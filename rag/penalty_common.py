"""Shared, source-checked time, subject and money rules for sanction lookups."""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import date
from typing import Any

from config.provision_validity import DEFERRED_PROVISIONS
from rag.context_builder import ContextBuilder
from rag.legal_time import EventTime, assess_source, query_event_time
from rag.statutory_lookup import LookupTopic

BOUNDARY = date(2026, 9, 10)


@dataclass(frozen=True)
class PenaltyAssessment:
    topic: LookupTopic | None = None
    clarification: str = ""
    minimum: int | None = None
    maximum: int | None = None
    unit: str = "đồng"
    formula: str = ""
    statutory_basis: str = ""
    inputs: dict[str, Any] = field(default_factory=dict)
    remedial_measures: tuple[str, ...] = ()
    organization_base: bool = False


@dataclass(frozen=True)
class PenaltyScope:
    event: EventTime
    ongoing: bool
    actor: str
    query: str

    @property
    def old(self) -> bool:
        return self.event.end < BOUNDARY

    @property
    def doc(self) -> str:
        return "ND_12_2022" if self.old else "ND_283_2026"

    @property
    def name(self) -> str:
        return "12/2022/NĐ-CP" if self.old else "283/2026/NĐ-CP"

    @property
    def actor_article(self) -> int:
        return 6 if self.old else 7


def penalty_scope(query: str, today: date | None = None) -> PenaltyScope | PenaltyAssessment:
    q = query.lower()
    event = query_event_time(query, today)
    if event.error:
        return PenaltyAssessment(clarification=event.error)
    ongoing = bool(re.search(r"vẫn (?:đang|còn)|đến (?:nay|hiện nay)|hiện (?:đang|nay)", q))
    ended = bool(re.search(r"đã (?:kết thúc|chấm dứt|khắc phục)|chỉ xảy ra|dứt điểm", q))
    if ongoing and ended:
        return PenaltyAssessment(clarification="Cần xác định hành vi nào đã kết thúc và hành vi nào còn đang diễn ra trước khi chọn quy định xử phạt.")
    if not event.explicit and not ongoing:
        return PenaltyAssessment(clarification="Cần thời điểm vi phạm và xác nhận hành vi đã kết thúc hay vẫn đang diễn ra để chọn đúng nghị định xử phạt.")
    if event.explicit and event.start < BOUNDARY and not ended and not ongoing:
        return PenaltyAssessment(clarification="Hành vi trước 10/09/2026 đã kết thúc trước ngày này hay vẫn đang diễn ra? Hai trường hợp có quy tắc chuyển tiếp khác nhau.")
    applies = query_event_time("", today) if ongoing else event
    if applies.start < date(2022, 1, 17) or applies.start < BOUNDARY <= applies.end:
        return PenaltyAssessment(clarification="Cần ngày xảy ra/kết thúc vi phạm cụ thể; khoảng thời gian này chưa xác định được một phiên bản nghị định áp dụng.")
    # References to a tariff for individuals/organizations do not identify an additional offender.
    actor_text = re.sub(r"\b(?:mức|khung) phạt(?: tiền)?\s+(?:(?:đối với|áp dụng cho|của) )?(?:cá nhân|tổ chức)\b",
                        "", q)
    if (not re.search(r"hộ kinh doanh|hộ gia đình|công ty|doanh nghiệp|hợp tác xã|tổ chức|cá nhân|đơn vị sự nghiệp", actor_text)
            or re.search(r"(?:so với|hay|hoặc)\s+(?:cá nhân|tổ chức|hộ kinh doanh)", q)):
        actor_text = q
    actors = {
        "hộ kinh doanh/hộ gia đình": bool(re.search(r"hộ kinh doanh|hộ gia đình", actor_text)),
        "tổ chức": bool(re.search(r"công ty|doanh nghiệp|hợp tác xã|tổ chức|đơn vị sự nghiệp", actor_text)),
        "cá nhân": bool(re.search(r"cá nhân", actor_text)),
    }
    selected = [actor for actor, present in actors.items() if present]
    if len(selected) != 1:
        return PenaltyAssessment(clarification="Cần xác định người sử dụng lao động/chủ thể vi phạm là doanh nghiệp/tổ chức, cá nhân hay hộ kinh doanh; mức phạt không giống nhau.")
    return PenaltyScope(applies, ongoing, selected[0], q)


def organization_exceptions(content: str) -> set[tuple[int, int | None]] | None:
    """Parse the closed exception list; unexpected source wording fails closed."""
    found = re.search(r"trừ trường hợp quy định tại\s*:?\s*(.+?)(?:của )?Nghị định này", content)
    if not found or not re.search(r"tổ chức bằng 0?2 lần mức phạt tiền đối với cá nhân", content):
        return None
    result: set[tuple[int, int | None]] = set()
    for part in found[1].split(";"):
        match = re.fullmatch(r"(?:khoản ([\d, ]+) )?Điều (\d+)", part.strip())
        if not match:
            return None
        article = int(match[2])
        if match[1]:
            if not re.fullmatch(r"\d+(?:,\s*\d+)*", match[1].strip()):
                return None
            result.update((article, int(clause)) for clause in match[1].split(","))
        else:
            result.add((article, None))
    return result


def checked_rows(builder: ContextBuilder, scope: PenaltyScope, ids: tuple[str, ...]) -> list[dict] | None:
    rows = [builder._get_chunk_by_id(cid) for cid in ids]
    if any(row is None or not assess_source(row, scope.event)[0] for row in rows):
        return None
    return [row for row in rows if row is not None]


def actor_basis(builder: ContextBuilder, scope: PenaltyScope, article: int, clause: int
                ) -> tuple[int, tuple[str, ...], bool] | PenaltyAssessment:
    cid = f"{scope.doc}#d{scope.actor_article}-k1"
    rows = checked_rows(builder, scope, (cid,))
    exceptions = organization_exceptions(rows[0]["content"]) if rows else None
    if exceptions is None:
        return PenaltyAssessment(clarification="Chưa kiểm chứng được quy tắc chủ thể và ngoại lệ của khung phạt; hệ thống không tự nhân đôi mức tiền.")
    organization_base = (article, None) in exceptions or (article, clause) in exceptions
    if organization_base and scope.actor != "tổ chức":
        return PenaltyAssessment(clarification="Điều khoản này quy định khung phạt đối với tổ chức. Cần kiểm tra đúng chủ thể và hành vi; không tự chia đôi để áp dụng cho cá nhân hoặc hộ kinh doanh.")
    ids = (cid,)
    actor_clause = 3 if scope.old else 2
    if scope.actor == "tổ chức":
        point = ("c" if "hợp tác xã" in scope.query else "b" if re.search(r"công ty|doanh nghiệp", scope.query)
                 else "d" if "đơn vị sự nghiệp" in scope.query else None)
        if point:
            ids += (f"{scope.doc}#d{scope.actor_article}-k{actor_clause}-{point}",)
    elif scope.actor == "hộ kinh doanh/hộ gia đình":
        ids += ("ND_118_2021#d3-k5" if scope.old else "ND_283_2026#d7-k3",)
    if not checked_rows(builder, scope, ids):
        return PenaltyAssessment(clarification="Thiếu quy định phân loại chủ thể còn hiệu lực cho thời điểm này.")
    return (2 if scope.actor == "tổ chức" and not organization_base else 1), ids, organization_base


def fixed_money_range(content: str) -> tuple[int, int] | None:
    if re.search(r"%|phần trăm|đối với mỗi|cho mỗi|trên mỗi|mỗi (?:người|lao động|lần|hành vi)|tối đa|không (?:quá|vượt quá)", content, re.I):
        return None
    matches = re.findall(r"\btừ\s+([\d.]+)\s+đồng\s+đến\s+([\d.]+)\s+đồng", content, re.I)
    if len(matches) != 1:
        return None
    if any(not re.fullmatch(r"(?:\d{1,3}(?:\.\d{3})+|\d+)", value) for value in matches[0]):
        return None
    lo, hi = (int(value.replace(".", "")) for value in matches[0])
    return (lo, hi) if 0 < lo <= hi else None


def money(value: int) -> str:
    return f"{value:,}".replace(",", ".")


def range_guide(scope: PenaltyScope, base: tuple[int, int], multiplier: int,
                reference: str, organization_base: bool = False) -> str:
    lo, hi = (value * multiplier for value in base)
    basis = ("Khung trong điều khoản đã là mức đối với tổ chức; không nhân đôi thêm. "
             if organization_base else "")
    household = ""
    if scope.actor == "hộ kinh doanh/hộ gia đình":
        reference_actor = "khoản 5 Điều 3 Nghị định 118/2021/NĐ-CP" if scope.old else "khoản 3 Điều 7 Nghị định 283/2026/NĐ-CP"
        household = f"Hộ kinh doanh/hộ gia đình áp dụng mức phạt như cá nhân theo {reference_actor}. "
    start, end = scope.event.start, scope.event.end
    if start == end:
        period = f"ngày {start:%d/%m/%Y}"
    elif start.month == end.month and start.year == end.year:
        period = f"tháng {start:%m/%Y}"
    else:
        period = f"giai đoạn từ {start:%d/%m/%Y} đến {end:%d/%m/%Y}"
    return (
        f"**Khung phạt tiền: {money(lo)}–{money(hi)} đồng.**\n\n"
        f"{reference} Nghị định {scope.name}. Chủ thể đã khai: {scope.actor}. "
        f"{household}{basis}Phép tính: [{money(base[0])}; {money(base[1])}] × {multiplier} "
        f"= [{money(lo)}; {money(hi)}] đồng, theo khoản 1 Điều {scope.actor_article}.\n\n"
        f"Đối chiếu theo {period} cho "
        f"{'hành vi vẫn đang diễn ra' if scope.ongoing else 'hành vi tại thời điểm đã khai'}. "
        "Đây là khung phạt cho một hành vi thuộc điều khoản đã xác định, chưa phải số tiền cụ thể trong quyết định xử phạt; "
        "cần xét thời hiệu, tình tiết tăng nặng/giảm nhẹ và các hành vi khác nếu có."
    )
def commencement_topic(query: str) -> LookupTopic | None:
    """Article 66 refers to two other instruments for its deferred start dates."""
    from rag.conversational import fold_vietnamese

    q = fold_vietnamese(query)
    if "283 2026" not in q:
        return None
    event = query_event_time(query)
    if event.error or event.start < BOUNDARY:
        return None
    decree = "ND_283_2026"
    if (re.search(r"ho kinh doanh|ho gia dinh", q) and "ca nhan" in q and re.search(r"gap doi|nhan doi|he so", q)
            and not re.search(r"bao nhieu tien|khieu nai|thu tuc|khac phuc|tra luong|sai pham cu the", q)):
        return LookupTopic("household_penalty_actor", "", ((decree, 7, (1, 3)),),
                           "Hộ kinh doanh và hộ gia đình **bị xử phạt như cá nhân** theo khoản 3 Điều 7 Nghị định "
                           "283/2026/NĐ-CP. Công ty có thể chịu mức phạt dành cho tổ chức. Bạn cần lấy đúng khung "
                           "của hành vi vi phạm, không nhân đôi mức của cá nhân khi chủ thể là hộ kinh doanh.")
    if "hieu luc" not in q or re.search(r"muc phat|bao nhieu tien|khieu nai|thu tuc", q):
        return None
    article_start = date.fromisoformat(DEFERRED_PROVISIONS[f"{decree}#d14"])
    power_start = date.fromisoformat(DEFERRED_PROVISIONS[f"{decree}#d61-k2"])
    article_day = article_start.strftime("%d/%m/%Y")
    power_day = power_start.strftime("%d/%m/%Y")
    if re.search(r"\bdieu 14\b", q) and "dieu 66" not in q:
        if event.start < article_start <= event.end:
            conclusion = f"Khoảng thời gian bạn hỏi đi qua ngày {article_day}. Điều 14 có hiệu lực kể từ ngày đó."
        elif event.end < article_start:
            conclusion = f"Ở thời điểm bạn nêu, Điều 14 chưa có hiệu lực. Ngày bắt đầu áp dụng là **{article_day}**."
        else:
            conclusion = f"Điều 14 đã có hiệu lực tại thời điểm bạn hỏi. Ngày bắt đầu áp dụng là **{article_day}**."
        guide = (conclusion + " Điều này quy định về tuyển dụng, quản lý người lao động Việt Nam làm việc cho tổ chức, "
                 "cá nhân nước ngoài tại Việt Nam. Khoản 3 Điều 66 gắn thời điểm áp dụng với ngày Nghị định 371/2026/NĐ-CP "
                 "có hiệu lực. [Thông tin hiệu lực Nghị định 371/2026/NĐ-CP](https://chinhphu.vn/?classid=1&docid=219635&orggroupid=2&pageid=27160)")
        return LookupTopic("article_14_commencement", "", ((decree, 66, (3,)),), guide, applicability_query=query)
    if "dieu 66" not in q or not re.search(r"moc|ngay nao|tu khi nao|thoi diem|muon hon", q):
        return None
    guide = (f"1. **Quy định chung.** Nghị định 283/2026/NĐ-CP có hiệu lực từ **{BOUNDARY:%d/%m/%Y}** theo khoản 1 Điều 66.\n\n"
             f"2. **Thẩm quyền xử phạt.** Khoản 2 Điều 61 và khoản 11 Điều 63 áp dụng từ **{power_day}**, cùng ngày "
             "Nghị định sửa đổi quy định về thẩm quyền xử phạt có hiệu lực (khoản 2 Điều 66). "
             "[Nghị định 311/2026/NĐ-CP](https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-311-2026-nd-cp-470244.htm)\n\n"
             f"3. **Tuyển dụng và quản lý lao động Việt Nam.** Các điểm e, g, h khoản 2 Điều 7 và Điều 14 áp dụng từ "
             f"**{article_day}** theo khoản 3 Điều 66 và ngày có hiệu lực của nghị định được dẫn chiếu. "
             "[Nghị định 371/2026/NĐ-CP](https://chinhphu.vn/?classid=1&docid=219635&orggroupid=2&pageid=27160)")
    return LookupTopic("penalty_commencement", "", ((decree, 66, (1, 2, 3)),), guide, applicability_query=query)
