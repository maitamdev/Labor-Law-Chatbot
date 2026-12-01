"""Apply working-time breaks to the reported shift, with separate evidence for handover."""
from __future__ import annotations

import re
from collections.abc import Sequence

from rag.calculation_inputs import asks_night_work_window
from rag.conversational import fold_accents, fold_vietnamese
from rag.paid_working_time import paid_activity
from rag.query_processor import mentions_time_off
from rag.statutory_lookup import DECREE, LABOR, LookupTopic, _has_separate_requests


def _text(query: str) -> str:
    return " ".join(fold_accents(query).split())


_MID = re.compile(r"\b(?:nghi giua (?:ca|gio|buoi)|giai lao|giua ca.{0,38}\bnghi|nghi an (?:trua|giua ca)|"
                  r"ca (?:lam viec )?\d+\s*(?:tieng|gio|h)\b.{0,30}\bduoc nghi (?:bao lau|may phut|bao nhieu phut))\b")
_CHANGE = re.compile(r"\b(?:nghi (?:chuyen|doi) ca|(?:nghi(?: ngoi)?(?: it nhat| toi thieu| bat buoc| lien tuc)?|"
                     r"khoang cach(?: toi thieu)?) giua (?:hai|2|cac) ca|"
                     r"(?:hai|2) ca (?:lam viec )?(?:lien tiep|lien ke).{0,42}\b(?:duoc nghi|phai nghi|cach nhau)|"
                     r"giua (?:hai|2) ca.{0,26}\bnghi|(?:ra|tan|het|ket thuc) ca\b[^.!?]{0,80}\b(?:vao|bat dau) (?:lam )?ca (?:moi|sau|khac)|"
                     r"(?:doi|chuyen) tu ca (?:toi|sang|chieu|dem|ngay) sang ca|(?:chuyen|doi) (?:sang )?ca(?: lam viec)? (?:khac|moi)|truoc khi (?:chuyen|doi) ca|"
                     r"(?:sau|roi).{0,40}(?:bat dau|vao|lam) ca (?:lam viec )?(?:khac|sau|tiep))\b")
_DURATION = r"(?P<n>\d+(?:[.,]\d+)?)\s*(?P<unit>phut|gio|tieng|h)\b(?:\s+(?P<extra>\d{1,2})\s*phut\b)?"
_QUALIFIERS = r"(?:(?:van|chi|co|duoc|la|lien tuc|dung)\s+)*"
_CLOCK = r"(\d{1,2})(?:\s*(?:[:h](\d{2})?|gio(?:\s+(\d{1,2})\s*phut)?))?\s*(sang|trua|chieu|toi|dem)?"
_NIGHT_WINDOW = re.compile(r"\b(?:lam(?: viec)?(?: theo ca| ca(?: dem| ngay)?)?|ca(?: lam viec| dem| ngay)?)"
                           r"(?: cua toi| cua em| keo dai)?\s+tu\s+" + _CLOCK + r"\s*(?:den|toi|[-–])\s*" + _CLOCK + r"\b")
_SHIFT_END_START = re.compile(
    r"\b(?:ra|tan|het|ket thuc) ca(?: (?:luc|vao))?\s+" + _CLOCK +
    r"[,; ]+(?:(hom sau|ngay sau|sang hom sau|(?:sang |hom )?nay)\s+)?"
    + _CLOCK + r"\s+(?:toi |em |da |phai |lai |moi )*(?:vao|bat dau) (?:lam )?ca (?:moi|sau|khac)\b"
)
_SHIFT_RESUMES = re.compile(
    r"\b(?:ra|tan|het|ket thuc) ca(?: (?:luc|vao))?\s+" + _CLOCK +
    r"(?: hom truoc)?[,; ]+(?:(?:va|roi|sau do|toi|em|lai|phai) )*"
    r"(?:vao|bat dau) (?:lam )?ca (?:moi|sau|khac)(?: (?:luc|vao))?\s+" + _CLOCK +
    r"(?:\s+((?:ngay )?hom sau|ngay mai))?\b"
)
_RELATED = re.compile(r"^(?:con\b|neu\b|vay\b|the\b|toi (?:xin )?dinh chinh|"
                      r"(?:thay|doi) (?:lai|thanh)|.*\b(?:van chi|ky do|ca do|truong hop tren)\b)")
_SHORT = re.compile(r"(?:con neu|vay neu|con|neu) (?:toi |em )?(?:chi )?(?:duoc )?(?:nghi |la )?" + _DURATION +
                    r"(?: lien tuc)?(?: thi sao| thi the nao|(?: thi)? co du khong)?[?!. ]*")
_OTHER_ISSUE = re.compile(r"\b(?:gio lam them|tang ca|luong lam dem|luong lam them|thu viec|bao hiem|"
                          r"xu phat|tien phat|khieu nai|khoi kien|cham dut|sa thai|boi thuong|"
                          r"mang thai|chua thanh nien|nuoi con|lai xe|khuyet tat|nghi phep|phep nam)\b")


def mentions_shift_rest(text: str) -> bool:
    return bool(_MID.search(text) or _CHANGE.search(text))


def _minutes(text: str, *patterns: str) -> float | None:
    values = set()
    for pattern in patterns:
        for match in re.finditer(pattern, text):
            value = float(match["n"].replace(",", ".")) * (1 if match["unit"] == "phut" else 60)
            if match["extra"] and match["unit"] != "phut":
                value += int(match["extra"])
            values.add(value)
    return values.pop() if len(values) == 1 else None


def _number(value: float) -> str:
    return f"{value:g}".replace(".", ",")


def _interval(minutes: float) -> str:
    hours, remainder = divmod(minutes, 60)
    return " ".join(part for part in (f"{_number(hours)} giờ" if hours else "",
                                      f"{_number(remainder)} phút" if remainder or not hours else "") if part)


def _clock_minutes(hour: str, minute: str, period: str | None) -> int | None:
    h, m = int(hour), int(minute)
    if h > 23 or m > 59:
        return None
    if ((period in ("chieu", "toi") and 1 <= h < 12) or (period == "dem" and 6 <= h < 12)
            or (period == "trua" and 1 <= h <= 4)):
        h += 12
    elif h == 12 and period in ("sang", "dem"):
        h = 0
    return 60 * h + m


def _rest_between_clocks(text: str, day_offset: int | None = None) -> int | None:
    between = _SHIFT_END_START.search(text)
    if between:
        ah, am1, am2, ap, next_day, bh, bm1, bm2, bp = between.groups()
    else:
        resumes = _SHIFT_RESUMES.search(text)
        if not resumes:
            return None
        ah, am1, am2, ap, bh, bm1, bm2, bp, next_day = resumes.groups()
    start = _clock_minutes(ah, am1 or am2 or "0", ap)
    end = _clock_minutes(bh, bm1 or bm2 or "0", bp)
    if start is None or end is None:
        return None
    if day_offset is None:
        if next_day and next_day.endswith("nay"):
            before = text[:between.start()] if between else ""
            if re.search(r"\b(?:hom|dem|toi) qua\b[^.!?]{0,32}$", before):
                day_offset = 1
            elif re.search(r"\b(?:hom|sang) nay\b[^.!?]{0,32}$", before):
                day_offset = 0
            else:
                return None
        if re.search(r"(?:chua|khong) (?:ro|nho) ngay", text) or (not next_day and end <= start):
            return None
        if day_offset is None:
            day_offset = int(bool(next_day))
    gap = end - start + day_offset * 1440
    return gap if gap >= 0 else None


def shift_day_reply(query: str, pending: str) -> LookupTopic | None:
    prior = _text(pending)
    if not (_CHANGE.search(prior) and (_SHIFT_END_START.search(prior) or _SHIFT_RESUMES.search(prior))
            and _rest_between_clocks(prior) is None):
        return None
    answer = re.fullmatch(r"(?:(?:toi |em )?(?:tan|het|ket thuc) ca hom truoc )?"
                          r"(?:ca (?:moi|sau|khac) (?:bat dau )?)?(?:ngay |sang |toi |chieu )*"
                          r"(hom sau|hom do|cung ngay|(\d{1,2}) ngay sau)(?: a)?", fold_vietnamese(query))
    if not answer:
        return None
    days = int(answer[2]) if answer[2] else int(answer[1] == "hom sau")
    gap = _rest_between_clocks(prior, days)
    if gap is None:
        return None
    return _change_rest_topic(gap, applicability=pending)


def _change_rest_topic(gap: float | None, *, unclear_day: bool = False, applicability: str = "") -> LookupTopic:
    guide = "Theo Điều 110 Bộ luật Lao động, người làm việc theo ca được nghỉ **ít nhất 12 giờ** trước khi chuyển sang ca làm việc khác."
    clarify = ""
    if gap is not None:
        guide += (f" Khoảng nghỉ {_interval(gap)} của bạn đã đạt mức tối thiểu."
                  if gap >= 720 else f" Bạn chỉ được nghỉ {_interval(gap)} giữa hai ca, còn thiếu {_interval(720-gap)}.")
    elif unclear_day:
        guide += " Cần xác định ngày của hai ca mới tính được khoảng nghỉ thực tế."
        clarify = "Ca mới bắt đầu ngay hôm sau hay sau đó bao nhiêu ngày?"
    return LookupTopic("Nghỉ trước khi chuyển ca", "", (), guide, clarification=clarify, applicability_query=applicability,
                       exact_chunk_ids=(f"{LABOR}#d110",))


def _facts(text: str) -> dict[str, float]:
    work = _minutes(text, r"\b(?:lam(?: viec)?(?: (?:theo )?ca(?: (?:ban )?(?:dem|ngay))?)?|"
                    r"ca(?: lam viec)? (?:dai|keo dai)|thoi luong ca)\s+(?:(?:dung|du|tron)\s+)?" + _DURATION,
                    r"(?:^|[.!?]\s+)ca(?: lam viec)?\s+" + _DURATION)
    night = _minutes(text, _DURATION + r"\s+(?:(?:lam viec|lam|vao)\s+)?(?:ban dem|trong khung gio ban dem)\b")
    if "ban ngay" in text and not re.search(r"ban dem|ca dem", text):
        night = 0
    window = _NIGHT_WINDOW.search(text)
    if window:
        ah, am1, am2, ap, bh, bm1, bm2, bp = window.groups()
        start = _clock_minutes(ah, am1 or am2 or "0", ap)
        end = _clock_minutes(bh, bm1 or bm2 or "0", bp)
        if start is not None and end is not None and start != end:
            if end < start:
                end += 1440
            if work is None:
                work = end - start
            if night is None:
                night = sum(max(0, min(end, b) - max(start, a)) for a, b in ((0, 360), (1320, 1800)))
    if night is None and ("ca ban ngay" in text or re.search(r"\b(?:chuyen|doi) sang ca ngay\b", text)):
        night = 0
    mid_pattern = r"\b(?:nghi giua (?:ca|gio)|giai lao)\s+" + _QUALIFIERS + _DURATION
    # A proposed minimum in a question is not an observed break in the shift.
    reported = re.sub(r"\b(?:co (?:duong nhien |mac nhien )?duoc|lieu co|co phai|phai duoc|"
                      r"co quyen|duoc phep) nghi [^.?!;]*", "", text)
    if re.search(mid_pattern, reported):
        mid = _minutes(reported, mid_pattern)
    else:
        # A duration qualified by "giữa hai ca" is a separate interval.
        mid_text = " ".join(part for part in re.split(r"[;!?]|(?<!\d)[.,]|[.,](?!\d)", reported) if not _CHANGE.search(part))
        mid = _minutes(mid_text, r"\b(?:chi |cho |duoc )nghi\s+" + _QUALIFIERS + _DURATION)
    gap = _minutes(text, r"\b(?:nghi chuyen ca|(?:nghi|khoang cach) giua (?:hai|2) ca|truoc ca sau)\s+" + _QUALIFIERS + _DURATION,
                   r"\bgiua (?:hai|2) ca(?: toi| em| minh)? (?:chi )?(?:duoc )?nghi\s+" + _QUALIFIERS + _DURATION,
                   _DURATION + r"\s+sau\s+(?:lai |toi |phai |moi |da |toi lai |toi phai )*(?:bat dau|vao|lam) ca")
    if gap is None:
        gap = _minutes(reported, r"\b(?:toi|em|minh) (?:chi )?(?:duoc )?nghi\s+" + _DURATION
                       + r"\s+truoc khi (?:chuyen|doi)(?: sang)? ca")
    if gap is None:
        gap = _rest_between_clocks(text)
    return {k: v for k, v in (("work", work), ("night", night), ("mid", mid), ("gap", gap)) if v is not None}


def _weekly_rest(query: str) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (not re.search(r"\b(?:moi tuan|hang tuan|trong (?:mot )?tuan|ngay nghi tuan|chu ky lao dong)\b", q)
            or not mentions_time_off(query) or _has_separate_requests(query)
            or re.search(r"nghi phep|phep nam|nghi giua|chuyen ca|nghi viec|bao hiem|lam them|tang ca|"
                         r"tien luong|tien cong|xu phat|khieu nai|chua thanh nien|mang thai|nuoi con", q)):
        return None
    if re.search(r"nghi le|ngay le|nghi tet|ngay tet|nghi bu", q):
        if not re.search(r"trung|roi vao|(?:le|tet).{0,25}(?:dung|cung) (?:vao )?(?:chu nhat|thu |ngay nghi)", q):
            return None
        clause = 3
        guide = ("Nếu ngày nghỉ hằng tuần của bạn trùng ngày nghỉ lễ, Tết theo khoản 1 Điều 112 Bộ luật "
                 "Lao động, bạn được **nghỉ bù ngày nghỉ hằng tuần vào ngày làm việc kế tiếp**, theo khoản 3 Điều 111.")
    elif re.search(r"chu nhat|ngay nao trong tuan|ngay khac trong tuan|noi quy|ai (?:duoc )?quyet dinh", q):
        clause = 2
        guide = ("Công ty có thể chọn **Chủ nhật hoặc một ngày xác định khác trong tuần** làm ngày nghỉ hằng "
                 "tuần. Công ty phải ghi ngày nghỉ đã chọn vào nội quy lao động (khoản 2 Điều 111 Bộ luật Lao động).")
    elif re.search(r"bao nhieu (?:gio|ngay)|may (?:gio|ngay)|toi thieu|it nhat|lien tuc|binh quan|chu ky lao dong", q):
        clause = 1
        normal = "Thông thường, bạn được **nghỉ ít nhất 24 giờ liên tục mỗi tuần**."
        exception = ("Khi chu kỳ lao động đặc biệt khiến công ty không thể bố trí nghỉ hằng tuần, công ty "
                     "vẫn phải bảo đảm bạn được nghỉ **bình quân ít nhất 4 ngày trong một tháng**.")
        guide = (exception if "chu ky" in q and "bao nhieu ngay" in q else normal + " " + exception)
        guide += " Đây là quy định tại khoản 1 Điều 111 Bộ luật Lao động."
    else:
        return None
    return LookupTopic("weekly_rest_application", "", (), guide, applicability_query=query,
                       exact_chunk_ids=(f"{LABOR}#d111-k{clause}",))


def shift_rest_topics(query: str, previous: Sequence[str] = ()) -> list[LookupTopic]:
    text = _text(query)
    activity = paid_activity(query) or _weekly_rest(query)
    if activity:
        return [activity]
    if asks_night_work_window(query):
        return [LookupTopic("night_work_window", "", (),
                            "Theo Điều 106 Bộ luật Lao động, **giờ làm việc ban đêm bắt đầu lúc 22 giờ "
                            "và kết thúc lúc 6 giờ sáng hôm sau**. Nếu ca làm việc chỉ trùng một phần "
                            "khoảng này, chỉ phần thời gian làm việc trong khung đó được tính là giờ ban đêm.",
                            applicability_query=query, exact_chunk_ids=(f"{LABOR}#d106",))]
    mid, change = bool(_MID.search(text)), bool(_CHANGE.search(text))
    short = _SHORT.fullmatch(text)
    if short and previous:
        prior = next((_text(item) for item in reversed(previous) if not _SHORT.fullmatch(_text(item))), "")
        if not _OTHER_ISSUE.search(prior):
            mid, change = bool(_MID.search(prior)), bool(_CHANGE.search(prior))
            if mid == change:
                return []  # A bare duration cannot identify one of two questions.
    if not (mid or change) or _OTHER_ISSUE.search(text):
        return []
    # A statement about an observed break cannot decide a different legal request.
    if re.search(r"thu tuc|duoc doi tien|nghi (?:hang |moi )?tuan|gio (?:moi |mot )?tuan|ky luat|co phai ky|tien luong.{0,20}bao nhieu|"
                 r"bao nhieu (?:tuoi|tien)|di muon|di tre|tinh phep", text):
        return []
    facts: dict[str, float] = {}
    if _RELATED.search(text):
        history = []
        for earlier in reversed(previous):
            folded = _text(earlier)
            if _SHORT.fullmatch(folded):
                continue
            if _OTHER_ISSUE.search(folded) or not (_MID.search(folded) or _CHANGE.search(folded)):
                break
            history.append(folded)
            if not _RELATED.search(folded):
                break
        for earlier in reversed(history):
            facts.update(_facts(earlier))
    current = _facts(text)
    if short:
        duration = _minutes(text, _SHORT.pattern)
        if duration is not None:
            current["mid" if mid else "gap"] = duration
    if "work" in current and "night" not in current and current["work"] != facts.get("work"):
        facts.pop("night", None)
    facts.update(current)
    if facts.get("night", 0) > facts.get("work", float("inf")):
        facts.pop("night")
    for clause in re.split(r"[;!?]|(?<!\d)[.,]|[.,](?!\d)|\bnhung\b", text):
        if not re.search(r"khong ro|khong nho|khong phai|uoc chung|khoang tu|"
                         r"\d+(?:\s*(?:phut|gio|tieng))?\s*(?:[-–]|hay|hoac)\s*\d+\s*(?:gio|phut|tieng)", clause):
            continue
        # One unknown interval must not discard the facts about the other.
        if _CHANGE.search(clause):
            facts.pop("gap", None)
        if _MID.search(clause):
            facts.pop("mid", None)
        if re.search(r"(?:gio|tieng) (?:lam )?ban dem|khung gio ban dem", clause):
            facts.pop("night", None)
        if re.search(r"(?:lam ca|ca keo dai)", clause) and not mentions_shift_rest(clause):
            facts.pop("work", None)
    topics = []
    if mid:
        ids = [f"{LABOR}#d109-k1", f"{DECREE}#d64-k1"]
        work, night, actual = (facts.get(k) for k in ("work", "night", "mid"))
        if work is not None and work < 360:
            guide = ("Riêng ca làm việc bạn nêu ngắn hơn 6 giờ. Khoản 1 Điều 109 áp dụng mức nghỉ tối thiểu "
                     "khi tổng thời gian làm việc theo quy định đạt 6 giờ trở lên trong ngày. Các đợt nghỉ giải lao khác do công ty bố trí trong nội quy.")
            ids.append(f"{LABOR}#d109-k2")
        else:
            limit = 45 if night is not None and night >= 180 else 30 if night is not None else None
            if limit and night is not None and (work is not None or night >= 360):
                guide = f"Với ca làm việc bạn nêu, bạn được nghỉ giữa giờ **ít nhất {limit} phút liên tục**."
                if night is not None and 0 < night < 180:
                    guide += (f" Bạn làm {_number(night / 60)} giờ trong khung ban đêm. "
                              "Mức nghỉ 45 phút áp dụng khi có ít nhất 3 giờ làm việc trong khung giờ ban đêm.")
                if actual is not None:
                    if actual < limit:
                        guide += f" Bạn chỉ được nghỉ {_number(actual)} phút, còn thiếu {_number(limit-actual)} phút."
                    elif re.search(r"chia (?:nho|thanh)|ngat quang|nhieu (?:dot|lan)|khong lien tuc", text):
                        each = _minutes(text, r"\bmoi (?:lan|dot)(?: nghi)?\s+" + _DURATION)
                        if (each is not None and each < limit) or (each is None and actual == limit):
                            guide += f" Các đợt nghỉ ngắn cộng lại chưa đủ điều kiện. Bạn cần có một lần nghỉ liên tục đủ {limit} phút."
                        elif each is not None:
                            guide += f" Mỗi đợt nghỉ {_number(each)} phút liên tục đã đủ mức tối thiểu."
                        else:
                            guide += f" Nếu công ty chia nhỏ giờ nghỉ, bạn vẫn phải có ít nhất một lần nghỉ liên tục đủ {limit} phút."
                    else:
                        guide += f" Nếu {_number(actual)} phút đó là một lần nghỉ liên tục thì bạn đã được nghỉ đủ."
            else:
                if re.search(r"\b(?:ban dem|ca dem|lam dem)\b", text):
                    guide = ("Bạn được nghỉ giữa giờ **ít nhất 45 phút liên tục** nếu làm việc **từ 6 giờ trở "
                             "lên trong ngày** và có **ít nhất 3 giờ** làm trong khung 22 giờ đến 6 giờ sáng "
                             "hôm sau. Nếu làm đủ 6 giờ trong ngày nhưng có dưới 3 giờ trong khung ban đêm, "
                             "bạn được nghỉ ít nhất 30 phút liên tục.")
                else:
                    guide = ("Nếu làm việc từ 6 giờ trở lên trong ngày, bạn được nghỉ **ít nhất 30 phút liên tục**. "
                             "Trong ngày làm việc đủ điều kiện đó, nếu có ít nhất 3 giờ làm trong khung 22 giờ "
                             "đến 6 giờ sáng hôm sau, mức nghỉ là **ít nhất 45 phút liên tục**.")
                ids.append(f"{LABOR}#d106")
                if actual is not None and work is not None and actual < 30:
                    guide += f" Bạn chỉ được nghỉ {_number(actual)} phút nên chưa đạt cả mức 30 phút."
            guide += " Căn cứ là khoản 1 Điều 109 Bộ luật Lao động và khoản 1 Điều 64 Nghị định 145/2020/NĐ-CP."
        criteria = ("ca lien tuc" in text and re.search(r"tieu chi|dau hieu|dieu kien (?:nao|de)|"
                                                        r"the nao (?:la|duoc coi)|duoc coi la khi nao", text))
        if criteria:
            guide = ("Để thời gian nghỉ giữa ca được tính vào giờ làm việc, bạn đối chiếu **cả ba điều kiện** "
                     "tại khoản 2 và khoản 3 Điều 63 Nghị định 145/2020/NĐ-CP.\n\n"
                     "1. Trong 24 giờ liên tục, có ít nhất **hai người hoặc hai nhóm người** thay phiên nhau "
                     "làm việc tại cùng một vị trí.\n\n2. Ca làm việc của bạn kéo dài **ít nhất 6 giờ**.\n\n"
                     "3. Thời gian chuyển tiếp giữa hai ca liền kề **không quá 45 phút**.")
            ids = [f"{LABOR}#d109-k1", f"{DECREE}#d63-k2", f"{DECREE}#d63-k3",
                   f"{DECREE}#d63-k3-a", f"{DECREE}#d63-k3-b"]
        elif re.search(r"tinh (?:vao|la) (?:thoi gian|thoi gio|gio) lam|(?:huong|tinh|tra|tru) luong|cham cong", text):
            interrupted = re.search(r"\bgian doan|khong (?:phai |lam (?:viec )?theo )?ca lien tuc", text)
            opening = ("Nếu bạn làm theo giờ hành chính bị gián đoạn như đã nêu, **giờ nghỉ giữa ca không mặc "
                       "nhiên được tính là giờ làm việc hưởng lương.** " if interrupted else
                       "**Công ty phải tính giờ nghỉ giữa ca theo quy định vào giờ làm việc có hưởng lương "
                       "khi bạn làm theo ca liên tục đủ điều kiện.** ")
            terms = ("Khoản 1 Điều 109 Bộ luật Lao động và khoản 2 Điều 64 Nghị định 145/2020/NĐ-CP áp dụng "
                     "quy tắc tính giờ nghỉ này khi có ít nhất hai người hoặc hai nhóm thay phiên nhau ở cùng "
                     "vị trí trong 24 giờ, ca làm việc dài ít nhất 6 giờ và thời gian chuyển tiếp giữa hai ca "
                     "liền kề không quá 45 phút. Ngoài trường hợp đó, khoản 4 Điều 64 khuyến khích bạn và công "
                     "ty thỏa thuận tính thời gian nghỉ vào giờ làm việc.")
            if not interrupted:
                terms += " Khoản 1 Điều 58 của Nghị định xác nhận đây là thời giờ làm việc được hưởng lương."
            duration_asked = actual is not None or re.search(r"bao lau|bao nhieu phut|may phut|nghi toi thieu", text)
            if duration_asked:
                guide += "\n\n" + opening + terms
            else:
                guide = opening + terms
                ids = [f"{LABOR}#d109-k1"]
            ids.extend((f"{DECREE}#d63-k2", f"{DECREE}#d63-k3-a", f"{DECREE}#d63-k3-b",
                        f"{DECREE}#d64-k2", f"{DECREE}#d64-k4"))
            if not interrupted:
                ids.append(f"{DECREE}#d58-k1")
        if re.search(r"\b(?:nghi|giai lao)\b[^.!?,;]{0,38}(?<!bat )\b(?:dau|cuoi) (?:gio lam viec|ca)|"
                     r"ai (?:duoc )?(?:quyet dinh|chon) (?:gio|luc) nghi", text):
            guide = ("Công ty được quyết định thời điểm nghỉ giữa giờ trong ca, nhưng phải bố trí khoảng nghỉ "
                     "sau khi ca đã bắt đầu và trước khi ca kết thúc (khoản 3 Điều 64 Nghị định 145/2020/NĐ-CP). "
                     + guide)
            ids.append(f"{DECREE}#d64-k3")
        topics.append(LookupTopic("Nghỉ giữa ca", "", (), guide, exact_chunk_ids=tuple(ids)))
    if change:
        unclear = "gap" not in facts and bool(_SHIFT_RESUMES.search(text) or _SHIFT_END_START.search(text))
        topics.append(_change_rest_topic(facts.get("gap"), unclear_day=unclear))
    return topics
