"""Read a simple probation duration from the applicable, complete source.

This branch needs an explicit job requirement. It does not decide wage,
termination, repeat-probation or contract disputes from a duration alone.
"""
from __future__ import annotations

import re
from dataclasses import dataclass

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.probation_facts import CONTRACT_PERIOD, TIER_LABELS, is_contract_under_one_month, probation_job_tier
from rag.statutory_lookup import LABOR, LookupTopic, complete_topic_context


@dataclass(frozen=True)
class ProbationDurationAssessment:
    topic: LookupTopic | None = None
    clarification: str = ""


def probation_result(query: str) -> LookupTopic | None:
    text = fold_vietnamese(query)
    if ("thu viec" in text and re.search(r"cung (?:mot )?(?:cong viec|vi tri)|chinh cong viec do", text)
            and re.search(r"(?:gia han|thu viec lai|(?:thu viec|thu) them \d+ ngay|lan (?:thu )?(?:hai|2)|them (?:mot|1) lan)", text)
            and not re.search(r"phat|boi thuong|luong|tranh chap|cong viec khac|chuc danh khac|khoi kien|khieu nai", text)):
        guide = ("Công ty chỉ được thử việc **một lần đối với một công việc** theo Điều 25 Bộ luật Lao động. "
            "Nếu đã kết thúc đợt thử việc, công ty không được yêu cầu bạn thử việc lần thứ hai cho cùng công việc đó. "
            "Công ty phải thông báo kết quả. Nếu bạn không đạt yêu cầu, hợp đồng thử việc hoặc hợp đồng lao động đã "
            "giao kết có nội dung thử việc sẽ chấm dứt theo khoản 1 Điều 27.")
        ids = [f"{LABOR}#d25", f"{LABOR}#d27-k1"]
        if (re.search(r"(?:cong viec|vi tri|noi lam viec) (?:yeu cau|can) (?:trinh do )?(?:cao dang|dai hoc)", text)
                and re.search(r"da thu viec (?:du )?60 ngay\b", text)):
            guide = ("**Không.** Nếu công việc yêu cầu trình độ từ cao đẳng trở lên, 60 ngày bạn đã thử "
                     "là mức tối đa theo khoản 2 Điều 25. Công ty không thể thử thêm ngày nào cho công việc đó. " + guide)
            ids.append(f"{LABOR}#d25-k2")
        return LookupTopic("probation_once_per_job", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(ids))
    if "thu viec" not in text or re.search(
            r"khong thong bao|chua thong bao|van (?:di )?lam|tiep tuc di lam|het han .*ngay|"
            r"tu dong|mac nhien|luong|bao hiem|bhxh|bhyt|bhtn|boi thuong|phan biet|gia han|tranh chap|"
            r"phat|khieu nai|khoi kien|thiet hai|mang thai|van ban|hinh thuc thong bao", text):
        return None
    if not re.search(r"ket thuc|sau thu viec|thong bao ket qua|dat yeu cau", text):
        return None
    if not re.search(r"thong bao|phai lam gi|xu ly|tiep tuc (?:thuc hien|ky)|phai ky|cham dut", text):
        return None
    notice = ("Khi kết thúc thời gian thử việc, công ty **phải thông báo kết quả cho người lao động** "
              "theo khoản 1 Điều 27 Bộ luật Lao động.")
    incorporated = re.search(r"ghi .{0,18}trong (?:hdld|hop dong lao dong)|thoa thuan trong (?:hdld|hop dong lao dong)", text)
    separate = "hop dong thu viec rieng" in text
    if incorporated and not separate and "khong dat" in text and re.search(r"cham dut|dieu 34", text):
        return LookupTopic("incorporated_probation_termination", "", (),
                           "**Có. Khi nội dung thử việc được ghi trong hợp đồng lao động và người lao động không đạt "
                           "yêu cầu, hợp đồng lao động chấm dứt** theo khoản 13 Điều 34 Bộ luật Lao động. " + notice +
                           "\n\nNếu một bên hủy bỏ thỏa thuận ngay trong thời gian thử việc, khoản 13 Điều 34 cũng "
                           "xác định đây là căn cứ chấm dứt. Khi đó mỗi bên có quyền hủy mà không cần báo trước và "
                           "không phải bồi thường chỉ vì việc hủy, theo khoản 2 Điều 27.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d34-k13", f"{LABOR}#d27-k1", f"{LABOR}#d27-k2"))
    if "khong dat" in text:
        guide = ("Nếu thử việc không đạt yêu cầu, hợp đồng thử việc riêng hoặc hợp đồng lao động có thỏa thuận "
                 "thử việc đã giao kết sẽ chấm dứt.\n\n" + notice)
    elif "dat yeu cau" in text and bool(incorporated) != separate:
        outcome = ("Hai bên **tiếp tục thực hiện hợp đồng lao động đã ký** khi người lao động đạt yêu cầu. "
                   "Hai bên không cần ký lại hợp đồng chỉ vì đã hết thử việc." if incorporated else
                   "Khi người lao động đạt yêu cầu sau khi ký hợp đồng thử việc riêng, công ty **phải giao kết "
                   "hợp đồng lao động** với người lao động.")
        guide = outcome + "\n\n" + notice
    elif "thong bao" in text or "ket qua" in text:
        guide = (notice + "\n\n1. Nếu đạt yêu cầu, hai bên tiếp tục thực hiện hợp đồng lao động đã ký. Nếu trước đó "
                 "chỉ ký hợp đồng thử việc riêng, công ty phải giao kết hợp đồng lao động.\n"
                 "2. Nếu thử việc không đạt yêu cầu, hợp đồng lao động có thỏa thuận thử việc hoặc hợp đồng thử việc "
                 "đã ký sẽ chấm dứt.")
    else:
        return None
    return LookupTopic("probation_result", "", ((LABOR, 27, (1,)),), guide, applicability_query=query)


def probation_agreement(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if (re.search(r"\bdieu 25\b", q) and re.search(r"\b0?6 ngay\b", q)
            and re.search(r"cong viec (?:khac|thong thuong)", q)
            and "ngay lich" in q and "ngay lam viec" in q
            and not re.search(r"nghi dinh|thong tu|bao hiem|bhxh|luat viec lam|luat dan su|luat doanh nghiep", q)):
        return LookupTopic("probation_working_days", "", ((LABOR, 25, (4,)),),
                           "Khoản 4 Điều 25 Bộ luật Lao động quy định **tối đa 6 ngày làm việc** đối với công việc "
                           "thuộc nhóm còn lại. Bạn đếm những ngày làm việc theo lịch làm việc áp dụng. "
                           "Một ngày nghỉ thực tế nằm giữa hai ngày làm việc không được cộng vào sáu ngày thử việc.", applicability_query=query)
    if "thu viec" not in q or re.search(r"luong toi thieu|bhxh|bao hiem|boi thuong|xu phat|khieu nai|"
                                        r"nghi viec|cham dut|sa thai|gia han hop dong|cong chuc|vien chuc", q):
        return None
    if (is_contract_under_one_month(q)
            and re.search(r"(?:duoc|co the|phai|bat buoc|ap dung)(?: phep)? (?:thoa thuan )?thu viec|"
                          r"(?:duoc|co the) (?:de nghi|yeu cau|cho) (?:toi |em |minh |nguoi lao dong )?thu viec|"
                          r"thu viec .{0,25}(?:duoc|dung) khong$|thu viec .{0,40}co duoc thoa thuan (?:nhu vay|nhu the) khong$|"
                          r"thoa thuan thu viec (?:nhu (?:vay|the)|nay) (?:co )?(?:duoc|hop phap|dung luat) khong", q)
            and not re.search(r"tro cap|thu tuc|tra giay|lam them|(?:tinh|doi|truy linh) (?:tien )?luong|"
                              r"(?:luong|tien) (?:la )?(?:bao nhieu|the nao)", q)):
        wage = " Một mức lương thử việc do công ty đề xuất cũng không làm thay đổi điều kiện này." if "luong" in q else ""
        return LookupTopic("short_contract_probation", "", ((LABOR, 24, (3,)),),
                           "Hai bên **không được thỏa thuận thử việc** trong trường hợp này. Khoản 3 Điều 24 "
                           "Bộ luật Lao động quy định hợp đồng lao động có thời hạn dưới 1 tháng không áp dụng "
                           "thử việc." + wage, applicability_query=query)
    if re.search(r"cung (?:mot|1) (?:cong viec|vi tri)", q) and re.search(r"hai lan|2 lan|lan (?:hai|2)|may lan", q):
        return LookupTopic("probation_once_per_job", "", (), "Hai bên chỉ được thử việc **một lần đối với một công việc** "
                           "theo Điều 25 Bộ luật Lao động. Nếu đã thử việc ở công việc đó, công ty không được yêu cầu "
                           "thử lần thứ hai với lý do cần thêm thời gian đánh giá.", applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d25",))
    if (re.search(r"cong viec moi|vi tri moi", q) and re.search(r"hoan toan khac|khac (?:han|voi) cong viec cu", q)
            and re.search(r"da thu viec|tung thu viec", q) and re.search(r"co cam|co duoc|duoc phep|co the", q)
            and not re.search(r"ep buoc|bat buoc|tu y|ha luong|doi ten|doi chuc danh|tranh chap", q)):
        return LookupTopic("probation_different_job", "", ((LABOR, 24, (1, 3)), (LABOR, 25, ()), (LABOR, 26, ())),
                           "Nếu công việc mới **thực sự khác** công việc đã thử, hai bên có thể thỏa thuận thử việc "
                           "cho công việc mới. Điều 25 Bộ luật Lao động giới hạn một lần thử việc **cho từng công việc**. "
                           "Đổi tên chức danh trong khi công việc vẫn như cũ không tạo thêm một lần thử việc.\n\n"
                           "Hai bên phải thỏa thuận, tuân thủ thời hạn theo nhóm công việc mới và trả lương thử việc ít nhất "
                           "85% mức lương của công việc đó. Hợp đồng lao động dưới một tháng không áp dụng thử việc "
                           "(Điều 24–26 Bộ luật Lao động).", applicability_query=query)
    if not re.search(r"hop dong thu viec|thoa thuan thu viec|noi dung thu viec", q):
        return None
    if (re.search(r"noi dung|ghi nhung gi", q) and re.search(r"gom|toi thieu|can (?:ghi|co)|phai co|chu yeu", q)
            and "hop dong thu viec" in q):
        base = f"{LABOR}#d24-k2"
        clause = builder._get_chunk_by_id(base) or {}
        points = re.search(r"các điểm ([a-zđ, và]+) khoản 1 Điều 21", clause.get("content", ""))
        if not points:
            return None
        keys = re.findall(r"\b[a-zđ]\b", points[1])
        ids = tuple(f"{LABOR}#d21-k1-{point}" for point in keys)
        items = ["Thời gian thử việc."]
        for point, cid in zip(keys, ids, strict=True):
            row = builder._get_chunk_by_id(cid) or {}
            item = re.match(rf"^{point}\)\s*(.+)", row.get("content", ""))
            if not item:
                return None
            items.append(item[1].strip().rstrip(";.") + ".")
        if not ids:
            return None
        guide = ("Theo khoản 2 Điều 24 Bộ luật Lao động, hợp đồng thử việc riêng phải ghi thời gian thử việc "
                 "và các thông tin được dẫn chiếu ở khoản 1 Điều 21.\n\n" +
                 "\n".join(f"{i}. {item}" for i, item in enumerate(items, 1)))
        return LookupTopic("probation_agreement_contents", "", (), guide, applicability_query=query, exact_chunk_ids=(base, *ids))
    if (re.search(r"trong (?:hdld|hop dong lao dong)|hop dong thu viec rieng", q)
            and re.search(r"co the|bat buoc|phai ky|hai cach|hinh thuc", q)
            and not re.search(r"bao lau|toi da|bao nhieu|da ky|chua ky|hai lan|2 lan|thu lan|thoi han \d", q)):
        return LookupTopic("probation_agreement_form", "", ((LABOR, 24, (1,)), (LABOR, 27, (1,))),
                           "Hai bên có thể chọn **một trong hai cách** theo khoản 1 Điều 24 Bộ luật Lao động.\n\n"
                           "1. Hai bên ghi nội dung thử việc ngay trong hợp đồng lao động. Nếu thử việc đạt yêu cầu, "
                           "hai bên tiếp tục thực hiện hợp đồng đã ký.\n"
                           "2. Hai bên ký hợp đồng thử việc riêng. Nếu thử việc đạt yêu cầu, người sử dụng lao động "
                           "phải giao kết hợp đồng lao động với người lao động theo khoản 1 Điều 27.", applicability_query=query)
    return None


def probation_duration(query: str, builder: ContextBuilder) -> ProbationDurationAssessment | None:
    q = fold_vietnamese(query)
    if "thu viec" not in q or is_contract_under_one_month(query):
        return None
    if not re.search(r"thoi gian|bao lau|toi da|\d+\s*ngay|may ngay|bao nhieu ngay", q):
        return None
    # A stated duration of at least one month is a contract fact, not a
    # separate question about the contract. Keep mixes and sub-month cases out.
    scope = CONTRACT_PERIOD.sub(" ", re.sub(r"\bmot (thang|nam)\b", r"1 \1", q))
    if len(q.split()) > 85 or re.search(
        r"luong|bao hiem|bhxh|bao truoc|cham dut|sa thai|\bphat\b|boi thuong|"
        r"hop dong|thu viec (?:lan|tiep)|lan thu|gia han|nghi viec|nghi le|ngay nghi|"
        r"khieu nai|khoi kien|cong chuc|vien chuc", scope,
    ):
        return None
    role = (r"(?:(?:o |tai )?(?:vi tri|chuc danh) )?(?:tong giam doc|giam doc(?: dieu hanh)?)")
    trial_title = re.search(rf"\bthu viec {role}\b", q)
    tier = probation_job_tier(query)
    if trial_title and not tier:
        tier = "probation_enterprise_manager"
    if tier is None:
        return None
    clause = {"probation_enterprise_manager": 1, "probation_college_degree": 2,
              "probation_intermediate": 3, "probation_other_work": 4}[tier]
    topic = LookupTopic("probation_duration", "", ((LABOR, 25, ()), (LABOR, 24, (3,))), "",
                        applicability_query=query, exact_chunk_ids=(f"{LABOR}#d25-k{clause}",))
    context = complete_topic_context(builder, topic, query)
    if context is None:
        return ProbationDurationAssessment(clarification="Chưa đủ phiên bản điều luật có hiệu lực tại thời điểm bạn nêu để xác định thời gian thử việc.")
    selected = next((b for b in context.evidence_blocks
                     if str(b.article_number) == "25" and str(b.clause_number) == str(clause) and not b.point), None)
    text = " ".join(selected.content.split()) if selected else ""
    duration = re.search(r"Không quá\s+(\d+)\s+(ngày(?: làm việc)?)\b", text)
    all_text = " ".join(b.content for b in context.evidence_blocks)
    if not duration or "chỉ được thử việc một lần" not in all_text or "dưới 01 tháng" not in all_text:
        return ProbationDurationAssessment(clarification="Thiếu toàn văn giới hạn và điều kiện thử việc; chưa thể kết luận thời hạn cho trường hợp này.")
    maximum, unit = int(duration[1]), duration[2]
    label = TIER_LABELS[tier]
    if clause == 3:
        label = "công việc cần trình độ trung cấp, công nhân kỹ thuật hoặc nhân viên nghiệp vụ"
    guide = (f"**Với nhóm công việc bạn nêu ({label}), thời gian thử việc không quá "
             f"{maximum} {unit}**, theo khoản {clause} Điều 25 Bộ luật Lao động. ")
    if clause == 1:
        guide += ("Mức này áp dụng khi công việc thuộc chức danh người quản lý doanh nghiệp theo các luật "
                  "được dẫn chiếu tại khoản 1. Chỉ riêng tên gọi “quản lý” trong công ty chưa đủ để áp dụng mức này. ")
    claimed = re.search(rf"\bthu viec (?:{role} )?(?:trong )?(\d+) (ngay(?: lam viec)?)\b", q)
    assumption = ""
    if trial_title and clause == 1 and "nguoi quan ly doanh nghiep" not in q:
        assumption = " nếu chức danh này thực sự là người quản lý doanh nghiệp theo luật"
        guide = (f"Khoản 1 Điều 25 Bộ luật Lao động đặt giới hạn **{maximum} {unit}** cho công việc của người quản lý "
                 "doanh nghiệp theo các luật được dẫn chiếu. Nếu đây chỉ là tên chức danh nội bộ, phải xét yêu cầu "
                 "của công việc để chọn giới hạn tương ứng. ")
    if claimed and int(claimed[1]) > maximum and (unit == "ngày" or claimed[2] == "ngay lam viec"):
        claimed_unit = "ngày làm việc" if claimed[2] == "ngay lam viec" else "ngày"
        guide = f"**Thời gian {claimed[1]} {claimed_unit} vượt giới hạn của nhóm công việc này.** " + guide
    elif claimed and int(claimed[1]) > 0 and int(claimed[1]) <= maximum and claimed[2] == fold_vietnamese(unit):
        guide = f"**Thử việc {claimed[1]} {unit} nằm trong giới hạn thời gian cho phép{assumption}.** " + guide
    guide += ("Hai bên thỏa thuận trong giới hạn đó và chỉ được thử việc một lần đối với một công việc. "
              "Khoản 3 Điều 24 không cho áp dụng thử việc với hợp đồng lao động có thời hạn dưới 01 tháng.")
    return ProbationDurationAssessment(topic=LookupTopic(
        topic.key, "", topic.provisions, guide, applicability_query=query, exact_chunk_ids=topic.exact_chunk_ids,
    ))
