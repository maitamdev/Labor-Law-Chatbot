"""Source-bound readings of frequently confused BHXH eligibility rules.

These are conditional statutory readings, not a classifier of all entitlement
facts. Multi-topic disputes stay in the reasoning pipeline. The reading is
enabled only for the reviewed text and its actual period of applicability.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass, replace
from datetime import date
from functools import lru_cache
from pathlib import Path

from rag.benefit_evidence import insurance_schemes, worker_sexes
from rag.context_builder import ContextBuilder
from rag.contribution_wages import contribution_rate_and_period, contribution_wage_topic
from rag.conversational import fold_vietnamese
from rag.evidence_mapper import enumerated_clause_points
from rag.legal_time import query_event_time
from rag.probation_facts import CONTRACT_PERIOD, is_contract_under_one_month
from rag.query_processor import employer_secondment
from rag.sickness_eligibility import sickness_eligibility_topic
from rag.statutory_lookup import INSURANCE, LookupTopic, complete_topic_context


@dataclass(frozen=True)
class InsuranceAssessment:
    topic: LookupTopic | None = None
    clarification: str = ""


def _contract_coverage_kind(q: str) -> str | None:
    if not re.search(r"\b(?:bhxh|bao hiem xa hoi)\b", q):
        return None
    if (employer_secondment(q) and re.search(r"tham gia|phai dong|tiep tuc dong", q)
            and not re.search(r"chi phi dao tao|boi hoan|giay phep|luong huu|muc dong|bhyt|bhtn", q)):
        return "secondment_contribution"
    if "nuoc ngoai" in q:
        if (re.search(r"\b(?:cong dan|lao dong|nguoi|chuyen gia) nuoc ngoai\b", q)
                and re.search(r"\b(?:hop dong|hdld)\b", q)
                and re.search(r"tham gia|phai dong|thuoc dien", q)
                and not re.search(r"giay phep|muc dong|luong dong|huong che do|muc huong|"
                                  r"tu nguyen|bhyt|bhtn|lam viec o nuoc ngoai", q)):
            return "foreign_contract_coverage"
        return None
    if (re.search(r"\b(?:hai|ba|nhieu|[2-9]) (?:hop dong|hdld|doanh nghiep|cong ty|nguoi su dung lao dong)\b", q)
            and re.search(r"(?:theo|tai|o|cho) (?:hop dong|hdld|cong ty|doanh nghiep|ben) nao\b|"
                          r"(?:can cu (?:tham gia|dong)|thu tu (?:dong|tham gia))", q)
            and not re.search(r"bhyt|bhtn|that nghiep|y te|tu nguyen|duoc (?:phep )?ky|"
                              r"muc dong|ty le|tai nan|ky tiep|ket tiep|lien tiep", q)):
        return "multiple_contracts_contribution"
    if re.search(r"ban thoi gian|khong tron thoi gian|part.time", q):
        if (re.search(r"\b(?:hop dong|hdld|tham gia|phai dong|duoc mien)\b", q)
                and not re.search(r"nhieu (?:hop dong|hdld)|gia han|ky tiep|lien tiep|hinh thuc|bang loi noi|"
                                  r"bao nhieu %|muc dong|muc huong", q)):
            if re.search(r"cong tac vien|hop dong dich vu|ten goi khac", q):
                return "employment_relationship_coverage"
            return "parttime_contract_coverage"
        return None
    if not re.search(r"\b(?:tham gia|phai dong|thuoc (?:dien|doi tuong)|co dong|co can dong|"
                     r"co (?:bat buoc|phai)|duoc mien|can cu de (?:dong|tham gia))\b", q):
        return None
    if re.search(r"\b(?:muc dong|muc luong|tien luong lam can cu|bao nhieu phan tram|nhieu (?:hop dong|hdld)|"
                 r"gia han|lien tiep|luong huu|huu tri|thai san|om dau|tu tuat|thu viec|bao hiem that nghiep|"
                 r"bhyt|bhtn|tu nguyen|ho kinh doanh|quan ly doanh nghiep|tam hoan|nghi khong luong)\b", q):
        return None
    if re.search(r"cong tac vien|hop dong dich vu|ten goi khac", q):
        return "employment_relationship_coverage"
    if (CONTRACT_PERIOD.search(q) or is_contract_under_one_month(q)
            or re.search(r"\b(?:hdld|hop dong(?: lao dong)?) (?:khong xac dinh thoi han|"
                         r"(?:tu |tu du )?(?:may|bao nhieu|mot|0?1) thang)\b", q)):
        return "employment_contract_coverage"
    return None


def benefits_overview_without_service_history(query: str) -> bool:
    """Keep entitlement overviews separate from decrees on crediting service before 1995."""
    from rag.retrieval_hints import service_history_text
    text = service_history_text(query)
    if (re.search(r"\bdieu 3[4-8]\b", text) and re.search(r"\b(?:nghi dinh|nd) (?:so )?158\b|\b158 2025 nd cp\b", text)
            or re.search(r"\b(?:thoi gian cong tac|qua trinh cong tac|cong tac (?:lien tuc|gian doan|truoc)|"
                         r"nghi cho viec|hop tac lao dong|cong noi|thoi bao cap|chuyen tiep|19(?:[0-8]\d|9[0-5]))\b", text)):
        return False
    return bool(re.search(r"\b(?:nghi phep|phep nam|ngay phep|nghi hang nam|ngay nghi|quyen loi|"
                          r"(?:cac|nhung) che do|che do (?:cua )?(?:bhxh|bao hiem xa hoi))\b", text))


def boundary_kind(query: str) -> str | None:
    q = fold_vietnamese(query)
    coverage = _contract_coverage_kind(q)
    asks_contribution = (re.search(r"\b(?:bhxh|bao hiem xa hoi)\b", q)
                         and re.search(r"(?:phai|can|viec|tiep tuc|tam dung|mien|dong bu|co) dong|"
                                       r"dong (?:bhxh|bao hiem xa hoi|bu)|nghia vu dong", q))
    other_request = re.search(r"boi thuong|sa thai|ti le huong|ty le huong|tro cap|"
                              r"luong huu|nghi phep|khieu nai|bao nhieu tien|xu phat|tu nguyen|"
                              r"thu tuc|ho so|dong bhyt|bao hiem y te|bao hiem that nghiep", q)
    if asks_contribution and not other_request:
        if re.search(r"tam giam|tam dinh chi (?:cong viec|lam viec)", q):
            return "suspended_contribution"
        if (re.search(r"khong (?:duoc )?(?:huong|nhan|tra) (?:tien )?luong|nghi (?:viec )?khong (?:huong )?luong", q)
                or re.search(r"thang (?:dau|dau tien).{0,60}(?:lam viec|tro lai)", q) and "om dau" in q):
            return "unpaid_contribution_month"
    # “Đã hưởng BHXH” may explain an absence in the narrative. The final request
    # can still be to reconcile the employer's annual-leave balance.
    asked = fold_vietnamese(re.split(r"[.!?;]\s*", query.rstrip(" ?.\n"))[-1])
    if re.search(r"\b(?:con (?:lai )?(?:may|bao nhieu) ngay (?:nghi )?phep|so du phep|phep nam con lai)\b", asked):
        return None
    # Do not erase an additional claim about payment, procedure or dismissal.
    subject = q
    if coverage == "secondment_contribution":
        subject = re.sub(r"van (?:duoc )?tra luong", "van huong luong", subject)
    if coverage in {"employment_relationship_coverage", "parttime_contract_coverage"}:
        subject = re.sub(r"(?<!khong )(?<!chua )\bduoc tra (?:tien )?luong\b(?! (?:cham|muon|tre|thieu))",
                         "nhan luong", subject)
    if ("nuoc ngoai" in q and coverage not in {"foreign_contract_coverage", "secondment_contribution"}) or len(q.split()) > 180 or re.search(
        r"sa thai|cham dut|thoi viec|bao truoc|khieu nai|khoi kien|boi thuong|"
        r"xu phat|phat tien|ho so|thu tuc|nop o dau|giup viec|"
        r"lam them|tang ca|cham luong|tra luong|nghi phep|truy thu|tron dong|no bhxh|tai nan lao dong|"
        r"cong an|quan doi|si quan|quan nhan|suy giam|nghi huu som|truoc tuoi|"
        r"bao nhieu tien|tinh (?:so tien|tien)|dong\s+(?:them|bu)|thang le", subject,
    ):
        return None
    kinds = []
    if (re.search(r"chu (?:cua )?ho kinh doanh|chu ho cua ho kinh doanh", q)
            and re.search(r"bhxh|bao hiem xa hoi", q) and re.search(r"tham gia|phai dong|thuoc (?:dien|doi tuong)", q)
            and not re.search(r"muc dong|ty le dong|muc luong|bao nhieu phan tram|cach tinh thue|thu tuc", q)):
        employed = bool(re.search(r"dong thoi|vua .+ vua ", q) and re.search(r"hop dong lao dong|hdld", q))
        kinds.append("household_owner_also_employee" if employed else "household_owner_coverage")
    if (re.search(r"(?:bhxh|bao hiem xa hoi) (?:mot|1) lan", q)
            and re.search(r"12 thang|mot nam", q)
            and not re.search(r"cach tinh|muc huong|bao nhieu (?:dong|tien)|(?:ho so|thu tuc)|"
                              r"bhxh tu nguyen mot lan|tu nguyen (?:thi|co|duoc)", q)):
        kinds.append("single_payment_transition")
    if re.search(r"duong suc|phuc hoi suc khoe", q) and re.search(r"thai san|sinh con|nghi sinh", q):
        kinds.append("maternity_convalescence")
    if re.search(r"\bcon\b.*(?:\bom\b|\bbenh\b|\bsot\b)", q) and re.search(r"cham|cha va me|bo va me", q):
        kinds.append("child_sickness_quota")
    if re.search(r"benh.*(?:chua tri|dieu tri) dai ngay|om dau dai ngay", q) and "duong suc" not in q:
        kinds.append("long_term_sickness")
    elif (re.search(r"\bom (?:dau|thong thuong)|\bnghi om\b", q)
          and re.search(r"ngay|bao lau|thoi gian huong|han muc|muc huong|ty le|phan tram|tro cap", q)
          and not re.search(r"cham con|con (?:bi )?om|(?:con|be) \d+ tuoi|dai ngay|thai|duong suc|"
                            r"tai nan|tu nguyen|vo toi|chong toi|sy quan|luc luong vu trang|dieu kien huong|loai tru|ai duoc huong", q)):
        kinds.append("sickness_quota_and_rate")
    if coverage and not re.search(r"ky tiep|hinh thuc|bang loi noi|bao nhieu %", q):
        kinds.append(coverage)
    if "luong huu" in q and re.search(r"ty le|phan tram|\d+\s*%|muc luong huu.{0,45}(?:tinh|toi da)", q):
        if not re.search(r"(?:nam|nu).*\d+\s*thang|vua.*(?:bat buoc|tu nguyen)|ca.*bat buoc.*tu nguyen|tuoi nghi huu|bao nhieu tuoi|may tuoi", q):
            kinds.append("pension_initial_rate")
    return kinds[0] if len(kinds) == 1 else None


def _sickness_duration(q: str) -> str:
    periods = {int(n) for n in re.findall(
        r"\b(?:da |tham gia |dong )*(?:dong|tham gia) (?:duoc |du |bhxh bat buoc |bao hiem xa hoi bat buoc |bhxh |bao hiem xa hoi )*(\d{1,2}) nam\b", q)}
    uncertain = re.search(r"\b(?:duoi|gan|khoang|hon|hoac|chua du|tu du|nam ruoi)\b|\d+\s*thang", q)
    ordinary = bool(re.search(r"(?:dieu kien|cong viec|moi truong|van phong)(?: lao dong| lam viec)? binh thuong", q))
    special = bool(re.search(r"nang nhoc|doc hai|nguy hiem|vung co dieu kien kinh te xa hoi dac biet kho khan", q)
                   and not re.search(r"khong (?:phai|thuoc)|khong (?:nang nhoc|doc hai|nguy hiem)", q))
    lower_band = bool(re.search(r"(?:bhxh|bao hiem xa hoi)(?: bat buoc)? (?:chua du|duoi) 15 nam\b", q))
    condition = "nếu công việc của bạn thuộc danh mục luật định hoặc nơi làm việc thuộc vùng kinh tế – xã hội đặc biệt khó khăn"
    if len(periods) == 1 and not uncertain and ordinary != special:
        years = periods.pop()
        band = 0 if years < 15 else 1 if years < 30 else 2
        days = ((30, 40, 60), (40, 50, 70))[int(special)][band]
        scope = condition if special else "khi làm việc trong điều kiện bình thường"
        duration = f"Với {years} năm đóng BHXH bắt buộc, bạn được hưởng tối đa **{days} ngày làm việc** trong năm {scope} (điểm {'b' if special else 'a'} khoản 1 Điều 43)."
    elif lower_band and ordinary != special:
        scope = condition if special else "khi làm việc trong điều kiện bình thường"
        duration = (f"Với thời gian đóng BHXH bắt buộc dưới 15 năm, bạn được hưởng tối đa "
                    f"**{40 if special else 30} ngày làm việc** trong năm {scope} (điểm {'b' if special else 'a'} khoản 1 Điều 43).")
    else:
        duration = ("Trong điều kiện làm việc bình thường, người lao động được hưởng tối đa **30, 40 hoặc 60 ngày làm việc** trong năm, "
                    "tương ứng với thời gian đóng BHXH bắt buộc dưới 15 năm, từ đủ 15 đến dưới 30 năm, hoặc từ đủ 30 năm. "
                    "Ba mức tương ứng là **40, 50 hoặc 70 ngày** nếu bạn làm nghề nặng nhọc, độc hại, nguy hiểm thuộc danh mục "
                    "hoặc làm việc ở vùng có điều kiện kinh tế – xã hội đặc biệt khó khăn theo điểm b khoản 1 Điều 43.")
    return (duration + " Hạn mức tính từ ngày 1/1 đến 31/12, chỉ tính các ngày làm việc phải nghỉ vì ốm, "
            "trừ ngày lễ, Tết và ngày nghỉ hằng tuần.")


def _topic(kind: str, query: str) -> LookupTopic:
    q = fold_vietnamese(query)
    exact: tuple[str, ...] = ()
    clarification = ""
    if kind == "suspended_contribution":
        exact = (f"{INSURANCE}#d37-k2",)
        guide = ("Trong thời gian người lao động bị tạm giam hoặc tạm đình chỉ công việc, cả người lao động "
                 "và công ty **tạm dừng đóng BHXH bắt buộc**. Nếu sau đó người lao động được truy lĩnh đủ "
                 "tiền lương, hai bên phải đóng bù đúng số tiền phải đóng của từng tháng đã tạm dừng "
                 "(khoản 2 Điều 37 Luật Bảo hiểm xã hội).")
        provisions = ()
    elif kind == "unpaid_contribution_month":
        exact = (f"{INSURANCE}#d33-k5", f"{INSURANCE}#d33-k6")
        guide = ("1. **Đối với người làm việc theo hợp đồng thuộc nhóm thông thường**, nếu trong tháng có từ "
                 "**14 ngày làm việc trở lên không hưởng lương**, người lao động không phải đóng BHXH tháng đó. "
                 "Nếu hai bên thỏa thuận vẫn đóng thì lấy căn cứ đóng của tháng gần nhất. Quy tắc này áp dụng cho "
                 "các đối tượng ở điểm a, b, c, d, i khoản 1 và khoản 2 Điều 2. Riêng các nhóm tại điểm đ, e, k "
                 "khoản 1 Điều 2 khi không làm việc từ 14 ngày làm việc trở lên thực hiện theo quy định của "
                 "Chính phủ (khoản 5 Điều 33 Luật Bảo hiểm xã hội).\n\n"
                 "2. **Nếu đây là tháng đầu làm việc hoặc tháng đầu trở lại làm việc**, người lao động nghỉ "
                 "hưởng chế độ ốm đau từ 14 ngày làm việc trở lên vẫn phải đóng BHXH của tháng đó "
                 "(khoản 6 Điều 33).")
        provisions = ()
    elif kind == "single_payment_transition":
        provisions = ((INSURANCE, 70, (1,)), (INSURANCE, 140, (1,)))
        guide = ("1. **Nếu đã có thời gian đóng BHXH trước ngày 01/07/2025.** Với người tham gia BHXH bắt buộc "
                 "thuộc khoản 1 Điều 2, điểm đ khoản 1 Điều 70 cho phép đề nghị hưởng BHXH một lần khi tổng thời gian "
                 "đóng chưa đủ 20 năm và đã qua 12 tháng không thuộc diện tham gia BHXH bắt buộc, đồng thời cũng "
                 "không tham gia BHXH tự nguyện. Chỉ đếm thời gian từ ngày nghỉ việc chưa đủ để xác định quyền hưởng.\n\n"
                 "2. **Nếu bắt đầu đóng từ ngày 01/07/2025 trở đi.** Riêng việc đã ngừng đóng 12 tháng không cho phép "
                 "rút theo điểm đ. Bạn vẫn có thể đề nghị nếu thuộc một căn cứ khác tại khoản 1 Điều 70, chẳng hạn "
                 "ra nước ngoài để định cư. Ngày chuyển tiếp là ngày Luật Bảo hiểm xã hội 2024 có hiệu lực (khoản 1 Điều 140).")
        joined = re.search(r"(?:dong|tham gia) (?:bhxh|bao hiem xa hoi)(?: bat buoc)? lan dau (?:tu |vao )?(?:thang )?(\d{1,2}) (?:nam )?(20\d{2})\b", q)
        if joined and 1 <= int(joined[1]) <= 12 and (int(joined[2]), int(joined[1])) >= (2025, 7):
            guide = (f"Bạn bắt đầu đóng BHXH vào tháng {int(joined[1])}/{joined[2]}, sau khi quy định chuyển tiếp đã có hiệu lực. "
                     "Bạn **không được rút BHXH một lần chỉ vì đã ngừng đóng đủ 12 tháng**, kể cả khi chưa đủ 20 năm đóng. "
                     "Điểm đ khoản 1 Điều 70 chỉ áp dụng cho người đã có thời gian đóng trước ngày 01/07/2025. "
                     "Nếu thuộc trường hợp khác tại khoản 1 Điều 70, chẳng hạn ra nước ngoài để định cư, "
                     "bạn vẫn có thể đề nghị hưởng theo căn cứ tương ứng.")
        elif (re.search(r"\b(?:toi|em|minh)\b", q) and not re.search(r"truoc (?:ngay )?0?1 0?7 2025|bat dau (?:tu )?(?:nam |thang )?\d|so sanh", q)):
            clarification = "Bạn bắt đầu đóng BHXH vào tháng/năm nào, và trong 12 tháng vừa qua bạn có tham gia BHXH ở nơi khác hoặc tự nguyện không?"
    elif kind == "maternity_convalescence":
        provisions = ((INSURANCE, 60, (1, 2, 3, 4)),)
        guide = (
            "**Không phải cứ chưa phục hồi sức khỏe là được hưởng dưỡng sức sau thai sản.** "
            "Khoản 4 Điều 60 loại trừ trường hợp lao động nữ trở lại làm việc trước khi hết thời gian "
            "nghỉ thai sản khi sinh con theo khoản 1 Điều 53. Nếu bạn đã đi làm lại trước khi hết thời gian này, "
            "bạn không được hưởng chế độ dưỡng sức theo các khoản 1, 2 và 3 Điều 60.\n\n"
            "Với người không thuộc trường hợp loại trừ, khoản 1 Điều 60 yêu cầu sức khỏe chưa phục hồi "
            "trong 30 ngày kể từ ngày hết thời gian nghỉ thai sản thuộc các trường hợp khoản này dẫn chiếu. "
            "Số ngày nghỉ do người sử dụng lao động và công đoàn quyết định theo khoản 2, với giới hạn "
            "10 ngày khi sinh từ hai con, 7 ngày khi sinh phải phẫu thuật, 5 ngày ở trường hợp khác; "
            "đây là giới hạn tối đa, không tự động được nghỉ đủ. Mức hưởng mỗi ngày theo khoản 3 là 30% mức tham chiếu."
        )
    elif kind == "sickness_quota_and_rate":
        duration_asked = re.search(r"bao lau|(?:bao nhieu|may|so) ngay|ngay (?:nghi|lam viec|trong nam)|thoi gian|han muc", q)
        rate_asked = re.search(r"ty le|ti le|phan tram|muc (?:tro cap|huong)|tien (?:tro cap|huong)|bao nhieu tien|tinh tien", q)
        duration = _sickness_duration(q)
        rate = ("Với trường hợp ốm đau thông thường thuộc khoản 1 Điều 43, mức trợ cấp theo tháng bằng "
                "**75% tiền lương làm căn cứ đóng BHXH** của tháng gần nhất trước tháng nghỉ. Nếu nghỉ ngay trong tháng "
                "đầu tham gia hoặc tham gia trở lại, dùng tiền lương đóng BHXH của chính tháng đó. "
                "Mức hưởng một ngày bằng mức theo tháng chia 24 (khoản 1, 2 và 5 Điều 45 Luật Bảo hiểm xã hội).")
        provisions = ((INSURANCE, 43, (1,)),)
        if duration_asked and not rate_asked:
            guide = duration
        else:
            provisions += ((INSURANCE, 45, (1, 2, 5)),)
            guide = rate if rate_asked and not duration_asked else f"1. **Thời gian hưởng.** {duration}\n\n2. **Mức hưởng.** {rate}"
    elif kind == "child_sickness_quota":
        multiple_children = re.search(r"\b(?:hai|ba|nhieu|ca hai|[2-9]) (?:dua )?(?:con|be)\b", q)
        concurrent = re.search(r"cung (?:bi |mot |mot luc|luc|om|thoi gian)|dong thoi|trung (?:ngay|thoi gian)", q)
        both_parents = re.search(r"(?:cha|bo) (?:va |lan )?me|vo chong|ca hai (?:bo me|phu huynh)", q)
        sections = []
        provisions = ((INSURANCE, 44, (1, 2, 3) if both_parents else (1, 3)),)
        if multiple_children and concurrent:
            provisions += (("TT_12_2025", 5, (3,)),)
            sections.append("Khi bạn nghỉ để chăm từ hai con dưới 7 tuổi cùng ốm, BHXH tính theo **số ngày bạn thực tế nghỉ**. "
                            "Nếu hai con cùng ốm trong một ngày bạn nghỉ làm thì chỉ tính ngày đó một lần. "
                            "Khoản 3 Điều 5 Thông tư 12/2025/TT-BNV quy định cách tính này.")
        if both_parents:
            sections.append("Nếu cả cha và mẹ cùng tham gia BHXH bắt buộc, thời gian hưởng được tính riêng cho mỗi người "
                            "theo khoản 2 Điều 44 Luật Bảo hiểm xã hội.")
        sections.append("Khoản 1 Điều 44 quy định hạn mức trong một năm cho mỗi con. Nếu con dưới 3 tuổi, "
                        "người chăm được nghỉ tối đa 20 ngày. Nếu con từ đủ 3 đến dưới 7 tuổi, mức tối đa là 15 ngày. "
                        "Con từ đủ 7 tuổi không thuộc hai nhóm này. Khoản 3 chỉ tính ngày làm việc, trừ ngày lễ, Tết và ngày nghỉ hằng tuần.")
        guide = "\n\n".join(sections)
    elif kind == "long_term_sickness":
        provisions = ((INSURANCE, 43, (1, 2)), (INSURANCE, 45, (1, 3)))
        guide = (
            "**Bạn được hưởng tiếp chế độ ốm đau nếu đã hết số ngày nghỉ thông thường và vẫn phải nghỉ làm để "
            "tiếp tục điều trị bệnh thuộc danh mục cần chữa trị dài ngày của Bộ trưởng Bộ Y tế.**\n\n"
            "1. **Số ngày hưởng tiếp.** Theo khoản 2 Điều 43 Luật Bảo hiểm xã hội, thời gian này tính theo ngày "
            "làm việc, trừ ngày lễ, Tết và ngày nghỉ hằng tuần.\n\n"
            "2. **Mức hưởng.** Khoản 3 Điều 45 quy định tỷ lệ dựa trên tiền lương làm căn cứ đóng BHXH quy định "
            "tại khoản 1 Điều 45. Nếu đã đóng dưới 15 năm, bạn hưởng 50%. Nếu đã đóng từ đủ 15 đến dưới 30 năm, "
            "bạn hưởng 55%. Nếu đã đóng từ đủ 30 năm trở lên, bạn hưởng 65%."
        )
    elif kind == "household_owner_also_employee":
        provisions = ()
        exact = ("ND_158_2025#d3-k3-a", f"{INSURANCE}#d2-k5-e", f"{INSURANCE}#d2-k1-m", f"{INSURANCE}#d2-k1-a")
        guide = ("Nếu bạn vừa là chủ hộ kinh doanh thuộc điểm m, vừa là người lao động theo hợp đồng thuộc điểm a "
                 "khoản 1 Điều 2, **bạn tham gia BHXH bắt buộc theo diện người lao động theo hợp đồng**. "
                 "Điểm e khoản 5 Điều 2 Luật Bảo hiểm xã hội giao Chính phủ quy định cho trường hợp này. "
                 "Điểm a khoản 3 Điều 3 Nghị định 158/2025/NĐ-CP quy định thứ tự ưu tiên. Bạn không phải đóng "
                 "BHXH bắt buộc hai lần theo hai tư cách.")
    elif kind == "household_owner_coverage":
        provisions = ()
        exact = (f"{INSURANCE}#d2-k1-m", "ND_158_2025#d3-k2", "ND_158_2025#d44-k1")
        guide = (
            "**Chủ hộ kinh doanh có đăng ký có thể thuộc diện BHXH bắt buộc từ ngày 01/07/2025.** "
            "Để xác định thời điểm của từng hộ, cần xét hai giai đoạn.\n\n"
            "1. **Từ 01/07/2025 đến hết 31/12/2025**, chủ hộ có đăng ký kinh doanh và nộp thuế theo phương pháp "
            "kê khai thuộc diện tham gia theo điểm a khoản 2 Điều 3 và khoản 1 Điều 44 Nghị định 158/2025/NĐ-CP.\n\n"
            "2. **Từ 01/01/2026**, BHXH Việt Nam hướng dẫn xét doanh thu kê khai. Chủ hộ đã đăng ký kinh doanh có "
            "doanh thu năm **trên 1 tỷ đồng**, thuộc diện nộp thuế giá trị gia tăng và thuế thu nhập cá nhân, "
            "phải tham gia BHXH bắt buộc. Hộ có doanh thu **từ 1 tỷ đồng trở xuống** chưa thuộc diện bắt buộc "
            "theo tiêu chí này. [Hướng dẫn của BHXH Việt Nam](https://baohiemxahoi.gov.vn/tintuc/Pages/linh-vuc-bao-hiem-xa-hoi.aspx?CateID=0&ItemID=27103)\n\n"
            "Theo lộ trình tại điểm b khoản 2 Điều 3 Nghị định 158/2025/NĐ-CP, các chủ hộ đã đăng ký kinh doanh "
            "còn lại thuộc diện tham gia từ **01/07/2029**.")
        if (re.search(r"\b2025\b", q) and not re.search(r"\b202[6-9]\b", q)
                and re.search(r"khong (?:thuoc (?:truong hop|nhom) )?nop thue theo phuong phap ke khai", q)):
            guide = ("**Trong năm 2025, bạn chưa phải tham gia BHXH bắt buộc theo diện chủ hộ** nếu hộ có đăng ký kinh doanh "
                     "và không nộp thuế theo phương pháp kê khai. Từ 01/07/2025, nhóm phải tham gia là chủ hộ nộp thuế "
                     "theo phương pháp kê khai. Khoản 2 Điều 3 Nghị định 158/2025/NĐ-CP đặt mốc 01/07/2029 cho nhóm "
                     "còn lại. Từ 01/01/2026, cần xét lại doanh thu và nghĩa vụ thuế của hộ để biết hộ có chuyển sang "
                     "nhóm phải tham gia sớm hơn hay không. [Hướng dẫn của BHXH Việt Nam](https://baohiemxahoi.gov.vn/tintuc/Pages/linh-vuc-bao-hiem-xa-hoi.aspx?CateID=0&ItemID=27103)")
    elif kind == "secondment_contribution":
        provisions = ()
        exact = ("ND_158_2025#d3-k1",)
        guide = ("**Người lao động vẫn thuộc diện tham gia BHXH bắt buộc nếu được cử đi học, thực tập hoặc công tác "
                 "và vẫn hưởng tiền lương ở trong nước.** Quy định áp dụng cả khi người lao động được cử ra nước ngoài. "
                 "Khoản 1 Điều 3 Nghị định 158/2025/NĐ-CP áp dụng điều kiện này cho người thuộc các điểm a, b, c, i, "
                 "k, l khoản 1 và khoản 2 Điều 2 Luật Bảo hiểm xã hội.")
    elif kind == "multiple_contracts_contribution":
        provisions = ()
        exact = (f"{INSURANCE}#d2-k5-a",)
        guide = ("**Bạn tham gia BHXH bắt buộc theo hợp đồng lao động giao kết đầu tiên** nếu thuộc đối tượng "
                 "tại điểm a hoặc điểm l khoản 1 Điều 2 và làm việc theo hợp đồng với nhiều người sử dụng lao động. "
                 "Điểm a khoản 5 Điều 2 Luật Bảo hiểm xã hội quy định cách chọn hợp đồng để đóng.")
        if "tam hoan" in q:
            guide += ("\n\nNếu hợp đồng đang dùng để đóng BHXH bị tạm hoãn, hãy kiểm tra hai bên có thỏa thuận tiếp tục "
                      "đóng trong thời gian tạm hoãn hay không. Nếu có, hai bên thực hiện thỏa thuận. Nếu không, "
                      "việc tham gia BHXH được xác định theo **thứ tự thời gian có hiệu lực** của các hợp đồng đã ký.")
    elif kind == "foreign_contract_coverage":
        provisions = ((INSURANCE, 2, (2,)),)
        term = CONTRACT_PERIOD.search(q)
        guide = ""
        if term:
            months = int(term[1]) * (12 if term[2] == "nam" else 1)
            status = "đạt" if months >= 12 else "chưa đạt"
            guide = f"**Hợp đồng {months} tháng {status} ngưỡng thời hạn tham gia BHXH bắt buộc.** "
        guide += ("Theo khoản 2 Điều 2 Luật Bảo hiểm xã hội, người lao động nước ngoài làm việc tại Việt Nam "
                  "thuộc diện tham gia khi ký hợp đồng xác định thời hạn từ đủ 12 tháng với người sử dụng lao động "
                  "tại Việt Nam, trừ ba trường hợp sau.\n\n"
                  "1. Người lao động di chuyển trong nội bộ doanh nghiệp theo quy định về lao động nước ngoài.\n\n"
                  "2. Người lao động đã đủ tuổi nghỉ hưu theo khoản 2 Điều 169 Bộ luật Lao động tại thời điểm ký hợp đồng.\n\n"
                  "3. Điều ước quốc tế mà Việt Nam là thành viên có quy định khác.")
    elif kind == "employment_relationship_coverage":
        provisions = ()
        exact = ("VBHN_18_2026#d13-k1", f"{INSURANCE}#d2-k1-a", f"{INSURANCE}#d2-k1-l")
        guide = ("**Có. Một thỏa thuận mang tên khác vẫn có thể làm căn cứ tham gia BHXH bắt buộc.**\n\n"
                 "1. **Xét công việc thực tế.** Nếu người làm việc được trả công, tiền lương và chịu sự quản lý, "
                 "điều hành, giám sát của một bên thì thỏa thuận đó được coi là hợp đồng lao động theo khoản 1 "
                 "Điều 13 Bộ luật Lao động.\n\n"
                 "2. **Xét điều kiện đóng BHXH.** Theo điểm a khoản 1 Điều 2 Luật Bảo hiểm xã hội, công dân Việt Nam "
                 "làm việc theo hợp đồng không xác định thời hạn hoặc hợp đồng có thời hạn **từ đủ 1 tháng** "
                 "thuộc diện tham gia nếu không thuộc trường hợp loại trừ. Với người làm việc không trọn thời gian, "
                 "điểm l cùng khoản còn yêu cầu tiền lương trong tháng bằng hoặc cao hơn mức tiền lương thấp nhất "
                 "làm căn cứ đóng BHXH bắt buộc.")
        if is_contract_under_one_month(q):
            guide += " Với thời hạn dưới 1 tháng đã nêu, hợp đồng này chưa đủ thời hạn để phải đóng theo hai điểm trên."
    elif kind == "employment_contract_coverage":
        provisions = ((INSURANCE, 2, (7,)),)
        exact = (f"{INSURANCE}#d2-k1-a",)
        term = CONTRACT_PERIOD.search(q)
        if is_contract_under_one_month(q):
            guide = "Hợp đồng dưới 1 tháng chưa đủ thời hạn để người lao động phải đóng BHXH theo diện hợp đồng này. "
        elif term:
            unit = "tháng" if term[2] == "thang" else "năm"
            guide = (f"**Hợp đồng {int(term[1])} {unit} đã đủ thời hạn để tham gia BHXH bắt buộc** "
                     "nếu người lao động là công dân Việt Nam và không thuộc trường hợp loại trừ. ")
        else:
            guide = ""
        guide += ("Theo điểm a khoản 1 Điều 2 Luật Bảo hiểm xã hội, công dân Việt Nam làm việc theo hợp đồng "
                  "không xác định thời hạn hoặc hợp đồng xác định thời hạn **từ đủ 1 tháng** thuộc diện tham gia. "
                  "Khoản 7 Điều 2 quy định các trường hợp loại trừ, trong đó có người đang hưởng lương hưu "
                  "và người giúp việc gia đình.")
    elif kind == "parttime_contract_coverage":
        provisions = ((INSURANCE, 2, (7,)),)
        exact = tuple(f"{INSURANCE}#d2-k1-{p}" for p in ("a", "l"))
        guide = (
            "**Làm việc bán thời gian không tự động miễn đóng BHXH bắt buộc.** "
            "Điểm l khoản 1 Điều 2 dẫn chiếu chính đối tượng tại điểm a cùng khoản: người làm theo hợp đồng "
            "không xác định thời hạn hoặc hợp đồng xác định thời hạn từ đủ 01 tháng trở lên. Điểm l còn yêu cầu "
            "tiền lương trong tháng bằng hoặc cao hơn mức tiền lương làm căn cứ đóng BHXH bắt buộc thấp nhất. "
            "Quy định này áp dụng với công dân Việt Nam, trừ các trường hợp loại trừ tại khoản 7 Điều 2."
        )
        if is_contract_under_one_month(q):
            guide += (" Với hợp đồng dưới 01 tháng mà bạn nêu, dù đủ mức lương, bạn vẫn chưa thuộc nhóm "
                      "phải đóng theo điểm a và điểm l khoản 1 Điều 2.")
    else:
        schemes = insurance_schemes(q)
        articles = (99,) if schemes == {"tu nguyen"} else (66,) if schemes == {"bat buoc"} else (66, 99)
        sexes = worker_sexes(query)
        points = ["a"] if sexes == {"nữ"} else ["b"] if sexes == {"nam"} else ["a", "b"]
        provisions = ()
        exact = tuple(f"{INSURANCE}#d{a}-k1-{point}" for a in articles for point in points)
        base = {66: "mức bình quân tiền lương làm căn cứ đóng BHXH",
                99: "mức bình quân thu nhập làm căn cứ đóng BHXH"}
        basis = base[articles[0]] if len(articles) == 1 else "mức bình quân làm căn cứ đóng BHXH"
        from rag.calculation_inputs import contribution_years
        from rag.legal_calculator import standard_pension_rate
        years = contribution_years(query)
        if (len(sexes) == 1 and years is not None and 15 <= years <= 100 and years.is_integer()
                and not re.search(r"toi da|tu du|duoi|gan|hoac|\d+ thang|nghi som|truoc tuoi", q)):
            sex = next(iter(sexes))
            rate, _, _ = standard_pension_rate(years, sex == "nữ")
            guide = (f"Nếu đã đủ điều kiện hưởng lương hưu, lao động {sex} có {years:g} năm đóng BHXH được hưởng "
                     f"**{rate * 100:g}% {basis}** mỗi tháng.")
            if sex == "nam" and years < 20:
                guide += " Nam đóng đủ 15 năm có tỷ lệ ban đầu 40%. Mỗi năm tiếp theo cho đến dưới 20 năm làm tăng thêm 1 điểm phần trăm."
            else:
                guide += (f" Tỷ lệ ban đầu là 45% khi đóng đủ {15 if sex == 'nữ' else 20} năm. "
                          "Mỗi năm sau mốc đó làm tăng thêm 2 điểm phần trăm, đến mức tối đa 75%.")
        elif "toi da" in q and not re.search(r"bao nhieu nam|bao lau|may nam", q):
            guide = f"Người lao động đủ điều kiện hưởng lương hưu có thể hưởng tối đa **75% {basis}**."
        else:
            female = (f"Lao động nữ đủ điều kiện hưởng lương hưu và đã đóng 15 năm được hưởng **45% {basis}**. "
                      "Mỗi năm đóng thêm làm tăng tỷ lệ hưởng thêm 2 điểm phần trăm, tối đa 75%.")
            male = (f"Với lao động nam đủ điều kiện và đóng từ đủ 15 đến dưới 20 năm, tỷ lệ hưởng là **40% {basis} "
                    "cho 15 năm đầu**. Mỗi năm đóng thêm trong khoảng này làm tăng tỷ lệ thêm 1 điểm phần trăm.")
            male_full = (f"Lao động nam đủ điều kiện hưởng lương hưu và đã đóng 20 năm được hưởng **45% {basis}**. "
                         "Mỗi năm đóng thêm sau mốc đó làm tăng tỷ lệ hưởng thêm 2 điểm phần trăm, tối đa 75%.")
            if re.search(r"\b20 nam\b", q) and "15 nam" not in q:
                male = male_full
            elif "15 nam" not in q or len(points) == 2:
                male += " " + male_full
            parts = [female if point == "a" else male for point in points]
            guide = parts[0] if len(parts) == 1 else "\n\n".join(f"{idx}. {part}" for idx, part in enumerate(parts, 1))
        sources = [f"BHXH {'bắt buộc' if art == 66 else 'tự nguyện'} áp dụng {base[art]} theo "
                   f"điểm {' và '.join(points)} khoản 1 Điều {art} Luật Bảo hiểm xã hội." for art in articles]
        if len(articles) == 2:
            sources.insert(0, "Khi chưa xác định rõ loại BHXH, có hai cách xác định mức bình quân.")
        guide += "\n\n" + " ".join(sources)
    return LookupTopic("bhxh_" + kind, "", provisions, guide, applicability_query=query,
                       exact_chunk_ids=exact, clarification=clarification)


@lru_cache(maxsize=1)
def _reviewed_sources() -> dict[str, str]:
    path = Path(__file__).resolve().parents[1] / "config" / "bhxh_boundary_sources.json"
    try:
        return json.loads(path.read_text(encoding="utf-8"))["assembled_content_sha256"]
    except (OSError, ValueError, KeyError):
        return {}


def _benefit_case_list(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if not re.search(r"truong hop nao|doi tuong nao|liet ke|nhung ai|gom (?:cac |nhung )?truong hop", q):
        return None
    # A case with a named person, dates, amounts or a second question needs its own analysis.
    residual = re.sub(r"\b(?:thai san|om dau|bhxh|bao hiem xa hoi|bo luat|luat|2024|bat buoc|che do|"
                      r"nguoi lao dong|truong hop|doi tuong|co quyen|liet ke|quy dinh|tham gia|"
                      r"duoc|huong|nghi viec|hien hanh|bao gom|nhung|nhom|cac|cua|nao|theo|"
                      r"dang|gom|co|ai|la|thi|trong|nhan|khong|xin|hoi|cho biet)\b", " ", q)
    if residual.strip() or ("thai san" in q) == ("om dau" in q):
        return None
    maternity = "thai san" in q
    negative = bool(re.search(r"khong (?:duoc |co quyen )?huong|khong duoc nhan", q))
    if maternity and negative or ("khong" in q and not negative):
        return None
    article, clause = (50, 1) if maternity else (42, 2 if negative else 1)
    provisions = ((INSURANCE, article, (clause,)),)
    topic = LookupTopic("enumerated_bhxh_cases", "", provisions, "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    points = enumerated_clause_points(context.evidence_blocks[0].content)
    if not points:
        return None
    benefit = "thai sản" if maternity else "ốm đau"
    lead = (f"Khoản {clause} Điều {article} Luật Bảo hiểm xã hội quy định những trường hợp "
            + ("người lao động không được hưởng" if negative else "người lao động thuộc diện BHXH bắt buộc có thể hưởng")
            + f" chế độ {benefit} như sau.")
    guide = lead + "\n\n" + "\n".join(f"{i}. {item}." for i, item in enumerate(points, 1))
    if maternity:
        guide += "\n\nThời gian phải đóng BHXH phụ thuộc vào trường hợp cụ thể theo các khoản 2 đến 5 Điều 50."
        provisions = ((INSURANCE, 50, (1, 2, 3, 4, 5)),)
    elif not negative:
        guide += "\n\nNgười lao động còn phải đối chiếu các trường hợp loại trừ tại khoản 2 Điều 42."
        provisions = ((INSURANCE, 42, (1, 2)),)
    return replace(topic, guide=guide, provisions=provisions)


def voluntary_membership(query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Read the entire eligibility point, including the exclusions sharing its age condition."""
    from rag.statutory_lookup import _has_separate_requests
    q = fold_vietnamese(query)
    target = r"(?:dang ky (?:tham gia )?|tham gia |dong )(?:bhxh|bao hiem xa hoi) tu nguyen"
    if not re.search(target, q):
        return None
    asks_to_join = re.search(r"(?:co the |co duoc |co quyen |du dieu kien (?:de )?)" + target, q)
    asks_groups = re.search(r"(?:ai |(?:doi tuong|nguoi) nao |dieu kien (?:de )?)(?:duoc |co the )?" + target, q)
    if (not (asks_to_join or asks_groups or re.search(target + r" (?:duoc |hay )?khong$", q))
            or re.search(r"\b(?:ho so|thu tuc|o dau|noi nop|bao nhieu tien|muc dong|muc huong|ho tro|ty le|"
                         r"dong bu|phuong thuc|bao luu|tro cap tuat|tham gia bao lau|thang dong|tinh tien|"
                         r"huong che do gi|co che do|khi nao duoc nghi huu|co duoc huong)\b", q)
            or _has_separate_requests(query)):
        return None
    topic = LookupTopic("voluntary_membership", "", ((INSURANCE, 2, (4,)),), "", applicability_query=query)
    context = complete_topic_context(builder, topic, query)
    if not context or len(context.evidence_blocks) != 1:
        return None
    block = context.evidence_blocks[0]
    points = enumerated_clause_points(block.content)
    if len(points) != 2:
        return None
    condition = re.fullmatch(r"Công dân Việt Nam từ đủ (\d+) tuổi trở lên không thuộc đối tượng tham gia "
                             r"bảo hiểm xã hội bắt buộc và không phải là người đang hưởng (.+)", points[0])
    exception = re.fullmatch(r"Đối tượng quy định tại (.+?) Điều này đang tạm hoãn thực hiện (.+?), "
                             r"trừ trường hợp (.+)", points[1])
    if not condition or not exception:
        return None
    minimum, excluded = condition.groups()
    ordinary = (f"Công dân Việt Nam từ đủ **{minimum} tuổi** có thể tham gia BHXH tự nguyện nếu họ đáp ứng "
                f"đồng thời hai điều kiện ở điểm a khoản {block.clause_number} Điều {block.article_number}.\n\n"
                "1. Họ không thuộc diện phải tham gia BHXH bắt buộc.\n\n"
                f"2. Họ không thuộc nhóm người đang hưởng {excluded}.")
    suspended = (f"Người thuộc {exception[1]} Điều {block.article_number} đang tạm hoãn thực hiện {exception[2]} "
                 f"cũng có thể tham gia BHXH tự nguyện, trừ trường hợp {exception[3]}.")
    asks_all = re.search(r"(?:nhung |cac )?(?:ai|doi tuong nao|nguoi nao)|^(?:dieu kien|doi tuong)", q)
    suspension = "tam hoan" in q
    if asks_all and not suspension:
        return replace(topic, guide=ordinary + "\n\n" + suspended)
    if suspension:
        return replace(topic, guide=suspended, provisions=(), exact_chunk_ids=(block.chunk_id + "-b",))
    if re.search(r"\bnguoi nuoc ngoai\b|\bcong dan nuoc ngoai\b", q):
        ordinary = "Điểm a chỉ áp dụng cho công dân Việt Nam. " + ordinary
    else:
        age = re.search(r"\b(?:(chua du|duoi) )?(\d{1,2}) tuoi\b", q)
        if age and (int(age[2]) < int(minimum) or (age[1] and int(age[2]) == int(minimum))):
            ordinary = f"Người chưa đủ {minimum} tuổi chưa đáp ứng điều kiện tuổi tại điểm a. " + ordinary
        elif re.search(r"\b(?:khong phai la nguoi |khong |chua )?(?:dang )?huong (?:luong huu|tro cap)", q):
            # State the complete statutory condition without inferring a person's status
            # from a negated statement or someone else's pension.
            ordinary = f"Nếu chính người đăng ký đang hưởng {excluded}, họ không thuộc nhóm được tham gia theo điểm a. " + ordinary
    return replace(topic, guide=ordinary, provisions=(), exact_chunk_ids=(block.chunk_id + "-a",))


def social_insurance_boundaries(query: str, builder: ContextBuilder) -> InsuranceAssessment | None:
    specific = (_benefit_case_list(query, builder) or contribution_rate_and_period(query, builder)
                or contribution_wage_topic(query) or sickness_eligibility_topic(query))
    kind = specific.key if specific else boundary_kind(query)
    if not kind:
        return None
    event = query_event_time(query)
    if event.error:
        return InsuranceAssessment(clarification=event.error)
    spans_owner_commencement = kind == "household_owner_coverage" and event.start < date(2025, 7, 1) <= event.end
    if event.start < date(2025, 7, 1) and not spans_owner_commencement:
        return InsuranceAssessment(clarification=(
            "Cần đối chiếu phiên bản BHXH trước ngày 01/07/2025 cho thời điểm bạn nêu; "
            "không áp dụng tự động quy định mới cho giai đoạn cũ. Nếu sự việc trong năm 2025, "
            "hãy xác định ngày hoặc tháng phát sinh quyền lợi để chọn đúng điều luật."
        ))
    topic = specific or _topic(kind, query)
    if spans_owner_commencement:
        topic = replace(topic, applicability_query="Quy định có hiệu lực ngày 01/07/2025")
    context = complete_topic_context(builder, topic, topic.applicability_query or query)
    if context is None:
        return InsuranceAssessment(clarification="Chưa đủ điều khoản BHXH có hiệu lực tại thời điểm bạn hỏi để kết luận về điều kiện này.")
    reviewed = _reviewed_sources()
    if any(reviewed.get(b.chunk_id) != hashlib.sha256(b.content.encode()).hexdigest() for b in context.evidence_blocks):
        return InsuranceAssessment(clarification="Nội dung nguồn BHXH thiếu hoặc đã thay đổi so với bản được kiểm chứng; cần đối chiếu lại điều khoản trước khi kết luận.")
    return InsuranceAssessment(topic=topic)
