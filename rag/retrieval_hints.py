# -*- coding: utf-8 -*-
"""
VietLabor AI - Retrieval routing tables.

DOMAIN_PRIMARY_DOCS: primary statutes per legal domain (used to re-order
candidates and for relevance grading).
EVIDENCE_ROLE_RETRIEVAL_HINTS: targeted retrieval phrases per required evidence
role, appended when an issue's mandatory provision was not retrieved.

Moved out of rag/chain.py unchanged; chain.py re-exports both names.
"""
from __future__ import annotations

import re
from functools import lru_cache
from typing import Dict, Set

from rag.conversational import fold_vietnamese


def service_history_text(question: str) -> str:
    """Remove birth dates and document numbers before interpreting years as prior service."""
    text = re.sub(r"\b\d+/\d{4}/[\wđ-]+", " ", question, flags=re.I)
    text = fold_vietnamese(text)
    return re.sub(r"\b(?:sinh(?: vao)?|(?:ngay|thang|nam) sinh(?: cua (?:toi|em|minh))?(?: la)?)"
                  r"(?: ngay| thang| nam)? (?:\d{1,2} (?:thang )?){0,2}(?:nam )?(?:19|20)\d{2}\b", "", text)


def asks_for_substantive_rule(query: str) -> bool:
    """Whether a sanction-only provision would leave the user's question unanswered."""
    from rag.query_processor import without_administrative_preamble

    # Folded "phát sinh" is not a request for a penalty. Monetary benefits may also have a "mức tiền".
    text = fold_vietnamese(without_administrative_preamble(query))
    if re.search(r"\b(?:xu phat|muc phat|tien phat|bi phat|phat tien|phat bao nhieu|phat (?:canh cao|the nao)|"
                 r"che tai|xu ly vi pham|truy cuu)\b", text):
        return False
    if re.search(r"\b(?:nghi dinh|nd) (?:12 2022|283 2026)\b", text):
        return False
    return bool(re.search(r"\b(?:co (?:quyen|duoc|hop phap|bat buoc|phai)|duoc khong|dong y khong|"
                          r"quyen (?:cua|tu choi|lanh dao|dinh cong)|dieu kien (?:de|doi voi|huong)|"
                          r"toi da|toi thieu|bao nhieu|may (?:ngay|thang|gio)|nhung .{1,55} nao|"
                          r"theo quy dinh nao|dung luat|trai luat)\b", text))


def prefer_governing_rule(rows: list[dict]) -> list[dict]:
    """Give the first relevant substantive source one slot before supplementary penalties."""
    def role(row):
        return (row.get("metadata") or row).get("source_role")

    if not rows or role(rows[0]) != "SANCTION_SOURCE":
        return rows
    for index, row in enumerate(rows[1:6], 1):
        if role(row) in {"FRAMEWORK_LAW", "IMPLEMENTING_DECREE", "IMPLEMENTING_CIRCULAR"}:
            return [row, *rows[:index], *rows[index + 1:]]
    return rows


_RESTRICTED_HEADINGS = (
    (r"giup viec gia dinh", r"giup viec|nguoi o|o sin|cham soc gia dinh"),
    (r"(?:nganh nghe|cong viec) dac thu", r"dac thu|dac biet|to lai|tau bay|hang khong|phi cong|"
     r"thuyen vien|tau bien|quan ly doanh nghiep|thuyen truong"),
    (r"lao dong chua thanh nien|nguoi chua du 15 tuoi", r"chua thanh nien|vi thanh nien|tre em|"
     r"chua du (?:15|18)|duoi (?:15|18)|\b(?:[1-9]|1[0-7]) tuoi"),
    (r"lao dong la nguoi khuyet tat|doi voi nguoi khuyet tat", r"khuyet tat|tan tat"),
)


@lru_cache(maxsize=4096)
def _heading_restrictions(heading: str):
    text = fold_vietnamese(heading)
    # The date in an article title can delimit the worker's service history,
    # independently of whether the document itself remains in force.
    cutoff = re.search(r"truoc (?:ngay \d+ thang \d+ nam |nam )((?:19|20)\d{2})\b", text)
    actors = tuple(cues for title, cues in _RESTRICTED_HEADINGS if re.search(title, text))
    return actors, int(cutoff[1]) if cutoff else None


_COMPULSORY_SCOPE = re.compile(r"\b(?P<negative>(?:khong|chua) )?thuoc (?:dien |doi tuong )"
                               r"(?:phai )?(?:tham gia |dong )?(?:bhxh|bao hiem(?: xa hoi)?) bat buoc\b")


def compulsory_coverage(text: str) -> str:
    """A worker outside mandatory insurance and an insured worker are different statutory subjects."""
    folded = fold_vietnamese(text)
    found = set()
    for match in _COMPULSORY_SCOPE.finditer(folded):
        if re.search(r"\b(?:co|lieu|co phai|khi nao) $", folded[:match.start()]):
            continue
        found.add("outside" if match["negative"] else "inside")
    return found.pop() if len(found) == 1 else ""


def opposite_insurance_scope(row: dict, wanted: str) -> bool:
    meta = row.get("metadata") or row
    heading = meta.get("article_title") or ""
    declared = compulsory_coverage(heading)
    if not declared and fold_vietnamese(heading).startswith(("doi tuong ", "hieu luc thi hanh")):
        declared = compulsory_coverage(row.get("content") or "")
    return bool(wanted and declared and wanted != declared)


def prefer_applicable_scope(query: str, rows: list[dict], case_query: str = "") -> list[dict]:
    """Preserve neural order within general and special rules, retaining both for exceptions."""
    if len(rows) < 2:
        return rows
    question = fold_vietnamese(case_query or query)
    years = [int(y) for y in re.findall(r"\b(?:19|20)\d{2}\b", service_history_text(case_query or query))]
    transition = re.search(r"chuyen tiep|che do cu|cong tac truoc|thoi gian cong tac cu", question)
    coverage = compulsory_coverage(query) or compulsory_coverage(question)
    issue = fold_vietnamese(query)
    preventing_accident = ("nguy co" in issue and re.search(r"tiep tuc lam|tro lai lam|roi (?:bo )?noi lam viec|tu choi lam", issue)
                           and not re.search(r"boi thuong|tro cap|giam dinh|tai nan da xay ra", issue))
    injury_event = re.sub(r"(?:quy )?(?:bao hiem )?tai nan lao dong (?:va )?benh nghe nghiep", "", issue)
    disease_only = "benh nghe nghiep" in injury_event and "tai nan" not in injury_event
    accident_only = "tai nan" in injury_event and "benh nghe nghiep" not in injury_event
    from rag.statutory_reference import article_title_key, procedural_heading, work_permit_attachment
    heading = procedural_heading(query)
    attachment = work_permit_attachment(issue) if heading and heading[1] == "ND_219_2025" else None
    definition = re.fullmatch(r"(.{5,90}) la gi", issue)
    if not definition:
        definition = re.search(r"(?:duoc (?:coi|xem|xac dinh) la|co phai la) (.{5,90}?) (?:hay )?khong$", issue)
    term = definition[1] if definition and not re.search(r"\b(?:the nao|thu tuc|thu tu|tham quyen|ho so|chi phi|nghia vu)\b", definition[1]) else ""
    registration_channels = (coverage and "dang ky lao dong" in issue and "tim kiem viec lam" not in issue
                             and re.search(r"o dau|kenh nao|(?:voi|tai) co quan nao|truc tuyen|cach nao", issue))
    channels, requested, definitions, compatible, other = [], [], [], [], []
    for row in rows:
        meta = row.get("metadata") or row
        actors, cutoff = _heading_restrictions(meta.get("article_title") or "")
        restricted = any(not re.search(cues, question) for cues in actors)
        historical = cutoff and not transition and not any(y <= cutoff for y in years)
        mismatch = coverage and opposite_insurance_scope(row, coverage)
        if (disease_only or accident_only) and meta.get("doc_id") == "L_84_2015":
            opposite = "45" if disease_only else "46"
            if str(meta.get("article_number")) == opposite:
                other.append(row)
                continue
        if preventing_accident:
            title = fold_vietnamese(meta.get("article_title") or "")
            if re.search(r"doi voi nguoi lao dong bi tai nan|boi thuong|tro cap|giam dinh muc suy giam", title):
                other.append(row)
                continue
            body = fold_vietnamese(row.get("content") or meta.get("content") or "")
            if "nguy co" in body and re.search(r"khong duoc buoc|tu choi lam cong viec hoac roi bo", body):
                requested.append(row)
                continue
        if restricted or historical or mismatch:
            other.append(row)
            continue
        if heading and meta.get("doc_id") == heading[1] and article_title_key(meta.get("article_title") or "", heading[1]) == heading[0]:
            if attachment and re.match(r"^(?:\d+ )?" + attachment + r"\b", fold_vietnamese(row.get("content") or meta.get("content") or "")):
                channels.append(row)
                continue
            if (heading[1] == "TT_24_2022" and re.search(r"tien|luong", issue)
                    and "khong duoc tra bang tien" in fold_vietnamese(row.get("content") or meta.get("content") or "")
                    and heading[0].startswith("nguyen tac")):
                channels.append(row)
                continue
            if heading[1] == "L_84_2015" and re.match(r"^(?:[a-z0-9]+ )?suy giam kha nang lao dong tu \d+",
                                                      fold_vietnamese(row.get("content") or meta.get("content") or "")):
                channels.append(row)
                continue
            requested.append(row)
            continue
        if registration_channels and "dang ky lao dong" in fold_vietnamese(meta.get("article_title") or ""):
            wording = fold_vietnamese(row.get("content") or "")
            if re.search(r"nguoi lao dong truy cap|nguoi su dung lao dong dang ky|hinh thuc dang ky lao dong truc tuyen", wording):
                channels.append(row)
                continue
            if "dang ky tim kiem viec lam" in wording:
                other.append(row)
                continue
        if term:
            body = re.sub(r"^Điều \d+[a-zđ]*\.[^\n]*\n", "", row.get("content") or "", flags=re.I)
            lead = fold_vietnamese(re.sub(r"^\s*(?:\d+|[a-zđ]+)[.)]\s+", "", body, count=1, flags=re.I))
            if lead.startswith((term + " la ", term + " giua ")):
                definitions.append(row)
                continue
        compatible.append(row)
    return channels + requested + definitions + compatible + other

DOMAIN_PRIMARY_DOCS: Dict[str, Set[str]] = {
    "SOCIAL_INSURANCE": {"VBHN_58_2025", "ND_158_2025", "ND_159_2025", "TT_12_2025", "ND_176_2025"},
    "OCCUPATIONAL_SAFETY": {"L_84_2015", "VBHN_04_BNV_2026", "VBHN_05_BNV_2026", "VBHN_06_BNV_2026", "VBHN_2279_2023", "ND_39_2016", "ND_44_2016", "TT_24_2022", "ND_129_2025"},
    "OCCUPATIONAL_ACCIDENT_DISEASE": {"L_84_2015", "VBHN_04_BNV_2026", "VBHN_05_BNV_2026", "VBHN_06_BNV_2026", "ND_39_2016", "ND_129_2025"},
    "UNEMPLOYMENT_INSURANCE": {"LVL_74_2025", "LUAT_74_2025", "ND_374_2025"},
    "FOREIGN_WORKER": {"ND_219_2025", "VBHN_18_2026"},
    "RETIREMENT": {"ND_135_2020", "VBHN_18_2026", "VBHN_58_2025"},
    "CORE_LABOR": {"VBHN_18_2026", "ND_145_2020", "LUAT_113_2025", "ND_168_2026"},
    "MATERNITY": {"VBHN_18_2026", "LUAT_113_2025", "ND_168_2026", "VBHN_58_2025"},
    "COLLECTIVE_LABOR": {"VBHN_18_2026", "VBHN_90_2025", "ND_145_2020", "ND_129_2025"},
    "EMPLOYMENT_SERVICE": {"LVL_74_2025", "ND_318_2025", "ND_352_2025", "NQ_66_18_2026"},
    "CROSS_DOMAIN": {"VBHN_58_2025", "L_84_2015", "LVL_74_2025", "LUAT_74_2025", "VBHN_18_2026", "ND_158_2025", "VBHN_06_BNV_2026", "ND_135_2020", "ND_374_2025"},
}

EVIDENCE_ROLE_RETRIEVAL_HINTS: Dict[str, str] = {
    "SICKNESS_ELIGIBILITY": "Điều 42 Luật Bảo hiểm xã hội đối tượng điều kiện hưởng và trường hợp không được hưởng chế độ ốm đau",
    "SURROGATE_BIRTH_BENEFIT": "Điều 54 Luật Bảo hiểm xã hội người mang thai hộ thời điểm giao trẻ",
    "INTENDED_MOTHER_BENEFIT": "Điều 55 Luật Bảo hiểm xã hội lao động nữ nhờ mang thai hộ thời điểm nhận con",
    "ADOPTIVE_PARENT_BENEFIT": "Điều 56 Luật Bảo hiểm xã hội người lao động nhận nuôi con nuôi dưới sáu tháng tuổi",
    "CONTRACEPTION_LEAVE": "Điều 57 Luật Bảo hiểm xã hội thời gian nghỉ khi thực hiện biện pháp tránh thai",
    "INTERNAL_RULE_REGISTRATION_AUTHORITY": "Khoản 1 Điều 119 Bộ luật Lao động đăng ký nội quy lao động cơ quan chuyên môn cấp tỉnh từ 10 người",
    "INTERNAL_RULE_DELEGATED_AUTHORITY": "Điều 67 Nghị định 129/2025 cơ quan nội vụ cấp xã được cấp tỉnh ủy quyền đăng ký nội quy lao động khoản 5 Điều 119",
    "INTERNAL_RULE_COMMENCEMENT": "Điều 121 Bộ luật Lao động nội quy có hiệu lực sau 15 ngày nhận đầy đủ hồ sơ đăng ký dưới 10 lao động",
    "OVERTIME_CONSENT": "Điều 107 Khoản 2 Điểm a sự đồng ý của người lao động làm thêm giờ",
    "OVERTIME_LIMIT": "Điều 107 Khoản 2 Điểm b giới hạn số giờ làm thêm trong ngày tháng năm",
    "BONUS_RULE": "Điều 104 Bộ luật Lao động quy chế thưởng căn cứ kết quả sản xuất kinh doanh mức độ hoàn thành công việc",
    "PROHIBITED_MONETARY_DISCIPLINE": "Điều 127 Khoản 2 cấm phạt tiền cắt lương thay xử lý kỷ luật",
    "WAGE_PAYMENT_RULE": "Điều 94 Điều 97 nguyên tắc kỳ hạn trả lương",
    "DELAYED_WAGE_REMEDY": "Điều 97 Khoản 4 trả lương chậm từ 15 ngày tiền lãi",
    "EMPLOYEE_NOTICE_REQUIREMENT": "Điều 35 Khoản 1 thời hạn báo trước của người lao động",
    "EMPLOYEE_NO_NOTICE_EXCEPTION": "Điều 35 Khoản 2 người lao động có quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước",
    "EMPLOYEE_NO_NOTICE_FOR_MISASSIGNED_WORK": "Điều 35 Khoản 2 Điểm a người lao động không được bố trí theo đúng công việc địa điểm làm việc được nghỉ không cần báo trước Điều 29",
    "WORK_REASSIGNMENT_LIMITS": "Điều 29 Bộ luật Lao động chuyển người lao động làm công việc khác so với hợp đồng lao động",
    "WORK_REASSIGNMENT_STOPPAGE_WAGE": "Khoản 4 Điều 29 người lao động không đồng ý làm công việc khác quá 60 ngày làm việc cộng dồn trong năm mà phải ngừng việc người sử dụng lao động phải trả lương ngừng việc Điều 99",
    "CONTRACT_APPENDIX_RULE": "Khoản 2 Điều 22 phụ lục hợp đồng lao động không được sửa đổi thời hạn hợp đồng lao động",
    "CONTRACT_AMENDMENT_AGREEMENT": "Khoản 2 Điều 33 thỏa thuận sửa đổi bổ sung hợp đồng lao động bằng phụ lục hoặc giao kết hợp đồng lao động mới",
    "EMPLOYEE_UNLAWFUL_TERMINATION_LIABILITY": "Điều 40 nghĩa vụ người lao động đơn phương chấm dứt trái pháp luật",
    "INDIVIDUAL_LABOUR_DISPUTE_PROCEDURE": "Điều 188 và Điều 190 Bộ luật Lao động thủ tục hòa giải quyền yêu cầu Tòa án và thời hiệu tranh chấp lao động cá nhân",
    "EMPLOYER_MISTREATMENT_PROHIBITION": "Điều 8 Khoản 2 Bộ luật Lao động cấm ngược đãi người lao động",
    "EMPLOYEE_NO_NOTICE_FOR_MISTREATMENT": "Điều 35 Khoản 2 Điểm c người lao động bị người sử dụng lao động đánh đập được nghỉ không cần báo trước",
    "EMPLOYER_MISTREATMENT_SANCTION": "Điều 17 Khoản 4 Điểm a Nghị định 283/2026 xử phạt người sử dụng lao động ngược đãi người lao động",
    "PRE_WORK_CONTRACT_REQUIREMENT": "Điều 13 Khoản 2 trước khi nhận người lao động vào làm việc phải giao kết hợp đồng lao động",
    "EMPLOYMENT_RELATIONSHIP_DEFINITION": "Điều 13 Khoản 1 việc làm có trả công và chịu quản lý được coi là hợp đồng lao động",
    "WRITTEN_CONTRACT_FORM": "Điều 14 Khoản 1 hợp đồng lao động phải bằng văn bản hoặc thông điệp dữ liệu",
    "ORAL_CONTRACT_EXCEPTION": "Điều 14 Khoản 2 hợp đồng dưới 01 tháng có thể giao kết bằng lời nói trừ trường hợp luật định",
    "FORMATION_EQUALITY_GOOD_FAITH": "Điều 15 Khoản 1 nguyên tắc tự nguyện bình đẳng thiện chí hợp tác và trung thực khi giao kết hợp đồng lao động",
    "FORMATION_FREEDOM_LIMITS": "Điều 15 Khoản 2 tự do giao kết nhưng không trái pháp luật thỏa ước lao động tập thể và đạo đức xã hội",
    "MULTIPLE_CONTRACTS_PERMISSION": "Điều 19 Khoản 1 Bộ luật Lao động người lao động có thể giao kết nhiều hợp đồng lao động với nhiều người sử dụng lao động",
    "TERMINATION_SEVERANCE_ALLOWANCE": "Điều 46 Bộ luật Lao động và Điều 8 Nghị định 145/2020 trợ cấp thôi việc người lao động làm việc thường xuyên từ đủ 12 tháng trở lên",
    "PROHIBITED_ACTS_IDENTIFICATION": "Điều 17 Khoản 1 Khoản 2 Bộ luật Lao động nghiêm cấm giữ bản chính giấy tờ tùy thân văn bằng chứng chỉ yêu cầu đặt cọc Điều 15 Nghị định 283/2026",
    "PROHIBITED_ORIGINAL_DOCUMENT_RETENTION": "Điều 17 Khoản 1 Bộ luật Lao động nghiêm cấm giữ bản chính giấy tờ tùy thân văn bằng chứng chỉ của người lao động Điều 15 Nghị định 283/2026",
    "PROHIBITED_SECURITY_DEPOSIT": "Điều 17 Khoản 2 Bộ luật Lao động nghiêm cấm yêu cầu người lao động thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác đặt cọc cho việc thực hiện hợp đồng lao động Điều 15 Nghị định 283/2026",
    "DISCIPLINE_LIMITATION_PERIOD": "Điều 123 Khoản 1 Khoản 2 Khoản 3 Bộ luật Lao động thời hiệu xử lý kỷ luật lao động 06 tháng 12 tháng Điều 122",
    "PREGNANCY_DISMISSAL_PROHIBITION": "Điều 37 Khoản 3 Điều 137 Khoản 3 Bộ luật Lao động người sử dụng lao động không được sa thải hoặc đơn phương chấm dứt hợp đồng lao động đối với lao động nữ mang thai nuôi con dưới 12 tháng tuổi",
    "EARLY_MATERNITY_RETURN": "trở lại làm việc trước khi hết thời gian nghỉ thai sản khoản 4 Điều 139 Bộ luật Lao động",
    "JOB_AFTER_MATERNITY": "bảo đảm việc làm cũ sau khi nghỉ hết thời gian thai sản Điều 140 Bộ luật Lao động",
    "UNINSURED_ACCIDENT_SUBSTITUTION": "Điều 39 Khoản 4 và Điều 38 Luật An toàn vệ sinh lao động người sử dụng lao động chưa đóng bảo hiểm tai nạn lao động phải bồi thường thanh toán chi phí y tế tiền lương",
    "EMPLOYER_MEDICAL_RESPONSIBILITY": "Điều 38 Khoản 1 Khoản 2 Luật An toàn vệ sinh lao động thanh toán chi phí y tế chi phí đồng chi trả cho người lao động bị tai nạn lao động",
    "EMPLOYER_WAGE_RESPONSIBILITY": "Điều 38 Khoản 3 Luật An toàn vệ sinh lao động trả đủ tiền lương cho người lao động bị tai nạn lao động trong thời gian điều trị",
    "EMPLOYER_ACCIDENT_COMPENSATION": "Điều 38 Khoản 4 Khoản 5 Luật An toàn vệ sinh lao động bồi thường cho người lao động bị tai nạn lao động không do lỗi của người lao động",
    "EMPLOYEE_NO_NOTICE_FOR_UNPAID_WAGE": "Điều 35 Khoản 2 Điểm b Bộ luật Lao động người lao động có quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước khi không được trả đủ lương hoặc trả lương không đúng thời hạn",
    "TERMINATION_SETTLEMENT_OBLIGATION": "Điều 48 Bộ luật Lao động khoản 1 thời hạn thanh toán các khoản tiền khi hợp đồng chấm dứt. Khoản 3 xác nhận thời gian đóng bảo hiểm xã hội bảo hiểm thất nghiệp trả lại bản chính giấy tờ cung cấp bản sao tài liệu khi có yêu cầu",
    "EMPLOYER_TRAINING_OBLIGATION": "Điều 61 Điều 62 Bộ luật Lao động học nghề tập nghề hợp đồng đào tạo nghề không phải hợp đồng lao động",
    "WAGE_DEDUCTION_LIMIT": "Điều 102 Bộ luật Lao động khấu trừ tiền lương người sử dụng lao động chỉ được khấu trừ bồi thường thiệt hại tài sản Điều 129",
    "UNDERPAYMENT_SANCTION": "Điều 17 Nghị định 12/2022 Điều 23 Nghị định 283/2026 xử phạt vi phạm tiền lương trả không đủ tiền lương khấu trừ tiền lương trái quy định buộc trả đủ tiền lương và tiền lãi",
    "DISPUTE_RESOLUTION_PROCEDURE": "Điều 188 Bộ luật Lao động hòa giải viên lao động giải quyết tranh chấp lao động cá nhân về tiền lương khởi kiện Tòa án nhân dân",
}
