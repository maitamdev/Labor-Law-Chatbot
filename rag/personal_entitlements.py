"""Resolve an individual entitlement only when the employee supplied its decisive facts."""
from __future__ import annotations

import re
from dataclasses import replace
from fractions import Fraction

from rag.context_builder import ContextBuilder
from rag.conversational import fold_vietnamese
from rag.legal_time import worker_age_range
from rag.query_processor import without_administrative_preamble
from rag.retirement_age import retirement_direction
from rag.statutory_lookup import (
    DECREE,
    INSURANCE,
    LABOR,
    LookupTopic,
    _has_separate_requests,
    _insurance_benefits,
    _overview_wording,
    _question_fragments,
    _retirement_by_birth_month,
)

_RETIRE = re.compile(r"(?=.*(?:nghi huu|ve huu|(?:nhan|huong|linh) luong huu))"
                     r"(?=.*(?:thang (?:(?:nam )?nao|may)|nam nao|khi nao|bao gio|thoi diem))")
_LEAVE = re.compile(r"phep nam|nghi hang nam|nghi phep hang nam|(?:mot|moi|hang) nam.{0,40}ngay phep|"
                    r"ngay (?:nghi )?phep (?:trong|moi|mot|hang) nam")
_PAYOUT = re.compile(r"(?:thanh toan|tra (?:tien|luong)|tien (?:luong cho|phep))")
_YEAR = re.compile(r"\bsinh(?: vao| ngay)? (?:\d{1,2} thang |thang )?(\d{1,2}) (?:nam )?((?:19|20)\d\d)\b")
_FOLLOWUP = re.compile(r"(?:(?:toi|em|minh) (?:la )?)?(?:lao dong (?:nam|nu)|nam|nu|sinh|lam (?:viec|cong viec|nghe)|"
                       r"cong viec|dieu kien|thuoc nhom|nhom|binh thuong|van phong|nang nhoc|dac biet nang nhoc|"
                       r"chua thanh nien|nguoi khuyet tat|thang \d|\d{1,2} \d{4})\b")

_PARTIAL_MONTH = ("Bạn cộng số ngày thực tế làm việc với số ngày nghỉ lễ, Tết, nghỉ hằng năm và nghỉ việc riêng "
                  "có hưởng lương. Nếu tổng này đạt **ít nhất 50%** số ngày làm việc bình thường trong tháng theo "
                  "thỏa thuận, tháng làm việc chưa đủ đó được tính là một tháng để tính phép năm. "
                  "Ví dụ, nếu lịch làm việc theo thỏa thuận là 22 ngày, tổng từ 11 ngày trở lên đã đủ điều kiện.")

# Điều 65 Nghị định 145. The conditions belong to each type of absence, not to all absences.
_CREDITED_ABSENCES = (
    (r"hoc nghe|tap nghe", 1, "Thời gian học nghề, tập nghề theo Điều 61 Bộ luật Lao động được tính nếu sau đó bạn làm việc cho người đã nhận bạn học nghề, tập nghề."),
    (r"thu viec", 2, "Thời gian thử việc được tính nếu sau khi kết thúc thử việc bạn tiếp tục làm việc cho cùng người sử dụng lao động."),
    (r"nghi (?:viec )?rieng.{0,16}(?:co|huong) luong", 3, "Thời gian nghỉ việc riêng có hưởng lương theo khoản 1 Điều 115 Bộ luật Lao động được tính khi xác định số ngày phép năm."),
    (r"nghi (?:viec )?khong (?:huong )?luong", 4, "Nếu công ty đồng ý cho bạn nghỉ không hưởng lương, thời gian được tính để xác định phép năm tối đa là **1 tháng cộng dồn trong một năm**."),
    (r"tai nan lao dong|benh nghe nghiep", 5, "Thời gian bạn nghỉ do tai nạn lao động hoặc bệnh nghề nghiệp được tính khi xác định phép năm, với giới hạn **6 tháng cộng dồn**."),
    (r"om dau|nghi om|benh tat|nghi benh", 6, "Thời gian bạn nghỉ do ốm đau được tính khi xác định phép năm, tối đa **2 tháng cộng dồn trong một năm**. Nếu bạn nghỉ ốm nhiều đợt, công ty cộng thời gian của các đợt trong năm để áp dụng giới hạn này."),
    (r"thai san", 7, "Thời gian bạn nghỉ hưởng chế độ thai sản theo pháp luật về bảo hiểm xã hội **được tính là thời gian làm việc để xác định số ngày phép năm**."),
    (r"nhiem vu.{0,30}to chuc dai dien", 8, "Thời gian thực hiện nhiệm vụ của tổ chức đại diện người lao động tại cơ sở được tính để xác định phép năm nếu pháp luật tính thời gian đó là thời gian làm việc."),
    (r"ngung viec|nghi viec khong do loi", 9, "Thời gian bạn phải ngừng việc hoặc nghỉ việc **không do lỗi của bạn** được tính khi xác định số ngày phép năm."),
    (r"tam dinh chi", 10, "Thời gian nghỉ vì bị tạm đình chỉ công việc được tính nếu sau đó bạn được kết luận không vi phạm hoặc không bị xử lý kỷ luật lao động."),
)


def _credited_leave_time(query: str, q: str) -> LookupTopic | None:
    if not _LEAVE.search(q):
        return None
    if _has_separate_requests(query):
        limits = r"(?:(?:gioi han|thoi gian) )?(?:toi da )?(?:la |khong qua )?(?:bao lau|bao nhieu thang)"
        if not all(re.fullmatch(limits, fold_vietnamese(part)) for part in _question_fragments(query)[1:]):
            return None
    if (re.search(r"ngay lam viec binh thuong (?:trong|cua) thang|thang (?:le|lam chua du)", q)
            and re.search(r"ngay nghi co huong luong|(?:mot|1) thang lam viec|50 phan tram", q)
            and not re.search(r"chua du 12 thang|cong thuc|tien luong", q)):
        return LookupTopic("annual_leave_partial_month", "", (), _PARTIAL_MONTH + " (Khoản 2 Điều 66 Nghị định 145/2020/NĐ-CP.)",
                           applicability_query=query, exact_chunk_ids=(f"{DECREE}#d66-k2",))
    if not re.search(r"(?:de tinh|khi tinh|khi xac dinh|tinh (?:vao|cho)) (?:so |thoi gian |tham nien )*(?:ngay )?(?:nghi )?(?:phep|hang nam)|"
                     r"(?:phep nam|nghi hang nam).{0,36}(?:co (?:duoc )?tinh ca|tinh ca thoi gian)|"
                     r"(?:lam giam|anh huong den) (?:so )?ngay (?:nghi )?phep|"
                     r"(?:giam|bot) (?:so ngay )?phep nam (?:vi|do) nghi (?:huong che do )?thai san", q):
        return None
    periods = [(clause, answer) for pattern, clause, answer in _CREDITED_ABSENCES if re.search(pattern, q)]
    if not periods:
        return None
    lines = [f"{answer} (Khoản {clause} Điều 65 Nghị định 145/2020/NĐ-CP.)" for clause, answer in periods]
    guide = lines[0] if len(lines) == 1 else "\n\n".join(f"{i}. {line}" for i, line in enumerate(lines, 1))
    return LookupTopic("annual_leave_credited_time", "", (), guide, applicability_query=query,
                       exact_chunk_ids=tuple(f"{DECREE}#d65-k{clause}" for clause, _ in periods))


def _years_with_employer(text: str) -> tuple[int | None, str]:
    """Attach completed service to the employer named in the question."""
    # Before stripping accents, distinguish "công ty. Mỗi năm" from "công ty mới".
    text = fold_vietnamese(re.sub(r"\bmỗi\b", "từng", text, flags=re.I))
    if re.search(r"chua (?:lam |du |tron )|gan \d|khoang \d|sap (?:du|tron)|"
                 r"sap nhap|sat nhap|chia tach|hop nhat|"
                 r"chuyen giao|chuyen cong tac|dieu dong|chuyen quyen so huu", text):
        return None, ""
    duration = r"(\d{1,2}|mot) nam(?: lien tuc)?"
    public = r"(?:doanh nghiep nha nuoc|(?:co quan|don vi|to chuc) (?:thuoc khu vuc )?nha nuoc)"
    if re.search(public, text):
        periods = re.findall(rf"\b(?:lam(?: viec)?|cong tac)(?: du| tron| duoc)? {duration} (?:o|tai|cho) {public}\b", text)
        if len(periods) == 2 and re.search(r"\b(?:roi|sau do) (?:toi )?tiep tuc\b", text):
            return sum(1 if value == "mot" else int(value) for value in periods), "public"
        return None, ""
    different = "cong ty cu" in text and re.search(r"cong ty moi (?:doc lap|khac chu)", text)
    if different:
        target = rf"lam(?: viec)? (?:du |tron |duoc )?{duration} (?:o|tai|cho) cong ty moi\b"
    else:
        if re.search(r"\b(?:cong ty cu|cong ty moi|nhieu cong ty|hai cong ty)\b", text):
            return None, ""
        target = (rf"\b(?:da (?:du|tron)|(?:da )?lam(?: viec)?(?: du| tron| duoc)?) {duration} "
                  r"(?:(?:o|tai|cho) )?cung (?:mot )?(?:cong ty|doanh nghiep|nguoi su dung lao dong)\b")
    values = {1 if item == "mot" else int(item) for item in re.findall(target, text)}
    return (values.pop(), "new" if different else "same") if len(values) == 1 else (None, "")


def personal_entitlement(query: str, builder: ContextBuilder, pending: str | None = None) -> LookupTopic | None:
    query = without_administrative_preamble(query)
    current = q = fold_vietnamese(query)
    if _LEAVE.search(q) and re.search(r"\bbhxh\b|bao hiem xa hoi", q):
        # Each request needs its own sources. A personal leave calculation here
        # would finish the entire turn before the insurance question is read.
        fragments = _question_fragments(query)
        if _has_separate_requests(query) or (len(fragments) > 1 and any(
                _insurance_benefits(_overview_wording(f), allow_label=True) for f in fragments)):
            return None
    credited = _credited_leave_time(query, q)
    if credited:
        return credited
    if pending and _FOLLOWUP.match(q) and len(q.split()) <= 25 and not (_RETIRE.search(q) or _LEAVE.search(q)):
        # A complete new question must never inherit the last employee's category.
        if not re.search(r"duoc khong|bao nhieu|the nao|co quyen|thu tuc|hop dong|nguoi khac", q):
            q = f"{fold_vietnamese(pending)} {q}"
    if re.search(r"khieu nai|khoi kien|xu phat|muc phat|lai suat|mang thai|tai nan|boi thuong", q):
        return None
    if (_RETIRE.search(q) and retirement_direction(q) == "ordinary" and not _has_separate_requests(query) and not re.search(
            r"nghi som|truoc tuoi|suy giam|lam viec o nuoc ngoai|luong huu bao nhieu|thoi diem dong|"
            r"nghe nang nhoc|luong huu.*phan tram|thu tuc|truy linh|hoi to|bao luu", q)):
        # A date requested for a statutory age limit is not an individual's birthday.
        # The month after retirement is a relative date even in a first-person question.
        relative_month = (re.search(r"(?:huong|nhan|linh) (?:luong huu|che do huu tri)", q)
                          and re.search(r"\bthang (?:sau|ke tiep|tiep theo|lien ke)\b", q))
        if not pending and not re.search(r"\bsinh\b", q) and (relative_month or not re.search(r"\b(?:toi|em|minh)\b", q)):
            from rag.retirement_context import retirement_timing_topic
            from rag.statutory_lookup import retirement_schedule_topic
            schedule = retirement_schedule_topic(query, builder) or retirement_timing_topic(query, builder)
            if schedule:
                return schedule
        female = bool(re.search(r"lao dong nu|(?:toi|em|minh) (?:la )?nu\b|gioi tinh nu|\bnu sinh\b", q))
        male = bool(re.search(r"lao dong nam|(?:toi|em|minh) (?:la )?nam\b|gioi tinh nam|\bnam sinh (?:thang )?\d{1,2}\b", q))
        birth = _YEAR.search(q)
        year_only = re.search(r"\b(?:sinh nam|nam sinh) ((?:19|20)\d{2})\b", q)
        incomplete_record = re.search(
            r"ho so.{0,65}(?:chi (?:ghi|co) (?:nam sinh|sinh nam|nam \d{4})|khong xac dinh duoc (?:ngay )?thang sinh)", q)
        month = int(birth[1]) if birth else None
        year = int(birth[2]) if birth else int(year_only[1]) if year_only else None
        if incomplete_record and not year:
            recorded = re.search(r"ho so.{0,65}chi (?:ghi|co) nam ((?:19|20)\d{2})\b", q)
            year = int(recorded[1]) if recorded else None
        if incomplete_record and year and not month:
            month = 1  # Article 3(3) of Decree 135 applies only to the official file.
        if not birth and pending and q != current:
            supplied = re.fullmatch(r"(?:toi |em |minh )?(?:sinh )?(?:vao )?(?:thang )?(\d{1,2})(?: (?:nam )?((?:19|20)\d\d))?(?: a)?", current)
            if supplied:
                month = int(supplied[1])
                year = int(supplied[2]) if supplied[2] else year
        normal = bool(re.search(r"binh thuong|van phong", q)) and "khong binh thuong" not in q
        if not re.search(r"\b(?:toi|em|minh)\b|sinh (?:thang )?\d|lao dong (?:nam|nu)", q):
            return None
        missing = []
        if female == male:
            missing.append("giới tính của người lao động")
        if not (month and year):
            missing.append("tháng sinh" if year else "tháng và năm sinh")
        if not normal:
            missing.append("điều kiện làm việc (bình thường hay thuộc diện nghỉ hưu sớm)")
        if missing or month is None or year is None:
            return LookupTopic("personal_retirement_inputs", "", (("ND_135_2020", 4, (2,)),),
                               "Tháng đủ tuổi nghỉ hưu phụ thuộc vào tháng sinh và lộ trình áp dụng cho nam hoặc nữ. "
                               "Để xác định mốc của bạn, cần đối chiếu theo đúng điều kiện làm việc.",
                               clarification="Bạn cho biết " + ", ".join(missing) + " được không?")
        result = _retirement_by_birth_month(builder, month, year, female)
        if result and incomplete_record:
            result = replace(result, provisions=(*result.provisions, ("ND_135_2020", 3, (3,))),
                             guide=f"Vì hồ sơ chỉ có năm sinh, khoản 3 Điều 3 Nghị định 135/2020/NĐ-CP lấy ngày 01/01/{year} làm căn cứ. " + result.guide)
        if result and re.search(r"(?:nhan|huong|linh) luong huu", q) and re.search(r"lam viec|hop dong|bat buoc", q):
            result = replace(result, provisions=(*result.provisions, (INSURANCE, 69, (1,))),
                             guide=result.guide + " Với người đang làm việc theo hợp đồng và đóng BHXH bắt buộc, thời điểm hưởng còn phụ thuộc vào việc đủ điều kiện hưởng và mốc ghi trong văn bản của người sử dụng lao động xác định việc chấm dứt hợp đồng hoặc chấm dứt làm việc.")
        return result
    # Distinguish completed service today from a future threshold in the same question.
    if ("tham nien" in q and re.search(r"ngay phep|phep nam|nghi hang nam", q)
            and re.search(r"(?:cung|mot) (?:mot )?(?:cong ty|nguoi su dung lao dong|doanh nghiep)", q)
            and not re.search(r"chuyen|gian doan|cong ty cu|khong lien tuc|tranh chap|thu viec|nghi om|"
                              r"thai san|khong luong|tong so|tong cong|bao hiem|nghi viec|lam them|nghi huu", q)):
        tenures = list(re.finditer(r"\b(\d{1,2}) nam(?: (\d{1,2}) thang)?\b", q))
        if len(tenures) == 2:
            current_tenure, future = tenures
            before = q[:current_tenure.start()]
            bridge = q[current_tenure.end():future.start()]
            months = int(current_tenure[2] or 0)
            if (months < 12 and not future[2] and int(future[1]) > int(current_tenure[1])
                    and re.search(r"(?:lam.{0,65}duoc|da lam(?: viec)?(?: duoc)?) $", before)
                    and re.search(r"(?:khi|neu|den khi) (?:lam )?(?:tron|du|dat) $", bridge)
                    and not re.search(r"chua|gan|khoang|neu|gia su", before)):
                years = int(current_tenure[1])
                earned, projected = years // 5, int(future[1]) // 5
                now = (f"bạn có **{earned} ngày phép tăng thêm** theo thâm niên" if earned
                       else "bạn **chưa có ngày phép tăng thêm** theo thâm niên")
                elapsed = f"{years} năm" + (f" {months} tháng" if months else "")
                guide = (f"Với {elapsed} làm việc cho cùng một công ty, {now}. Khi bạn làm đủ {future[1]} năm "
                         f"cho công ty đó, số ngày phép tăng theo thâm niên sẽ là **{projected} ngày** mỗi năm. "
                         "Điều 114 Bộ luật Lao động quy định cứ đủ 5 năm làm việc cho cùng một người sử dụng "
                         "lao động, người lao động được tăng thêm 1 ngày nghỉ hằng năm.")
                return LookupTopic("annual_leave_seniority", "", ((LABOR, 114, ()),), guide, applicability_query=query)
    if (_LEAVE.search(q) and re.search(r"tham nien|ngoai phep.{0,18}co ban", q)
            and re.search(r"cong them|tang them|duoc them|tang theo|tinh (?:the nao|nhu the nao|ra sao)", q)
            and not _has_separate_requests(query)
            and not re.search(r"thoi viec|tong cong|tong so|chuyen (?:viec|cong ty)|gian doan|con lai|nghi om|"
                              r"lam them gio|tang ca|doi ra tien|bao hiem|khong lien tuc|cong don|cong ty cu", q)):
        periods = re.findall(r"\b(\d{1,2}) nam\b", q)
        rule = ("Theo Điều 114 Bộ luật Lao động, **cứ đủ 5 năm làm việc cho cùng một người sử dụng lao động, "
                "bạn được thêm 1 ngày nghỉ phép hằng năm** vào số ngày phép cơ bản.")
        if not periods and not re.search(r"\d|hai cong ty|nhieu cong ty|hop nhat|sat nhap", q):
            return LookupTopic("annual_leave_seniority", "", ((LABOR, 114, ()),), rule +
                               " Ví dụ, khi đã làm đủ 10 năm cho cùng một công ty, mỗi năm bạn được thêm 2 "
                               "ngày phép theo thâm niên.", applicability_query=query)
        same_employer = re.search(r"(?:cung|mot) (?:mot )?(?:cong ty|nguoi su dung lao dong|doanh nghiep)", q)
        if len(periods) == 1 and same_employer and not re.search(r"chua du|chua tron|(?:gan|khoang) \d|hai cong ty|hoac|neu", q):
            years = int(periods[0])
            return LookupTopic("annual_leave_seniority", "", ((LABOR, 114, ()),),
                               f"Với {years} năm làm việc cho cùng một người sử dụng lao động, bạn được "
                               f"**{years // 5} ngày phép thâm niên** cộng vào số ngày phép năm cơ bản. "
                               + rule, applicability_query=query)
    if not _LEAVE.search(q) or re.search(r"nghi giua|nghi om|rut bhxh|thai san|luong lam them|con lai|da dung|"
                                         r"doi ra tien|bao truoc|nghi viec rieng|chuyen sang nam|truy linh", q):
        return None
    payout = bool(_PAYOUT.search(q) and re.search(r"thoi viec|mat viec|cham dut", q))
    asks_formula = bool(re.search(r"cach tinh|cong thuc|tinh(?: toan)? (?:nhu )?the nao|tinh (?:toan )?ra sao", q))
    asks_basis = asks_formula or bool(re.search(r"(?:tieu chuan|chinh xac|12 ngay.{0,40}16 ngay)|(?:bao nhieu|may) ngay", q))
    service_years, employer = _years_with_employer(f"{pending}. {query}" if pending and current != q else query)
    asks_tenure = employer in {"new", "public"} and re.search(r"tinh .{0,55}(?:theo|cong don|cong ca|cong thoi gian)", q)
    if not (asks_basis or asks_tenure) or (not payout and re.search(r"thoi viec|mat viec|cham dut", q)):
        return None
    # Count a year actually worked. A one-year contract alone establishes no service time.
    year = re.search(r"\b(?:(chua|khong) )?(?:da lam(?: viec)?(?: (?:du|tron|duoc))?|"
                     r"lam(?: viec)? (?:(chua|khong) )?(?:du|tron|duoc)) (?:mot|1) nam\b", q)
    if year:
        duration = "chua lam du 12 thang" if year[1] or year[2] else "lam du 12 thang"
        q = q[:year.start()] + duration + q[year.end():]
    months = set(re.findall(r"(?<!chua )(?<!khong )\b(?:moi |da )?lam(?: viec)? (?:tron |duoc |du )?(\d{1,2}) thang\b", q))
    worked = int(next(iter(months))) if len(months) == 1 else None
    partial_year = bool(re.search(r"\b(?:chua|khong|duoi) (?:lam viec |lam )?(?:du |toi )?12 thang\b", q)
                        or (worked and 0 < worked < 12 and not re.search(r"\d+ nam|cong ty (?:cu|khac)|nua nam truoc", q)))
    if not partial_year and not service_years and not re.search(r"\b(?:du|tron|duoc) 12 thang\b", q):
        return None
    if re.search(r"bao nhieu tien|tinh tien|luong.{0,16}(?:trieu|dong mot ngay)|tinh theo muc luong nao", q):
        return None
    base = ("Khi đã làm đủ 12 tháng cho cùng một người sử dụng lao động, mức phép cơ bản trong năm là "
            "**12 ngày làm việc** nếu làm việc trong điều kiện bình thường, **14 ngày** nếu bạn chưa thành niên, "
            "là người khuyết tật hoặc làm nghề nặng nhọc, độc hại, nguy hiểm, và **16 ngày** nếu làm nghề "
            "đặc biệt nặng nhọc, độc hại, nguy hiểm (khoản 1 Điều 113).")
    group_facts = current if pending and current != q else q
    age = worker_age_range(query)
    age_source = [(LABOR, 143, (1,))] if age and age[1] < 18 else []
    if re.search(r"(?:khong|chua) (?:ro|biet)|khong (?:phai |thuoc |lam )?(?:nghe |nhom |dieu kien )?(?:nang nhoc|binh thuong|khuyet tat)|"
                 r"(?:binh thuong|nang nhoc|khuyet tat) (?:hay|hoac)", group_facts):
        days = None
    elif "dac biet nang nhoc" in group_facts:
        days = 16
    elif (re.search(r"nang nhoc|khuyet tat|chua thanh nien", group_facts)
          or age and age[1] < 18):
        days = 14
    elif age and age[0] < 18 <= age[1] and "binh thuong" in group_facts:
        return LookupTopic("personal_annual_leave", "", ((LABOR, 113, (1, 2)), (LABOR, 143, (1,))),
                           "Với công việc trong điều kiện bình thường, mức phép cơ bản cho đủ 12 tháng làm việc là "
                           "14 ngày làm việc nếu bạn chưa đủ 18 tuổi và 12 ngày nếu bạn đã đủ 18 tuổi, trừ khi bạn "
                           "thuộc diện hưởng mức cao hơn. Nếu làm chưa đủ 12 tháng, số ngày nghỉ được tính theo tỷ lệ.",
                           clarification="Bạn sinh ngày, tháng nào và đang tính phép cho thời gian nào?")
    elif "binh thuong" in group_facts:
        days = 12
    else:
        days = None
    if partial_year:
        if payout:
            return None
        if _has_separate_requests(query):
            return None
        guide = ("Vì bạn làm chưa đủ 12 tháng cho cùng một người sử dụng lao động, số ngày nghỉ phép năm hưởng nguyên "
                 "lương được tính **theo tỷ lệ số tháng làm việc trong năm** theo khoản 2 Điều 113 Bộ luật Lao động. "
                 "Công ty lấy số ngày phép cả năm theo nhóm công việc, cộng số ngày tăng theo thâm niên nếu có, chia "
                 "cho 12 rồi nhân với số tháng làm việc thực tế theo khoản 1 Điều 66 Nghị định 145/2020/NĐ-CP.")
        decreed_clauses = (1,)
        if asks_formula or re.search(r"thang le|chua du thang|chua du mot thang", q):
            guide += ("\n\nNếu làm chưa đủ một tháng, bạn cộng số ngày làm việc với số ngày nghỉ lễ, Tết, "
                      "nghỉ hằng năm và nghỉ việc riêng có hưởng lương. Khi tổng này đạt **ít nhất 50%** số ngày làm việc "
                      "bình thường trong tháng theo thỏa thuận, tháng đó được tính là một tháng làm việc "
                      "(khoản 2 Điều 66).")
            decreed_clauses = (1, 2)
        if worked and 0 < worked < 12 and days and not re.search(r"\btham nien|\d+ nam|\d+ thang (?:va )?\d+ ngay|"
                                                                 r"\b(?:cong ty|noi lam viec) (?:cu|khac)\b", q):
            entitlement = Fraction(days * worked, 12)
            guide += (f" Với {worked} tháng làm việc bạn nêu và mức cả năm {days} ngày, phần phép cơ bản của bạn "
                      f"là **{entitlement} ngày làm việc** ({days} × {worked} / 12).")
        return LookupTopic("personal_annual_leave", "", ((LABOR, 113, (1, 2)), (DECREE, 66, decreed_clauses), *age_source), guide)
    if days:
        base = (f"Theo nhóm công việc và thời gian làm việc bạn nêu, mức nghỉ phép năm cơ bản của bạn là "
                f"**{days} ngày làm việc hưởng nguyên lương** (khoản 1 Điều 113).")
        if days == 14 and age and age[1] < 18:
            base += " Bạn thuộc nhóm lao động chưa thành niên vì bạn chưa đủ 18 tuổi (khoản 1 Điều 143)."
    base += " Cứ đủ 5 năm làm việc cho cùng một người sử dụng lao động, bạn được thêm 1 ngày theo Điều 114."
    if service_years and employer == "new":
        base = (f"Nếu hai công ty độc lập ở khu vực tư nhân, công ty mới tính thâm niên theo "
                f"**{service_years} năm bạn làm việc tại công ty mới** (Điều 114). " + base)
    if employer == "public":
        base = (f"**Có. Bạn được cộng thời gian ở cả hai nơi, tổng cộng {service_years} năm.** "
                "Bạn tiếp tục làm việc trong khu vực nhà nước nên thời gian ở đơn vị trước cũng được tính "
                "theo khoản 3 Điều 66 Nghị định 145/2020/NĐ-CP. " + base)
    if service_years and days:
        extra = service_years // 5
        days += extra
        amount = (f"Với {service_years} năm được tính thâm niên, bạn có **{days} ngày làm việc hưởng nguyên lương** "
                  f"mỗi năm ({days - extra} ngày cơ bản + {extra} ngày thâm niên).")
        base = base + " " + amount if employer in {"new", "public"} else amount + " " + base
    provisions = [(LABOR, 113, (1,)), (LABOR, 114, ()), *age_source]
    if employer in {"new", "public"}:
        provisions.append((DECREE, 66, (3,)))
        if employer == "new":
            base += (" Có một quy định riêng nếu cả hai nơi đều thuộc khu vực nhà nước và bạn tiếp tục làm việc "
                     "trong khu vực này. Khi đó thời gian ở cả hai nơi được tính theo khoản 3 Điều 66 Nghị định 145/2020/NĐ-CP.")
    promised = re.search(r"(?:hop dong(?: lao dong)?|hdld)(?: cua (?:toi|em|minh))? "
                         r"(?:ghi|quy dinh|thoa thuan) (?:ro )?(?:moi nam |hang nam )?(?:chi )?"
                         r"(?:cho (?:nghi )?|duoc (?:nghi )?|co )?(\d{1,2}) ngay (?:nghi )?phep\b", q)
    if days and promised:
        agreed = int(promised[1])
        if agreed < days:
            base += (f" Hợp đồng ghi {agreed} ngày phép mỗi năm là thấp hơn mức luật định. Công ty vẫn phải bảo đảm "
                     f"cho bạn ít nhất **{days} ngày làm việc**. Khoản 2 Điều 15 yêu cầu nội dung hai bên thỏa thuận "
                     "phải phù hợp với pháp luật.")
            provisions.append((LABOR, 15, (2,)))
        elif agreed > days:
            base += (f" Nếu hợp đồng đã thỏa thuận {agreed} ngày phép hưởng lương mỗi năm thì bạn được hưởng "
                     f"**{agreed} ngày** theo thỏa thuận có lợi hơn. Khoản 1 Điều 4 khuyến khích những thỏa thuận "
                     "bảo đảm điều kiện thuận lợi hơn cho người lao động.")
            provisions.append((LABOR, 4, (1,)))
    if payout:
        base = ("1. **Số ngày nghỉ.** " + base + "\n\n2. **Khi thôi việc hoặc mất việc.** Nếu bạn chưa nghỉ "
                "hoặc chưa nghỉ hết số ngày phép năm, công ty phải thanh toán tiền lương cho những ngày chưa nghỉ "
                "theo khoản 3 Điều 113.")
        provisions.append((LABOR, 113, (3,)))
    return LookupTopic("personal_annual_leave", "", tuple(provisions), base,
                       clarification="" if days else "Công việc và đối tượng của bạn thuộc nhóm nào trong ba nhóm trên?")
