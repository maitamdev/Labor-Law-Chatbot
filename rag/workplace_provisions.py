"""Answer a narrowly identified rights question from the applicable clauses themselves."""
from __future__ import annotations

import re
from dataclasses import dataclass, replace
from difflib import SequenceMatcher

from rag.birth_leave_intent import maternity_return_timing
from rag.context_builder import ContextBuilder
from rag.contract_ending import contract_ending_ground, return_employment_records, termination_allowance_rule
from rag.contract_suspension import contract_suspension_topic
from rag.contract_terms import (
    contract_amendment_topic,
    contract_content_topic,
    contract_effect_topic,
    contract_invalidity_topic,
    electronic_change_topic,
    part_time_topic,
    workplace_change_topic,
    workplace_rule_and_collective_agreement,
)
from rag.conversational import fold_vietnamese
from rag.cross_border_employment import cross_border_procedure
from rag.employer_termination import employer_termination_topic
from rag.labor_disputes import (
    arbitration_and_court,
    arbitration_appointment,
    arbitration_decision_deadline,
    arbitration_referral,
    collective_interest_after_mediation,
    dispute_classification,
    individual_mediation_exceptions,
    mediation_deadline,
    strike_hearing_deadlines,
    strike_notice,
    strike_pay,
    strike_restrictions,
)
from rag.legal_issue_parser import _detect_minor_worker_flags
from rag.occupational_safety import workplace_safety_rule
from rag.probation_duration import probation_agreement, probation_result
from rag.query_processor import UNPAID_WAGE
from rag.retirement_context import affirmative_retirement_text, pensioner_contribution_question
from rag.statutory_lookup import (
    INSURANCE,
    LABOR,
    LookupTopic,
    _has_separate_requests,
    _question_fragments,
    complete_topic_context,
)
from rag.temporary_assignment import temporary_assignment_topic
from rag.worker_representation import bargaining_timetable


@dataclass(frozen=True)
class Reading:
    key: str
    signals: tuple[str, ...]
    excludes: str
    ids: tuple[str, ...]
    opening: str
    complete: bool = False


_READINGS = (
    Reading("request_safe_work_conditions", (r"yeu cau", r"bao dam dieu kien lam viec an toan"),
            r"tu choi|muc phat|boi thuong|dinh cong",
            ("L_84_2015#d6-k1-a",), "Người lao động theo hợp đồng có quyền yêu cầu công ty bảo đảm điều kiện làm việc an toàn, vệ sinh ngay tại nơi làm việc, theo điểm a khoản 1 Điều 6 Luật An toàn, vệ sinh lao động.", complete=True),
    Reading("report_workplace_hazard", (r"phat hien nguy co", r"bao ngay|bao cao|thong bao", r"nguoi lao dong|cong nhan|nhan vien"),
            r"chet nguoi|bi thuong nang|cong an|dieu tra|ho so|khong theo hop dong",
            ("L_84_2015#d6-k2-c",), "Khi phát hiện nguy cơ gây tai nạn, người lao động phải báo kịp thời cho người có trách nhiệm.", complete=True),
    Reading("employer_safety_duties", (r"huan luyen", r"phuong tien bao ve|thiet bi bao ho", r"cham soc suc khoe"),
            r"gia tien|chi phi|boi thuong|tan suat|thuoc nhom",
            ("L_84_2015#d7-k2-b", "L_84_2015#d23-k1", "L_84_2015#d21-k1"), "Công ty có nghĩa vụ thực hiện cả ba việc."),
    Reading("false_accident_reporting", (r"che giau|bao cao sai|khai bao sai", r"tai nan lao dong|benh nghe nghiep"),
            r"xu phat|bao nhieu|pham toi|truy cuu",
            ("L_84_2015#d12-k1",), "Luật cấm che giấu hoặc khai báo sai sự thật về tai nạn lao động, bệnh nghề nghiệp.", complete=True),
    Reading("assess_workplace_exposure", (r"danh gia|kiem soat", r"yeu to nguy hiem", r"yeu to co hai"),
            r"boi duong|boi thuong|chi phi|co quan nao|muc phat|to chuc quan trac|thong bao ket qua",
            tuple(f"L_84_2015#d18-k{k}" for k in (1, 2, 3, "4-a", "4-c")) + tuple(f"ND_39_2016#d3-k{i}" for i in range(1, 6)),
            "1. Doanh nghiệp phải xác định và đánh giá các yếu tố có thể gây tai nạn hoặc gây hại cho sức khỏe để chọn biện pháp khắc phục, kiểm soát và bảo vệ người lao động tại nơi làm việc.\n\n"
            "2. Với yếu tố nguy hiểm, doanh nghiệp phải kiểm soát thường xuyên và kiểm tra, đánh giá ít nhất mỗi năm một lần. Với yếu tố có hại mà Bộ trưởng Bộ Y tế đã quy định giới hạn tiếp xúc, doanh nghiệp phải tổ chức quan trắc ít nhất mỗi năm một lần.\n\n"
            "3. Doanh nghiệp phải có quy trình kiểm soát, giao rõ người hoặc bộ phận chịu trách nhiệm, quy định việc kiểm soát tới từng tổ, đội, phân xưởng và lưu hồ sơ. Ngay khi có kết quả, doanh nghiệp phải công khai cho người lao động tại nơi kiểm tra, quan trắc và thực hiện biện pháp khắc phục. Các nghĩa vụ này được quy định tại Điều 18 Luật An toàn, vệ sinh lao động và Điều 3 Nghị định 39/2016/NĐ-CP.", complete=True),
    Reading("hazard_inspection_frequency", (r"kiem tra|danh gia", r"yeu to nguy hiem", r"tan suat|may lan|bao lau|dinh ky"),
            r"yeu to co hai|quan trac|thiet bi|chi phi",
            ("L_84_2015#d18-k3",), "Doanh nghiệp phải kiểm soát thường xuyên và tổ chức kiểm tra, đánh giá yếu tố nguy hiểm ít nhất một lần mỗi năm.", complete=True),
    Reading("disclose_workplace_monitoring", (r"ket qua", r"quan trac", r"cong khai|thong bao cho"),
            r"tan suat|gui bao cao|nop cho|luu tru|chi phi",
            ("L_84_2015#d18-k4-a",), "Ngay khi có kết quả, công ty phải công khai cho người lao động tại nơi quan trắc hoặc nơi kiểm tra, đánh giá yếu tố nguy hiểm (điểm a khoản 4 Điều 18 Luật An toàn, vệ sinh lao động).", complete=True),
    Reading("workplace_emergency_drills", (r"su co ky thuat", r"ung cuu|dien tap", r"phuong an"),
            r"bao lau|may lan|bao nhieu|boi thuong|tham quyen",
            ("L_84_2015#d19-k1",), "Cơ sở phải có phương án xử lý sự cố, ứng cứu khẩn cấp và tổ chức diễn tập định kỳ.", complete=True),
    Reading("protective_equipment_issuance", (r"phuong tien bao ve ca nhan|trang bi bao ho",
            r"tra tien thay|phat tien thay|tu mua|mien phi|thu tien"), r"lam hong|lam mat|boi thuong|thuoc loai nao|muc phat",
            ("L_84_2015#d23-k1", "L_84_2015#d23-k3-b", "L_84_2015#d23-k3-a", "L_84_2015#d23-k3-c"),
            "**Công ty phải cấp miễn phí phương tiện bảo vệ cá nhân cho người làm công việc có yếu tố nguy hiểm, có hại.** "
            "Công ty phải cấp đúng loại, đúng người, đủ số lượng và bảo đảm chất lượng. Công ty không được phát tiền thay cho "
            "phương tiện bảo vệ, bắt người lao động tự mua hoặc thu tiền của họ để mua.\n\n"
            "Công ty còn phải hướng dẫn và giám sát cách sử dụng. Người lao động có nghĩa vụ sử dụng phương tiện đã được cấp khi "
            "làm việc (khoản 1 và các điểm a, b, c khoản 3 Điều 23 Luật An toàn, vệ sinh lao động).", complete=True),
    Reading("in_kind_allowance_payment", (r"boi duong.{0,12}hien vat", r"thanh tien|sang tien|bang tien|tra tien|tra vao luong|cong vao luong"),
            r"muc phat|xu phat|muc boi duong|gia tri|bao nhieu|dieu kien",
            ("L_84_2015#d12-k7", "L_84_2015#d24-k2-c", "TT_24_2022#d5-k1", "TT_24_2022#d5-k2"),
            "Doanh nghiệp phải cấp hiện vật cho người lao động. Khoản 7 Điều 12 Luật An toàn, vệ sinh lao động cấm trả tiền thay cho hiện vật. Khoản 2 Điều 5 Thông tư 24/2022/TT-BLĐTBXH cũng cấm gộp khoản này vào tiền lương.\n\n"
            "Thông thường, người lao động được bồi dưỡng ngay trong ca, ngày làm việc. Nếu công việc lưu động, phân tán hoặc có cách tổ chức đặc thù khiến doanh nghiệp không thể bố trí tập trung tại chỗ, doanh nghiệp vẫn phải cấp hiện vật cho người lao động sử dụng.", complete=True),
    Reading("in_kind_allowance_eligibility", (r"boi duong.{0,12}hien vat", r"dieu kien|ai duoc|truong hop nao|doi tuong nao"),
            r"muc phat|xu phat|bao nhieu tien|gia tri|muc [1234]",
            ("L_84_2015#d24-k1", "TT_24_2022#d3-k1", "TT_24_2022#d3-k2-a", "TT_24_2022#d3-k2-b"),
            "Theo Điều 3 Thông tư 24/2022/TT-BLĐTBXH, người lao động được hưởng bồi dưỡng bằng hiện vật khi **đáp ứng đồng thời hai điều kiện**.\n\n"
            "1. Họ làm nghề, công việc nằm trong danh mục nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, độc hại, nguy hiểm.\n\n"
            "2. Tổ chức đủ điều kiện quan trắc xác định nơi làm việc có ít nhất một yếu tố nguy hiểm, có hại không đạt tiêu chuẩn, quy chuẩn vệ sinh cho phép theo quy định của Bộ Y tế, hoặc người lao động tiếp xúc với nguồn gây bệnh truyền nhiễm được chấm từ 4 điểm trở lên theo chỉ tiêu mà Thông tư quy định.", complete=True),
    Reading("work_after_occupational_injury", (r"tai nan lao dong|benh nghe nghiep", r"bo tri|sap xep", r"cong viec phu hop|phu hop.{0,15}suc khoe"),
            r"muc phat|xet huong|cham dut|tu choi|mat viec",
            ("L_84_2015#d38-k8",), "Nếu người lao động tiếp tục làm việc sau khi điều trị, phục hồi chức năng do tai nạn lao động hoặc bệnh nghề nghiệp, doanh nghiệp phải bố trí công việc phù hợp với sức khỏe của họ theo kết luận của Hội đồng giám định y khoa (khoản 8 Điều 38 Luật An toàn, vệ sinh lao động).", complete=True),
    Reading("employer_injury_claim", (r"tai nan lao dong|benh nghe nghiep", r"lap ho so", r"nguoi su dung lao dong|doanh nghiep|cong ty"),
            r"bao nhieu ngay|thoi han|giay to|gom nhung gi|tai nan giao thong|chi phi|muc phat",
            ("L_84_2015#d38-k9",), "Doanh nghiệp có trách nhiệm lập hồ sơ để người lao động bị tai nạn lao động hoặc mắc bệnh nghề nghiệp được xét hưởng chế độ từ Quỹ bảo hiểm tai nạn lao động, bệnh nghề nghiệp theo khoản 9 Điều 38 Luật An toàn, vệ sinh lao động.", complete=True),
    Reading("protective_exams_cost", (r"kham phat hien benh nghe nghiep", r"chi phi|ai chi tra|ben nao tra"),
            r"giam dinh|tai kham|luong huu|bao hiem y te",
            ("L_84_2015#d21-k6",), "Người sử dụng lao động chịu chi phí khám phát hiện bệnh nghề nghiệp cho người lao động.", complete=True),
    Reading("authority_for_hazardous_occupations", (r"danh muc nghe|danh muc cong viec", r"nang nhoc|doc hai",
            r"co quan|ban hanh|doanh nghiep tu"), r"mien|bao nhieu ngay|nghi huu|xu phat|ma nghe",
            ("L_84_2015#d22-k2", "ND_276_2026#d2-k14-d"),
            "Danh mục do cơ quan nhà nước ban hành. Doanh nghiệp phải đối chiếu công việc thực tế với danh mục để áp dụng chế độ cho người lao động. Theo điểm d khoản 14 Điều 2 Nghị định 276/2026/NĐ-CP, Bộ Nội vụ hiện chủ trì ban hành danh mục. Khoản 2 Điều 22 Luật An toàn, vệ sinh lao động yêu cầu lấy ý kiến Bộ Y tế.", complete=True),
    Reading("protection_for_hazardous_occupations", (r"nang nhoc.{0,18}doc hai", r"che do bao ho|bao ho lao dong"),
            r"nghi huu|nghi phep|nghi hang nam|gia tri|muc phat|doi tien|boi thuong",
            ("L_84_2015#d22-k3", "L_84_2015#d21-k1", "L_84_2015#d23-k1", "TT_24_2022#d3-k1",
             "TT_24_2022#d3-k2-a", "TT_24_2022#d3-k2-b"),
            "Nếu công việc thuộc danh mục nghề, công việc nặng nhọc, độc hại, nguy hiểm hoặc đặc biệt nặng nhọc, "
            "độc hại, nguy hiểm, doanh nghiệp phải thực hiện chế độ bảo hộ và chăm sóc sức khỏe theo khoản 3 Điều 22 "
            "Luật An toàn, vệ sinh lao động.\n\n"
            "1. **Khám sức khỏe.** Doanh nghiệp phải tổ chức khám sức khỏe cho người lao động ít nhất 6 tháng một lần (khoản 1 Điều 21).\n\n"
            "2. **Phương tiện bảo vệ cá nhân.** Nếu công việc có yếu tố nguy hiểm, có hại, doanh nghiệp phải cấp đầy đủ phương tiện phù hợp (khoản 1 Điều 23).\n\n"
            "3. **Bồi dưỡng bằng hiện vật.** Ngoài điều kiện về danh mục nghề, nơi làm việc phải có ít nhất một yếu tố nguy hiểm, "
            "có hại không đạt tiêu chuẩn, quy chuẩn vệ sinh cho phép, hoặc người lao động tiếp xúc với nguồn gây bệnh truyền nhiễm "
            "được chấm từ 4 điểm trở lên theo Điều 3 Thông tư 24/2022/TT-BLĐTBXH.", complete=True),
    Reading("work_injury_wages", (r"tai nan lao dong", r"tra du (?:tien )?luong|tien luong.{0,30}(?:dieu tri|phuc hoi)",
            r"dieu tri|phuc hoi"), r"ty le suy giam|tien boi thuong|tro cap|muc phat|cham tra",
            ("L_84_2015#d38-k3",), "Công ty phải trả đủ tiền lương trong thời gian người lao động phải nghỉ để điều trị hoặc phục hồi chức năng do tai nạn lao động.", complete=True),
    Reading("collective_agreement_after_reorganization", (r"thoa uoc (?:lao dong )?tap the",
            r"chia tach|chia doanh nghiep|tach doanh nghiep|hop nhat|sap nhap|chuyen nhuong|chuyen doi loai hinh"),
            r"mat viec|thoi viec|sa thai|cham dut hop dong|boi thuong|tien luong|tham quyen toa an",
            (f"{LABOR}#d80-k1", f"{LABOR}#d80-k2"), ""),
    Reading("enterprise_bargaining_process", (r"thuong luong tap the", r"quy trinh|trinh tu|cac buoc",
            r"phien hop|to chuc|tien hanh"), r"nhieu doanh nghiep|nganh|khong thanh|dinh cong|tranh chap|thoa uoc",
            tuple(f"{LABOR}#d70-k{i}" for i in range(1, 6)), ""),
    Reading("bargaining_minutes", (r"bien ban", r"thuong luong tap the"),
            r"doi thoai|huy|gia mao|hoi dong|tu choi ky|khong chiu ky|nhieu doanh nghiep|nganh",
            (f"{LABOR}#d70-k5",), ""),
    Reading("bargaining_information", (r"thuong luong tap the", r"cung cap thong tin"),
            r"doi thoai|xu phat|boi thuong|huy|dinh cong|nhieu doanh nghiep|nganh",
            (f"{LABOR}#d70-k3",), ""),
    Reading("bargaining_costs", (r"chi phi|kinh phi", r"thuong luong tap the|ky ket thoa uoc",
            r"do ai|ai (?:chi|tra)|ben nao|ai (?:phai |co trach nhiem )?(?:thanh toan|chi tra)"),
            r"hoi dong|trong tai|hoa giai|dinh cong|tro cap|ho tro|ngan sach", (f"{LABOR}#d89",), ""),
    Reading("collective_agreement_term", (r"thoa uoc lao dong tap the", r"thoi han|toi thieu va toi da",
            r"bao lau|may nam|bao nhieu nam"), r"su[a]? doi|het han|gui|gia han|ky lai|lay y kien|"
            r"ngay co hieu luc|truoc khi|sau khi|cong bo|nhan duoc|vo hieu",
            (f"{LABOR}#d78-k3",), ""),
    Reading("collective_agreement_entry", (r"thoa uoc lao dong tap the", r"thoi diem|ngay nao|tu khi nao|khi nao",
            r"co hieu luc"), r"het han|vo hieu|sap nhap|gui|cong bo|sua doi|phan quyet",
            (f"{LABOR}#d78-k1",), ""),
    Reading("agreement_vote_logistics", (r"thoa uoc", r"lay y kien|bieu quyet", r"thoi gian|dia diem|cach thuc|hinh thuc",
            r"do ai|ai quyet dinh|to chuc nao"), r"ty le|phan tram|thoi han|bao nhieu ngay|vo hieu",
            (f"{LABOR}#d76-k3",), ""),
    Reading("household_worker_board", (r"giup viec (?:gia dinh|nha)|nguoi giup viec",
            r"(?:chi phi|tien|khoan) (?:an(?: o)?|o)\b|an o (?:tai|trong|cung|voi)"),
            r"boi thuong|hu hong|mat tai san|thoi viec|tro cap|lam them|tang ca|bao hiem|"
            r"xu phat|khieu nai|\d+ (?:trieu|nghin|dong)", ("ND_145_2020#d89-k2",), ""),
    Reading("job_wage_floor", (r"luong (?:theo )?(?:cong viec|chuc danh)",
                               r"(?:thap|it) hon (?:muc )?luong toi thieu"),
            r"thu viec|ngung viec|ban thoi gian|phat|khau tru|luong thuc nhan|"
            r"giam gio|nghi khong luong|tro cap|muc tang|can cu dong|vung [1-4i]|\d+ (?:dong|trieu)",
            (f"{LABOR}#d90-k2",), ""),
    *(Reading(f"wage_period_{clause}", (r"(?:ky (?:han )?|thoi han )tra luong|"
                                        r"bao (?:nhieu|lau).{0,20}(?:mot|may) lan|may lan|khi nao.*tra luong|"
                                        r"(?:chi )?tra (?:tien )?luong (?:duoc thuc hien )?(?:nhu )?the nao",
                                        rf"\bluong (?:theo )?(?:{forms})\b"),
              r"tra (?:cham|tre)|no luong|den bu|lai suat|khau tru|tang ca|lam them|cham dut|nghi viec|bat kha khang|"
              r"tien mat|hien vat|ngoai te|tai khoan|chuyen khoan|muc luong|cong thuc",
              (f"{LABOR}#d97-k{clause}",), "")
      for clause, forms in ((1, "gio|ngay|tuan"), (2, "thang"), (3, "san pham|khoan"))),
    Reading("employer_precontract_disclosure", (r"hdld|hop dong lao dong", r"giao ket|ky (?:ket |hop dong |hdld)|truoc khi ky",
            r"\b(?:nguoi su dung lao dong|nsdld|cong ty|doanh nghiep) (?:(?:co|phai|can|nghia vu|trach nhiem) )*cung cap",
            r"thong tin"), r"khong trung thuc|gian doi|boi thuong|tu choi|che giau|duoc nghi|xu phat",
            (f"{LABOR}#d16-k1",), ""),
    Reading("worker_precontract_disclosure", (r"hdld|hop dong lao dong", r"giao ket|ky (?:ket |hop dong |hdld)|truoc khi ky",
            r"\b(?:nguoi lao dong|nld|ung vien) (?:(?:co|phai|can|nghia vu|trach nhiem) )*cung cap",
            r"thong tin"), r"khong trung thuc|gian doi|boi thuong|tu choi|che giau|duoc nghi|xu phat",
            (f"{LABOR}#d16-k2",), ""),
    Reading("paper_employment_contract_copies", (r"\b(?:hop dong lao dong|hdld)\b",
                                                 r"\b(?:bao nhieu ban|may ban|so ban|moi ben giu)\b"),
            r"dao tao|hoc nghe|tap nghe|giup viec|duoi 15|uy quyen|thu viec|dien tu|thu hoi|that lac|"
            r"bi mat|khong giao|khong giu|khong duoc giu|khong dua|xu ly|gia han|phu luc|tap the",
            (f"{LABOR}#d14-k1",), ""),
    Reading("later_retirement_by_agreement", (r"nghi huu.{0,28}(?:cao hon|muon hon)", r"chuyen mon|ky thuat cao",
                                               r"may tuoi|bao nhieu (?:tuoi|nam)|toi da"),
            r"luong huu|bao hiem|nghi som|suy giam", (f"{LABOR}#d169-k4", "ND_135_2020#d6-k1"),
            "Nếu bạn có trình độ chuyên môn, kỹ thuật cao và thỏa thuận với công ty để tiếp tục làm việc, "
            "tuổi nghỉ hưu có thể cao hơn tối đa 5 tuổi so với tuổi nghỉ hưu thông thường tại thời điểm nghỉ, "
            "trừ khi pháp luật có quy định khác."),
    Reading("foreign_worker_moves_between_provinces", (r"nuoc ngoai", r"da (?:duoc )?cap giay phep lao dong",
                                                        r"nhieu tinh|nhieu (?:thanh pho|dia phuong)", r"thong bao"),
            r"gia han|doi nguoi su dung|khong thuoc dien|cap lai|mien giay phep", ("ND_219_2025#d22-k5",),
            "Theo khoản 5 Điều 22 Nghị định 219/2025/NĐ-CP, khi người lao động nước ngoài đã có giấy phép và làm cho cùng người sử dụng lao động ở nhiều tỉnh, "
            "doanh nghiệp phải thông báo cho cơ quan có thẩm quyền ở nơi người đó sắp làm việc, "
            "ít nhất 3 ngày trước ngày dự kiến bắt đầu."),
    Reading("pay_to_an_authorized_person", (r"(?:nhan|giao|tra) (?:tien )?luong|nhan (?:tien )?thay",
                                           r"nguoi (?:khac|nha|than)|uy quyen|khong the (?:truc tiep )?nhan|"
                                           r"(?:cha|me|vo|chong|con) (?:toi |em )?nhan (?:ho|thay)"),
            r"tranh chap|ngan hang|tai khoan|phi|chet|thoi viec", (f"{LABOR}#d94-k1",), ""),
    Reading("bank_wage_fees", (r"tra luong|chuyen (?:tien )?luong", r"tai khoan|ngan hang", r"phi"),
            r"luong tre|tra cham|khau tru|boi thuong|tien lai", (f"{LABOR}#d96-k2",), ""),
    Reading("payslip_contents", (r"bang ke|phieu luong", r"luong", r"noi dung|ghi|cung cap|thong bao|"
                                r"(?:tra|gui|dua) (?:bang ke|phieu)|bao gom|co phai"),
            r"khong (?:cung cap|gui|thong bao)|khau tru (?:toi da|qua|bao nhieu)|khau tru sai|"
            r"phat|tranh chap|lai suat|tra tre|tinh tong|gia mao", (f"{LABOR}#d95-k3",), ""),
    Reading("wage_currency", (r"luong", r"ngoai te|\busd\b|tien do la|dong tien nao|bang tien gi"),
            r"ty gia|quy doi|khau tru|muc phat|di lam viec o nuoc ngoai|lam viec tai nuoc ngoai|"
            r"tranh chap|tra thieu|cham tra|lai suat", (f"{LABOR}#d95-k2",), ""),
    Reading("wage_in_kind", (r"(?:tra|thanh toan|nhan) (?:tien )?luong", r"hien vat|hang hoa|"
                             r"bang (?:chinh )?san pham|san pham thay (?:cho )?(?:tien|luong)"),
            r"thuong|muc phat|khau tru|thue thu nhap|lam them|tien an|phu cap",
            (f"{LABOR}#d96-k2", f"{LABOR}#d94-k2"), ""),
    Reading("bonus_rules", (r"quy che thuong", r"cong khai|quyet dinh|tham khao"),
            r"phat|no luong|ky luat|cat thuong|bao nhieu tien", (f"{LABOR}#d104-k2",), ""),
    Reading("worker_signs_own_contract", (r"\b(?:hdld|hop dong lao dong)\b", r"nguoi lao dong|\bnld\b",
            r"\bai\b.{0,30}(?:truc tiep )?(?:giao ket|ky)|(?:giao ket|ky).{0,45}la ai\b"),
            r"nguoi su dung|nsdld|dai dien|duoi|chua du|\d+ tuoi|tre em|nhom|uy quyen|nguoi khuyet tat|mat nang luc",
            (f"{LABOR}#d18-k1", f"{LABOR}#d18-k2", f"{LABOR}#d18-k5"), ""),
    Reading("group_contract_signing", (r"uy quyen", r"nhom (?:nguoi )?lao dong|nguoi lao dong trong nhom", r"giao ket|ky (?:ket |chung )?(?:hop dong|hdld)"),
            r"ngoai nuoc|nuoc ngoai|uy quyen lai|don phuong|boi thuong", (f"{LABOR}#d18-k2",), ""),
    Reading("oral_contract_exceptions", (r"hop dong", r"duoi 0?1 thang", r"(?:loi|bang) noi|bang mieng|van ban", r"ngoai le|truong hop nao"),
            r"thu viec|thoi viec|bao hiem|boi thuong|phat tien",
            (f"{LABOR}#d14-k2", f"{LABOR}#d18-k2", f"{LABOR}#d145-k1-a", f"{LABOR}#d162-k1"),
            "Hợp đồng dưới một tháng thường có thể giao kết bằng lời nói. Ba ngoại lệ phải lập bằng văn bản là hợp đồng "
            "do một người được nhóm lao động ủy quyền ký theo khoản 2 Điều 18, hợp đồng với người chưa đủ 15 tuổi và hợp đồng với người giúp việc gia đình."),
    Reading("annual_overtime_ceiling", (r"lam them|tang ca", r"trong.{0,6}nam|hang nam|moi nam", r"300 gio|300 tieng"),
            r"lam dem|tien luong|thanh nien|thien tai|dong y cua co quan|bao nhieu tien|truong hop khan cap|"
            r"xin phep|chap thuan|dang ky|thu tuc|thong bao|nop o dau|gui cho ai|mau so|cham nhat",
            (f"{LABOR}#d107-k2-a", f"{LABOR}#d107-k2-b", f"{LABOR}#d107-k2-c", f"{LABOR}#d107-k3",
             *(f"{LABOR}#d107-k3-{p}" for p in "abcdđ"), f"{LABOR}#d107-k4",
             *(f"ND_145_2020#d61-k{i}" for i in (1, 2, 3))),
            "Doanh nghiệp có thể tổ chức làm thêm **trên 200 đến tối đa 300 giờ mỗi năm** nếu thuộc một "
            "trong các nhóm tại khoản 3 Điều 107 Bộ luật Lao động và Điều 61 Nghị định 145/2020/NĐ-CP.\n\n"
            "1. Sản xuất, gia công xuất khẩu dệt may, da giày, điện, điện tử hoặc chế biến nông, lâm, diêm nghiệp, thủy sản.\n"
            "2. Sản xuất, cung cấp điện, viễn thông, lọc dầu, cấp hoặc thoát nước.\n"
            "3. Công việc cần người có trình độ chuyên môn, kỹ thuật cao mà thị trường chưa cung ứng đủ và kịp thời.\n"
            "4. Công việc cấp bách, không thể trì hoãn do thời vụ, thời điểm của nguyên liệu, sản phẩm hoặc "
            "yếu tố khách quan không dự liệu trước thuộc điểm d khoản 3 Điều 107.\n"
            "5. Công việc công vụ cấp bách do yếu tố khách quan trong cơ quan, đơn vị nhà nước, trừ trường hợp tại Điều 108.\n"
            "6. Cung ứng dịch vụ công, khám bệnh, chữa bệnh, giáo dục hoặc giáo dục nghề nghiệp.\n"
            "7. Công việc trực tiếp sản xuất, kinh doanh ở doanh nghiệp có thời giờ làm việc bình thường **không quá 44 giờ/tuần**.\n\n"
            "Khi áp dụng diện trên 200 giờ, doanh nghiệp vẫn phải có sự đồng ý của người lao động, tuân thủ giới hạn "
            "trong ngày và mức tối đa 40 giờ làm thêm mỗi tháng, đồng thời thông báo bằng văn bản theo khoản 4 Điều 107."),
    Reading("over_200_overtime_notification", (r"lam them|tang ca", r"(?:200|300) (?:gio|tieng)",
                                                r"xin phep|dang ky|thong bao|co quan.{0,20}chap thuan"),
            r"xu phat|bi phat|muc phat|boi thuong|nganh nao|nhung nganh|truong hop nao|"
            r"khong duoc lam them|thien tai|quoc phong|khong dong y",
            (f"{LABOR}#d107-k4", "ND_145_2020#d62-k1-a", "ND_145_2020#d62-k1-b",
             "ND_145_2020#d62-k2", "ND_145_2020#d62-k3", "ND_283_2026#d24-k1-b"),
            "**Doanh nghiệp không phải xin phép trước.** Khi tổ chức làm thêm trên 200 đến 300 giờ trong một năm, "
            "doanh nghiệp phải thông báo bằng văn bản cho cơ quan chuyên môn về lao động cấp tỉnh theo khoản 4 Điều 107 "
            "Bộ luật Lao động và Điều 62 Nghị định 145/2020/NĐ-CP.\n\n"
            "1. **Nơi nhận.** Doanh nghiệp gửi cho Sở Nội vụ tại nơi tổ chức làm thêm. Nếu trụ sở chính ở tỉnh, thành "
            "phố trực thuộc Trung ương khác, doanh nghiệp còn phải gửi cho Sở Nội vụ nơi đặt trụ sở chính.\n"
            "2. **Thời hạn.** Doanh nghiệp phải thông báo chậm nhất 15 ngày kể từ ngày bắt đầu thực hiện làm thêm "
            "vượt 200 giờ trong năm. Văn bản thông báo dùng Mẫu số 02/PLIV."),
    Reading("pension_contribution_threshold", (r"du tuoi nghi huu|du tuoi (?:huong|linh) luong huu", r"20 nam", r"bhxh|bao hiem xa hoi",
                                               r"bat buoc|toi thieu|it nhat"),
            r"suy giam|nghi som|vu trang|cong an|tu nguyen|nguyen vong|bao nhieu tien|phan tram|truoc (?:2025|ngay)",
            (f"{INSURANCE}#d64-k1", f"{INSURANCE}#d64-k1-a"),
            "Với người lao động thuộc diện thông thường, đã nghỉ việc và đủ tuổi nghỉ hưu, từ ngày 01/07/2025 "
            "thời gian đóng BHXH bắt buộc tối thiểu là **15 năm**. Bạn không phải chờ đóng đủ 20 năm chỉ vì đó là mốc trước đây."),
    Reading("unpaid_wage_resignation", (UNPAID_WAGE,
                                       r"nghi ngang|nghi ngay|khong (?:can )?bao truoc"), r"tien lai|lai suat|duoc den bu|boi thuong|tro cap|ky luat",
            (f"{LABOR}#d35-k2-b", f"{LABOR}#d97-k4"),
            "Nếu công ty trả thiếu lương hoặc trả lương trễ hạn, **bạn có quyền nghỉ việc mà không cần báo trước** "
            "theo điểm b khoản 2 Điều 35 Bộ luật Lao động."),
    Reading("temporary_work_suspension", (r"tam dinh chi (?:cong viec|lam viec)", r"bao lau|bao nhieu ngay|toi da|tam ung|tien luong|tra luong"),
            r"nghi viec|cham dut|sa thai|khoa the|tam hoan hop dong", tuple(f"{LABOR}#d128-k{i}" for i in (1, 2, 3, 4)),
            "Công ty chỉ được tạm đình chỉ công việc khi có đủ điều kiện tại Điều 128. Trong thời gian này, bạn được tạm ứng "
            "50% tiền lương trước khi bị đình chỉ. Tiền lương sau đó phụ thuộc vào kết quả xử lý."),
    Reading("return_from_contract_suspension", (r"tam hoan", r"hop dong|hdld", r"tro lai|nhan (?:lai|nguoi lao dong)|co mat"),
            r"don phuong|sa thai|tro cap|xin nghi|luong trong thoi gian|ly do", (f"{LABOR}#d31",), ""),
    Reading("salary_advance", (r"tam ung (?:tien )?luong", r"tinh lai|lai suat|tinh tien lai"),
            r"nghia vu|tam dinh chi|nghi phep|nghi hang nam|cham tra|khau tru", (f"{LABOR}#d101-k1",), ""),
    Reading("employee_unlawful_termination", (r"nguoi lao dong.{0,35}don phuong cham dut", r"trai (?:phap )?luat", r"hau qua|nghia vu|trach nhiem"),
            r"nguoi su dung lao dong.{0,40}don phuong|sa thai|co (?:trai|hop phap)|dung khong",
            tuple(f"{LABOR}#d40-k{i}" for i in (1, 2, 3)), "Nếu bạn đơn phương chấm dứt hợp đồng trái pháp luật, Điều 40 quy định ba hậu quả."),
    Reading("trade_secrets", (r"bi mat kinh doanh|bi mat cong nghe", r"thoa thuan.{0,25}van ban", r"thoi han|noi dung"),
            r"cam canh tranh|doi thu|xu ly ky luat|sa thai|doi boi thuong", (f"{LABOR}#d21-k2",), ""),
    Reading("nursing_break", (r"nuoi con|cho con bu", r"60 phut|mot tieng|1 tieng", r"tru luong|tru.{0,22}tien luong|huong luong"),
            r"lam them|thoi gian lam viec toi da|thoi hieu|truoc 2021", (f"{LABOR}#d137-k4",),
            "Nếu bạn đang nuôi con dưới 12 tháng tuổi, công ty phải trả đủ tiền lương cho thời gian nghỉ 60 phút mỗi ngày trong giờ làm việc."),
    Reading("sickness_exclusions", (r"che do om dau", r"khong duoc huong|loai tru", r"truong hop nao|nhung truong hop|khoan 2 dieu 42"),
            r"suy giam|so ngay|bao nhieu tien|muc huong", (f"{INSURANCE}#d42-k2",), ""),
)


def _short_oral_contract(q: str, query: str) -> LookupTopic | None:
    if (not re.search(r"bang (?:loi noi|mieng)|thoa thuan mieng|hop dong mieng", q)
            or not re.search(r"\b(?:hdld|hop dong lao dong|cong viec|thue|tuyen)\b", q)
            or re.search(r"bao hiem|boi thuong|tra luong|thu viec|vo hieu|doi quyen loi|cham dut|tranh chap", q)):
        return None
    days = re.search(r"(?:keo dai|thoi han|trong|thue|lam viec|cong viec|hdld|hop dong(?: lao dong)?)\s+(\d+) ngay\b(?! lam viec)", q)
    short_month = re.search(r"\bduoi (?:0?1|mot) thang\b", q)
    # At 28–30 days the start date can determine whether a full calendar month elapsed.
    if not short_month and (not days or not 0 < int(days[1]) < 28):
        return None
    period = f"{int(days[1])} ngày" if days else "dưới một tháng"
    clause = f"{LABOR}#d14-k2"
    child = f"{LABOR}#d145-k1-a"
    domestic = f"{LABOR}#d162-k1"
    group = f"{LABOR}#d18-k2"
    if re.search(r"chua du 15 tuoi|duoi 15 tuoi|(?:tre|nguoi lao dong|nguoi lam) (?:[1-9]|1[0-4]) tuoi", q):
        guide = (f"Phải lập hợp đồng bằng văn bản, dù công việc chỉ kéo dài {period}. Người sử dụng lao động "
                 "phải giao kết với cả người chưa đủ 15 tuổi và người đại diện theo pháp luật của người đó "
                 "(điểm a khoản 1 Điều 145 và khoản 2 Điều 14 Bộ luật Lao động).")
        ids = (clause, child)
    elif "giup viec gia dinh" in q:
        guide = (f"Hai bên phải lập hợp đồng bằng văn bản khi thuê người giúp việc gia đình, kể cả khi thời hạn chỉ là "
                 f"{period} (khoản 1 Điều 162 và khoản 2 Điều 14 Bộ luật Lao động).")
        ids = (clause, domestic)
    else:
        if re.search(r"\d+ tuoi|uy quyen|chua thanh nien|nguoi dai dien", q):
            return None
        guide = (f"Về nguyên tắc, hai bên **có thể giao kết bằng lời nói** đối với công việc có thời hạn {period}, "
                 "vì khoản 2 Điều 14 Bộ luật Lao động cho phép hình thức này đối với hợp đồng dưới một tháng.\n\n"
                 "Hai bên vẫn phải lập hợp đồng bằng văn bản nếu thuê người chưa đủ 15 tuổi hoặc người giúp việc gia đình. "
                 "Yêu cầu lập văn bản cũng áp dụng khi nhóm lao động từ đủ 18 tuổi ủy quyền cho một người trong nhóm ký "
                 "hợp đồng làm công việc theo mùa vụ hoặc công việc nhất định có thời hạn dưới 12 tháng.")
        ids = (clause, child, domestic, group)
    return LookupTopic("short_oral_employment_contract", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def _fixed_term_renewal(text: str, query: str) -> LookupTopic | None:
    asks_exceptions = (re.search(r"ngoai le|truong hop nao", text)
                       and re.search(r"nhieu (?:hon|lan)|khong (?:bi gioi han|han che)|vuot gioi han", text))
    contract = r"\b(?:hdld|hop dong(?: lao dong)?|hd) "
    fixed = re.search(contract + r"(?:co )?xac dinh thoi han\b", text)
    term = re.search(contract + r"(?:(?:co )?thoi han )?(\d+) (thang|nam)\b", text)
    stated_fixed = term and 0 < int(term[1]) * (12 if term[2] == "nam" else 1) <= 36
    if (not (fixed or stated_fixed)
            or not asks_exceptions and not (re.search(r"het han|het thoi han", text)
                                             and re.search(r"(?:tiep tuc|van) (?:di )?lam\b", text))
            or re.search(r"boi thuong|bao hiem|tro cap|phat|cham dut trai|sa thai|"
                         r"nuoc ngoai|cao tuoi|nhiem ky|giam doc|mang thai|thai san|thu viec", text)):
        return None
    clause = f"{LABOR}#d20-k2"
    deadline = re.search(r"bao lau|may ngay|bao nhieu ngay|thoi han (?:de |phai )?ky", text)
    conversion = re.search(r"tro thanh|chuyen thanh|thanh loai (?:gi|nao)|(?:hop dong|hdld|hd) (?:bay gio |gio |hien tai )?(?:la|thuoc) loai (?:gi|nao)", text)
    term_limit = re.search(r"toi da.{0,19}(?:may|bao nhieu) (?:thang|nam)|(?:may|bao nhieu) thang la toi da", text)
    sections = []
    sources = []
    if term_limit:
        sections.append("Một hợp đồng lao động xác định thời hạn có thể kéo dài tối đa **36 tháng** kể từ ngày "
                        "hợp đồng có hiệu lực (điểm b khoản 1 Điều 20 Bộ luật Lao động).")
        sources.append(f"{LABOR}#d20-k1-b")
    if deadline or conversion:
        within = ("Hai bên phải ký hợp đồng mới **trong 30 ngày kể từ ngày hợp đồng xác định thời hạn hết hạn** "
                  "nếu người lao động vẫn tiếp tục làm việc. Trong thời gian chờ ký, quyền, nghĩa vụ và lợi ích của "
                  "hai bên vẫn thực hiện theo hợp đồng cũ (điểm a khoản 2 Điều 20).")
        after = ("Nếu đã hết 30 ngày mà hai bên chưa ký hợp đồng mới và người lao động vẫn làm việc, hợp đồng cũ "
                 "**trở thành hợp đồng lao động không xác định thời hạn** theo điểm b khoản 2 Điều 20.")
        elapsed = re.search(r"\b(?:duoc |suot |them |da )?(\d+) ngay (?:ke )?tu (?:hom |ngay |luc |khi )?(?:hop dong )?het han\b|"
                            r"\bhet han (?:duoc |da |cach day )(\d+) ngay\b", text)
        unsigned = re.search(r"\b(?:khong|chua) (?:he )?(?:ky lai|ky (?:hop dong |hdld |hd )?moi)\b", text)
        if elapsed and unsigned and not re.search(r"\b(?:neu|gia su|khoang|gan|it nhat|hon|chua toi|ngay lam viec|da ky|vua ky)\b", text):
            days = int(elapsed[1] or elapsed[2])
            if days > 30:
                sections.append(f"**Hợp đồng của bạn đã trở thành hợp đồng lao động không xác định thời hạn.** "
                                f"Bạn vẫn làm việc {days} ngày kể từ khi hợp đồng hết hạn và hai bên chưa ký hợp đồng mới. "
                                "Khoảng thời gian này đã vượt 30 ngày theo điểm b khoản 2 Điều 20 Bộ luật Lao động.")
                sources.append(clause + "-b")
            else:
                sections.append(f"Đến ngày thứ {days}, hai bên vẫn còn trong thời hạn ký hợp đồng mới. " + within + " " + after)
                sources.extend((clause + "-a", clause + "-b"))
        else:
            sections.append(" ".join((after, within) if conversion and not deadline else (within, after)))
            sources.extend((clause + "-a", clause + "-b"))
    if asks_exceptions or re.search(r"ky (?:them|tiep).*(?:lan nua|lan thu|may lan|bao nhieu lan)|lan thu ba|lan thu 3", text):
        lead = ("Điểm c khoản 2 Điều 20 Bộ luật Lao động quy định bốn trường hợp ngoại lệ."
                if asks_exceptions else
                "Thông thường, hai bên chỉ được ký thêm **một hợp đồng xác định thời hạn** sau hợp đồng đầu tiên. "
                "Nếu người lao động tiếp tục làm việc sau khi hợp đồng xác định thời hạn thứ hai hết hạn, hai bên "
                "phải ký hợp đồng không xác định thời hạn. Điểm c khoản 2 Điều 20 quy định bốn ngoại lệ sau.")
        exceptions = (
            "1. Người được thuê làm giám đốc trong doanh nghiệp có vốn nhà nước thuộc trường hợp ngoại lệ ngay tại điểm c.\n"
            "2. Người lao động cao tuổi và người sử dụng lao động có thể thỏa thuận ký nhiều lần (khoản 1 Điều 149).\n"
            "3. Người lao động nước ngoài làm việc tại Việt Nam và người sử dụng lao động có thể thỏa thuận ký nhiều lần. "
            "Thời hạn hợp đồng không được vượt quá thời hạn của giấy phép lao động (khoản 2 Điều 151).\n"
            "4. Nếu hợp đồng hết hạn khi người lao động đang là thành viên ban lãnh đạo tổ chức đại diện người lao động "
            "tại cơ sở, công ty phải gia hạn hợp đồng đến hết nhiệm kỳ (khoản 4 Điều 177).")
        sources.extend((clause + "-c", f"{LABOR}#d149-k1", f"{LABOR}#d151-k2", f"{LABOR}#d177-k4"))
        if not sections:
            return LookupTopic("fixed_term_renewal_count", "", (), lead + "\n\n" + exceptions,
                               applicability_query=query, exact_chunk_ids=tuple(sources))
        sections.append("Thông thường, hai bên chỉ được ký thêm **01 lần** hợp đồng xác định thời hạn. Sau đó, "
                        "nếu người lao động tiếp tục làm việc, hai bên phải ký hợp đồng không xác định thời hạn. "
                        "Điểm c khoản 2 Điều 20 quy định ngoại lệ cho người được thuê làm giám đốc trong doanh nghiệp "
                        "có vốn nhà nước, người lao động cao tuổi, người lao động nước ngoài và trường hợp gia hạn "
                        "đến hết nhiệm kỳ của thành viên ban lãnh đạo tổ chức đại diện người lao động tại cơ sở.")
    if not sections:
        return None
    guide = sections[0] if len(sections) == 1 else "\n\n".join(f"{i}. {s}" for i, s in enumerate(sections, 1))
    return LookupTopic("fixed_term_renewal_deadline", "", (), guide, applicability_query=query, exact_chunk_ids=tuple(sources))


def _minor_scheduling(q: str, query: str) -> LookupTopic | None:
    school = bool(re.search(r"gio (?:di )?hoc|(?:thoi gian|lich|buoi|tiet|ca) hoc|len lop", q) and
                  re.search(r"lam viec|gio lam|ca lam|xep ca|di lam", q))
    if (not (school or re.search(r"lam them|tang ca|ban dem|lam dem|ca dem|thoi (?:gian|gio) lam viec|may gio|bao nhieu gio|\d+ (?:gio|tieng) (?:mot |moi )?ngay", q))
            or re.search(r"luong|thu tuc|giay to|hop dong|boi thuong|danh muc (?:gom|nhung)|liet ke|nghe (?:cu the|nao)|"
                         r"cong viec (?:cu the|nao)|nghi giua|nghi phep|khong (?:con |phai )?(?:duoi|chua du)", q)):
        return None
    under15, older, minor = _detect_minor_worker_flags(query.lower())
    if not minor:
        return None
    mixed = bool(re.search(r"\b(?:16|17) tuoi\b|(?:tu )?(?:du )?15 (?:tuoi )?(?:den|toi)", q))
    age15plus = older and bool(re.search(r"\b(?:15|16|17) tuoi\b|(?:tu )?(?:du )?15 (?:tuoi )?(?:den|toi)", q))
    if school:
        if (not under15 or mixed or re.search(
                r"lam them|tang ca|ban dem|lam dem|ca dem|gioi han|toi da|bao nhieu gio|may gio|\d+ (?:gio|tieng)", q)):
            return None  # Several questions or age regimes require separate evidence.
        return LookupTopic("minor_school_schedule", "", (),
                           "Công ty phải xếp giờ làm để người chưa đủ 15 tuổi có thể đi học đầy đủ. "
                           "Nếu ca làm trùng với giờ học, công ty phải bố trí lại ca làm để bảo đảm thời gian học tập "
                           "(điểm b khoản 1 Điều 145 Bộ luật Lao động).",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d145-k1-b",))
    hours = bool(re.search(r"bao nhieu gio|may gio|toi da|gioi han|thoi (?:gian|gio) lam viec", q))
    daily = re.search(r"\b(\d{1,2}) (?:gio|tieng) (?:mot |moi )?ngay\b", q)
    days = re.search(r"\b(\d) ngay (?:moi |mot )?tuan\b", q)
    if under15 and daily and days and not mixed and 0 < int(days[1]) <= 7 and 0 < int(daily[1]) <= 24:
        h, n = int(daily[1]), int(days[1])
        weekly = h * n
        verdict = "Lịch này vượt giới hạn." if h > 4 or weekly > 20 else "Xét riêng số giờ, lịch này nằm trong giới hạn."
        return LookupTopic("minor_work_schedule", "", (),
                           f"**{verdict}** Người chưa đủ 15 tuổi được làm tối đa 4 giờ một ngày và 20 giờ một tuần. "
                           f"Lịch bạn nêu là {h} giờ mỗi ngày ({'vượt' if h > 4 else 'không vượt'} mức 4 giờ) "
                           f"và {h} × {n} = {weekly} giờ mỗi tuần ({'vượt' if weekly > 20 else 'không vượt'} mức 20 giờ). "
                           "Căn cứ là khoản 1 Điều 146 Bộ luật Lao động.", exact_chunk_ids=(f"{LABOR}#d146-k1",))
    first = "**Người chưa đủ 15 tuổi không được làm thêm giờ hoặc làm việc ban đêm.**"
    second = ("**Người từ đủ 15 đến dưới 18 tuổi chỉ được làm thêm giờ hoặc làm việc ban đêm đối với "
              "nghề, công việc thuộc danh mục được phép** cho hình thức làm việc tương ứng. Danh mục này nằm "
              "tại Phụ lục V ban hành kèm Thông tư 09/2020/TT-BLĐTBXH, theo Điều 10 của Thông tư. "
              "Thời giờ làm việc bình thường tối đa là 8 giờ mỗi ngày và 40 giờ mỗi tuần.")
    if hours:
        first += " Thời giờ làm việc tối đa là 4 giờ mỗi ngày và 20 giờ mỗi tuần."
    if under15 and not mixed:
        guide, clauses = first + " Đây là quy định tại khoản 1 Điều 146 Bộ luật Lao động.", (1,)
        if re.search(r"dac biet|ngoai le|khan cap", q):
            guide += " Công ty cũng không được bố trí người ở độ tuổi này làm thêm trong trường hợp đặc biệt bạn hỏi."
    elif age15plus:
        guide, clauses = second + " Quy định này nằm tại khoản 2 Điều 146 Bộ luật Lao động.", (2,)
    else:
        guide, clauses = f"Theo Điều 146 Bộ luật Lao động, quy định phụ thuộc vào tuổi của người làm việc.\n\n1. {first}\n\n2. {second}", (1, 2)
    ids = tuple(f"{LABOR}#d146-k{clause}" for clause in clauses)
    if 2 in clauses:
        ids += ("TT_09_2020#d10",)
    return LookupTopic("young_worker_hours", "", (), guide, applicability_query=query, exact_chunk_ids=ids)


def _minor_listed_restriction(q: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Match named entries in the statutory lists, retaining the age scope of each source."""
    _, _, minor = _detect_minor_worker_flags(query.lower())
    if (not minor or not re.search(r"\b(?:lam|giao|tuyen|thue|su dung|bo tri)\b", q)
            or re.search(r"muc phat|xu phat|thu tuc|boi thuong|luong|thoi gio|may gio|lam them|"
                         r"ca dem|hop dong|lam the nao|khong (?:con |phai )?(?:duoi|chua du)", q)):
        return None
    listed = (builder._corpus_cache or {}).get("by_article", {}).get((LABOR, "147"), ())
    matches = []
    for row in listed:
        clause, point = row.get("clause_number"), row.get("point")
        if not point or (clause, point) in {("1", "h"), ("2", "đ")}:
            continue  # These refer to other lists and do not name a task or place.
        entry = re.sub(r"^[a-zđ]\)\s*", "", row["content"].strip()).rstrip(";.")
        # Actions can have a shared object or qualifier after a comma. Only
        # venues are independent entries which can safely be split on commas.
        names = re.split(r"[,;]", entry) if clause == "2" else [entry.split(" của người chưa thành niên")[0]]
        named = [name.strip() for name in names if name.strip() and f" {fold_vietnamese(name)} " in f" {q} "]
        if named:
            matches.append((row, ", ".join(named)))
    if len(matches) != 1:
        return None
    row, entry = matches[0]
    place = row["clause_number"] == "2"
    minimum, maximum = 0, 17
    if re.search(r"\d+ tuoi", q):
        interval = re.search(r"\btu (?:du )?(\d+) (?:tuoi )?(?:den|toi) (?:chua du|duoi) (\d+) tuoi", q)
        ceiling = re.search(r"\b(?:duoi|chua du|chua den) (\d+) tuoi", q)
        ages = re.findall(r"\b(\d+) tuoi", q)
        if interval:
            minimum, maximum = int(interval[1]), int(interval[2]) - 1
        elif len(ages) == 1 and ceiling:
            maximum = int(ceiling[1]) - 1
        elif len(ages) == 1 and not re.search(r"\b(?:tu|tren|hon|den|duoi) (?:du )?\d+|[<>≤≥]", q) and not re.search(r"[<>≤≥]", query):
            minimum = maximum = int(ages[0])
        else:
            return None
        if not 0 <= minimum <= maximum < 18:
            return None
    ids, parts = [], []
    if maximum >= 15:
        what = "làm việc tại" if place else "làm công việc"
        parts.append(f"**Từ đủ 15 đến dưới 18 tuổi.** Công ty không được bố trí người lao động {what} "
                     f"{entry[:1].lower() + entry[1:]} (điểm {row['point']} khoản {row['clause_number']} Điều 147 Bộ luật Lao động).")
        ids.append(row["chunk_id"])
    if minimum < 15 and maximum >= 13:
        ids.append(f"{LABOR}#d143-k3")
        younger = ("**Từ đủ 13 đến dưới 15 tuổi.** Công ty chỉ được giao công việc nhẹ thuộc danh mục "
                   "cho phép (khoản 3 Điều 143 Bộ luật Lao động).")
        if place:
            younger += (" Kể cả khi công việc nhẹ, công ty vẫn bị cấm bố trí ở địa điểm nêu trong câu hỏi "
                        "(điểm b khoản 5 Điều 3 Thông tư 09/2020/TT-BLĐTBXH).")
            ids.extend((row["chunk_id"], "TT_09_2020#d3-k5-b"))
        parts.append(younger)
    if minimum < 13:
        parts.append("**Dưới 13 tuổi.** Công ty chỉ được tuyển trẻ làm công việc nghệ thuật, thể dục, thể thao "
                     "khi công việc bảo đảm sự phát triển thể lực, trí lực, nhân cách của trẻ và có sự đồng ý "
                     "của cơ quan chuyên môn về lao động thuộc UBND cấp tỉnh (khoản 3 Điều 145 Bộ luật Lao động).")
        ids.append(f"{LABOR}#d145-k3")
    if not parts:
        return None
    lead = ""
    if not place and row["point"] == "a":
        lead = ("**Công ty không được giao việc mang, vác hoặc nâng vật vượt quá thể trạng cho người chưa thành niên.** "
                "Mọi người lao động dưới 18 tuổi chỉ được làm việc phù hợp với sức khỏe (khoản 1 Điều 144 Bộ luật Lao động).\n\n")
        ids.append(f"{LABOR}#d144-k1")
    body = "\n\n".join(f"{i}. {part}" for i, part in enumerate(parts, 1)) if len(parts) > 1 else parts[0]
    return LookupTopic("minor_listed_restriction", "", (), lead + body, applicability_query=query,
                       exact_chunk_ids=tuple(dict.fromkeys(ids)))


def _notified_permit_exemption(q: str, query: str, builder: ContextBuilder) -> LookupTopic | None:
    """Resolve a named exemption inside the list actually referenced by the notification rule."""
    if (not re.search(r"giay phep lao dong|gpld|work permit|mien giay phep", q)
            or re.search(r"xu phat|muc phat|gia han|cap lai|het han|doi ho chieu|bao hiem|thi thuc|"
                         r"ho so|thoi han cua giay phep|da ly hon|chua ket hon|khong (?:sinh song|cu tru)", q)):
        return None
    notice_id = "ND_219_2025#d9-k4"
    notice = builder._get_chunk_by_id(notice_id)
    if not notice:
        return None
    notice_text = " ".join(notice["content"].split())
    crossref = re.search(r"các khoản ([\d, và]+) Điều 154", notice_text)
    deadline = re.search(r"trước ít nhất (\d+) ngày làm việc", notice_text)
    if not crossref or not deadline:
        return None
    # Compare the factual description against every clause first. The fact that
    # one clause has a simpler procedure must not bias selection toward it.
    terms = re.sub(r"(?:xin |cap )?giay phep lao dong|theo quy dinh cua phap luat", " ", q).split()
    matches = []
    rows = (builder._corpus_cache or {}).get("by_article", {}).get((LABOR, "154"), ())
    for row in rows:
        if row.get("point") or not row.get("clause_number"):
            continue
        body = re.sub(r"^\d+[a-zđ]?\.\s*", "", row["content"].strip()).rstrip(".")
        words = fold_vietnamese(body).split()
        span = SequenceMatcher(None, terms, words, autojunk=False).find_longest_match()
        if span.size >= 4:
            matches.append((span.size, row, body))
    matches.sort(key=lambda match: -match[0])
    if not matches or len(matches) > 1 and matches[1][0] == matches[0][0]:
        return None
    _, row, body = matches[0]
    clause = str(row["clause_number"])
    if clause not in re.findall(r"\d+", crossref[1]):
        return None
    # Geography, a time limit or the words "giấy phép" are not a ground for exemption.
    grounds = (r"chao ban dich vu", r"xu ly su co|tinh huong ky thuat|cong nghe phuc tap",
               r"luat su", r"ket hon")
    if not any(re.search(ground, q) and re.search(ground, fold_vietnamese(body)) for ground in grounds):
        return None
    condition = re.sub(r"^Người nước ngoài ", "", body)
    guide = (f"**Người nước ngoài không phải xin giấy phép lao động** nếu họ {condition[:1].lower() + condition[1:]} "
             f"(khoản {clause} Điều 154 Bộ luật Lao động).\n\n"
             f"Người sử dụng lao động cũng không phải xin giấy xác nhận miễn giấy phép cho trường hợp này. "
             f"Họ phải thông báo cho cơ quan có thẩm quyền nơi người nước ngoài dự kiến làm việc **ít nhất "
             f"{deadline[1]} ngày làm việc trước ngày bắt đầu làm việc** (khoản 4 Điều 9 Nghị định 219/2025/NĐ-CP).")
    topic = LookupTopic("notified_permit_exemption", "", (), guide, applicability_query=query,
                        exact_chunk_ids=(row["chunk_id"], notice_id))
    context = complete_topic_context(builder, topic, query)
    if context and {b.chunk_id for b in context.evidence_blocks} == set(topic.exact_chunk_ids):
        return topic
    return None


def workplace_provision(query: str, builder: ContextBuilder) -> LookupTopic | None:
    q = fold_vietnamese(query)
    if len(q.split()) > 100 or re.search(r"khieu nai|muc phat|xu phat|bao nhieu tien|the nao la vo hieu", q):
        return None
    safety = workplace_safety_rule(query, builder)
    if safety:
        return safety
    if (maternity_return_timing(query) == "after" and re.search(r"cong viec|viec lam|vi tri|tien luong|muc luong", q)
            and not re.search(r"bhxh|bao hiem|tro cap|duong suc|cho con bu|nghi phep|phut|thu viec|sa thai|"
                              r"cham dut|ky luat|nghi viec|lam them|tang ca|boi thuong|bao lau|bao nhieu ngay", q)):
        return LookupTopic("job_after_maternity_leave", "", (),
            "Khi bạn trở lại làm việc sau khi nghỉ hết thời gian thai sản theo luật, công ty phải bảo đảm "
            "**việc làm cũ** cho bạn. Công ty không được cắt giảm tiền lương, quyền và lợi ích của bạn so với trước khi nghỉ.\n\n"
            "Nếu việc làm cũ không còn, công ty phải **bố trí việc làm khác** cho bạn với mức lương "
            "**không thấp hơn mức lương trước khi nghỉ thai sản** (Điều 140 Bộ luật Lao động).",
            applicability_query=query, exact_chunk_ids=(f"{LABOR}#d140",))
    if (re.search(r"giup viec (?:gia dinh|nha)|nguoi giup viec", q)
            and re.search(r"cham dut|nghi viec|thoi viec", q) and "bao truoc" in q
            and not re.search(r"boi thuong|tro cap|khieu nai|giu giay|nghi phep|tai nan|tien an|ky luat|tranh chap", q)):
        rule = (f"{LABOR}#d162-k2", "ND_145_2020#d89-k1-d")
        if re.search(r"ngoai le|truong hop nao|khi nao|nhung ly do|ly do nao", q):
            guide = ("Mỗi bên có thể chấm dứt hợp đồng giúp việc gia đình bất kỳ lúc nào. Thông thường, bên muốn "
                     "chấm dứt phải báo trước cho bên kia **ít nhất 15 ngày** (khoản 2 Điều 162 Bộ luật Lao động). "
                     "Điểm d khoản 1 Điều 89 Nghị định 145/2020/NĐ-CP quy định các ngoại lệ theo từng bên.\n\n"
                     "1. **Người giúp việc** được nghỉ ngay nếu chủ nhà giao sai việc, địa điểm hoặc điều kiện đã thỏa thuận "
                     "(trừ trường hợp điều chuyển hợp lệ theo Điều 29), hoặc trả thiếu hay chậm lương (trừ trường hợp "
                     "tại khoản 4 Điều 97). Các lý do khác gồm bị ngược đãi, đánh đập, xúc phạm, cưỡng bức lao động hoặc "
                     "quấy rối tình dục tại nơi làm việc. Quyền này cũng áp dụng khi người lao động mang thai phải nghỉ "
                     "theo khoản 1 Điều 138, đủ tuổi nghỉ hưu trừ khi hai bên có thỏa thuận khác, hoặc bị chủ nhà cung cấp "
                     "thông tin không trung thực khi giao kết làm ảnh hưởng đến việc thực hiện hợp đồng.\n\n"
                     "2. **Chủ nhà** được chấm dứt ngay nếu người giúp việc không có mặt sau thời hạn trở lại làm việc theo "
                     "Điều 31, hoặc tự ý bỏ việc từ **5 ngày làm việc liên tục** trở lên mà không có lý do chính đáng.")
            return LookupTopic("domestic_notice_exceptions", "", (), guide, applicability_query=query, exact_chunk_ids=rule)
    if "trong tai" in q and not _has_separate_requests(query):
        arbitration = arbitration_and_court(q, query)
        if arbitration:
            return arbitration
    mediation = individual_mediation_exceptions(q, query, builder)
    if mediation:
        return mediation
    if "khoi kien" in q:
        return None
    suspension = contract_suspension_topic(query)
    if suspension:
        return suspension
    termination = employer_termination_topic(query)
    if termination:
        return termination
    if _has_separate_requests(query):
        # A question about suspension may ask for both its duration and the advance.
        # Only inherit that topic when every later fragment asks about one of those benefits.
        parts = [fold_vietnamese(p) for p in _question_fragments(query)]
        pay_followup = (r"(?:(?:sau do|khi do|con|thi|muc luong(?: moi)?|tien luong|it nhat|toi thieu|bang|duoc|"
                        r"tra|la|cong ty|phai) )*(?:bao nhieu|may) (?:phan tram|ngay lam viec)(?: luong cu)?")
        if (len(parts) > 1 and "luong" in parts[0] and all(re.fullmatch(pay_followup, p) for p in parts[1:])):
            assignment = temporary_assignment_topic(q, query, builder)
            if assignment:
                return assignment
        salary_or_duration = (r"(?:(?:trong thoi gian (?:nay|do)|cong ty|nguoi lao dong|toi|co|phai|duoc|co phai|"
                              r"co duoc|thi|co can) )*(?:tam ung (?:tien )?luong|thoi han (?:tam )?dinh chi|"
                              r"tien luong (?:trong thoi gian (?:nay|do)|khi (?:bi )?dinh chi))"
                              r"(?: (?:cho (?:toi|em|minh|nguoi lao dong)|bao nhieu|may ngay|toi da|la|khong|the nao|bao lau))*")
        if not (parts and "tam dinh chi" in parts[0] and all(re.fullmatch(salary_or_duration, p) for p in parts[1:])):
            return None
    minor_schedule = _minor_scheduling(q, query)
    if minor_schedule:
        return minor_schedule
    restriction = _minor_listed_restriction(q, query, builder)
    if restriction:
        return restriction
    exemption = cross_border_procedure(q, query, builder) or _notified_permit_exemption(q, query, builder)
    if exemption:
        return exemption
    retirement = fold_vietnamese(affirmative_retirement_text(query))
    if (re.search(r"(?:dang (?:huong|nhan) luong huu|lao dong cao tuoi)\b", retirement)
            and re.search(r"\b(?:nhieu lan|may lan|bao nhieu lan|(?:mot|hai|ba|0?[123]) lan|"
                          r"lan (?:thu )?(?:hai|ba|0?[23])|(?:hai|0?2) hop dong)\b", q)
            and re.search(r"(?:hop dong|hdld)(?: lao dong)? (?:co )?xac dinh thoi han", q)
            and not re.search(r"\b(?:bhxh|bao hiem|tien luong|tro cap|chi phi|nguy hiem|nang nhoc|nuoc ngoai|"
                              r"chua ky|chua giao ket|khong ky|khong giao ket|30 ngay)\b", q)):
        return LookupTopic("elderly_fixed_term_renewal", "", (),
            "Hai bên được thỏa thuận ký nhiều lần hợp đồng lao động xác định thời hạn nếu người lao động đã quá "
            "tuổi nghỉ hưu theo khoản 2 Điều 169. Đây là điều kiện để được coi là người lao động cao tuổi theo "
            "khoản 1 Điều 148 và áp dụng khoản 1 Điều 149 Bộ luật Lao động. Nếu người đó đang hưởng lương hưu do "
            "nghỉ hưu sớm, cần đối chiếu tuổi thực tế trước khi áp dụng ngoại lệ tại điểm c khoản 2 Điều 20.",
            applicability_query=query, exact_chunk_ids=(f"{LABOR}#d149-k1", f"{LABOR}#d148-k1", f"{LABOR}#d169-k2", f"{LABOR}#d20-k2-c"))
    if (pensioner_contribution_question(query)
            and not re.search(r"ho so|thu tuc|xu phat|tranh chap|truy thu|ngung dong|boi thuong|"
                              r"nghi phep|that nghiep (?:bao lau|bao nhieu)|tro cap|tinh tien|\d+ trieu|tu nguyen", q)):
        ids = (f"{INSURANCE}#d2-k7-a", f"{LABOR}#d168-k3")
        topic = LookupTopic("pensioner_compulsory_contributions", "", (),
            "**Người đang hưởng lương hưu không phải đóng BHXH bắt buộc khi đi làm lại.** Doanh nghiệp "
            "không phải đóng BHXH bắt buộc cho người đó theo hợp đồng mới, căn cứ điểm a khoản 7 Điều 2 Luật BHXH 2024.\n\n"
            "Khoản tiền trả thêm cùng kỳ lương có điều kiện riêng. Nếu người lao động không thuộc đối tượng tham gia "
            "cả BHXH bắt buộc, bảo hiểm y tế và bảo hiểm thất nghiệp, doanh nghiệp phải trả thêm khoản tương đương "
            "phần doanh nghiệp đóng cho cả ba loại bảo hiểm (khoản 3 Điều 168 Bộ luật Lao động).",
            applicability_query=query, exact_chunk_ids=ids)
        if re.search(r"tuong duong|tra them", q):
            ids += (f"{LABOR}#d149-k2",)
            topic = replace(topic, guide=topic.guide + "\n\nNếu bạn là người lao động cao tuổi đang hưởng lương hưu "
                            "và ký hợp đồng mới, bạn còn được nhận tiền lương và các quyền lợi khác theo pháp luật "
                            "và hợp đồng (khoản 2 Điều 149 Bộ luật Lao động).", exact_chunk_ids=ids)
        context = complete_topic_context(builder, topic, query)
        if context and {b.chunk_id for b in context.evidence_blocks} == set(ids):
            return topic
    if (re.search(r"nang nhoc|doc hai|yeu to (?:nguy hiem|co hai)", q)
            and re.search(r"thoi (?:gio|gian) (?:lam viec|tiep xuc)|gioi han (?:gio|thoi gian) tiep xuc", q)
            and not re.search(r"nghi phep|nghi som|nghi huu|thai san|mang thai|lam them|luong|tro cap|"
                              r"nghi giua|boi thuong|chua thanh nien|khuyet tat|\d+\s*(?:db|mg|do c)", q)):
        return LookupTopic("hazard_exposure_time", "", (),
                           "**Công ty phải giới hạn thời gian bạn làm việc tiếp xúc với yếu tố nguy hiểm hoặc "
                           "có hại.** Theo khoản 3 Điều 105 Bộ luật Lao động, giới hạn này phải tuân theo quy "
                           "chuẩn kỹ thuật quốc gia và quy định pháp luật áp dụng cho yếu tố tiếp xúc cụ thể. "
                           "Điều 105 không ấn định cùng một số giờ cho mọi nghề nặng nhọc, độc hại, nguy hiểm.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d105-k3",))
    if (re.search(r"tuan lam viec 40 gio|40 gio (?:moi |mot |trong (?:mot )?)?tuan", q)
            and re.search(r"khuyen khich|bat buoc|phai ap dung", q)
            and not re.search(r"lam them|tang ca|chua thanh nien|\d+ tuoi|luong|mi[eê]n|thoa uoc|hop dong", q)):
        return LookupTopic("forty_hour_week", "", (), "Nhà nước **khuyến khích** doanh nghiệp áp dụng tuần "
                           "làm việc 40 giờ theo khoản 2 Điều 105 Bộ luật Lao động. Đây là khuyến khích của "
                           "Nhà nước, doanh nghiệp không bắt buộc phải áp dụng tuần 40 giờ chỉ vì quy định này.",
                           applicability_query=query, exact_chunk_ids=(f"{LABOR}#d105-k2",))
    if ("khuyet tat" in q and re.search(r"lam them|tang ca|ca dem|lam dem|ban dem", q)
            and not re.search(r"tien luong|muc luong|bao nhieu gio|may gio|gioi han|bao nhieu ngay|"
                              r"khan cap|nguy hiem|doc hai|nang nhoc|mang thai|nuoi con|chua thanh nien|"
                              r"ky luat|sa thai|cham dut|tai nan|boi thuong|khong (?:phai |bi )?khuyet tat", q)):
        guide = ("**Công ty chỉ được bố trí người thuộc các nhóm sau làm thêm giờ hoặc làm việc ban đêm khi "
                 "chính người lao động đồng ý.** Khoản 1 Điều 160 Bộ luật Lao động áp dụng với người khuyết tật "
                 "nhẹ suy giảm khả năng lao động từ 51% trở lên, người khuyết tật nặng và người khuyết tật "
                 "đặc biệt nặng. Nếu bạn thuộc một trong các nhóm này, bạn có quyền từ chối.")
        return LookupTopic("disability_scheduling_consent", "", (), guide, applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d160-k1",))
    collective = (dispute_classification(q, query) or mediation_deadline(q, query, builder)
                  or collective_interest_after_mediation(q, query)
                  or arbitration_appointment(q, query) or arbitration_referral(q, query)
                  or arbitration_decision_deadline(q, query, builder) or strike_notice(q, query, builder) or strike_pay(q, query)
                  or strike_restrictions(q, query)
                  or strike_hearing_deadlines(q, query, builder) or bargaining_timetable(q, query, builder))
    if collective:
        return collective
    oral = _short_oral_contract(q, query)
    if oral:
        return oral
    renewal = _fixed_term_renewal(q, query)
    if renewal:
        return renewal
    contract = (workplace_rule_and_collective_agreement(q, query) or contract_invalidity_topic(q, query)
                or return_employment_records(q, query) or contract_ending_ground(q, query)
                or workplace_change_topic(q, query) or electronic_change_topic(q, query)
                or contract_amendment_topic(q, query) or part_time_topic(q, query)
                or contract_effect_topic(q, query) or contract_content_topic(q, query, builder))
    if contract:
        return contract
    assignment = temporary_assignment_topic(q, query, builder)
    if assignment:
        return assignment
    probation = probation_result(query) or probation_agreement(query, builder)
    if probation:
        return probation
    if (re.search(r"bi mat (?:kinh doanh|cong nghe)", q)
            and re.search(r"thoa thuan|ky (?:rieng|cam ket)", q) and re.search(r"bao ve|bao mat", q)
            and not re.search(r"sa thai|ky luat|roi cong ty|da tiet lo|da vi pham|phat|khoi kien|canh tranh", q)):
        return LookupTopic("employment_confidentiality_agreement", "", (),
            "Được, nếu công việc của người lao động **liên quan trực tiếp đến bí mật kinh doanh hoặc bí mật công nghệ**. "
            "Hai bên có thể ghi thỏa thuận bảo vệ bí mật trong hợp đồng lao động hoặc lập **văn bản riêng**.\n\n"
            "Hai bên có thể thỏa thuận nội dung cần bảo vệ, thời hạn bảo vệ, quyền lợi của người lao động và "
            "việc bồi thường khi vi phạm (khoản 2 Điều 21 Bộ luật Lao động và khoản 1 Điều 4 Thông tư 10/2020/TT-BLĐTBXH).",
            applicability_query=query, exact_chunk_ids=(f"{LABOR}#d21-k2", "TT_10_2020#d4-k1"))
    if (re.search(r"\b(?:hdld|hop dong lao dong)\b", q) and re.search(r"\b(?:ky|giao ket)\b", q)
            and re.search(r"\b(?:ai|tu minh|dai dien|dong y|ky mot minh)\b", q)
            and not re.search(r"vo hieu|uy quyen lai|tranh chap|lam dem|lam them|thoi gio|"
                              r"thu viec|cham dut|bao hiem|tien luong|kham suc khoe|phat", q)):
        under15, minor, _ = _detect_minor_worker_flags(query.lower())
        if under15:
            return LookupTopic("child_contract_signatories", "", (),
                "Người sử dụng lao động phải ký hợp đồng bằng văn bản với **cả người chưa đủ 15 tuổi và người đại diện "
                "theo pháp luật của người đó**. Hai người cùng tham gia giao kết theo điểm c khoản 4 Điều 18 và "
                "điểm a khoản 1 Điều 145 Bộ luật Lao động.", applicability_query=query,
                exact_chunk_ids=(f"{LABOR}#d18-k4-c", f"{LABOR}#d145-k1-a"))
        # “Dưới 18 tuổi” alone includes both signing regimes.
        if minor and re.search(r"\b(?:15|16|17) tuoi\b|\b(?:tu du |tu )?15 den", q):
            return LookupTopic("minor_contract_signatory", "", (),
                "Người lao động từ đủ 15 tuổi đến chưa đủ 18 tuổi **tự ký hợp đồng lao động**, nhưng phải có "
                "**sự đồng ý bằng văn bản của người đại diện theo pháp luật**. Nếu thiếu văn bản đồng ý thì việc "
                "giao kết chưa đáp ứng điều kiện tại điểm b khoản 4 Điều 18 Bộ luật Lao động.",
                applicability_query=query, exact_chunk_ids=(f"{LABOR}#d18-k4-b",))
    if (re.search(r"\b(?:nguoi su dung lao dong|nsdld|phia cong ty|ben doanh nghiep)\b", q)
            and re.search(r"\b(?:ai|chu the nao|nhung nguoi nao)\b", q) and re.search(r"giao ket|ky (?:ket )?(?:hdld|hop dong)", q)
            and re.search(r"\b(?:hdld|hop dong lao dong)\b", q)
            and not re.search(r"trai tham quyen|vo hieu|uy quyen lai|nhom|duoi \d+|boi thuong|tranh chap", q)):
        parent = f"{LABOR}#d18-k3"
        topic = LookupTopic("employer_signatories", "", ((LABOR, 18, (3,)),), "",
                            applicability_query=query, required_clause_points=((parent, "abcd"),))
        source = complete_topic_context(builder, topic, query)
        if source and len(source.evidence_blocks) == 1:
            points = re.findall(r"^[a-d]\)\s*(.+)", source.evidence_blocks[0].content, re.M)
            if len(points) == 4:
                subjects = "\n".join(f"{n}. {p.rstrip(';.')}." for n, p in enumerate(points, 1))
                lead = ("Theo khoản 3 Điều 18 Bộ luật Lao động, người ký hợp đồng bên phía người sử dụng lao động "
                        "thuộc một trong bốn trường hợp sau.")
                return replace(topic, guide=f"{lead}\n\n{subjects}")
    if (re.search(r"\b(?:hdld|hop dong lao dong)\b", q) and re.search(r"tu do (?:giao ket|thoa thuan)|moi dieu khoan", q)
            and re.search(r"moi dieu khoan|gioi han|chi (?:vi|can)|trai (?:phap )?luat", q)
            and not re.search(r"vo hieu|thu tuc|xu ly|boi thuong|tien luong|bao hiem|thoi gian lam viec", q)):
        return LookupTopic("limits_of_contract_freedom", "", ((LABOR, 15, (2,)),),
                           "Sự đồng ý của cả hai bên **chưa đủ để hợp pháp hóa mọi điều khoản**. Theo khoản 2 Điều 15 "
                           "Bộ luật Lao động, hai bên được tự do giao kết hợp đồng, nhưng nội dung thỏa thuận phải "
                           "phù hợp với pháp luật, thỏa ước lao động tập thể và đạo đức xã hội.", applicability_query=query)
    if (re.search(r"\b(?:hdld|hop dong lao dong)\b", q) and re.search(r"thong diep du lieu|dien tu|ky so", q)
            and re.search(r"gia tri|tuong duong|ngang (?:voi|nhau)", q) and re.search(r"van ban|ban giay", q)
            and not re.search(r"email|tin nhan|zalo|scan|ban chup|gia mao|tranh chap|chua ky|khong ky|"
                              r"don phuong|vo hieu|truoc nam|ho so|bao nhieu|phu luc", q)):
        return LookupTopic("electronic_contract_equivalence", "", (),
                           "Có. Hợp đồng lao động được giao kết qua phương tiện điện tử dưới dạng thông điệp dữ liệu "
                           "**có giá trị pháp lý như hợp đồng giấy** khi đáp ứng pháp luật về lao động và giao dịch điện tử "
                           "(khoản 1 Điều 14 Bộ luật Lao động và khoản 1 Điều 3 Nghị định 337/2025/NĐ-CP).\n\n"
                           "Khi hai bên ký trên eContract, hệ thống xác thực danh tính, các bên ký số kèm dấu thời gian "
                           "và nhà cung cấp chứng thực thông điệp dữ liệu. Theo Điều 7 Nghị định 337, hợp đồng có hiệu lực "
                           "khi bên sau cùng ký số và hoàn tất các bước xác thực nêu trên, trừ khi hai bên thỏa thuận khác. "
                           "Nhà cung cấp phải gửi hợp đồng lên nền tảng để gắn mã ID trong 24 giờ kể từ khi bên sau cùng ký "
                           "(khoản 4 Điều 6).", applicability_query=query,
                           exact_chunk_ids=(f"{LABOR}#d14-k1", "ND_337_2025#d3-k1", "ND_337_2025#d6-k4", "ND_337_2025#d7"))
    if ("tai nan" in q and re.search(r"duong (?:di |ve )?(?:tu |den |noi )|tren duong (?:den|ve|di lam)", q)
            and "dieu kien" in q and "che do" in q
            and not re.search(r"ho so|thu tuc|luong|boi thuong|trach nhiem.{0,12}cong ty|phuong tien|lai xe|bao hiem xe", q)):
        return LookupTopic("commuting_accident", "", (),
                           "Tai nạn trên đường giữa nơi ở và nơi làm việc thuộc trường hợp quy định tại điểm c khoản 1 "
                           "Điều 45 Luật An toàn, vệ sinh lao động nếu xảy ra **trong khoảng thời gian và trên tuyến đường hợp lý**. "
                           "Quy định áp dụng cho cả chiều đi và chiều về.\n\n"
                           "Để hưởng chế độ từ Quỹ bảo hiểm tai nạn lao động, người lao động còn phải tham gia bảo hiểm "
                           "tai nạn lao động, suy giảm khả năng lao động từ 5% trở lên do tai nạn và không thuộc "
                           "các nguyên nhân bị loại trừ tại khoản 1 Điều 40.",
                           applicability_query=query, exact_chunk_ids=("L_84_2015#d45-k1", "L_84_2015#d45-k1-c",
                               "L_84_2015#d45-k2", "L_84_2015#d45-k3"))
    if ("gio to hung vuong" in q and re.search(r"may ngay|bao nhieu ngay", q) and re.search(r"nghi|huong nguyen luong", q)
            and not re.search(r"lam them|tang ca|thu bay|chu nhat|nghi bu|phan tram|tru luong|trung|nuoc ngoai|ngoai quoc", q)):
        return LookupTopic("hung_kings_holiday", "", (), "Người lao động được nghỉ **1 ngày hưởng nguyên lương** "
                           "vào ngày Giỗ Tổ Hùng Vương, tức ngày 10 tháng 3 âm lịch hằng năm (điểm e khoản 1 Điều 112 Bộ luật Lao động).",
                           exact_chunk_ids=(f"{LABOR}#d112-k1", f"{LABOR}#d112-k1-e"), applicability_query=query)
    if ("tro cap thoi viec" in q and re.search(r"bao hiem that nghiep|bhtn", q)
            and re.search(r"(?:ca \d+ nam deu|toan bo thoi gian.{0,27}(?:dong|tham gia)|dong.{0,14}toan bo thoi gian)", q)
            and not re.search(r"thu viec|chua dong|gian doan|tro cap mat viec|nghi thai san|nghi khong luong", q)):
        duration = re.search(r"lam viec (\d+) nam", q)
        insured = re.search(r"ca (\d+) nam deu", q)
        if not insured or duration and int(duration[1]) == int(insured[1]):
            return LookupTopic("fully_insured_severance_period", "", ((LABOR, 46, (1, 2)),),
                               "Nếu toàn bộ thời gian làm việc thực tế tại công ty đã được tính là thời gian tham gia "
                               "bảo hiểm thất nghiệp, thời gian còn lại để tính trợ cấp thôi việc bằng **0**. "
                               "Công ty không phải trả thêm trợ cấp thôi việc cho quãng thời gian đó.\n\n"
                               "Khoản 2 Điều 46 yêu cầu lấy thời gian làm việc thực tế, trừ thời gian đã tham gia "
                               "bảo hiểm thất nghiệp và thời gian đã được công ty trả trợ cấp thôi việc hoặc mất việc.",
                               applicability_query=query)
    allowance = termination_allowance_rule(q, query)
    if allowance:
        return allowance
    if (re.search(r"chuyen gia nuoc ngoai", q) and re.search(r"mien giay phep|khong thuoc dien cap giay phep", q)
            and not re.search(r"\d|ho so|thu tuc|xin o dau|da co|chuyen noi|noi bo|da tung|vuot|bao lau|bao nhieu", q)):
        return LookupTopic("foreign_expert_exemption", "", (("ND_219_2025", 7, (13,)),),
                           "Riêng chức danh chuyên gia nước ngoài chưa đủ để kết luận bạn được miễn giấy phép lao động. "
                           "Khoản 13 Điều 7 Nghị định 219/2025/NĐ-CP quy định hai trường hợp cho nhóm chuyên gia.\n\n"
                           "1. Bạn vào Việt Nam làm việc với tổng thời gian dưới 90 ngày trong năm, tính từ ngày 1/1 "
                           "đến hết năm.\n\n2. Bạn di chuyển có thời hạn trong nội bộ doanh nghiệp nước ngoài có hiện diện "
                           "thương mại tại Việt Nam thuộc 11 ngành dịch vụ theo cam kết WTO và đã được doanh nghiệp "
                           "nước ngoài tuyển dụng ít nhất 12 tháng liên tục trước đó.",
                           clarification="Bạn dự kiến làm việc tại Việt Nam tổng cộng bao nhiêu ngày trong năm và sang theo hình thức nào?",
                           applicability_query=query)
    if (re.search(r"(?:khoa|chan|thu) the|bi chan.{0,15}(?:vao|cong)", q) and "dinh chi" in q
            and not re.search(r"sa thai|boi thuong|cham dut", q)):
        return LookupTopic("suspension_by_access_card", "", ((LABOR, 128, (1, 2)),),
                           "Việc quản lý khóa thẻ chỉ cho thấy bạn bị chặn vào nơi làm việc. Riêng sự việc này chưa đủ "
                           "để xác định công ty có quyền tạm đình chỉ công việc của bạn.\n\n"
                           "1. Công ty chỉ được tạm đình chỉ khi vụ vi phạm có tình tiết phức tạp và việc bạn tiếp tục "
                           "làm việc gây khó khăn cho xác minh. Nếu bạn là thành viên của tổ chức đại diện người lao động "
                           "tại cơ sở, công ty phải tham khảo ý kiến tổ chức đó trước khi đình chỉ.\n\n"
                           "2. Thời hạn thông thường tối đa 15 ngày, trường hợp đặc biệt tối đa 90 ngày. Trong thời gian "
                           "đình chỉ, bạn được tạm ứng 50% tiền lương trước khi bị đình chỉ. Hết hạn, công ty phải nhận bạn trở lại.",
                           clarification="Công ty thông báo lý do, thời hạn đình chỉ và việc tham khảo ý kiến tổ chức đại diện của bạn (nếu có) thế nào?",
                           applicability_query=query)
    if (re.search(r"phu luc (?:iii|3)\b", q) and "135 2020" in q and re.search(r"dia ban|danh muc vung", q)
            and re.search(r"hieu luc|thay the|bai bo", q)):
        guide = ("Phụ lục III của Nghị định 135/2020/NĐ-CP là danh mục **công việc khai thác than trong hầm lò**. "
                 "Phụ lục này đã bị bãi bỏ từ ngày 01/07/2025 theo điểm c khoản 2 và khoản 1 Điều 44 Nghị định 158/2025/NĐ-CP.\n\n"
                 "Để xác định **địa bàn đặc biệt khó khăn** khi xét nghỉ hưu sớm, cần tra theo thời gian thực tế làm việc. "
                 "Giai đoạn 2021–2025 áp dụng danh mục tại Thông tư 19/2021/TT-BLĐTBXH. Riêng từ tháng 7 đến hết "
                 "tháng 12/2025, địa bàn được xác định theo tình trạng tại tháng 6/2025. Từ 01/01/2026, áp dụng danh mục "
                 "ban hành kèm Thông tư 26/2025/TT-BNV (Điều 1 và Điều 4). "
                 "[Thông tư 26/2025/TT-BNV](https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/12/26-bnv.pdf)")
        return LookupTopic("mining_appendix_and_retirement_areas", "", (), guide, applicability_query=query,
                           exact_chunk_ids=("ND_158_2025#d44-k1", "ND_158_2025#d44-k2-c"))
    matches = [r for r in _READINGS if all(re.search(s, q) for s in r.signals) and not re.search(r.excludes, q)]
    if len(matches) != 1:
        return None
    rule = matches[0]
    topic = LookupTopic(rule.key, "", (), rule.opening, applicability_query=query, exact_chunk_ids=rule.ids)
    context = complete_topic_context(builder, topic, query)
    if not context:
        return None
    # These summaries describe the current versions. An earlier source with a different
    # identity must go through the historical pipeline even when the article number matches.
    if {b.chunk_id for b in context.evidence_blocks} != set(rule.ids):
        return None
    if rule.complete:
        return topic
    if rule.key == "employer_safety_duties":
        return replace(topic, guide=("Theo Luật An toàn, vệ sinh lao động, công ty có ba nghĩa vụ liên quan.\n\n"
            "1. **Huấn luyện.** Công ty phải tổ chức huấn luyện và hướng dẫn người lao động về nội quy, quy trình và "
            "biện pháp an toàn khi làm việc (điểm b khoản 2 Điều 7).\n\n"
            "2. **Bảo hộ.** Công ty phải cấp đầy đủ phương tiện bảo vệ cá nhân cho người làm công việc có yếu tố nguy hiểm, "
            "có hại. Người lao động phải sử dụng phương tiện này khi làm việc (khoản 1 Điều 23).\n\n"
            "3. **Sức khỏe.** Công ty phải chăm sóc sức khỏe và tổ chức khám định kỳ. Thông thường người lao động được "
            "khám ít nhất mỗi năm một lần. Các nhóm thuộc diện khám thường xuyên hơn được khám ít nhất sáu tháng một lần "
            "(khoản 1 Điều 21)."))
    if (rule.key == "over_200_overtime_notification" and re.search(r"thoi han|cham nhat|bao lau|may ngay|bao nhieu ngay", q)
            and not re.search(r"xin phep|noi nhan|gui (?:den dau|cho ai)|mau so", q)):
        return replace(topic, guide="Doanh nghiệp phải gửi thông báo **chậm nhất 15 ngày kể từ ngày bắt đầu làm thêm "
                       "vượt 200 giờ trong năm**, theo khoản 2 Điều 62 Nghị định 145/2020/NĐ-CP. "
                       "Ví dụ, khi tổ chức đợt làm thêm khiến số giờ vượt mốc 200, doanh nghiệp tính thời hạn "
                       "từ ngày thực hiện phần làm thêm vượt mốc, không chờ đến khi làm đủ 300 giờ.",
                       exact_chunk_ids=("ND_145_2020#d62-k2",))
    if rule.key in {"annual_overtime_ceiling", "over_200_overtime_notification"}:
        return topic
    if rule.key == "household_worker_board":
        source = " ".join(context.evidence_blocks[0].content.split())
        cap = re.search(r"tối đa không quá (\d+)% mức lương theo công việc", source)
        if not cap or "không được thấp hơn mức lương tối thiểu vùng" not in source:
            return None
        if re.search(r"\d+(?:[.,]\d+)?\s*(?:%|phần trăm)", query.lower()):
            return None  # A proposed rate needs an individual comparison.
        return replace(topic, guide=(
            "**Hai bên được thỏa thuận chi phí ăn, ở khi người giúp việc ăn, ở tại nhà chủ.** "
            "Chủ nhà không được tự đặt khoản này rồi trừ vào lương.\n\n"
            f"1. Hai bên thỏa thuận số tiền ăn, ở hằng tháng. Khoản này tối đa bằng **{cap[1]}% mức lương theo công việc** "
            "ghi trong hợp đồng.\n\n"
            "2. Mức lương theo công việc, tính cả chi phí ăn, ở nếu có, phải **ít nhất bằng mức lương tối thiểu vùng** "
            "(khoản 2 Điều 89 Nghị định 145/2020/NĐ-CP)."))
    if rule.key == "pay_to_an_authorized_person":
        guide = ("Công ty chỉ có thể trả lương cho người nhận thay khi người lao động **không thể trực tiếp nhận lương** "
                 "và **đã ủy quyền hợp pháp cho người đó** theo khoản 1 Điều 94 Bộ luật Lao động. "
                 "Nếu người nhà chưa được ủy quyền, công ty không thể giao lương cho họ chỉ vì họ là người thân.")
        return replace(topic, guide=guide)
    if rule.key == "wage_currency":
        foreign = "Người lao động nước ngoài làm việc tại Việt Nam có thể thỏa thuận ghi và nhận lương bằng ngoại tệ."
        domestic = "Với người lao động là công dân Việt Nam, cả tiền lương ghi trong hợp đồng lẫn tiền lương thực trả đều phải bằng đồng Việt Nam."
        if re.search(r"cong dan viet nam|nguoi (?:lao dong )?viet nam", q) and re.search(r"ngoai te|usd|do la", q):
            guide = f"Không. {domestic} {foreign}"
        elif re.search(r"(?:nguoi lao dong|nhan vien|chuyen gia) (?:la nguoi )?nuoc ngoai", q):
            guide = f"{foreign} {domestic}"
        else:
            guide = f"{domestic} {foreign}"
        return replace(topic, guide=guide + " Căn cứ khoản 2 Điều 95 Bộ luật Lao động.")
    if rule.key == "wage_in_kind":
        return replace(topic, guide="Công ty phải trả lương bằng tiền mặt hoặc chuyển tiền vào tài khoản ngân hàng "
                       "cá nhân của người lao động. Công ty không được giao hàng hóa hoặc sản phẩm để thay tiền lương "
                       "(khoản 2 Điều 96 Bộ luật Lao động).\n\n"
                       "Sau khi trả lương, công ty cũng không được ép người lao động dùng tiền lương để mua hàng hoặc "
                       "sử dụng dịch vụ của công ty hay của đơn vị do công ty chỉ định (khoản 2 Điều 94).")
    if rule.key == "unpaid_wage_resignation":
        timing = next(b for b in context.evidence_blocks if b.chunk_id == f"{LABOR}#d97-k4")
        limits = re.search(r"không được chậm quá (\d+) ngày;\s*nếu trả lương chậm từ (\d+) ngày trở lên",
                           " ".join(timing.content.split()), re.I)
        if not limits:
            return None
        return replace(topic, guide=rule.opening + "\n\nRiêng với **trường hợp trả chậm**, nếu vì lý do bất khả "
                       "kháng mà công ty đã tìm mọi biện pháp khắc phục nhưng vẫn không thể trả đúng hạn, công ty được "
                       f"chậm tối đa {limits[1]} ngày theo khoản 4 Điều 97. Khi công ty đáp ứng ngoại lệ này, bạn "
                       f"không thể lấy riêng việc trả chậm làm căn cứ nghỉ ngay. Nếu chậm từ {limits[2]} ngày trở lên, "
                       "công ty còn phải đền bù cho bạn theo khoản này.")
    if rule.key == "group_contract_signing":
        duration = re.search(r"(?:thoi han |mua vu |trong )(\d+) thang\b", q)
        eligible = ("tu du 18 tuoi" in q and ("theo mua vu" in q or
                    ("cong viec nhat dinh" in q and duration and 0 < int(duration[1]) < 12)))
        lead = "Có. " if eligible else ""
        return LookupTopic(rule.key, "", (), lead +
            "Theo khoản 2 Điều 18 Bộ luật Lao động, nhóm người lao động từ đủ 18 tuổi có thể ủy quyền cho một "
            "người trong nhóm ký hợp đồng làm công việc theo mùa vụ hoặc công việc nhất định có thời hạn dưới 12 tháng.\n\n"
            "1. Các bên phải lập hợp đồng bằng văn bản. Hợp đồng có hiệu lực như hợp đồng ký với từng người lao động.\n"
            "2. Hợp đồng phải kèm danh sách ghi họ tên, ngày tháng năm sinh, giới tính, nơi cư trú và chữ ký của từng người.",
            applicability_query=query, exact_chunk_ids=rule.ids)
    paragraphs = [rule.opening] if rule.opening else []
    for index, block in enumerate(context.evidence_blocks, 1):
        body = re.sub(r"^Điều \d+[a-zđ]*\.[^\n]*\n", "", block.content.strip())
        body = re.sub(r"^\s*(?:\d+\.|[a-zđ]\))\s+", "", body)
        # The gazette's PDF can wrap in mid-sentence, even between “khoản 2” and “Điều 36”.
        body = re.sub(r"(?<![.!?;:\n])\n(?!\s*(?:\n|\d+[.)]\s|[a-zđ]\)\s|[-•]\s))", " ", body)
        if rule.key in {"employer_precontract_disclosure", "worker_precontract_disclosure"}:
            lead, _, details = " ".join(body.split()).partition(" về ")
            if details:
                groups = re.split(r", (?=thời giờ làm việc|an toàn|tiền lương|bảo hiểm xã hội|quy định về bảo vệ|"
                                  r"trình độ học vấn|xác nhận tình trạng sức khỏe)| và (?=vấn đề khác liên quan)", details)
                introduction = "Có. " if re.search(r"\bco phai\b.*\bkhong$", q) else ""
                paragraphs.append(f"{introduction}Theo khoản {block.clause_number} Điều 16 Bộ luật Lao động, "
                                  f"{lead[:1].lower() + lead[1:]} về các nội dung sau.")
                paragraphs.extend(f"{n}. {g[0].upper() + g[1:].rstrip('.')}." for n, g in enumerate(groups, 1))
                continue
        if len(rule.ids) > 1:
            paragraphs.append(f"{index}. {body[:1].upper()}{body[1:]}")
        else:
            paragraphs.append(body)
    return LookupTopic(rule.key, "", (), "\n\n".join(paragraphs), applicability_query=query, exact_chunk_ids=rule.ids)
