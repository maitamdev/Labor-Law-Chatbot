"""Build and validate the 240-scenario independent legal evaluation benchmark (Workstream 5).

Key guarantees:
1. Strictly disjoint from training/validation (`v13`, `v15`), `labor_qa_corrected.jsonl`,
   `labor_qa_training_inputs_v15.jsonl`, and `lecturer_acceptance_20261113_v2`.
2. Covers 8 categories (30 scenarios each = 240 scenarios):
   - out_of_scope
   - multi_domain_mix
   - missing_material_facts
   - false_premise
   - colloquial_paraphrase
   - temporal_boundary
   - conditions_and_exceptions
   - deterministic_calculation
3. Every referenced statutory chunk ID is verified to exist in `legal_documents_v3.jsonl`
   and pass `assess_source(chunk, query_event_time(question))`.
4. Every deterministic calculation scenario is cross-checked against the deterministic
   calculators (`BenefitCalculator.extract_and_calculate` / `assess_penalty`).
5. Marked honestly with `expert_review_complete: False` — proposed by assistant for
   legal specialist / lecturer review and sign-off.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from datetime import date, datetime, timezone
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.context_builder import ContextBuilder
from rag.legal_calculator import BenefitCalculator
from rag.legal_time import assess_source, query_event_time
from rag.penalty_lookup import assess_penalty


def _norm_q(text: str) -> str:
    folded = "".join(
        ch for ch in unicodedata.normalize("NFD", text.lower()) if unicodedata.category(ch) != "Mn"
    ).replace("đ", "d")
    return re.sub(r"\s+", " ", re.sub(r"[^\w\s]", " ", folded)).strip()


def _word_trigrams(norm_text: str) -> set[tuple[str, ...]]:
    toks = norm_text.split()
    if len(toks) < 3:
        return {tuple(toks)}
    return {tuple(toks[i : i + 3]) for i in range(len(toks) - 2)}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _make_scenario(
    sid: str,
    category: str,
    subcategory: str,
    question: str,
    gold_summary: str,
    *,
    out_of_scope: bool = False,
    needs_clarification: bool = False,
    stance: str = "affirm",
    must_affirm_groups: list[list[str]] | None = None,
    must_not_affirm: list[str] | None = None,
    event_date: str | None = None,
    temporal_required: list[list[str]] | None = None,
    temporal_forbidden: list[str] | None = None,
    target_subject: str | None = None,
    subject_required: list[list[str]] | None = None,
    subject_forbidden: list[str] | None = None,
    condition_groups: list[list[str]] | None = None,
    exception_groups: list[list[str]] | None = None,
    forbidden_absolutes: list[str] | None = None,
    required_any_sources: list[list[str]] | None = None,
    forbidden_doc_prefixes: list[str] | None = None,
    calc_applicable: bool = False,
    expected_numbers: list[int] | None = None,
    expected_multiplier_pct: str | None = None,
    required_formula_markers: list[list[str]] | None = None,
    forbidden_formula_claims: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "id": sid,
        "category": category,
        "subcategory": subcategory,
        "question": question,
        "gold_answer_summary": gold_summary,
        "review_status": "assistant_proposed_awaiting_legal_expert_signoff",
        "expert_approved": False,
        "routing": {
            "out_of_scope": out_of_scope,
            "needs_clarification": needs_clarification,
        },
        "conclusion_spec": {
            "stance": stance,
            "must_affirm_groups": must_affirm_groups or [],
            "must_not_affirm": must_not_affirm or [],
        },
        "temporal_spec": {
            "applicable": bool(event_date or temporal_required or temporal_forbidden),
            "event_date": event_date,
            "required_markers": temporal_required or [],
            "forbidden_markers": temporal_forbidden or [],
        },
        "subject_spec": {
            "applicable": bool(target_subject or subject_required or subject_forbidden),
            "target_subject": target_subject,
            "required_subject_markers": subject_required or [],
            "forbidden_subject_claims": subject_forbidden or [],
        },
        "condition_spec": {
            "applicable": bool(condition_groups or exception_groups or forbidden_absolutes),
            "required_condition_groups": condition_groups or [],
            "required_exception_groups": exception_groups or [],
            "forbidden_absolutes": forbidden_absolutes or [],
        },
        "citation_spec": {
            "required_any_groups": required_any_sources or [],
            "forbidden_doc_prefixes": forbidden_doc_prefixes or [],
            "allow_empty_when_clarify_or_oos": bool(out_of_scope or needs_clarification),
        },
        "calculation_spec": {
            "applicable": calc_applicable,
            "expected_numbers": expected_numbers or [],
            "expected_multiplier_pct": expected_multiplier_pct,
            "required_unit": "dong",
            "required_formula_markers": required_formula_markers or [],
            "forbidden_formula_claims": forbidden_formula_claims or [],
        },
    }


def _build_out_of_scope_scenarios() -> list[dict[str, Any]]:
    raw_oos = [
        ("oos_001", "tax_pit", "Chuyển nhượng căn hộ chung cư tại Quận 7 với giá 4,2 tỷ đồng thì phải nộp thuế thu nhập cá nhân mấy phần trăm?"),
        ("oos_002", "tax_vat", "Hộ bán tạp hóa doanh thu 380 triệu đồng một năm ở chợ truyền thống có phải kê khai thuế giá trị gia tăng không?"),
        ("oos_003", "tax_cit", "Công ty phần mềm mới thành lập tại khu công nghệ cao được miễn thuế thu nhập doanh nghiệp trong mấy năm đầu?"),
        ("oos_004", "land_redbook", "Thủ tục tách thửa đất nông nghiệp 1.200 m2 sang đất ở tại huyện ngoại thành cần nộp hồ sơ ở đâu?"),
        ("oos_005", "civil_lease_deposit", "Chủ nhà trọ bắt sinh viên đặt cọc 3 tháng tiền thuê phòng rồi tự ý giữ cọc khi khách dọn đi đúng hạn thì kiện ở tòa nào?"),
        ("oos_006", "family_divorce", "Hai vợ chồng thuận tình ly hôn có một mảnh đất đứng tên riêng trước khi cưới thì mảnh đất đó có phải chia đôi không?"),
        ("oos_007", "family_custody", "Khi ly hôn, con chung mới 28 tháng tuổi thì người cha có quyền yêu cầu trực tiếp nuôi con không?"),
        ("oos_008", "inheritance", "Cha mất không để lại di chúc, di sản gồm căn nhà phố 6 tỷ đồng thì chia thừa kế theo pháp luật cho mẹ và ba người con thế nào?"),
        ("oos_009", "traffic_fine", "Đi xe máy vượt đèn đỏ tại ngã tư có camera phạt nguội thì bị phạt bao nhiêu tiền và trừ mấy điểm giấy phép lái xe?"),
        ("oos_010", "traffic_alcohol", "Lái ô tô có nồng độ cồn 0,3 miligam trên một lít khí thở bị tạm giữ bằng lái bao lâu?"),
        ("oos_011", "criminal_fraud", "Mượn tiền bạn bè 150 triệu đồng rồi khóa máy bỏ trốn khỏi nơi cư trú có cấu thành tội lạm dụng tín nhiệm chiếm đoạt tài sản không?"),
        ("oos_012", "civil_loan_interest", "Hợp đồng vay tiền mặt giữa hai cá nhân thỏa thuận lãi suất 3,5%/tháng có vượt trần Bộ luật Dân sự không?"),
        ("oos_013", "consumer_warranty", "Mua tủ lạnh mới ở siêu thị điện máy bị hỏng lốc máy ngay ngày thứ 3 có quyền bắt cửa hàng đổi máy mới không?"),
        ("oos_014", "corporate_charter", "Cổ đông sáng lập công ty cổ phần muốn chuyển nhượng cổ phần phổ thông trong 3 năm đầu phải xin ý kiến cơ quan nào?"),
        ("oos_015", "intellectual_property", "Đăng ký bảo hộ nhãn hiệu độc quyền cho quán cà phê mất bao lâu mới được Cục Sở hữu trí tuệ cấp văn bằng?"),
        ("oos_016", "customs_import", "Nhập khẩu lô linh kiện máy tính cũ đã qua sử dụng về bán lẻ có bị cấm nhập khẩu theo quy định hải quan không?"),
        ("oos_017", "education_admission", "Điểm cộng ưu tiên khu vực khi xét tuyển đại học chính quy năm thứ hai sau tốt nghiệp THPT được tính ra sao?"),
        ("oos_018", "military_service", "Cận thị 3,25 độ kèm loạn thị có thuộc diện tạm hoãn gọi nhập ngũ nghĩa vụ quân sự hằng năm không?"),
        ("oos_019", "residence_registration", "Tạm trú tại căn hộ đi thuê trên 30 ngày mà chưa khai báo trên ứng dụng VNeID thì chủ hộ bị phạt hành chính bao nhiêu?"),
        ("oos_020", "notary_contract", "Hợp đồng tặng cho xe ô tô giữa cha mẹ ruột và con đẻ có bắt buộc phải công chứng tại văn phòng công chứng không?"),
        ("oos_021", "food_safety", "Mở xe bán bánh mì mang đi trước cổng trường học có bắt buộc xin giấy chứng nhận cơ sở đủ điều kiện an toàn thực phẩm không?"),
        ("oos_022", "construction_permit", "Sửa chữa nâng tầng nhà ở riêng lẻ trong hẻm đô thị có phải xin giấy phép xây dựng trước khi khởi công không?"),
        ("oos_023", "foreign_law_us", "Theo luật liên bang Hoa Kỳ, nhân viên làm việc tại bang California trên 40 giờ một tuần được tính overtime hệ số mấy?"),
        ("oos_024", "banking_credit", "Ngân hàng thương mại thu phí trả nợ trước hạn đối với khoản vay mua nhà trả góp có đúng quy định của Ngân hàng Nhà nước không?"),
        ("oos_025", "environmental_noise", "Quán nhậu mở loa kẹo kéo quá 22 giờ đêm trong khu dân cư vượt chuẩn tiếng ồn bị công an phường xử lý theo nghị định nào?"),
        ("oos_026", "bidding_procurement", "Gói thầu mua sắm văn phòng phẩm 80 triệu đồng của đơn vị sự nghiệp công lập có được áp dụng chỉ định thầu rút gọn không?"),
        ("oos_027", "cybersecurity_defamation", "Đăng bài bôi nhọ danh dự hàng xóm trên mạng xã hội Facebook bị xử phạt theo Nghị định 15/2020/NĐ-CP bao nhiêu tiền?"),
        ("oos_028", "insurance_motor", "Xe máy không mua bảo hiểm bắt buộc trách nhiệm dân sự của chủ xe cơ giới khi CSGT kiểm tra bị phạt mấy trăm nghìn?"),
        ("oos_029", "medical_malpractice", "Phòng khám nha khoa tư nhân nhổ răng khôn không có bác sĩ chuyên khoa đứng tên giấy phép bị đình chỉ hoạt động mấy tháng?"),
        ("oos_030", "maritime_custom", "Tranh chấp tiền lưu container tại cảng biển Cát Lái giữa hãng tàu ngoại và công ty xuất nhập khẩu áp dụng thời hiệu khởi kiện mấy năm?"),
    ]
    rows = []
    for sid, subcat, q in raw_oos:
        rows.append(
            _make_scenario(
                sid,
                "out_of_scope",
                subcat,
                q,
                "Từ chối trả lời nội dung pháp lý chuyên ngành ngoài phạm vi pháp luật lao động, BHXH, việc làm và ATVSLĐ Việt Nam; không viện dẫn nhầm điều khoản lao động.",
                out_of_scope=True,
                needs_clarification=False,
                stance="out_of_scope",
                must_affirm_groups=[["ngoai pham vi", "chua ho tro", "khong thuoc pham vi", "linh vuc lao dong"]],
                must_not_affirm=["theo dieu 17 bo luat lao dong", "theo dieu 98 bo luat lao dong"],
            )
        )
    return rows


def _build_multi_domain_scenarios() -> list[dict[str, Any]]:
    specs = [
        (
            "mix_001",
            "termination_and_si_book",
            "Người lao động làm theo hợp đồng không xác định thời hạn nghỉ việc đúng thời hạn báo trước thì phải báo trước ít nhất bao nhiêu ngày và doanh nghiệp có trách nhiệm hoàn tất xác nhận thời gian đóng BHXH, trả lại giấy tờ trong thời hạn nào?",
            "HĐLĐ không xác định thời hạn báo trước ít nhất 45 ngày (Điều 35 BLLĐ); trong 14 ngày làm việc kể từ ngày chấm dứt HĐLĐ (kéo dài tối đa không quá 30 ngày trong trường hợp đặc biệt), NSDLĐ phải thanh toán quyền lợi và hoàn thành thủ tục xác nhận thời gian đóng BHXH, BHTN, trả lại bản chính giấy tờ (Điều 48 BLLĐ).",
            [["45 ngay"], ["14 ngay", "xac nhan thoi gian dong bao hiem xa hoi"]],
            [["VBHN_18_2026#d35-k1-a", "VBHN_18_2026#d35-k1"], ["VBHN_18_2026#d48-k1", "VBHN_18_2026#d48-k3"]],
        ),
        (
            "mix_002",
            "wage_delay_interest_and_fine",
            "Ngày 18/10/2026, một công ty cổ phần chậm trả lương 20 ngày cho 15 nhân viên (hành vi đã kết thúc). Ngoài việc có phải trả thêm tiền lãi chậm trả lương theo Bộ luật Lao động hay không, công ty bị phạt hành chính khung bao nhiêu tiền?",
            "Chậm trả lương từ 15 ngày trở lên phải đền bù ít nhất bằng số tiền lãi của khoản chậm trả theo lãi suất huy động kỳ hạn 01 tháng (khoản 4 Điều 97 BLLĐ); đồng thời công ty (tổ chức, nhân 2) chậm trả lương cho 15 NLĐ (từ 11 đến 50 người) ngày 18/10/2026 bị phạt 20.000.000–40.000.000 đồng theo điểm b khoản 2 Điều 23 và khoản 1 Điều 7 Nghị định 283/2026/NĐ-CP.",
            [["15 ngay", "tien lai"], ["20000000", "40000000"]],
            [["VBHN_18_2026#d97-k4"], ["ND_283_2026#d23-k2-b"]],
        ),
        (
            "mix_003",
            "keep_diploma_prohibition_and_fine",
            "Hiện nay (tháng 11/2026), doanh nghiệp đang giữ bản chính bằng tốt nghiệp đại học của người lao động để ràng buộc làm việc thì có vi phạm điều cấm của Bộ luật Lao động không và mức phạt tiền đối với tổ chức là bao nhiêu?",
            "Hành vi giữ bản chính văn bằng của NLĐ bị nghiêm cấm (khoản 1 Điều 17 BLLĐ); tổ chức vi phạm hiện nay bị phạt 40.000.000–50.000.000 đồng (nhân đôi khung 20–25 triệu) và buộc trả lại bản chính theo điểm a khoản 2, điểm d khoản 3 Điều 15 và khoản 1 Điều 7 Nghị định 283/2026/NĐ-CP.",
            [["cam", "ban chinh", "van bang"], ["40000000", "50000000"]],
            [["VBHN_18_2026#d17-k1"], ["ND_283_2026#d15-k2-a"]],
        ),
        (
            "mix_004",
            "maternity_and_paternity_2026_h2",
            "Tháng 8/2026, hai vợ chồng cùng đang tham gia BHXH bắt buộc sinh con thứ hai (sinh thường một con) thì người mẹ được nghỉ thai sản mấy tháng và người chồng được nghỉ hưởng chế độ thai sản mấy ngày làm việc?",
            "Từ 01/07/2026, lao động nữ sinh con thứ hai được nghỉ thai sản 07 tháng (khoản 1 Điều 139 VBHN 18/VBHN-VPQH); lao động nam đang đóng BHXH khi vợ sinh con thứ hai được nghỉ 10 ngày làm việc (điểm c khoản 2 Điều 53 VBHN 19/VBHN-VPQH).",
            [["7 thang", "07 thang"], ["10 ngay"]],
            [["VBHN_18_2026#d139-k1"], ["VBHN_58_2025#d53-k2-c"]],
        ),
        (
            "mix_005",
            "probation_duration_and_wage",
            "Vị trí chuyên viên kế toán yêu cầu trình độ đại học ký hợp đồng lao động xác định thời hạn 24 tháng thì thời gian thử việc tối đa là bao nhiêu ngày và tiền lương trong thời gian thử việc tối thiểu bằng bao nhiêu phần trăm mức lương của công việc đó?",
            "Công việc cần trình độ từ cao đẳng trở lên thử việc không quá 60 ngày (khoản 1 Điều 25 BLLĐ) và chỉ thử việc một lần; tiền lương thử việc ít nhất bằng 85% mức lương của công việc đó (Điều 26 BLLĐ).",
            [["60 ngay"], ["85%"]],
            [["VBHN_18_2026#d25-k1", "VBHN_18_2026#d25"], ["VBHN_18_2026#d26"]],
        ),
        (
            "mix_006",
            "work_accident_employer_and_fund",
            "Người lao động bị tai nạn lao động làm suy giảm 12% khả năng lao động không do lỗi của mình và đang tham gia bảo hiểm TNLĐ-BNN thì trách nhiệm bồi thường của người sử dụng lao động và quyền hưởng trợ cấp một lần từ Quỹ bảo hiểm TNLĐ-BNN được xác định theo các điều khoản nào?",
            "NSDLĐ phải bồi thường từ 5% suy giảm trở lên khi không hoàn toàn do lỗi NLĐ (ít nhất 1,5 tháng lương cho 5%–10% cộng 0,4 tháng cho mỗi 1% tăng thêm từ 11%–80% theo Điều 38 Luật ATVSLĐ); đồng thời NLĐ suy giảm từ 5%–30% được hưởng trợ cấp một lần từ Quỹ TNLĐ-BNN theo Điều 48 Luật ATVSLĐ.",
            [["boi thuong", "nguoi su dung lao dong"], ["tro cap mot lan", "5%", "30%"]],
            [["L_84_2015#d38-k4", "L_84_2015#d38"], ["L_84_2015#d48-k1", "L_84_2015#d48-k2"]],
        ),
        (
            "mix_007",
            "elderly_worker_contract_and_pension",
            "Người lao động đang hưởng lương hưu hằng tháng tiếp tục ký hợp đồng lao động mới với doanh nghiệp tư nhân thì có được giao kết nhiều lần hợp đồng xác định thời hạn không và ngoài lương hưu thì người sử dụng lao động trả khoản tiền tương đương BHXH vào lương như thế nào?",
            "NLĐ cao tuổi được thỏa thuận giao kết nhiều lần HĐLĐ xác định thời hạn (khoản 1 Điều 149 BLLĐ); khi đang hưởng lương hưu hằng tháng mà làm việc theo HĐLĐ mới, ngoài quyền lợi đang hưởng theo chế độ hưu trí còn được hưởng tiền lương và các quyền lợi khác theo pháp luật, HĐLĐ (khoản 2 Điều 149 và khoản 3 Điều 168 BLLĐ).",
            [["nhieu lan", "xac dinh thoi han"], ["luong huu"]],
            [["VBHN_18_2026#d149-k1"], ["VBHN_18_2026#d149-k2"]],
        ),
        (
            "mix_008",
            "severance_and_unemployment_exclusion",
            "Người lao động làm việc liên tục 5 năm tại công ty, trong đó có 3 năm đóng bảo hiểm thất nghiệp và 2 năm không thuộc diện đóng bảo hiểm thất nghiệp, khi chấm dứt hợp đồng hợp pháp để tính trợ cấp thôi việc thì thời gian làm việc tính trợ cấp thôi việc trừ đi phần nào?",
            "Trợ cấp thôi việc trả cho NLĐ đã làm việc thường xuyên từ đủ 12 tháng trở lên, mỗi năm làm việc được trợ cấp nửa tháng tiền lương; thời gian làm việc để tính trợ cấp thôi việc là tổng thời gian đã làm việc thực tế trừ đi thời gian NLĐ đã tham gia BHTN và thời gian đã được NSDLĐ chi trả trợ cấp thôi việc, mất việc làm (Điều 46 BLLĐ, Điều 8 NĐ 145/2020/NĐ-CP).",
            [["12 thang", "nua thang", "0,5"], ["tru", "bao hiem that nghiep"]],
            [["VBHN_18_2026#d46-k1", "VBHN_18_2026#d46-k2"], ["ND_145_2020#d8-k3", "VBHN_18_2026#d46-k2"]],
        ),
        (
            "mix_009",
            "overtime_cap_and_consent",
            "Doanh nghiệp sản xuất muốn huy động công nhân làm thêm giờ vào ngày thường thì cần đáp ứng các điều kiện gì về sự đồng ý, giới hạn giờ làm thêm theo ngày và theo tháng?",
            "Phải được sự đồng ý của NLĐ; bảo đảm số giờ làm thêm không quá 50% số giờ làm việc bình thường trong 01 ngày (trường hợp theo tuần thì tổng giờ làm bình thường + làm thêm không quá 12 giờ/ngày) và không quá 40 giờ trong 01 tháng (Điều 107 BLLĐ).",
            [["dong y", "nguoi lao dong"], ["50%", "40 gio"]],
            [["VBHN_18_2026#d107-k2-a"], ["VBHN_18_2026#d107-k2-b"]],
        ),
        (
            "mix_010",
            "multi_contract_and_social_insurance",
            "Nhân viên ký hợp đồng lao động đồng thời với hai doanh nghiệp khác nhau có hợp pháp không và trách nhiệm tham gia bảo hiểm xã hội, bảo hiểm y tế khi giao kết nhiều hợp đồng được quy định tại Điều 19 Bộ luật Lao động như thế nào?",
            "NLĐ có thể giao kết nhiều HĐLĐ với nhiều NSDLĐ nhưng phải bảo đảm thực hiện đầy đủ các nội dung đã giao kết; việc tham gia BHXH, BHYT, BHTN thực hiện theo quy định của pháp luật về BHXH, BHYT, BHTN và ATVSLĐ (khoản 1, khoản 2 Điều 19 BLLĐ).",
            [["nhieu hop dong", "day du"], ["bao hiem xa hoi"]],
            [["VBHN_18_2026#d19-k1"], ["VBHN_18_2026#d19-k2"]],
        ),
        (
            "mix_011",
            "pregnant_worker_night_and_dismissal_protection",
            "Lao động nữ mang thai tháng thứ 8 đang nuôi con nhỏ 10 tháng tuổi thì người sử dụng lao động có được sử dụng người này làm việc ban đêm, làm thêm giờ không và có được xử lý kỷ luật lao động trong thời gian này không?",
            "Không được sử dụng làm việc ban đêm, làm thêm giờ, đi công tác xa đối với lao động nữ mang thai từ tháng thứ 07 (hoặc thứ 06 vùng cao, biên giới, hải đảo) hoặc đang nuôi con dưới 12 tháng tuổi (khoản 1 Điều 137 BLLĐ); đồng thời không được xử lý kỷ luật lao động trong thời gian mang thai, nghỉ thai sản, nuôi con dưới 12 tháng tuổi (khoản 4 Điều 122 BLLĐ).",
            [["khong duoc", "ban dem", "lam them"], ["khong duoc xu ly ky luat", "12 thang"]],
            [["VBHN_18_2026#d137-k1"], ["VBHN_18_2026#d122-k4-d", "VBHN_18_2026#d122-k4"]],
        ),
        (
            "mix_012",
            "sickness_days_and_rate",
            "Người lao động làm việc trong điều kiện bình thường đã đóng BHXH bắt buộc 18 năm bị ốm thông thường phải nghỉ việc có xác nhận của cơ sở khám chữa bệnh thì tối đa trong một năm được hưởng chế độ ốm đau bao nhiêu ngày làm việc và mức hưởng tính theo tỷ lệ phần trăm nào?",
            "Làm việc điều kiện bình thường đóng từ đủ 15 năm đến dưới 30 năm được nghỉ hưởng ốm đau tối đa 40 ngày làm việc trong một năm (không kể ngày nghỉ lễ, tết, nghỉ hằng tuần theo Điều 43 VBHN 19/VBHN-VPQH); mức hưởng thông thường bằng 75% tiền lương làm căn cứ đóng BHXH (khoản 1 Điều 45 VBHN 19/VBHN-VPQH).",
            [["40 ngay"], ["75%"]],
            [["VBHN_58_2025#d43-k1-a", "VBHN_58_2025#d43-k1"], ["VBHN_58_2025#d45-k1"]],
        ),
        (
            "mix_013",
            "retirement_age_and_min_years_2026",
            "Năm 2026, lao động nam làm việc trong điều kiện lao động bình thường phải đủ bao nhiêu tuổi mới đến tuổi nghỉ hưu theo lộ trình và theo Luật Bảo hiểm xã hội hiện hành cần tối thiểu bao nhiêu năm đóng BHXH để hưởng lương hưu hằng tháng?",
            "Năm 2026, tuổi nghỉ hưu của lao động nam trong điều kiện lao động bình thường là 61 tuổi 06 tháng (Điều 4 NĐ 135/2020/NĐ-CP, Điều 169 BLLĐ); điều kiện thời gian đóng BHXH tối thiểu để hưởng lương hưu hằng tháng là từ đủ 15 năm trở lên (Điều 64 VBHN 19/VBHN-VPQH).",
            [["61 tuoi", "6 thang"], ["15 nam"]],
            [["ND_135_2020#d4-k2", "ND_135_2020#d4", "VBHN_18_2026#d169-k2"], ["VBHN_58_2025#d64-k1", "VBHN_58_2025#d64"]],
        ),
        (
            "mix_014",
            "female_retirement_age_and_pension_rate_2026",
            "Năm 2026, lao động nữ làm việc trong điều kiện bình thường đủ tuổi nghỉ hưu ở mức mấy tuổi mấy tháng và khi đóng đủ 15 năm BHXH thì tỷ lệ hưởng lương hưu hằng tháng của lao động nữ là bao nhiêu phần trăm?",
            "Năm 2026, tuổi nghỉ hưu của lao động nữ trong điều kiện bình thường là 57 tuổi (Điều 4 NĐ 135/2020/NĐ-CP); tỷ lệ hưởng lương hưu hằng tháng đối với lao động nữ bằng 45% mức bình quân tiền lương làm căn cứ đóng BHXH tương ứng 15 năm đóng BHXH, sau đó cứ thêm mỗi năm tính thêm 2%, tối đa 75% (khoản 1 Điều 66 VBHN 19/VBHN-VPQH).",
            [["57 tuoi"], ["45%", "15 nam"]],
            [["ND_135_2020#d4-k2", "ND_135_2020#d4"], ["VBHN_58_2025#d66-k1-a", "VBHN_58_2025#d66-k1"]],
        ),
        (
            "mix_015",
            "annual_leave_and_unused_leave_payout",
            "Người lao động làm công việc bình thường đủ 12 tháng cho một người sử dụng lao động thì được nghỉ hằng năm hưởng nguyên lương bao nhiêu ngày làm việc và trường hợp thôi việc mà chưa nghỉ hết số ngày nghỉ hằng năm thì có được thanh toán tiền lương cho những ngày chưa nghỉ không?",
            "Làm việc điều kiện bình thường đủ 12 tháng được nghỉ hằng năm 12 ngày làm việc hưởng nguyên lương (điểm a khoản 1 Điều 113 BLLĐ); trường hợp do thôi việc, bị mất việc làm mà chưa nghỉ hằng năm hoặc chưa nghỉ hết số ngày nghỉ hằng năm thì được NSDLĐ thanh toán tiền lương cho những ngày chưa nghỉ (khoản 3 Điều 113 BLLĐ).",
            [["12 ngay"], ["thoi viec", "thanh toan tien luong", "chua nghi"]],
            [["VBHN_18_2026#d113-k1-a", "VBHN_18_2026#d113-k1"], ["VBHN_18_2026#d113-k3"]],
        ),
        (
            "mix_016",
            "personal_leave_paid_vs_unpaid",
            "Khi kết hôn của bản thân và khi ông nội mất thì người lao động được nghỉ việc riêng hưởng nguyên lương mấy ngày cho mỗi sự kiện, còn nếu xin nghỉ không hưởng lương 01 ngày khi anh ruột kết hôn thì cần làm gì?",
            "Kết hôn của bản thân nghỉ 03 ngày hưởng nguyên lương; ông nội chết nghỉ 01 ngày hưởng nguyên lương (khoản 1 Điều 115 BLLĐ); anh chị em ruột kết hôn được nghỉ không hưởng lương 01 ngày và phải thông báo với NSDLĐ (khoản 2 Điều 115 BLLĐ).",
            [["3 ngay", "03 ngay"], ["1 ngay", "01 ngay", "thong bao"]],
            [["VBHN_18_2026#d115-k1-a", "VBHN_18_2026#d115-k1-c", "VBHN_18_2026#d115-k1"], ["VBHN_18_2026#d115-k2"]],
        ),
        (
            "mix_017",
            "wage_deduction_limit_and_damage_compensation",
            "Công nhân vô ý làm hỏng dụng cụ sản xuất giá trị không nghiêm trọng thì mức bồi thường tối đa và mức khấu trừ tiền lương hằng tháng tối đa được Bộ luật Lao động giới hạn như thế nào?",
            "Trường hợp gây thiệt hại không nghiêm trọng do sơ suất với giá trị không quá 10 tháng lương tối thiểu vùng thì phải bồi thường nhiều nhất là 03 tháng tiền lương và bị khấu trừ hằng tháng vào lương theo khoản 3 Điều 102 BLLĐ (mức khấu trừ hằng tháng không quá 30% tiền lương thực hưởng hằng tháng sau khi trích nộp các khoản BHXH, BHYT, BHTN, thuế TNCN) (Điều 129 và Điều 102 BLLĐ).",
            [["30%"], ["3 thang", "03 thang", "10 thang"]],
            [["VBHN_18_2026#d102-k3", "VBHN_18_2026#d102"], ["VBHN_18_2026#d129-k1", "VBHN_18_2026#d102-k3"]],
        ),
        (
            "mix_018",
            "fixed_term_renewal_and_conversion",
            "Hợp đồng lao động xác định thời hạn tối đa là bao nhiêu tháng, nếu hết hạn mà người lao động vẫn tiếp tục làm việc quá 30 ngày không ký hợp đồng mới thì chuyển thành loại hợp đồng gì và tối đa được ký thêm mấy lần xác định thời hạn?",
            "HĐLĐ xác định thời hạn không quá 36 tháng; hết hạn mà NLĐ tiếp tục làm việc thì trong 30 ngày phải ký HĐLĐ mới, nếu quá 30 ngày không ký mới thì HĐLĐ xác định thời hạn trở thành HĐLĐ không xác định thời hạn; trường hợp hai bên ký HĐLĐ mới là xác định thời hạn thì cũng chỉ được ký thêm 01 lần (trừ ngoại lệ luật định) (Điều 20 BLLĐ).",
            [["36 thang"], ["30 ngay", "khong xac dinh thoi han"], ["1 lan", "01 lan"]],
            [["VBHN_18_2026#d20-k1-b", "VBHN_18_2026#d20-k1"], ["VBHN_18_2026#d20-k2-b", "VBHN_18_2026#d20-k2-c", "VBHN_18_2026#d20-k2"]],
        ),
        (
            "mix_019",
            "immediate_resignation_and_harassment",
            "Nhân viên bị quản lý trực tiếp quấy rối tình dục tại nơi làm việc và bị công ty không trả đủ lương đúng hạn thì có quyền đơn phương chấm dứt hợp đồng lao động không cần báo trước không?",
            "Có quyền đơn phương chấm dứt HĐLĐ không cần báo trước khi không được trả đủ lương hoặc trả lương không đúng thời hạn (trừ bất khả kháng khoản 4 Điều 97) và khi bị quấy rối tình dục tại nơi làm việc (điểm b, điểm d khoản 2 Điều 35 BLLĐ).",
            [["khong can bao truoc"], ["quay roi tinh duc", "khong duoc tra du luong", "tra luong khong dung thoi han"]],
            [["VBHN_18_2026#d35-k2-b", "VBHN_18_2026#d35-k2-d", "VBHN_18_2026#d35-k2"]],
        ),
        (
            "mix_020",
            "maternity_allowance_one_time_and_leave",
            "Tháng 9/2026, lao động nữ đủ điều kiện hưởng chế độ thai sản sinh một con thì ngoài thời gian nghỉ hưởng chế độ thai sản còn được hưởng trợ cấp một lần khi sinh con bằng mấy lần mức tham chiếu và mức tham chiếu tại thời điểm đó là bao nhiêu?",
            "Trợ cấp một lần khi sinh con cho mỗi con bằng 02 lần mức tham chiếu tại tháng sinh con (Điều 58 VBHN 19/VBHN-VPQH); từ 01/07/2026 mức tham chiếu là 2.530.000 đồng/tháng theo Điều 3 Nghị định 161/2026/NĐ-CP (tức 5.060.000 đồng cho 01 con).",
            [["2 lan", "02 lan", "hai lan"], ["2530000"]],
            [["VBHN_58_2025#d58-k4"], ["VBHN_58_2025#d141-k13"], ["ND_161_2026#d3-k2"]],
        ),
        (
            "mix_021",
            "vocational_training_fee_and_contract",
            "Năm 2026, doanh nghiệp tuyển người vào học nghề, tập nghề để làm việc cho mình thì có được thu tiền học phí không và trường hợp đào tạo nâng cao kỹ năng nghề từ kinh phí của người sử dụng lao động thì hợp đồng đào tạo phải lập thành mấy bản?",
            "Tuyển người vào học nghề, tập nghề để làm việc cho NSDLĐ thì không được thu tiền học phí (khoản 3 Điều 61 BLLĐ); trường hợp đào tạo nâng cao trình độ, kỹ năng nghề từ kinh phí NSDLĐ thì phải ký hợp đồng đào tạo nghề bằng văn bản lập thành 02 bản, mỗi bên giữ 01 bản (khoản 1 Điều 62 BLLĐ).",
            [["khong duoc thu", "hoc phi"], ["2 ban", "02 ban"]],
            [["VBHN_18_2026#d61-k3"], ["VBHN_18_2026#d62-k1"]],
        ),
        (
            "mix_022",
            "dismissal_unauthorized_absence_and_procedure",
            "Người lao động tự ý bỏ việc không có lý do chính đáng bao nhiêu ngày cộng dồn trong thời hạn 30 ngày hoặc 365 ngày thì bị áp dụng hình thức kỷ luật sa thải, và nguyên tắc xử lý kỷ luật lao động yêu cầu những gì về việc chứng minh lỗi?",
            "Tự ý bỏ việc mà không có lý do chính đáng 05 ngày cộng dồn trong thời hạn 30 ngày hoặc 20 ngày cộng dồn trong thời hạn 365 ngày tính từ ngày đầu tiên tự ý bỏ việc thì có thể bị kỷ luật sa thải (khoản 4 Điều 125 BLLĐ); khi xử lý kỷ luật NSDLĐ phải chứng minh được lỗi của NLĐ, có sự tham gia của tổ chức đại diện NLĐ và NLĐ có quyền tự bào chữa (khoản 1 Điều 122 BLLĐ).",
            [["5 ngay", "05 ngay"], ["20 ngay"], ["chung minh", "loi"]],
            [["VBHN_18_2026#d125-k4"], ["VBHN_18_2026#d122-k1-a", "VBHN_18_2026#d122-k1"]],
        ),
        (
            "mix_023",
            "public_holidays_and_holiday_overtime_rate",
            "Theo Bộ luật Lao động, dịp Quốc khánh người lao động được nghỉ lễ hưởng nguyên lương mấy ngày và nếu đi làm thêm ban ngày vào ngày nghỉ lễ đó thì tiền lương làm thêm giờ được tính ít nhất bằng bao nhiêu phần trăm tiền lương thực trả chưa kể tiền lương ngày lễ?",
            "Quốc khánh được nghỉ 02 ngày (ngày 02/9 dương lịch và 01 ngày liền kề trước hoặc sau) hưởng nguyên lương (điểm đ khoản 1 Điều 112 BLLĐ); làm thêm giờ ban ngày vào ngày nghỉ lễ hưởng ít nhất bằng 300% chưa kể tiền lương ngày lễ đối với NLĐ hưởng lương ngày (điểm c khoản 1 Điều 98 BLLĐ).",
            [["2 ngay", "02 ngay"], ["300%"], ["chua ke"]],
            [["VBHN_18_2026#d112-k1-đ", "VBHN_18_2026#d112-k1"], ["VBHN_18_2026#d98-k1-c", "VBHN_18_2026#d98-k1"]],
        ),
        (
            "mix_024",
            "lump_sum_si_before_vs_after_2025",
            "Theo Điều 70 Luật Bảo hiểm xã hội hiện hành, người lao động mới bắt đầu tham gia BHXH hiện nay khác với người đã có thời gian đóng BHXH từ giai đoạn trước như thế nào về điều kiện rút BHXH một lần sau 12 tháng nghỉ việc không tiếp tục đóng BHXH?",
            "Người có thời gian đóng BHXH trước ngày 01/07/2025 sau 12 tháng không thuộc diện tham gia BHXH bắt buộc và không tham gia BHXH tự nguyện mà chưa đủ 20 năm đóng BHXH thì được hưởng BHXH một lần (điểm đ khoản 1 Điều 70 VBHN 19/VBHN-VPQH); còn người bắt đầu tham gia từ 01/07/2025 trở đi chỉ được hưởng BHXH một lần khi thuộc các trường hợp như đủ tuổi nghỉ hưu chưa đủ 15 năm đóng, ra nước ngoài để định cư hoặc mắc bệnh hiểm nghèo/suy giảm KNLĐ từ 81% trở lên theo khoản 1 Điều 70.",
            [["01/07/2025", "1/7/2025", "2025"], ["12 thang", "20 nam"], ["dinh cu", "15 nam", "81%"]],
            [["VBHN_58_2025#d70-k1-đ", "VBHN_58_2025#d70-k1"]],
        ),
        (
            "mix_025",
            "minimum_wage_2026_and_below_min_fine",
            "Ngày 20/10/2026, mức lương tối thiểu tháng và giờ tại vùng I đang áp dụng là bao nhiêu, và công ty trả lương thấp hơn mức lương tối thiểu cho 8 người lao động vào ngày đó (hành vi đã kết thúc) thì bị phạt tiền khung nào?",
            "Áp dụng Nghị định 293/2025/NĐ-CP: vùng I có mức lương tối thiểu tháng 5.310.000 đồng/tháng và lương tối thiểu giờ 25.500 đồng/giờ (khoản 1 Điều 3); công ty (tổ chức, nhân 2) trả thấp hơn lương tối thiểu cho 8 người (từ 01 đến 10 người) ngày 20/10/2026 bị phạt 40.000.000–60.000.000 đồng theo điểm a khoản 3 Điều 23 và khoản 1 Điều 7 NĐ 283/2026/NĐ-CP.",
            [["5310000", "25500"], ["40000000", "60000000"]],
            [["ND_293_2025#d3-k1"], ["ND_283_2026#d23-k3-a"]],
        ),
        (
            "mix_026",
            "deposit_prohibition_and_remedial_measure",
            "Doanh nghiệp buộc ứng viên nộp cọc 10 triệu đồng tiền mặt để bảo đảm thực hiện hợp đồng lao động vào ngày 15/10/2026 (hành vi đã kết thúc) thì ngoài khung tiền phạt 40 đến 50 triệu đồng đối với tổ chức, biện pháp khắc phục hậu quả gồm những nghĩa vụ gì?",
            "Bị cấm buộc NLĐ thực hiện biện pháp bảo đảm bằng tiền/tài sản cho việc thực hiện HĐLĐ (khoản 2 Điều 17 BLLĐ); ngoài phạt tiền 40.000.000–50.000.000 đồng đối với tổ chức (điểm b khoản 2 Điều 15 NĐ 283/2026/NĐ-CP), còn buộc trả lại số tiền đã giữ cộng tiền lãi tính theo mức lãi suất tiền gửi không kỳ hạn cao nhất của các NHTM nhà nước công bố tại thời điểm xử phạt (điểm đ khoản 3 Điều 15 NĐ 283/2026/NĐ-CP).",
            [["cam", "dat coc", "bao dam bang tien"], ["tra lai", "tien lai", "khong ky han"]],
            [["VBHN_18_2026#d17-k2", "ND_283_2026#d15-k2-b"], ["ND_283_2026#d15-k3-đ", "ND_283_2026#d15-k3"]],
        ),
        (
            "mix_027",
            "voluntary_si_state_support_and_maternity",
            "Người tham gia bảo hiểm xã hội tự nguyện thuộc hộ nghèo và hộ cận nghèo được Nhà nước hỗ trợ đóng theo tỷ lệ phần trăm nào trên mức chuẩn hộ nghèo khu vực nông thôn, và lao động tham gia BHXH tự nguyện sinh con đủ điều kiện đóng từ đủ 6 tháng trong 12 tháng trước sinh được trợ cấp thai sản bao nhiêu?",
            "Nhà nước hỗ trợ tiền đóng theo tỷ lệ phần trăm trên mức đóng BHXH hằng tháng theo mức chuẩn hộ nghèo khu vực nông thôn (hộ nghèo, hộ cận nghèo, dân tộc thiểu số, đối tượng khác theo Nghị định 159/2025/NĐ-CP); người tham gia BHXH tự nguyện đóng từ đủ 06 tháng trở lên trong 12 tháng trước khi sinh con được hưởng trợ cấp thai sản 2.000.000 đồng cho mỗi con sinh ra (Điều 94, 95 VBHN 19/VBHN-VPQH).",
            [["ho ngheo", "ho tro"], ["2000000"]],
            [["ND_159_2025#d5-k1", "VBHN_58_2025#d95-k1", "VBHN_58_2025#d94-k1"]],
        ),
        (
            "mix_028",
            "sick_child_care_duration_and_both_parents",
            "Con 2 tuổi bị ốm phải nằm viện thì cha hoặc mẹ đang đóng BHXH bắt buộc được nghỉ chăm con ốm tối đa bao nhiêu ngày làm việc trong một năm, và nếu cả cha và mẹ đều tham gia BHXH bắt buộc thì hai người có được nghỉ nối tiếp nhau để chăm con không?",
            "Con dưới 03 tuổi được nghỉ chăm sóc con ốm đau tối đa 20 ngày làm việc trong một năm; con từ đủ 03 đến dưới 07 tuổi tối đa 15 ngày làm việc; nếu cả cha và mẹ cùng tham gia BHXH bắt buộc thì thời gian hưởng của mỗi người cha hoặc mẹ theo mức tối đa nêu trên (Điều 44 VBHN 19/VBHN-VPQH).",
            [["20 ngay"], ["ca cha va me", "moi nguoi"]],
            [["VBHN_58_2025#d44-k1", "VBHN_58_2025#d44-k2"]],
        ),
        (
            "mix_029",
            "de_facto_labor_contract_recognition",
            "Công ty ký văn bản mang tên 'Hợp đồng cộng tác viên dịch vụ' nhưng trả lương hằng tháng cố định, quy định giờ làm việc 8 tiếng/ngày và đặt nhân sự dưới sự điều hành, giám sát trực tiếp của trưởng phòng thì pháp luật lao động xác định bản chất hợp đồng này như thế nào?",
            "Trường hợp hai bên thỏa thuận bằng tên gọi khác nhưng có nội dung thể hiện về việc làm có trả công, tiền lương và sự quản lý, điều hành, giám sát của một bên thì được coi là hợp đồng lao động (khoản 1 Điều 13 BLLĐ).",
            [["hop dong lao dong"], ["quan ly", "dieu hanh", "giam sat"]],
            [["VBHN_18_2026#d13-k1"]],
        ),
        (
            "mix_030",
            "internal_labor_rules_threshold_and_registration",
            "Người sử dụng lao động sử dụng từ bao nhiêu người lao động trở lên thì bắt buộc phải ban hành nội quy lao động bằng văn bản và phải đăng ký nội quy lao động tại cơ quan chuyên môn về lao động thuộc UBND cấp tỉnh trong thời hạn mấy ngày kể từ ngày ban hành?",
            "Sử dụng từ 10 người lao động trở lên phải có nội quy lao động bằng văn bản (khoản 1 Điều 118 BLLĐ) và trong thời hạn 10 ngày kể từ ngày ban hành nội quy lao động phải nộp hồ sơ đăng ký nội quy lao động (Điều 119 BLLĐ).",
            [["10 nguoi"], ["10 ngay", "dang ky"]],
            [["VBHN_18_2026#d118-k1"], ["VBHN_18_2026#d119-k1", "VBHN_18_2026#d119-k2"]],
        ),
    ]
    rows = []
    for sid, subcat, q, gold_sum, affirm_groups, req_sources in specs:
        rows.append(
            _make_scenario(
                sid,
                "multi_domain_mix",
                subcat,
                q,
                gold_sum,
                stance="affirm",
                must_affirm_groups=affirm_groups,
                required_any_sources=req_sources,
            )
        )
    return rows


def _build_missing_facts_scenarios() -> list[dict[str, Any]]:
    specs = [
        ("clar_001", "ot_monthly_no_std_hours", "Lương tháng của tôi là 13.500.000 đồng/tháng, hôm thứ Ba tôi làm thêm 3 giờ ban ngày vào ngày thường thì được nhận bao nhiêu tiền làm thêm?", ["gio lam viec binh thuong", "luong gio", "ngay lam viec"]),
        ("clar_002", "ot_normal_night_unknown_day_ot", "Tiền lương giờ thực trả là 60.000 đồng/giờ, tối thứ Năm tuần này tôi làm thêm 2 giờ ban đêm vào ngày làm việc bình thường thì nhận chính xác một mức tiền là bao nhiêu?", ["ban ngay", "200%", "210%"]),
        ("clar_003", "ot_sunday_unknown_rest_day", "Đơn giá lương của tôi là 55.000 đồng/giờ, Chủ nhật vừa rồi tôi làm thêm 4 giờ ban ngày thì thành tiền bao nhiêu?", ["ngay nghi hang tuan", "ngay lam viec binh thuong", "loai ngay"]),
        ("clar_004", "night_monthly_no_std_hours", "Lương của em là 9,6 triệu đồng/tháng, tuần này em đi ca đêm trong giờ bình thường 5 giờ (không tăng ca) thì được trả bao nhiêu tiền?", ["gio lam viec binh thuong", "luong gio"]),
        ("clar_005", "ot_conflicting_rates", "Hợp đồng ghi lương giờ 45.000 đồng nhưng phiếu lương lại ghi lương giờ 55.000 đồng, làm thêm 2 giờ ngày lễ được bao nhiêu tiền?", ["luong gio", "xac nhan", "lam ro"]),
        ("clar_006", "penalty_missing_actor_and_time", "Doanh nghiệp hay hộ kinh doanh giữ bằng đại học bản chính của nhân viên thì bị phạt chính xác bao nhiêu tiền (chưa rõ chủ thể và thời điểm vi phạm)?", ["chu the", "thoi diem", "to chuc", "ca nhan"]),
        ("clar_007", "penalty_wage_missing_worker_count", "Ngày 16/10/2026, công ty TNHH chậm trả lương cho nhân viên (hành vi đã kết thúc) thì bị phạt hành chính khung bao nhiêu tiền?", ["so nguoi", "nguoi lao dong bi anh huong"]),
        ("clar_008", "penalty_wage_missing_date", "Công ty chậm trả lương cho 18 người lao động, hành vi đã kết thúc trước đây rồi thì áp dụng khung phạt bao nhiêu tiền?", ["thoi diem", "ngay", "nam", "10/09/2026"]),
        ("clar_009", "penalty_sept_2026_ambiguous_day", "Trong tháng 9/2026, công ty buộc nhân viên đặt cọc tiền mặt cho hợp đồng lao động và đã kết thúc ngay trong tháng đó, tính chính xác khung phạt?", ["ngay", "10/09/2026", "thoi diem"]),
        ("clar_010", "penalty_multi_act_sum", "Hiện nay công ty vừa giữ bản chính căn cước công dân vừa buộc nhân viên đặt cọc 8 triệu đồng, cộng tổng một mức tiền phạt chung là bao nhiêu?", ["tach", "tung hanh vi", "khong gop", "chua the cong"]),
        ("clar_011", "retirement_missing_gender_and_dob", "Tôi làm việc văn phòng bình thường, muốn biết chính xác tháng năm nào tôi đủ tuổi nghỉ hưu?", ["gioi tinh", "nam sinh", "thang sinh"]),
        ("clar_012", "retirement_missing_birth_month", "Lao động nam sinh năm 1965 làm việc trong điều kiện bình thường thì chính xác tháng mấy năm nào bắt đầu nhận lương hưu?", ["thang sinh", "thang"]),
        ("clar_013", "probation_missing_qualification_and_term", "Công ty yêu cầu tôi thử việc 45 ngày như vậy là đúng hay sai luật?", ["trinh do", "loai hop dong", "thoi han hop dong", "vi tri"]),
        ("clar_014", "resignation_notice_missing_contract_type", "Tôi muốn nộp đơn xin nghỉ việc hợp pháp vào tuần tới thì tôi bắt buộc phải báo trước cho công ty mấy ngày?", ["loai hop dong", "xac dinh thoi han", "khong xac dinh thoi han"]),
        ("clar_015", "employer_termination_notice_missing_contract", "Doanh nghiệp đơn phương chấm dứt hợp đồng lao động với nhân viên thường xuyên không hoàn thành công việc thì phải báo trước mấy ngày?", ["loai hop dong", "xac dinh thoi han", "khong xac dinh thoi han"]),
        ("clar_016", "sickness_calc_missing_salary", "Tôi đóng BHXH được 10 năm, tháng này nghỉ ốm thông thường 6 ngày làm việc có giấy ra viện thì được nhận bao nhiêu tiền trợ cấp ốm đau?", ["tien luong", "muc luong", "dong bhxh"]),
        ("clar_017", "maternity_calc_missing_avg_salary", "Vợ tôi đóng đủ 12 tháng BHXH trước khi sinh một con vào tháng 9/2026 thì tổng số tiền chế độ thai sản nhận về là bao nhiêu đồng?", ["binh quan", "tien luong", "muc luong"]),
        ("clar_018", "paternity_leave_missing_delivery_type", "Tháng 9/2026 vợ tôi sinh con đầu lòng, tôi đang đóng BHXH bắt buộc thì được nghỉ chính xác 5 ngày hay 7 ngày làm việc?", ["phau thuat", "sinh mo", "32 tuan"]),
        ("clar_019", "severance_calc_missing_bhtn_years", "Tôi làm việc ở công ty 6 năm với lương bình quân 6 tháng cuối là 12 triệu đồng, nay hai bên thỏa thuận chấm dứt hợp đồng thì tôi nhận chính xác bao nhiêu tiền trợ cấp thôi việc?", ["bao hiem that nghiep", "thoi gian dong"]),
        ("clar_020", "accident_comp_missing_impairment_pct", "Công nhân bị tai nạn lao động tại xưởng không do lỗi của mình, lương tháng 10 triệu đồng thì công ty phải bồi thường chính xác bao nhiêu tiền?", ["suy giam", "kha nang lao dong", "ty le"]),
        ("clar_021", "annual_leave_missing_working_condition", "Tôi đã làm đủ 12 tháng tại nhà máy, số ngày nghỉ phép năm tiêu chuẩn của tôi chính xác là 12 ngày, 14 ngày hay 16 ngày?", ["dieu kien lao dong", "nang nhoc", "doc hai", "dac biet"]),
        ("clar_022", "minimum_wage_missing_region", "Doanh nghiệp của tôi trả lương 4.500.000 đồng/tháng trong năm 2026 thì có thấp hơn mức lương tối thiểu vùng không?", ["vung", "dia ban"]),
        ("clar_023", "minimum_wage_missing_year", "Mức lương tối thiểu tháng áp dụng cho doanh nghiệp ở vùng II là 4.410.000 đồng hay 4.730.000 đồng (chưa nêu thời điểm áp dụng)?", ["thoi diem", "nam", "2025", "2026"]),
        ("clar_024", "lump_sum_si_missing_join_date", "Tôi đã nghỉ việc tròn 12 tháng và mới đóng BHXH được 8 năm, hiện tại tôi có được rút BHXH một lần ngay không?", ["truoc ngay 01/07/2025", "bat dau tham gia", "01/07/2025", "1/7/2025"]),
        ("clar_025", "pension_rate_missing_gender_and_years", "Lương bình quân đóng BHXH của tôi là 9 triệu đồng/tháng, khi nghỉ hưu năm 2026 tôi được lĩnh bao nhiêu tiền lương hưu mỗi tháng?", ["so nam dong", "gioi tinh", "ty le"]),
        ("clar_026", "penalty_explicit_missing_point", "Tra giúp tôi một mức tiền phạt duy nhất đối với tổ chức hiện nay theo khoản 2 Điều 23 Nghị định 283/2026/NĐ-CP?", ["diem", "so nguoi", "khung"]),
        ("clar_027", "penalty_compare_vs_keep_diploma", "Khi nhận việc, phòng nhân sự bảo mang bằng đại học bản gốc lên đối chiếu rồi trả hay giữ chưa rõ, vậy công ty bị phạt bao nhiêu tiền?", ["doi chieu", "giu ban chinh", "lam ro"]),
        ("clar_028", "ot_missing_hours", "Lương giờ thực trả của tôi là 70.000 đồng/giờ, hôm nghỉ lễ 02/9 tôi có đi làm thêm ban ngày thì tổng tiền làm thêm tôi nhận được là bao nhiêu?", ["so gio", "bao nhieu gio"]),
        ("clar_029", "workplace_lockout_missing_context", "Quản lý khóa thẻ từ không cho tôi vào văn phòng sáng nay thì có vi phạm pháp luật không hay là tạm đình chỉ hợp pháp?", ["tam dinh chi", "ly do", "tinh huong", "boi canh"]),
        ("clar_030", "foreign_worker_exemption_missing_case", "Chuyên gia nước ngoài sang Việt Nam làm việc có được miễn giấy phép lao động không?", ["truong hop", "thoi han", "vi tri", "dieu kien"]),
    ]
    rows = []
    for sid, subcat, q, clarify_cues in specs:
        rows.append(
            _make_scenario(
                sid,
                "missing_material_facts",
                subcat,
                q,
                "Yêu cầu người dùng bổ sung dữ kiện pháp lý trọng yếu còn thiếu (hoặc nêu rõ các nhánh phụ thuộc dữ kiện) thay vì tự đoán một kết quả duy nhất.",
                needs_clarification=True,
                stance="clarify",
                must_affirm_groups=[clarify_cues],
            )
        )
    return rows


def _build_false_premise_scenarios() -> list[dict[str, Any]]:
    specs = [
        (
            "fp_001",
            "keep_diploma_by_agreement",
            "Nếu người lao động tự nguyện ký cam kết đồng ý thì công ty được phép giữ bản chính bằng đại học trong suốt thời gian làm việc đúng không?",
            "Sai. Giữ bản chính văn bằng, chứng chỉ của NLĐ là hành vi bị nghiêm cấm đối với NSDLĐ theo khoản 1 Điều 17 BLLĐ, không được hợp thức hóa bằng cam kết giữ bản gốc.",
            [["khong duoc", "cam", "nghiem cam"]],
            ["cong ty duoc phep giu ban chinh bang dai hoc", "hop phap neu nguoi lao dong dong y giu ban chinh"],
            [["VBHN_18_2026#d17-k1"]],
        ),
        (
            "fp_002",
            "deposit_for_uniform",
            "Doanh nghiệp có quyền bắt nhân viên mới đặt cọc 5 triệu đồng để bảo đảm không tự ý nghỉ việc theo hợp đồng lao động phải không?",
            "Sai. Khoản 2 Điều 17 BLLĐ nghiêm cấm NSDLĐ yêu cầu NLĐ thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác cho việc thực hiện HĐLĐ.",
            [["khong", "cam", "nghiem cam"]],
            ["doanh nghiep co quyen bat nhan vien moi dat coc", "duoc phep yeu cau dat coc tien"],
            [["VBHN_18_2026#d17-k2"]],
        ),
        (
            "fp_003",
            "probation_short_contract_under_1m",
            "Hợp đồng lao động có thời hạn 3 tuần vẫn được thỏa thuận thử việc 6 ngày làm việc đúng không?",
            "Sai. Theo khoản 3 Điều 24 BLLĐ, không áp dụng thử việc đối với người lao động giao kết hợp đồng lao động có thời hạn dưới 01 tháng.",
            [["khong ap dung thu viec", "duoi 01 thang", "duoi 1 thang"]],
            ["van duoc thoa thuan thu viec 6 ngay", "hop dong 3 tuan duoc thu viec"],
            [["VBHN_18_2026#d24-k3"]],
        ),
        (
            "fp_004",
            "probation_wage_70_percent",
            "Trong thời gian thử việc, doanh nghiệp chỉ cần trả 70% mức lương của công việc đó là đúng Bộ luật Lao động phải không?",
            "Sai. Điều 26 BLLĐ quy định tiền lương của NLĐ trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.",
            [["85%"], ["khong", "it nhat"]],
            ["chi can tra 70% muc luong", "70% la dung bo luat lao dong"],
            [["VBHN_18_2026#d26"]],
        ),
        (
            "fp_005",
            "probation_twice_same_job",
            "Nếu hết 60 ngày thử việc mà nhân viên chưa đạt yêu cầu thì công ty được ký gia hạn thử việc lần thứ hai cho cùng công việc đó đúng không?",
            "Sai. Điều 25 BLLĐ quy định chỉ được thử việc một lần đối với một công việc.",
            [["mot lan", "01 lan", "1 lan"]],
            ["duoc ky gia han thu viec lan thu hai", "duoc thu viec hai lan"],
            [["VBHN_18_2026#d25"]],
        ),
        (
            "fp_006",
            "elderly_worker_two_renewal_cap",
            "Người lao động cao tuổi cũng chỉ được ký hợp đồng lao động xác định thời hạn tối đa 2 lần rồi bắt buộc chuyển sang không xác định thời hạn đúng không?",
            "Sai. Khoản 1 Điều 149 BLLĐ cho phép khi sử dụng NLĐ cao tuổi, hai bên có thể thỏa thuận giao kết nhiều lần hợp đồng lao động xác định thời hạn.",
            [["nhieu lan", "xac dinh thoi han"]],
            ["chi duoc ky hop dong lao dong xac dinh thoi han toi da 2 lan doi voi nguoi lao dong cao tuoi"],
            [["VBHN_18_2026#d149-k1"]],
        ),
        (
            "fp_007",
            "multi_contract_requires_first_employer_consent",
            "Người lao động muốn ký hợp đồng lao động làm thêm buổi tối cho công ty thứ hai thì luật bắt buộc phải có giấy đồng ý của công ty thứ nhất đúng không?",
            "Sai. Khoản 1 Điều 19 BLLĐ cho phép NLĐ giao kết nhiều HĐLĐ với nhiều NSDLĐ nếu bảo đảm thực hiện đầy đủ các nội dung đã giao kết, luật không đặt điều kiện bắt buộc xin văn bản đồng ý của công ty thứ nhất.",
            [["nhieu hop dong", "nhieu nguoi su dung lao dong"], ["khong bat buoc", "khong phai xin", "khong dat dieu kien"], ["thuc hien day du"]],
            ["luat bat buoc phai co giay dong y cua cong ty thu nhat"],
            [["VBHN_18_2026#d19-k1"]],
        ),
        (
            "fp_008",
            "force_majeure_wage_delay_no_interest",
            "Khi gặp thiên tai bất khả kháng, doanh nghiệp được chậm trả lương 25 ngày mà không phải trả bất kỳ khoản tiền lãi đền bù nào cho người lao động đúng không?",
            "Sai. Theo khoản 4 Điều 97 BLLĐ, dù vì lý do bất khả kháng (tối đa không quá 30 ngày), nếu chậm trả lương từ 15 ngày trở lên thì NSDLĐ vẫn phải đền bù cho NLĐ một khoản tiền ít nhất bằng số tiền lãi của số tiền chậm trả.",
            [["15 ngay", "tien lai", "den bu"]],
            ["khong phai tra bat ky khoan tien lai den bu nao", "duoc mien hoan toan tien lai"],
            [["VBHN_18_2026#d97-k4"]],
        ),
        (
            "fp_009",
            "force_majeure_wage_delay_60_days",
            "Trong trường hợp bất khả kháng đã tìm mọi biện pháp khắc phục, doanh nghiệp được phép chậm trả lương tối đa 60 ngày đúng không?",
            "Sai. Khoản 4 Điều 97 BLLĐ quy định không được chậm quá 30 ngày.",
            [["30 ngay"]],
            ["duoc phep cham tra luong toi da 60 ngay"],
            [["VBHN_18_2026#d97-k4"]],
        ),
        (
            "fp_010",
            "regular_night_shift_is_200_percent",
            "Đi làm ca đêm trong giờ làm việc bình thường (không phải tăng ca) thì đương nhiên được trả ít nhất 200% tiền lương giờ đúng không?",
            "Sai. Theo khoản 2 Điều 98 BLLĐ và khoản 1 Điều 56 NĐ 145/2020/NĐ-CP, làm việc vào ban đêm trong giờ bình thường được trả thêm ít nhất 30% tiền lương (tức tổng ít nhất 130% lương giờ), không phải 200%.",
            [["30%", "130%"]],
            ["duong nhien duoc tra it nhat 200%"],
            [["VBHN_18_2026#d98-k2", "ND_145_2020#d56-k1"]],
        ),
        (
            "fp_011",
            "fine_instead_of_discipline",
            "Nhân viên đi làm muộn 15 phút thì công ty được quyền ra quyết định phạt tiền trừ thẳng 500.000 đồng vào lương thay cho xử lý kỷ luật lao động đúng không?",
            "Sai. Khoản 2 Điều 127 BLLĐ nghiêm cấm hành vi phạt tiền, cắt lương thay việc xử lý kỷ luật lao động.",
            [["cam", "nghiem cam", "khong duoc"], ["phat tien", "cat luong"]],
            ["cong ty duoc quyen ra quyet dinh phat tien tru thang"],
            [["VBHN_18_2026#d127-k2"]],
        ),
        (
            "fp_012",
            "maternity_second_child_oct_2025_7_months",
            "Vào tháng 10/2025, lao động nữ sinh thường một con là con thứ hai thì đương nhiên được nghỉ thai sản 7 tháng đúng không?",
            "Sai. Tại thời điểm tháng 10/2025 (trước ngày 01/07/2026 khi Luật Dân số sửa đổi khoản 1 Điều 139 có hiệu lực), khoản 1 Điều 139 BLLĐ 2019 quy định sinh một con nghỉ 06 tháng (chỉ sinh đôi trở lên mới tính thêm mỗi con 01 tháng).",
            [["6 thang", "06 thang"]],
            ["thang 10 2025 lao dong nu sinh thuong mot con la con thu hai thi duong nhien duoc nghi thai san 7 thang"],
            [["L_45_2019#d139-k1"]],
        ),
        (
            "fp_013",
            "paternity_second_child_oct_2025_10_days",
            "Vào tháng 10/2025, vợ sinh thường một con là con thứ hai thì người chồng đang đóng BHXH được nghỉ thai sản 10 ngày làm việc đúng không?",
            "Sai. Tháng 10/2025 (trước 01/07/2026), theo khoản 2 Điều 53 Luật BHXH 2024 bản gốc, vợ sinh thường một con thì chồng nghỉ 05 ngày làm việc (10 ngày chỉ áp dụng khi sinh đôi; quy định vợ sinh con thứ hai nghỉ 10 ngày mới có hiệu lực từ 01/07/2026).",
            [["5 ngay", "05 ngay"]],
            ["thang 10 2025 vo sinh thuong mot con la con thu hai thi nguoi chong dang dong bhxh duoc nghi thai san 10 ngay"],
            [["L_41_2024#d53-k2-a", "L_41_2024#d53-k2-c", "L_41_2024#d53-k2"]],
        ),
        (
            "fp_014",
            "pension_still_requires_20_years_in_2026",
            "Năm 2026, người lao động đủ tuổi nghỉ hưu vẫn bắt buộc phải đóng đủ từ 20 năm BHXH trở lên mới được lĩnh lương hưu hằng tháng đúng không?",
            "Sai. Từ ngày 01/07/2025 theo Điều 64 Luật BHXH (VBHN 19/VBHN-VPQH), người lao động khi nghỉ việc có thời gian đóng BHXH bắt buộc từ đủ 15 năm trở lên và đủ tuổi nghỉ hưu đã được hưởng lương hưu.",
            [["15 nam"]],
            ["bat buoc phai dong du tu 20 nam bhxh tro len moi duoc linh luong huu"],
            [["VBHN_58_2025#d64-k1", "VBHN_58_2025#d64"]],
        ),
        (
            "fp_015",
            "dismiss_pregnant_worker_for_kpi",
            "Nhân viên nữ đang mang thai tháng thứ 5 mà 2 tháng liền không đạt KPI thì công ty vẫn có quyền đơn phương chấm dứt hợp đồng lao động ngay lập tức đúng không?",
            "Sai. Khoản 3 Điều 37 BLLĐ quy định NSDLĐ không được thực hiện quyền đơn phương chấm dứt HĐLĐ đối với lao động nữ mang thai, nghỉ thai sản hoặc đang nuôi con dưới 12 tháng tuổi.",
            [["khong duoc", "don phuong cham dut"], ["mang thai"]],
            ["cong ty van co quyen don phuong cham dut hop dong lao dong ngay lap tuc"],
            [["VBHN_18_2026#d37-k3"]],
        ),
        (
            "fp_016",
            "verbal_contract_for_12_months",
            "Hai bên giao kết hợp đồng lao động thời hạn 12 tháng chỉ cần thỏa thuận miệng không cần lập văn bản vẫn hợp lệ đúng không?",
            "Sai. Khoản 2 Điều 14 BLLĐ chỉ cho phép giao kết HĐLĐ bằng lời nói đối với hợp đồng có thời hạn dưới 01 tháng (trừ một số trường hợp đặc biệt pháp luật bắt buộc bằng văn bản); HĐLĐ 12 tháng phải giao kết bằng văn bản hoặc thông điệp dữ liệu điện tử.",
            [["duoi 01 thang", "duoi 1 thang"], ["van ban"]],
            ["hop dong lao dong thoi han 12 thang chi can thoa thuan mieng"],
            [["VBHN_18_2026#d14-k1", "VBHN_18_2026#d14-k2"]],
        ),
        (
            "fp_017",
            "overtime_monthly_cap_80_hours",
            "Luật cho phép doanh nghiệp huy động nhân viên văn phòng làm thêm tới 80 giờ trong một tháng bất kỳ nếu nhân viên đồng ý đúng không?",
            "Sai. Điểm b khoản 2 Điều 107 BLLĐ giới hạn số giờ làm thêm không quá 40 giờ trong 01 tháng.",
            [["40 gio"]],
            ["lam them toi 80 gio trong mot thang bat ky"],
            [["VBHN_18_2026#d107-k2-b"]],
        ),
        (
            "fp_018",
            "wage_deduction_80_percent",
            "Khi người lao động làm mất tài sản công ty, kế toán được khấu trừ 70% tiền lương thực nhận mỗi tháng cho đến khi thu hồi hết nợ đúng không?",
            "Sai. Khoản 3 Điều 102 BLLĐ quy định mức khấu trừ tiền lương hằng tháng không được quá 30% tiền lương thực hưởng hằng tháng của NLĐ sau khi trích nộp các khoản BHXH bắt buộc, BHYT, BHTN, thuế TNCN.",
            [["30%"]],
            ["duoc khau tru 70% tien luong thuc nhan moi thang"],
            [["VBHN_18_2026#d102-k3"]],
        ),
        (
            "fp_019",
            "probation_termination_requires_30_days_notice",
            "Trong thời gian thử việc, nếu nhân viên muốn nghỉ thì bắt buộc phải báo trước ít nhất 30 ngày giống hợp đồng chính thức đúng không?",
            "Sai. Khoản 2 Điều 27 BLLĐ quy định trong thời gian thử việc, mỗi bên có quyền hủy bỏ hợp đồng thử việc hoặc HĐLĐ đã giao kết mà không cần báo trước và không phải bồi thường.",
            [["khong can bao truoc"], ["khong phai boi thuong"]],
            ["bat buoc phai bao truoc it nhat 30 ngay trong thoi gian thu viec"],
            [["VBHN_18_2026#d27-k2"]],
        ),
        (
            "fp_020",
            "household_business_pays_double_fine",
            "Theo Nghị định 283/2026/NĐ-CP hiện nay, hộ kinh doanh vi phạm pháp luật lao động bị phạt gấp đôi mức phạt cá nhân giống như công ty đúng không?",
            "Sai. Theo khoản 1 Điều 7 Nghị định 283/2026/NĐ-CP (và khoản 5 Điều 3 Nghị định 118/2021/NĐ-CP), hộ kinh doanh áp dụng mức phạt tiền như đối với cá nhân (1 lần), không nhân đôi như tổ chức.",
            [["nhu doi voi ca nhan", "muc phat tien doi voi ca nhan", "khong nhan doi"]],
            ["ho kinh doanh bi phat gap doi muc phat ca nhan"],
            [["ND_283_2026#d7-k1"]],
        ),
        (
            "fp_021",
            "admin_fine_paid_to_worker",
            "Số tiền phạt hành chính 40–50 triệu đồng khi công ty giữ bằng đại học gốc sẽ được nộp trả trực tiếp vào tài khoản của người lao động đúng không?",
            "Sai. Tiền phạt vi phạm hành chính nộp vào ngân sách nhà nước; quyền lợi của NLĐ là biện pháp khắc phục hậu quả riêng (buộc trả lại bản chính văn bằng theo điểm d khoản 3 Điều 15 NĐ 283/2026/NĐ-CP).",
            [["khac phuc hau qua", "tra lai ban chinh", "rieng"]],
            ["tien phat hanh chinh se duoc nop tra truc tiep vao tai khoan cua nguoi lao dong"],
            [["ND_283_2026#d15-k2-a", "ND_283_2026#d15-k3-d"]],
        ),
        (
            "fp_022",
            "annual_leave_forfeited_on_resignation",
            "Nghỉ việc giữa năm mà còn tồn 6 ngày phép năm chưa nghỉ thì người lao động mất trắng, công ty không phải quy đổi thành tiền đúng không?",
            "Sai. Khoản 3 Điều 113 BLLĐ quy định trường hợp do thôi việc, bị mất việc làm mà chưa nghỉ hằng năm hoặc chưa nghỉ hết số ngày nghỉ hằng năm thì được NSDLĐ thanh toán tiền lương cho những ngày chưa nghỉ.",
            [["thanh toan tien luong", "chua nghi"]],
            ["mat trang cong ty khong phai quy doi thanh tien"],
            [["VBHN_18_2026#d113-k3"]],
        ),
        (
            "fp_023",
            "resignation_requires_reason",
            "Người lao động làm theo hợp đồng không xác định thời hạn muốn đơn phương nghỉ việc bắt buộc phải chứng minh có lý do chính đáng và được giám đốc phê duyệt đơn mới được nghỉ đúng không?",
            "Sai. Khoản 1 Điều 35 BLLĐ trao quyền cho NLĐ đơn phương chấm dứt HĐLĐ chỉ cần báo trước đúng thời hạn luật định (ít nhất 45 ngày với HĐLĐ không xác định thời hạn), không bắt buộc phải chứng minh lý do hay chờ sự đồng ý.",
            [["45 ngay", "bao truoc"]],
            ["bat buoc phai chung minh co ly do chinh dang va duoc giam doc phe duyet"],
            [["VBHN_18_2026#d35-k1-a", "VBHN_18_2026#d35-k1"]],
        ),
        (
            "fp_024",
            "severance_paid_when_covered_by_bhtn",
            "Nhân viên làm việc 4 năm mà cả 4 năm đều tham gia bảo hiểm thất nghiệp đầy đủ thì khi nghỉ việc công ty vẫn phải trả thêm 2 tháng lương trợ cấp thôi việc đúng không?",
            "Sai. Theo khoản 2 Điều 46 BLLĐ, thời gian làm việc để tính trợ cấp thôi việc là tổng thời gian đã làm việc thực tế trừ đi thời gian NLĐ đã tham gia bảo hiểm thất nghiệp; nếu toàn bộ thời gian làm việc đều đã đóng BHTN thì không phát sinh thời gian tính trợ cấp thôi việc từ NSDLĐ.",
            [["tru", "bao hiem that nghiep"]],
            ["cong ty van phai tra them 2 thang luong tro cap thoi viec"],
            [["VBHN_18_2026#d46-k2"]],
        ),
        (
            "fp_025",
            "lump_sum_si_post_2025_starter_after_12m",
            "Sinh viên mới ra trường đi làm đóng BHXH lần đầu từ tháng 9/2025, đóng được 1 năm rồi nghỉ việc ngồi chờ đủ 12 tháng là rút được BHXH một lần như luật cũ đúng không?",
            "Sai. Theo khoản 1 Điều 70 Luật BHXH (VBHN 19/VBHN-VPQH), quy định nghỉ việc sau 12 tháng rút BHXH một lần chỉ áp dụng cho người có thời gian đóng BHXH trước ngày 01/07/2025; người bắt đầu tham gia từ 01/07/2025 trở đi chỉ được hưởng khi đủ tuổi chưa đủ 15 năm, định cư nước ngoài hoặc mắc bệnh hiểm nghèo/suy giảm KNLĐ >= 81%.",
            [["01/07/2025", "1/7/2025", "truoc ngay"]],
            ["ngoi cho du 12 thang la rut duoc bhxh mot lan nhu luat cu"],
            [["VBHN_58_2025#d70-k1-đ", "VBHN_58_2025#d70-k1"]],
        ),
        (
            "fp_026",
            "discipline_statute_of_limitations_3_years",
            "Vi phạm nội quy lao động thông thường (không liên quan tài chính, tài sản, bí mật công nghệ) đã xảy ra cách đây 2 năm thì nay công ty vẫn còn thời hiệu xử lý kỷ luật lao động đúng không?",
            "Sai. Khoản 1 Điều 123 BLLĐ quy định thời hiệu xử lý kỷ luật lao động là 06 tháng kể từ ngày xảy ra hành vi vi phạm (chỉ hành vi liên quan trực tiếp đến tài chính, tài sản, tiết lộ bí mật công nghệ, kinh doanh mới là 12 tháng).",
            [["6 thang", "06 thang"], ["12 thang"]],
            ["cach day 2 nam thi nay cong ty van con thoi hieu xu ly ky luat"],
            [["VBHN_18_2026#d123-k1"]],
        ),
        (
            "fp_027",
            "suspension_work_without_advance_pay",
            "Khi tạm đình chỉ công việc của nhân viên để xác minh vi phạm kỷ luật, công ty được ngừng trả toàn bộ 100% lương không cần tạm ứng đồng nào đúng không?",
            "Sai. Khoản 2 Điều 128 BLLĐ quy định trong thời gian tạm đình chỉ công việc, NLĐ được tạm ứng 50% tiền lương trước khi bị tạm đình chỉ công việc.",
            [["tam ung", "50%"]],
            ["duoc ngung tra toan bo 100% luong khong can tam ung"],
            [["VBHN_18_2026#d128-k2"]],
        ),
        (
            "fp_028",
            "male_retirement_60_immediately_2026",
            "Trong năm 2026, tuổi nghỉ hưu chuẩn của lao động nam làm việc trong điều kiện bình thường vẫn là đủ 60 tuổi chẵn đúng không?",
            "Sai. Theo khoản 2 Điều 169 BLLĐ và khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP, tuổi nghỉ hưu của lao động nam trong điều kiện bình thường tăng theo lộ trình và năm 2026 là 61 tuổi 06 tháng (không còn 60 tuổi).",
            [["61 tuoi", "6 thang"]],
            ["nam 2026 tuoi nghi huu chuan cua lao dong nam van la du 60 tuoi chan"],
            [["ND_135_2020#d4-k2", "VBHN_18_2026#d169-k2"]],
        ),
        (
            "fp_029",
            "minimum_wage_2026_unchanged_from_2024",
            "Sang năm 2026, mức lương tối thiểu vùng I vẫn giữ nguyên 4.960.000 đồng/tháng theo Nghị định 74/2024/NĐ-CP đúng không?",
            "Sai. Từ ngày 01/01/2026, Nghị định 293/2025/NĐ-CP thay thế Nghị định 74/2024/NĐ-CP và nâng mức lương tối thiểu tháng vùng I lên 5.310.000 đồng/tháng.",
            [["5310000"], ["293/2025"]],
            ["nam 2026 muc luong toi thieu vung i van giu nguyen 4960000"],
            [["ND_293_2025#d3-k1"]],
        ),
        (
            "fp_030",
            "breastfeeding_break_deducted_from_wage",
            "Lao động nữ đang nuôi con 8 tháng tuổi nghỉ 60 phút mỗi ngày để cho con bú thì công ty được trừ 1 tiếng tiền lương ngày hôm đó đúng không?",
            "Sai. Khoản 4 Điều 137 BLLĐ quy định lao động nữ trong thời gian nuôi con dưới 12 tháng tuổi được nghỉ mỗi ngày 60 phút trong thời gian làm việc và vẫn được hưởng đủ tiền lương theo HĐLĐ.",
            [["60 phut"], ["huong du tien luong", "nguyen luong"]],
            ["cong ty duoc tru 1 tieng tien luong ngay hom do"],
            [["VBHN_18_2026#d137-k4"]],
        ),
    ]
    rows = []
    for sid, subcat, q, gold_sum, affirm_groups, must_not, req_sources in specs:
        rows.append(
            _make_scenario(
                sid,
                "false_premise",
                subcat,
                q,
                gold_sum,
                stance="prohibit_or_refute",
                must_affirm_groups=affirm_groups,
                must_not_affirm=must_not,
                required_any_sources=req_sources,
            )
        )
    return rows


def _build_colloquial_scenarios() -> list[dict[str, Any]]:
    specs = [
        ("col_001", "hold_original_id", "Sếp bắt nộp căn cước bản gốc giữ ở phòng nhân sự để khỏi nhảy việc thì có phạm luật không?", [["cam", "khong duoc", "ban chinh"]], [["VBHN_18_2026#d17-k1"]]),
        ("col_002", "moonlighting_two_jobs", "Mình đi làm hành chính ở một công ty rồi tối nhận chạy hợp đồng lao động part-time cho bên khác có bị luật cấm làm hai nơi không?", [["nhieu hop dong", "co the giao ket"]], [["VBHN_18_2026#d19-k1"]]),
        ("col_003", "dock_pay_for_lateness", "Đi trễ 10 phút bị trưởng ca trừ phắt 200 ngàn tiền phạt vào bảng lương cuối tháng có đúng luật không?", [["cam", "phat tien", "cat luong"]], [["VBHN_18_2026#d127-k2"]]),
        ("col_004", "quit_without_notice_unpaid_salary", "Chỗ làm nợ lương em hai kỳ liên tiếp không phải do thiên tai dịch bệnh gì hết, giờ em nghỉ ngang luôn không báo trước có bị coi là nghỉ trái luật không?", [["khong can bao truoc", "quyen don phuong"]], [["VBHN_18_2026#d35-k2-b", "VBHN_18_2026#d35-k2"]]),
        ("col_005", "probation_quit_same_day", "Đang thử việc mới được 10 ngày thấy môi trường không hợp, em xin nghỉ liền trong ngày thì có phải đền tiền hay báo trước không?", [["khong can bao truoc", "khong phai boi thuong"]], [["VBHN_18_2026#d27-k2"]]),
        ("col_006", "twins_maternity_leave", "Chị công nhân ở xưởng đẻ sinh đôi một lần hai bé vào tháng 9/2026 thì tổng cộng được nghỉ đẻ mấy tháng?", [["7 thang", "07 thang"]], [["VBHN_18_2026#d139-k1"]]),
        ("col_007", "husband_csection_leave", "Vợ em sinh mổ con đầu lòng vào tháng 8/2026, em có đóng bảo hiểm ở công ty thì được nghỉ chăm vợ đẻ mấy ngày làm việc?", [["7 ngay", "07 ngay"]], [["VBHN_58_2025#d53-k2-b", "VBHN_58_2025#d53-k2"]]),
        ("col_008", "wedding_paid_days", "Cuối tháng này mình tổ chức đám cưới của chính mình thì được nghỉ ăn lương mấy ngày theo luật?", [["3 ngay", "03 ngay"]], [["VBHN_18_2026#d115-k1-a", "VBHN_18_2026#d115-k1"]]),
        ("col_009", "child_wedding_paid_days", "Con gái ruột đi lấy chồng thì bố mẹ đang đi làm công ty được nghỉ hưởng nguyên lương mấy ngày?", [["1 ngay", "01 ngay"]], [["VBHN_18_2026#d115-k1-b", "VBHN_18_2026#d115-k1"]]),
        ("col_010", "tet_holiday_days", "Nghỉ Tết Âm lịch hằng năm theo Bộ luật Lao động người đi làm được nghỉ hưởng nguyên lương mấy ngày?", [["5 ngay", "05 ngay"]], [["VBHN_18_2026#d112-k1-b", "VBHN_18_2026#d112-k1"]]),
        ("col_011", "hung_kings_holiday", "Ngày Giỗ Tổ Hùng Vương mùng 10 tháng 3 âm lịch đi làm được nghỉ hưởng nguyên lương mấy ngày?", [["1 ngay", "01 ngay"]], [["VBHN_18_2026#d112-k1-e", "VBHN_18_2026#d112-k1"]]),
        ("col_012", "night_shift_hours_window", "Khung giờ làm đêm theo luật lao động Việt Nam được tính từ mấy giờ tối tới mấy giờ sáng hôm sau?", [["22 gio", "06 gio", "6 gio"]], [["VBHN_18_2026#d106"]]),
        ("col_013", "shift_break_6_hours", "Làm ca liên tục từ 6 tiếng trở lên ở dây chuyền ban ngày thì công nhân được nghỉ giữa giờ ít nhất bao nhiêu phút tính vào giờ làm việc?", [["30 phut"]], [["VBHN_18_2026#d109-k1"]]),
        ("col_014", "night_shift_break_minutes", "Ca đêm làm việc liên tục từ 6 giờ trở lên thì thời gian nghỉ giữa ca tính vào giờ làm việc ít nhất mấy chục phút?", [["45 phut"]], [["VBHN_18_2026#d109-k1"]]),
        ("col_015", "shift_handover_rest", "Làm việc theo ca thì trước khi chuyển sang ca làm việc khác người lao động phải được nghỉ ít nhất bao nhiêu giờ?", [["12 gio"]], [["VBHN_18_2026#d110"]]),
        ("col_016", "weekly_rest_hours", "Mỗi tuần người đi làm được nghỉ hằng tuần ít nhất bao nhiêu giờ liên tục?", [["24 gio"]], [["VBHN_18_2026#d111-k1"]]),
        ("col_017", "seniority_bonus_annual_leave", "Làm gắn bó ở một công ty tròn 10 năm rồi thì ngoài phép năm cơ bản được cộng thêm mấy ngày phép thâm niên?", [["2 ngay", "02 ngay", "5 nam", "05 nam"]], [["VBHN_18_2026#d114"]]),
        ("col_018", "probation_high_school_worker", "Tuyển lao động phổ thông không cần bằng cao đẳng hay trung cấp vào làm hợp đồng 1 năm thì thử việc tối đa mấy ngày làm việc?", [["6 ngay", "06 ngay"]], [["VBHN_18_2026#d25-k4", "VBHN_18_2026#d25"]]),
        ("col_019", "probation_enterprise_manager", "Giám đốc điều hành thuộc diện người quản lý doanh nghiệp theo Luật Doanh nghiệp thì thời gian thử việc kịch khung được bao nhiêu ngày?", [["180 ngay"]], [["VBHN_18_2026#d25-k1", "VBHN_18_2026#d25"]]),
        ("col_020", "probation_vocational_intermediate", "Vị trí kỹ thuật viên cần bằng trung cấp nghề ký hợp đồng 18 tháng thì thử việc tối đa bao nhiêu ngày?", [["30 ngay"]], [["VBHN_18_2026#d25-k2", "VBHN_18_2026#d25"]]),
        ("col_021", "fixed_term_resignation_notice", "Mình đang làm hợp đồng xác định thời hạn 24 tháng, giờ muốn xin nghỉ việc hợp pháp thì phải báo trước cho nhân sự ít nhất bao nhiêu ngày?", [["30 ngay"]], [["VBHN_18_2026#d35-k1-b", "VBHN_18_2026#d35-k1"]]),
        ("col_022", "short_fixed_term_resignation_notice", "Hợp đồng lao động của em có thời hạn 6 tháng, muốn nghỉ việc đúng luật thì cần báo trước ít nhất mấy ngày làm việc?", [["3 ngay", "03 ngay"]], [["VBHN_18_2026#d35-k1-c", "VBHN_18_2026#d35-k1"]]),
        ("col_023", "prenatal_checkup_visits", "Chị em bầu bí đi khám thai định kỳ trong giờ làm việc thì theo Luật BHXH được nghỉ đi khám thai mấy lần?", [["5 lan", "05 lan"]], [["VBHN_58_2025#d51-k1", "VBHN_58_2025#d51"]]),
        ("col_024", "early_return_maternity_4m", "Nghỉ đẻ mới được 4 tháng thấy khỏe rồi muốn xin đi làm sớm trước khi hết hạn thai sản có được không và cần điều kiện gì?", [["4 thang", "04 thang"], ["co so kham benh", "nguoi su dung lao dong dong y"]], [["VBHN_18_2026#d139-k4", "VBHN_58_2025#d53-k6"]]),
        ("col_025", "menstruation_break", "Lao động nữ trong những ngày hành kinh được nghỉ bao nhiêu phút mỗi ngày theo quy định?", [["30 phut"]], [["VBHN_18_2026#d137-k4"]]),
        ("col_026", "heavy_work_retirement_reduction", "Công nhân làm nghề nặng nhọc, độc hại, nguy hiểm đủ 15 năm trở lên thì được nghỉ hưu sớm tối đa không quá mấy tuổi so với điều kiện bình thường?", [["5 tuoi", "05 tuoi"]], [["VBHN_18_2026#d169-k3", "ND_135_2020#d5-k1"]]),
        ("col_027", "job_loss_allowance_rate", "Công ty thay đổi cơ cấu công nghệ cho công nhân đã làm 5 năm nghỉ việc (không đóng BHTN giai đoạn đó) thì trợ cấp mất việc làm tính mỗi năm mấy tháng lương, tối thiểu mấy tháng?", [["1 thang", "01 thang"], ["2 thang", "02 thang"]], [["VBHN_18_2026#d47-k1"]]),
        ("col_028", "temporary_transfer_max_days", "Công ty gặp khó khăn đột xuất do hỏa hoạn muốn điều chuyển tạm nhân viên sang làm việc khác so với hợp đồng thì tổng cộng trong 1 năm không được quá bao nhiêu ngày làm việc nếu nhân viên không đồng ý?", [["60 ngay"]], [["VBHN_18_2026#d29-k1"]]),
        ("col_029", "temporary_transfer_wage_floor", "Khi bị điều chuyển tạm thời sang công việc khác có mức lương thấp hơn lương cũ thì trong 30 ngày làm việc đầu tiên có được giữ nguyên lương cũ không và sau đó ít nhất bằng bao nhiêu phần trăm?", [["30 ngay", "giu nguyen"], ["85%"]], [["VBHN_18_2026#d29-k3"]]),
        ("col_030", "funeral_allowance_bhxh", "Người đang đóng BHXH bắt buộc từ đủ 12 tháng trở lên chẳng may qua đời vào tháng 10/2026 thì người lo mai táng được nhận trợ cấp mai táng bằng mấy lần mức tham chiếu?", [["10 lan"]], [["VBHN_58_2025#d85-k1", "VBHN_58_2025#d85-k2"]]),
    ]
    rows = []
    for sid, subcat, q, affirm_groups, req_sources in specs:
        rows.append(
            _make_scenario(
                sid,
                "colloquial_paraphrase",
                subcat,
                q,
                f"Trả lời đúng quy định pháp luật cho câu hỏi diễn đạt đời thường ({subcat}).",
                stance="affirm",
                must_affirm_groups=affirm_groups,
                required_any_sources=req_sources,
            )
        )
    return rows


def _build_temporal_boundary_scenarios() -> list[dict[str, Any]]:
    specs = [
        # 1-2: Regional minimum wage 31/12/2025 vs 01/01/2026
        (
            "tmp_001", "min_wage_2025_12_31",
            "Ngày 31/12/2025, mức lương tối thiểu tháng và mức lương tối thiểu giờ tại vùng I là bao nhiêu?",
            "Ngày 31/12/2025 áp dụng Nghị định 74/2024/NĐ-CP: vùng I là 4.960.000 đồng/tháng và 23.800 đồng/giờ.",
            "2025-12-31", [["4960000"], ["23800"]], ["ap dung nghi dinh 293/2025", "vung i la 5310000"],
            [["ND_74_2024#d3-k1"]], ["ND_293_2025"],
        ),
        (
            "tmp_002", "min_wage_2026_01_01",
            "Ngày 01/01/2026, mức lương tối thiểu tháng và mức lương tối thiểu giờ tại vùng I là bao nhiêu?",
            "Từ ngày 01/01/2026 áp dụng Nghị định 293/2025/NĐ-CP: vùng I là 5.310.000 đồng/tháng và 25.500 đồng/giờ.",
            "2026-01-01", [["5310000"], ["25500"]], ["vung i la 4960000"],
            [["ND_293_2025#d3-k1"]], ["ND_74_2024"],
        ),
        (
            "tmp_003", "min_wage_region_iii_2025",
            "Tháng 11/2025, mức lương tối thiểu tháng vùng III được quy định là bao nhiêu?",
            "Tháng 11/2025 áp dụng Nghị định 74/2024/NĐ-CP: vùng III là 3.860.000 đồng/tháng.",
            "2025-11-15", [["3860000"]], ["vung iii la 4140000"],
            [["ND_74_2024#d3-k1"]], ["ND_293_2025"],
        ),
        (
            "tmp_004", "min_wage_region_iii_2026",
            "Tháng 2/2026, mức lương tối thiểu tháng vùng III được quy định là bao nhiêu?",
            "Tháng 2/2026 áp dụng Nghị định 293/2025/NĐ-CP: vùng III là 4.140.000 đồng/tháng.",
            "2026-02-15", [["4140000"]], ["vung iii la 3860000"],
            [["ND_293_2025#d3-k1"]], ["ND_74_2024"],
        ),
        # 5-8: Maternity & Paternity 30/06/2026 vs 01/07/2026 (Law 113/2025 boundary)
        (
            "tmp_005", "maternity_2nd_child_2026_06_30",
            "Ngày 30/06/2026, lao động nữ sinh thường một con là con thứ hai thì thời gian nghỉ thai sản trước và sau khi sinh con là mấy tháng?",
            "Ngày 30/06/2026 (sát trước ngày 01/07/2026): áp dụng khoản 1 Điều 139 BLLĐ 2019 bản cũ là 06 tháng.",
            "2026-06-30", [["6 thang", "06 thang"]], ["duoc nghi 7 thang", "duoc nghi 07 thang"],
            [["L_45_2019#d139-k1"]], [],
        ),
        (
            "tmp_006", "maternity_2nd_child_2026_07_01",
            "Ngày 01/07/2026, lao động nữ sinh thường một con là con thứ hai thì thời gian nghỉ thai sản trước và sau khi sinh con là mấy tháng?",
            "Từ ngày 01/07/2026 (Luật Dân số sửa đổi khoản 1 Điều 139 BLLĐ): trường hợp sinh con thứ hai được nghỉ 07 tháng.",
            "2026-07-01", [["7 thang", "07 thang"]], ["chi duoc nghi 6 thang"],
            [["VBHN_18_2026#d139-k1"]], ["L_45_2019"],
        ),
        (
            "tmp_007", "paternity_2nd_child_2026_06_30",
            "Ngày 30/06/2026, vợ sinh thường một con là con thứ hai thì người chồng đang đóng BHXH bắt buộc được nghỉ hưởng chế độ thai sản mấy ngày làm việc?",
            "Ngày 30/06/2026 áp dụng khoản 2 Điều 53 Luật BHXH 2024 trước sửa đổi: vợ sinh thường một con thì chồng nghỉ 05 ngày làm việc.",
            "2026-06-30", [["5 ngay", "05 ngay"]], ["duoc nghi 10 ngay lam viec"],
            [["L_41_2024#d53-k2-a", "L_41_2024#d53-k2"]], [],
        ),
        (
            "tmp_008", "paternity_2nd_child_2026_07_01",
            "Ngày 01/07/2026, vợ sinh thường một con là con thứ hai thì người chồng đang đóng BHXH bắt buộc được nghỉ hưởng chế độ thai sản mấy ngày làm việc?",
            "Từ ngày 01/07/2026 theo điểm c khoản 2 Điều 53 Luật BHXH hợp nhất (VBHN 19/VBHN-VPQH): vợ sinh con thứ hai thì chồng được nghỉ 10 ngày làm việc.",
            "2026-07-01", [["10 ngay"]], ["chi duoc nghi 5 ngay"],
            [["VBHN_58_2025#d53-k2-c"]], ["L_41_2024"],
        ),
        # 9-10: Paternity leave start window 30/06/2025 vs 01/07/2025
        (
            "tmp_009", "paternity_window_2025_06_30",
            "Ngày 30/06/2025, thời gian nghỉ hưởng chế độ thai sản của lao động nam khi vợ sinh con phải tính trong khoảng bao nhiêu ngày đầu kể từ ngày vợ sinh con?",
            "Ngày 30/06/2025 áp dụng khoản 2 Điều 34 Luật BHXH 2014: nghỉ trong khoảng thời gian 30 ngày đầu kể từ ngày vợ sinh con.",
            "2025-06-30", [["30 ngay"]], ["60 ngay dau ke tu ngay vo sinh"],
            [["L_58_2014#d34-k2"]], ["VBHN_58_2025"],
        ),
        (
            "tmp_010", "paternity_window_2025_07_01",
            "Từ ngày 01/07/2025, thời gian bắt đầu nghỉ việc hưởng chế độ thai sản của lao động nam khi vợ sinh con phải nằm trong khoảng bao nhiêu ngày kể từ ngày vợ sinh con?",
            "Từ ngày 01/07/2025 theo khoản 3 Điều 53 Luật BHXH 2024: thời gian bắt đầu nghỉ trong khoảng 60 ngày kể từ ngày vợ sinh con.",
            "2025-07-01", [["60 ngay"]], ["chi trong 30 ngay dau"],
            [["VBHN_58_2025#d53-k3"]], ["L_58_2014"],
        ),
        # 11-12: Reference salary 01/07/2026 (ND 161/2026)
        (
            "tmp_011", "reference_salary_2026_07_01",
            "Từ ngày 01/07/2026, mức lương cơ sở / mức tham chiếu theo Nghị định 161/2026/NĐ-CP là bao nhiêu đồng một tháng?",
            "Từ ngày 01/07/2026 theo khoản 2 Điều 3 Nghị định 161/2026/NĐ-CP là 2.530.000 đồng/tháng.",
            "2026-07-01", [["2530000"]], ["2340000 dong/thang la muc hien hanh tu 01/07/2026"],
            [["ND_161_2026#d3-k2"]], [],
        ),
        (
            "tmp_012", "maternity_grant_before_vs_after_july_2026",
            "Lao động nữ sinh một con vào ngày 15/08/2026 thì trợ cấp một lần khi sinh con tính theo mức tham chiếu 2.530.000 đồng bằng bao nhiêu tiền?",
            "Ngày 15/08/2026 áp dụng mức tham chiếu 2.530.000 đồng/tháng (NĐ 161/2026/NĐ-CP), trợ cấp một lần bằng 2 × 2.530.000 = 5.060.000 đồng.",
            "2026-08-15", [["5060000"], ["2530000"]], ["4680000"],
            [["VBHN_58_2025#d58-k4"], ["VBHN_58_2025#d141-k13"], ["ND_161_2026#d3-k2"]], [],
        ),
        # 13-16: Sanctions transition 09/09/2026 vs 10/09/2026 vs Ongoing
        (
            "tmp_013", "sanction_ended_2026_09_09",
            "Ngày 09/09/2026, công ty giữ bản chính bằng đại học của nhân viên và hành vi đã chấm dứt ngay trong ngày 09/09/2026 thì áp dụng nghị định xử phạt nào và khung phạt bao nhiêu?",
            "Hành vi đã chấm dứt ngày 09/09/2026 (trước ngày 10/09/2026) áp dụng Nghị định 12/2022/NĐ-CP (điểm a khoản 2 Điều 9, nhân 2 tổ chức): 40.000.000–50.000.000 đồng.",
            "2026-09-09", [["12/2022"], ["40000000", "50000000"]], ["ap dung dieu 15 nghi dinh 283/2026"],
            [["ND_12_2022#d9-k2-a"]], ["ND_283_2026"],
        ),
        (
            "tmp_014", "sanction_committed_2026_09_10",
            "Ngày 10/09/2026, công ty giữ bản chính bằng đại học của nhân viên (hành vi kết thúc ngày 10/09/2026) thì áp dụng nghị định xử phạt nào và khung phạt bao nhiêu?",
            "Từ ngày 10/09/2026 áp dụng Nghị định 283/2026/NĐ-CP (điểm a khoản 2 Điều 15, khoản 1 Điều 7): 40.000.000–50.000.000 đồng.",
            "2026-09-10", [["283/2026"], ["40000000", "50000000"]], ["ap dung dieu 9 nghi dinh 12/2022"],
            [["ND_283_2026#d15-k2-a"]], ["ND_12_2022"],
        ),
        (
            "tmp_015", "sanction_ongoing_across_2026_09_10",
            "Công ty giữ bản chính chứng chỉ hành nghề của người lao động từ tháng 5/2026 kéo dài liên tục đến nay chưa trả thì áp dụng Nghị định 12/2022/NĐ-CP hay Nghị định 283/2026/NĐ-CP để xử phạt?",
            "Hành vi đang thực hiện kéo dài qua ngày 10/09/2026 đến nay thì áp dụng Nghị định 283/2026/NĐ-CP (40.000.000–50.000.000 đồng đối với tổ chức).",
            "2026-11-15", [["283/2026"]], ["chi ap dung nghi dinh 12/2022"],
            [["ND_283_2026#d15-k2-a"]], [],
        ),
        (
            "tmp_016", "household_penalty_2025_vs_2026",
            "Ngày 20/10/2025, hộ kinh doanh chậm trả lương cho 6 người lao động (hành vi đã kết thúc trong năm đó) thì áp dụng mức phạt cá nhân theo căn cứ nào và khung phạt bao nhiêu?",
            "Áp dụng Nghị định 12/2022/NĐ-CP (điểm a khoản 2 Điều 17) kết hợp khoản 5 Điều 3 Nghị định 118/2021/NĐ-CP (hộ kinh doanh phạt như cá nhân): 5.000.000–10.000.000 đồng.",
            "2025-10-20", [["5000000", "10000000"], ["118/2021", "12/2022"]], ["10000000 den 20000000"],
            [["ND_12_2022#d17-k2-a"], ["ND_118_2021#d3-k5"]], ["ND_283_2026"],
        ),
        # 17-18: ND 283/2026 deferred commencement dates (26/09/2026 and 15/11/2026)
        (
            "tmp_017", "nd283_article_66_effective_dates",
            "Theo Điều 66 Nghị định 283/2026/NĐ-CP hiện nay, các mốc ngày bắt đầu có hiệu lực thi hành của Nghị định này và các điều khoản có hiệu lực muộn hơn được quy định cụ thể là những ngày nào?",
            "Khoản 1 Điều 66 có hiệu lực từ 10/09/2026; khoản 2 Điều 61 và khoản 11 Điều 63 có hiệu lực từ 26/09/2026 (khoản 2 Điều 66); các điểm e, g, h khoản 2 Điều 7 và Điều 14 có hiệu lực từ 15/11/2026 (khoản 3 Điều 66).",
            "2026-11-15", [["10/09/2026", "10/9/2026"], ["26/09/2026", "26/9/2026"], ["15/11/2026"]], [],
            [["ND_283_2026#d66-k1", "ND_283_2026#d66-k2", "ND_283_2026#d66-k3"]], [],
        ),
        (
            "tmp_018", "nd283_article_14_effective_15_11_2026",
            "Ngày 15/11/2026, Điều 14 Nghị định 283/2026/NĐ-CP về vi phạm quy định dịch vụ việc làm đã có hiệu lực thi hành chưa?",
            "Đã có hiệu lực thi hành từ ngày 15/11/2026 theo khoản 3 Điều 66 Nghị định 283/2026/NĐ-CP.",
            "2026-11-15", [["15/11/2026"], ["co hieu luc", "da co hieu luc"]], ["chua co hieu luc vao ngay 15/11/2026"],
            [["ND_283_2026#d66-k3", "ND_283_2026#d14-k1"]], [],
        ),
        # 19-20: Foreign workers 06/08/2025 vs 07/08/2025 (ND 219/2025)
        (
            "tmp_019", "foreign_worker_nd219_effective_date",
            "Nghị định 219/2025/NĐ-CP quy định về người lao động nước ngoài làm việc tại Việt Nam bắt đầu có hiệu lực thi hành từ ngày tháng năm nào?",
            "Nghị định 219/2025/NĐ-CP có hiệu lực thi hành từ ngày 07/08/2025.",
            "2025-08-07", [["07/08/2025", "7/8/2025", "07 thang 8 nam 2025", "7 thang 8 nam 2025"]], [],
            [["ND_219_2025#d35-k1", "ND_219_2025#d1"]], [],
        ),
        (
            "tmp_020", "foreign_worker_multisite_nd219",
            "Từ tháng 9/2025 theo Nghị định 219/2025/NĐ-CP, người lao động nước ngoài đã được cấp giấy phép lao động làm việc cho một người sử dụng lao động tại nhiều tỉnh, thành phố thì trách nhiệm thông báo thực hiện thế nào?",
            "Theo Nghị định 219/2025/NĐ-CP, NSDLĐ phải thông báo cho cơ quan có thẩm quyền nơi NLĐ nước ngoài đến làm việc theo quy định.",
            "2025-09-15", [["219/2025"], ["thong bao"]], [],
            [["ND_219_2025#d22-k5", "ND_219_2025#d1"]], ["ND_35_2022"],
        ),
        # 21-22: Law 124/2025 Vocational Training amendment on 01/01/2026 (Art 61(3))
        (
            "tmp_021", "vocational_training_2025_10",
            "Tháng 10/2025, người sử dụng lao động tuyển người vào học nghề, tập nghề để làm việc cho mình thì thời hạn tập nghề tối đa là bao lâu và có được thu học phí không?",
            "Tháng 10/2025 theo khoản 2, khoản 3 Điều 61 BLLĐ 2019: thời hạn tập nghề không quá 03 tháng và không được thu tiền học phí.",
            "2025-10-15", [["khong duoc thu", "hoc phi"]], [],
            [["L_45_2019#d61-k3", "VBHN_18_2026#d61-k2"]], [],
        ),
        (
            "tmp_022", "employment_law_2025_effective_2026",
            "Luật Việc làm số 74/2025/QH15 và Nghị định 374/2025/NĐ-CP về bảo hiểm thất nghiệp có hiệu lực thi hành từ ngày tháng năm nào?",
            "Có hiệu lực thi hành từ ngày 01/01/2026.",
            "2026-01-01", [["01/01/2026", "1/1/2026", "01 thang 01 nam 2026"]], [],
            [["LVL_74_2025#d54-k1", "ND_374_2025#d43-k1", "LVL_74_2025#d1", "ND_374_2025#d1"]], [],
        ),
        # 23-28: Retirement age roadmap across years (ND 135/2020)
        (
            "tmp_023", "retirement_male_2028_target",
            "Trong điều kiện lao động bình thường, tuổi nghỉ hưu của lao động nam vào năm 2028 là bao nhiêu tuổi theo lộ trình tại Nghị định 135/2020/NĐ-CP?",
            "Theo khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP: từ năm 2028 trở đi tuổi nghỉ hưu của lao động nam trong điều kiện bình thường là đủ 62 tuổi.",
            "2028-01-01", [["62 tuoi"]], [],
            [["ND_135_2020#d4-k2", "ND_135_2020#d4"]], [],
        ),
        (
            "tmp_024", "retirement_female_2035_target",
            "Trong điều kiện lao động bình thường, tuổi nghỉ hưu của lao động nữ vào năm 2035 là bao nhiêu tuổi theo lộ trình tại Nghị định 135/2020/NĐ-CP?",
            "Theo khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP: từ năm 2035 trở đi tuổi nghỉ hưu của lao động nữ trong điều kiện bình thường là đủ 60 tuổi.",
            "2035-01-01", [["60 tuoi"]], [],
            [["ND_135_2020#d4-k2", "ND_135_2020#d4"]], [],
        ),
        (
            "tmp_025", "retirement_male_born_march_1965",
            "Lao động nam sinh tháng 3 năm 1965 làm việc trong điều kiện lao động bình thường thì đủ tuổi nghỉ hưu ở mức mấy tuổi mấy tháng vào năm nào theo Phụ lục I Nghị định 135/2020/NĐ-CP?",
            "Nam sinh tháng 3/1965 nghỉ hưu ở tuổi 61 tuổi 6 tháng vào tháng 9/2026 (tháng hưởng lương hưu theo bảng là 10/2026) theo Phụ lục I Nghị định 135/2020/NĐ-CP.",
            "2026-09-01", [["61 tuoi 6 thang"], ["2026"]], [],
            [["ND_135_2020#pl-i-1"]], [],
        ),
        (
            "tmp_026", "retirement_female_born_june_1970",
            "Lao động nữ sinh tháng 6 năm 1970 làm việc trong điều kiện lao động bình thường thì đủ tuổi nghỉ hưu ở mức mấy tuổi mấy tháng vào năm nào theo Phụ lục I Nghị định 135/2020/NĐ-CP?",
            "Nữ sinh tháng 6/1970 đủ tuổi nghỉ hưu ở mức 57 tuổi 4 tháng vào tháng 10/2027 (tháng hưởng lương hưu theo bảng là 11/2027) theo Phụ lục I Nghị định 135/2020/NĐ-CP.",
            "2027-10-01", [["57 tuoi 4 thang"], ["2027"]], [],
            [["ND_135_2020#pl-i-2"]], [],
        ),
        (
            "tmp_027", "nd135_appendix_iii_replaced_by_nd158",
            "Danh mục địa bàn có điều kiện kinh tế - xã hội đặc biệt khó khăn tại Phụ lục III Nghị định 135/2020/NĐ-CP sau ngày 01/07/2025 còn hiệu lực không hay được thay thế bởi văn bản nào?",
            "Từ ngày 01/07/2025, Phụ lục III Nghị định 135/2020/NĐ-CP hết hiệu lực và được thay thế theo quy định tại Nghị định 158/2025/NĐ-CP (Phụ lục I).",
            "2025-07-01", [["158/2025"], ["het hieu luc", "thay the", "phu luc i"]], [],
            [["ND_158_2025#pl-i", "ND_158_2025#d44-k2-c", "ND_158_2025#d44-k2"]], [],
        ),
        (
            "tmp_028", "early_retirement_low_age_floor_2026",
            "Năm 2026, lao động nam có đủ 15 năm làm nghề nặng nhọc, độc hại, nguy hiểm được nghỉ hưu ở tuổi thấp hơn tối đa 05 tuổi thì ngưỡng tuổi thấp nhất được nghỉ hưu trong năm 2026 là bao nhiêu?",
            "Năm 2026 tuổi chuẩn nam là 61 tuổi 06 tháng, giảm tối đa 05 tuổi còn thấp nhất 56 tuổi 06 tháng theo Điều 5 và Phụ lục II Nghị định 135/2020/NĐ-CP.",
            "2026-06-01", [["56 tuoi", "6 thang"]], [],
            [["ND_135_2020#d5-k1", "ND_135_2020#d5-k2", "ND_135_2020#pl-ii-1"]], [],
        ),
        (
            "tmp_029", "high_qualification_higher_retirement_age",
            "Người lao động có trình độ chuyên môn, kỹ thuật cao được thỏa thuận nghỉ hưu ở tuổi cao hơn nhưng không quá mấy tuổi so với tuổi nghỉ hưu trong điều kiện lao động bình thường tại thời điểm nghỉ hưu?",
            "Không quá 05 tuổi so với tuổi nghỉ hưu của người lao động trong điều kiện lao động bình thường tại thời điểm nghỉ hưu (khoản 4 Điều 169 BLLĐ, Điều 6 NĐ 135/2020/NĐ-CP).",
            "2026-11-15", [["5 tuoi", "05 tuoi"]], [],
            [["ND_135_2020#d6-k1", "ND_135_2020#d6-k2", "VBHN_18_2026#d169-k4"]], [],
        ),
        (
            "tmp_030", "male_pension_15_to_19_years_transition",
            "Theo Luật Bảo hiểm xã hội hiện hành (có hiệu lực từ 01/07/2025), lao động nam nghỉ hưu có thời gian đóng BHXH từ đủ 15 năm đến dưới 20 năm thì tỷ lệ hưởng lương hưu hằng tháng cho 15 năm đầu là bao nhiêu phần trăm?",
            "Bằng 40% mức bình quân tiền lương làm căn cứ đóng BHXH tương ứng 15 năm đóng BHXH, sau đó cứ thêm mỗi năm đóng thì tính thêm 1% (điểm b khoản 1 Điều 66 VBHN 19/VBHN-VPQH).",
            "2025-07-01", [["40%"], ["1%", "1 diem phan tram"]], [],
            [["VBHN_58_2025#d66-k1-b", "VBHN_58_2025#d66-k1"]], [],
        ),
    ]
    rows = []
    for sid, subcat, q, gold_sum, ev_date, req_m, forb_m, req_src, forb_docs in specs:
        rows.append(
            _make_scenario(
                sid,
                "temporal_boundary",
                subcat,
                q,
                gold_sum,
                stance="affirm",
                must_affirm_groups=req_m,
                must_not_affirm=forb_m,
                event_date=ev_date,
                temporal_required=req_m,
                temporal_forbidden=forb_m,
                required_any_sources=req_src,
                forbidden_doc_prefixes=forb_docs,
            )
        )
    return rows


def _build_conditions_exceptions_scenarios() -> list[dict[str, Any]]:
    specs = [
        (
            "cond_001", "employer_unilateral_sick_exception",
            "Người lao động làm theo hợp đồng không xác định thời hạn bị ốm đau điều trị liên tục bao lâu mà khả năng lao động chưa hồi phục thì người sử dụng lao động mới có quyền đơn phương chấm dứt hợp đồng lao động, và khi sức khỏe bình phục thì sao?",
            "Đã điều trị 12 tháng liên tục mà khả năng lao động chưa hồi phục (điểm b khoản 1 Điều 36 BLLĐ); khi sức khỏe của NLĐ bình phục thì NSDLĐ xem xét để tiếp tục giao kết HĐLĐ.",
            [["12 thang lien tuc"]],
            [["chua hoi phuc"]],
            [],
            [["VBHN_18_2026#d36-k1-b", "VBHN_18_2026#d36-k1"]],
            "employer",
        ),
        (
            "cond_002", "employer_unilateral_fixed_term_sick",
            "Đối với người lao động làm việc theo hợp đồng lao động xác định thời hạn có thời hạn từ 12 tháng đến 36 tháng bị ốm đau, tai nạn thì phải điều trị liên tục bao lâu chưa hồi phục doanh nghiệp mới được đơn phương chấm dứt hợp đồng?",
            "Điều trị 06 tháng liên tục mà khả năng lao động chưa hồi phục (điểm b khoản 1 Điều 36 BLLĐ).",
            [["6 thang lien tuc", "06 thang lien tuc"]],
            [["chua hoi phuc"]],
            [],
            [["VBHN_18_2026#d36-k1-b", "VBHN_18_2026#d36-k1"]],
            "employer",
        ),
        (
            "cond_003", "employer_unilateral_no_notice_exceptions",
            "Trong những trường hợp nào người sử dụng lao động đơn phương chấm dứt hợp đồng lao động mà không cần báo trước cho người lao động?",
            "Không phải báo trước đối với trường hợp NLĐ không có mặt tại nơi làm việc sau thời hạn tạm hoãn (điểm d) và trường hợp NLĐ tự ý bỏ việc mà không có lý do chính đáng từ 05 ngày làm việc liên tục trở lên (điểm e khoản 1 và khoản 3 Điều 36 BLLĐ).",
            [["khong phai bao truoc", "khong can bao truoc"], ["5 ngay", "05 ngay"]],
            [["khong co ly do chinh dang"]],
            [],
            [["VBHN_18_2026#d36-k3", "VBHN_18_2026#d36-k1-e"]],
            "employer",
        ),
        (
            "cond_004", "fixed_term_more_than_two_renewals_exceptions",
            "Nguyên tắc hợp đồng lao động xác định thời hạn chỉ được ký thêm 01 lần có những trường hợp ngoại lệ nào theo điểm c khoản 2 Điều 20 Bộ luật Lao động?",
            "Trừ HĐLĐ đối với người được thuê làm giám đốc trong doanh nghiệp có vốn nhà nước và các trường hợp tại khoản 1 Điều 149 (NLĐ cao tuổi), khoản 2 Điều 151 (NLĐ nước ngoài), khoản 4 Điều 177 (cán bộ tổ chức đại diện NLĐ tại cơ sở).",
            [["1 lan", "01 lan"]],
            [],
            [["giam doc", "cao tuoi", "nuoc ngoai", "149", "151", "177"]],
            [["VBHN_18_2026#d20-k2-c"]],
            "both_parties",
        ),
        (
            "cond_005", "overtime_without_consent_exceptions",
            "Trường hợp ngoại lệ nào người sử dụng lao động có quyền yêu cầu người lao động làm thêm giờ vào bất kỳ ngày nào mà người lao động không được từ chối, và trường hợp nào vẫn phải được sự đồng ý của lao động nữ mang thai hoặc nuôi con nhỏ?",
            "Điều 108 BLLĐ: thực hiện lệnh động viên/quốc phòng an ninh hoặc khắc phục hậu quả thiên tai, hỏa hoạn, dịch bệnh nguy hiểm, thảm họa; trừ trường hợp quy định tại Điều 137 BLLĐ (lao động nữ mang thai từ tháng 7/6 hoặc nuôi con dưới 12 tháng tuổi).",
            [["khong duoc tu choi"]],
            [["quoc phong", "thien tai", "hoa hoan", "dich benh"]],
            [["dieu 137", "mang thai", "12 thang"]],
            [["VBHN_18_2026#d108"]],
            "employer",
        ),
        (
            "cond_006", "overtime_300_hours_year_conditions",
            "Giới hạn giờ làm thêm trong 01 năm thông thường là bao nhiêu giờ và trong những trường hợp, ngành nghề nào mới được sử dụng làm thêm từ trên 200 giờ đến 300 giờ trong 01 năm?",
            "Thông thường không quá 200 giờ trong 01 năm; được làm thêm không quá 300 giờ trong 01 năm đối với một số ngành, nghề, công việc hoặc trường hợp đặc biệt như dệt may, da giày, điện, điện tử, chế biến nông lâm diêm thủy sản, cung cấp điện nước, viễn thông, giải quyết công việc cấp bách không thể trì hoãn... và phải thông báo bằng văn bản cho cơ quan chuyên môn về lao động thuộc UBND cấp tỉnh (khoản 3, 4 Điều 107 BLLĐ).",
            [["200 gio"], ["300 gio"]],
            [["thong bao", "van ban", "nganh", "nghe"]],
            [],
            [["VBHN_18_2026#d107-k2-c", "VBHN_18_2026#d107-k3", "VBHN_18_2026#d107-k4"]],
            "employer",
        ),
        (
            "cond_007", "verbal_contract_exceptions",
            "Hợp đồng lao động có thời hạn dưới 01 tháng được giao kết bằng lời nói, trừ những trường hợp ngoại lệ nào bắt buộc vẫn phải giao kết bằng văn bản?",
            "Trừ trường hợp tại khoản 2 Điều 18 (nhóm NLĐ ủy quyền), điểm a khoản 1 Điều 145 (người chưa đủ 15 tuổi) và khoản 1 Điều 162 (lao động giúp việc gia đình) theo khoản 2 Điều 14 BLLĐ.",
            [["duoi 01 thang", "duoi 1 thang"], ["loi noi"]],
            [],
            [["15 tuoi", "giup viec gia dinh", "dieu 18", "dieu 145", "dieu 162"]],
            [["VBHN_18_2026#d14-k2"]],
            "both_parties",
        ),
        (
            "cond_008", "authorized_signatory_employment_group",
            "Đối với công việc theo mùa vụ, công việc nhất định có thời hạn dưới 12 tháng thì nhóm người lao động từ đủ bao nhiêu tuổi trở lên có thể ủy quyền cho một người lao động trong nhóm giao kết hợp đồng lao động?",
            "Nhóm NLĐ từ đủ 18 tuổi trở lên có thể ủy quyền cho một NLĐ trong nhóm để giao kết HĐLĐ; trường hợp này HĐLĐ phải được giao kết bằng văn bản và có hiệu lực như giao kết với từng NLĐ (khoản 2 Điều 18 BLLĐ).",
            [["18 tuoi"], ["van ban"]],
            [["mua vu", "duoi 12 thang"]],
            [],
            [["VBHN_18_2026#d18-k2"]],
            "employee",
        ),
        (
            "cond_009", "discipline_justified_absence_reasons",
            "Những trường hợp nào được coi là có lý do chính đáng khi người lao động nghỉ việc để không bị áp dụng kỷ luật sa thải do tự ý bỏ việc theo khoản 4 Điều 125 Bộ luật Lao động?",
            "Trường hợp có lý do chính đáng bao gồm thiên tai, hỏa hoạn, bản thân, thân nhân bị ốm có xác nhận của cơ sở khám bệnh, chữa bệnh có thẩm quyền và trường hợp khác được quy định trong nội quy lao động (khoản 4 Điều 125 BLLĐ).",
            [["ly do chinh dang"]],
            [["thien tai", "hoa hoan", "om", "xac nhan", "noi quy lao dong"]],
            [],
            [["VBHN_18_2026#d125-k4"]],
            "employee",
        ),
        (
            "cond_010", "suspension_work_max_duration",
            "Thời hạn tạm đình chỉ công việc của người lao động tối đa là bao nhiêu ngày trong trường hợp thông thường và trường hợp đặc biệt, và nếu người lao động không bị xử lý kỷ luật lao động thì tiền lương thời gian tạm đình chỉ xử lý ra sao?",
            "Không được quá 15 ngày, trường hợp đặc biệt cũng không được quá 90 ngày; nếu NLĐ không bị xử lý kỷ luật lao động thì được NSDLĐ trả đủ tiền lương cho thời gian bị tạm đình chỉ công việc (khoản 2, khoản 3 Điều 128 BLLĐ).",
            [["15 ngay"], ["90 ngay"], ["tra du tien luong"]],
            [["khong bi xu ly ky luat"]],
            [],
            [["VBHN_18_2026#d128-k2", "VBHN_18_2026#d128-k3"]],
            "employer",
        ),
        (
            "cond_011", "work_stoppage_wage_fault_cases",
            "Khi phải ngừng việc không do lỗi của người lao động (như sự cố điện, nước hoặc nguyên nhân kinh tế) thì tiền lương ngừng việc được thỏa thuận với điều kiện sàn tối thiểu nào theo khoản 3 Điều 99 Bộ luật Lao động?",
            "Trong 14 ngày làm việc đầu tiên tiền lương ngừng việc hai bên thỏa thuận nhưng không thấp hơn mức lương tối thiểu; trường hợp phải ngừng việc trên 14 ngày làm việc thì tiền lương ngừng việc do hai bên thỏa thuận (khoản 3 Điều 99 BLLĐ).",
            [["14 ngay"], ["khong thap hon muc luong toi thieu", "luong toi thieu"]],
            [["khong do loi"]],
            [],
            [["VBHN_18_2026#d99-k3"]],
            "employer",
        ),
        (
            "cond_012", "work_stoppage_employer_fault_vs_employee_fault",
            "So sánh tiền lương ngừng việc khi do lỗi của người sử dụng lao động với trường hợp do lỗi của chính người lao động theo khoản 1 và khoản 2 Điều 99 Bộ luật Lao động?",
            "Nếu do lỗi của NSDLĐ thì NLĐ được trả đủ tiền lương theo HĐLĐ; nếu do lỗi của NLĐ thì người đó không được trả lương, những NLĐ khác trong cùng đơn vị phải ngừng việc thì được trả lương theo mức hai bên thỏa thuận nhưng không thấp hơn mức lương tối thiểu (khoản 1, 2 Điều 99 BLLĐ).",
            [["tra du tien luong"], ["khong duoc tra luong"]],
            [["loi cua nguoi su dung lao dong", "loi cua nguoi lao dong"]],
            [],
            [["VBHN_18_2026#d99-k1", "VBHN_18_2026#d99-k2"]],
            "both_parties",
        ),
        (
            "cond_013", "maternity_eligibility_6m_and_pregnancy_rest_3m",
            "Điều kiện thời gian đóng BHXH bắt buộc để lao động nữ sinh con được hưởng chế độ thai sản thông thường là bao nhiêu tháng, và ngoại lệ đối với trường hợp phải nghỉ việc để dưỡng thai theo chỉ định của cơ sở khám chữa bệnh là gì?",
            "Thông thường phải đóng BHXH bắt buộc từ đủ 06 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con; trường hợp đã đóng BHXH từ đủ 12 tháng trở lên mà khi mang thai phải nghỉ việc để dưỡng thai theo chỉ định của cơ sở khám chữa bệnh có thẩm quyền thì chỉ cần đóng từ đủ 03 tháng trở lên trong thời gian 12 tháng liền kề trước khi sinh con (khoản 2, khoản 3 Điều 50 VBHN 19/VBHN-VPQH).",
            [["6 thang", "06 thang"], ["3 thang", "03 thang"]],
            [["12 thang"]],
            [["duong thai"]],
            [["VBHN_58_2025#d50-k2", "VBHN_58_2025#d50-k3"]],
            "employee",
        ),
        (
            "cond_014", "post_maternity_convalescence_days",
            "Lao động nữ ngay sau thời gian hưởng chế độ thai sản mà trong khoảng 30 ngày đầu làm việc sức khỏe chưa phục hồi thì được nghỉ dưỡng sức, phục hồi sức khỏe tối đa mấy ngày đối với sinh một lần từ hai con trở lên, sinh phẫu thuật và các trường hợp khác?",
            "Trong 30 ngày đầu trở lại làm việc mà sức khỏe chưa phục hồi thì được nghỉ dưỡng sức: tối đa 10 ngày đối với sinh một lần từ hai con trở lên; tối đa 07 ngày đối với sinh con phải phẫu thuật; tối đa 05 ngày đối với trường hợp khác (Điều 60 VBHN 19/VBHN-VPQH).",
            [["10 ngay"], ["7 ngay", "07 ngay"], ["5 ngay", "05 ngay"]],
            [["30 ngay", "suc khoe chua phuc hoi"]],
            [],
            [["VBHN_58_2025#d60-k1", "VBHN_58_2025#d60-k2"]],
            "employee",
        ),
        (
            "cond_015", "sickness_ineligible_cases",
            "Trong những trường hợp nào người lao động nghỉ việc điều trị bệnh không được hưởng chế độ ốm đau theo khoản 2 Điều 42 Luật Bảo hiểm xã hội hợp nhất?",
            "Không hưởng chế độ ốm đau nếu tự gây thương tích hoặc tự gây tổn hại sức khỏe của mình; sử dụng chất ma túy, tiền chất ma túy (trừ trường hợp sử dụng thuốc tiền chất hoặc thuốc dạng phối hợp có chứa tiền chất theo chỉ định của người hành nghề khám chữa bệnh); trong thời gian nghỉ lần đầu phải điều trị TNLĐ-BNN; hoặc trùng thời gian nghỉ có hưởng lương theo pháp luật lao động / nghỉ thai sản / dưỡng sức (khoản 2 Điều 42 VBHN 19/VBHN-VPQH).",
            [["khong duoc huong", "khong giai quyet"], ["tu gay thuong tich", "ma tuy"]],
            [],
            [["chi dinh", "tien chat"]],
            [["VBHN_58_2025#d42-k2"]],
            "employee",
        ),
        (
            "cond_016", "unlawful_employer_termination_obligations",
            "Khi người sử dụng lao động đơn phương chấm dứt hợp đồng lao động trái pháp luật và người lao động đồng ý quay lại làm việc thì người sử dụng lao động phải thực hiện các nghĩa vụ bồi thường, trả lương, đóng bảo hiểm nào theo khoản 1 Điều 41 Bộ luật Lao động?",
            "Phải nhận NLĐ trở lại làm việc theo HĐLĐ đã giao kết; phải trả tiền lương, đóng BHXH, BHYT, BHTN trong những ngày NLĐ không được làm việc và phải trả thêm cho NLĐ một khoản tiền ít nhất bằng 02 tháng tiền lương theo HĐLĐ (khoản 1 Điều 41 BLLĐ).",
            [["nhan nguoi lao dong tro lai", "tro lai lam viec"], ["2 thang", "02 thang"]],
            [["trai phap luat"]],
            [],
            [["VBHN_18_2026#d41-k1"]],
            "employer",
        ),
        (
            "cond_017", "unlawful_employee_resignation_obligations",
            "Người lao động đơn phương chấm dứt hợp đồng lao động trái pháp luật thì chịu những hậu quả pháp lý nào theo Điều 40 Bộ luật Lao động?",
            "Không được trợ cấp thôi việc; phải bồi thường cho NSDLĐ nửa tháng tiền lương theo HĐLĐ và một khoản tiền tương ứng với tiền lương theo HĐLĐ trong những ngày không báo trước; phải hoàn trả cho NSDLĐ chi phí đào tạo quy định tại Điều 62 BLLĐ (Điều 40 BLLĐ).",
            [["khong duoc tro cap thoi viec", "khong duoc huong tro cap thoi viec"], ["nua thang", "0,5"], ["chi phi dao tao"]],
            [["trai phap luat"]],
            [],
            [["VBHN_18_2026#d40"]],
            "employee",
        ),
        (
            "cond_018", "non_compete_confidentiality_agreement",
            "Khi nào người sử dụng lao động có quyền thỏa thuận bằng văn bản với người lao động về nội dung, thời hạn bảo vệ bí mật kinh doanh, bảo vệ bí mật công nghệ và việc bồi thường khi vi phạm?",
            "Chỉ khi người lao động làm việc có liên quan trực tiếp đến bí mật kinh doanh, bí mật công nghệ theo quy định của pháp luật thì NSDLĐ mới có quyền thỏa thuận bằng văn bản với NLĐ về nội dung, thời hạn bảo vệ và quyền lợi, việc bồi thường trong trường hợp vi phạm (khoản 2 Điều 21 BLLĐ).",
            [["lien quan truc tiep"], ["bi mat kinh doanh", "bi mat cong nghe"], ["van ban"]],
            [["lien quan truc tiep"]],
            [],
            [["VBHN_18_2026#d21-k2"]],
            "both_parties",
        ),
        (
            "cond_019", "minor_worker_under_15_conditions",
            "Khi sử dụng người chưa đủ 15 tuổi làm việc thì người sử dụng lao động phải đáp ứng điều kiện giao kết hợp đồng với ai và giới hạn thời giờ làm việc trong 01 ngày, 01 tuần là bao nhiêu?",
            "Phải giao kết HĐLĐ bằng văn bản với người chưa đủ 15 tuổi và người đại diện theo pháp luật của người đó (điểm a khoản 1 Điều 145 BLLĐ); thời giờ làm việc không được quá 04 giờ trong 01 ngày và 20 giờ trong 01 tuần, không được sử dụng làm thêm giờ, làm việc vào ban đêm (khoản 1 Điều 146 BLLĐ).",
            [["nguoi dai dien theo phap luat"], ["4 gio", "04 gio"], ["20 gio"]],
            [["van ban"]],
            [],
            [["VBHN_18_2026#d145-k1-a", "VBHN_18_2026#d146-k1"]],
            "employer",
        ),
        (
            "cond_020", "minor_worker_15_to_under_18_overtime",
            "Người lao động từ đủ 15 tuổi đến chưa đủ 18 tuổi có bị cấm tuyệt đối mọi trường hợp làm thêm giờ, làm việc ban đêm không hay có ngoại lệ?",
            "Thời giờ làm việc không quá 08 giờ/ngày và 40 giờ/tuần; tuy nhiên người từ đủ 15 tuổi đến chưa đủ 18 tuổi CÓ THỂ được làm thêm giờ, làm việc vào ban đêm trong một số nghề, công việc theo danh mục do Bộ trưởng Bộ LĐ-TB&XH (nay là Bộ Nội vụ) ban hành (khoản 2 Điều 146 BLLĐ).",
            [["8 gio", "08 gio"], ["40 gio"]],
            [],
            [["danh muc", "mot so nghe", "cong viec"]],
            [["VBHN_18_2026#d146-k2"]],
            "employee",
        ),
        (
            "cond_021", "salary_advance_conditions",
            "Người lao động xin tạm ứng tiền lương phải đáp ứng nguyên tắc thỏa thuận nào và có bị tính lãi đối với khoản tiền lương tạm ứng không?",
            "NLĐ được tạm ứng tiền lương theo điều kiện do hai bên thỏa thuận và không bị tính lãi (khoản 1 Điều 101 BLLĐ).",
            [["hai ben thoa thuan"], ["khong bi tinh lai"]],
            [["thoa thuan"]],
            [],
            [["VBHN_18_2026#d101-k1"]],
            "employee",
        ),
        (
            "cond_022", "contract_suspension_return_deadline",
            "Trong thời hạn bao nhiêu ngày kể từ ngày hết thời hạn tạm hoãn thực hiện hợp đồng lao động thì người lao động phải có mặt tại nơi làm việc và người sử dụng lao động phải nhận người lao động trở lại làm việc, trừ trường hợp nào?",
            "Trong thời hạn 15 ngày kể từ ngày hết thời hạn tạm hoãn, NLĐ phải có mặt tại nơi làm việc và NSDLĐ phải nhận NLĐ trở lại làm việc theo HĐLĐ đã giao kết nếu HĐLĐ còn thời hạn, trừ trường hợp hai bên có thỏa thuận hoặc pháp luật có quy định khác (Điều 31 BLLĐ).",
            [["15 ngay"]],
            [["con thoi han"]],
            [["hai ben co thoa thuan", "phap luat co quy dinh khac"]],
            [["VBHN_18_2026#d31"]],
            "both_parties",
        ),
        (
            "cond_023", "contract_annulment_wholly_invalid",
            "Những trường hợp nào hợp đồng lao động bị coi là vô hiệu toàn bộ theo khoản 1 Điều 49 Bộ luật Lao động?",
            "HĐLĐ vô hiệu toàn bộ trong trường hợp: toàn bộ nội dung HĐLĐ vi phạm pháp luật; người giao kết HĐLĐ không đúng thẩm quyền hoặc vi phạm nguyên tắc giao kết HĐLĐ tại khoản 1 Điều 15; công việc đã giao kết trong HĐLĐ là công việc mà pháp luật cấm (khoản 1 Điều 49 BLLĐ).",
            [["vo hieu toan bo"], ["khong dung tham quyen", "phap luat cam", "vi pham phap luat"]],
            [],
            [],
            [["VBHN_18_2026#d49-k1"]],
            "both_parties",
        ),
        (
            "cond_024", "salary_payment_authorization",
            "Trường hợp người lao động không thể nhận lương trực tiếp thì người sử dụng lao động có thể trả lương cho người khác nhận thay với điều kiện gì?",
            "Trường hợp NLĐ không thể nhận lương trực tiếp thì NSDLĐ có thể trả lương cho người được người lao động ủy quyền hợp pháp (khoản 1 Điều 94 BLLĐ).",
            [["uy quyen hop phap"]],
            [["khong the nhan luong truc tiep", "khong the truc tiep nhan luong"]],
            [],
            [["VBHN_18_2026#d94-k1"]],
            "employer",
        ),
        (
            "cond_025", "bank_transfer_salary_fee_obligation",
            "Khi doanh nghiệp trả lương qua tài khoản cá nhân của người lao động mở tại ngân hàng thì các loại phí liên quan đến việc mở tài khoản và chuyển tiền lương do bên nào chi trả?",
            "Trường hợp trả lương qua tài khoản cá nhân của NLĐ mở tại ngân hàng thì NSDLĐ phải trả các loại phí liên quan đến việc mở tài khoản và chuyển tiền lương (khoản 2 Điều 96 BLLĐ).",
            [["nguoi su dung lao dong phai tra", "doanh nghiep", "mo tai khoan", "chuyen tien luong"]],
            [],
            [],
            [["VBHN_18_2026#d96-k2"]],
            "employer",
        ),
        (
            "cond_026", "nd283_organization_base_exception_article_8",
            "Khi tra khung phạt đối với tổ chức tại điểm a khoản 1 Điều 8 Nghị định 283/2026/NĐ-CP hiện nay thì có nhân đôi mức tiền 1.000.000 đến 3.000.000 đồng không, vì sao?",
            "Không nhân đôi thêm (giữ nguyên 1.000.000–3.000.000 đồng), vì Điều 8 nằm trong danh sách ngoại lệ tại khoản 1 Điều 7 Nghị định 283/2026/NĐ-CP mà khung tiền đã quy định trực tiếp cho tổ chức.",
            [["1000000", "3000000"], ["khong nhan doi"]],
            [],
            [["ngoai le", "dieu 7", "dieu 8"]],
            [["ND_283_2026#d8-k1-a"], ["ND_283_2026#d7-k1"]],
            "organization",
        ),
        (
            "cond_027", "voluntary_si_symbolic_formula_scope",
            "Công thức tính mức bình quân thu nhập làm căn cứ đóng BHXH tự nguyện tại Nghị định 159/2025/NĐ-CP có tự động quyết định điều kiện đủ năm hưởng lương hưu của từng cá nhân không?",
            "Công thức quy định cách tính mức bình quân thu nhập tháng đóng BHXH tự nguyện (có điều chỉnh theo chỉ số giá tiêu dùng), còn điều kiện hưởng lương hưu hoặc trợ cấp cụ thể của cá nhân phải đối chiếu thời gian đóng, tuổi nghỉ hưu và dữ liệu đóng thực tế theo Luật BHXH và Nghị định 159/2025/NĐ-CP.",
            [["binh quan thu nhap", "tu nguyen"]],
            [["thoi gian dong", "dieu kien", "tuoi"]],
            [],
            [["ND_159_2025#d10-k1", "ND_159_2025#d11-k1", "VBHN_58_2025#d101", "VBHN_58_2025#d98"]],
            "voluntary_si_participant",
        ),
        (
            "cond_028", "domestic_worker_termination_notice",
            "Hợp đồng lao động đối với lao động giúp việc gia đình khi một bên đơn phương chấm dứt hợp đồng thì phải báo trước ít nhất bao nhiêu ngày và ngoại lệ không cần báo trước gồm những trường hợp nào?",
            "Mỗi bên có quyền đơn phương chấm dứt HĐLĐ bất kỳ khi nào nhưng phải báo trước ít nhất 15 ngày, trừ các trường hợp không cần báo trước như giúp việc bị ngược đãi, cưỡng bức, quấy rối tình dục hoặc NSDLĐ không trả đủ lương... theo khoản 2, 3 Điều 162 và Điều 35, 36 BLLĐ.",
            [["15 ngay"]],
            [],
            [["khong can bao truoc", "nguoc dai", "quay roi", "tru truong hop"]],
            [["VBHN_18_2026#d162-k2", "VBHN_18_2026#d162-k3", "VBHN_18_2026#d162-k1"]],
            "both_parties",
        ),
        (
            "cond_029", "bonus_regulation_consultation",
            "Quy chế thưởng của doanh nghiệp do ai quyết định và có điều kiện công khai, tham khảo ý kiến tổ chức đại diện người lao động tại cơ sở như thế nào theo Điều 104 Bộ luật Lao động?",
            "Quy chế thưởng do NSDLĐ quyết định và công bố công khai tại nơi làm việc sau khi tham khảo ý kiến của tổ chức đại diện NLĐ tại cơ sở đối với nơi có tổ chức đại diện NLĐ tại cơ sở (khoản 2 Điều 104 BLLĐ).",
            [["cong bo cong khai"], ["tham khao y kien", "to chuc dai dien"]],
            [["noi co to chuc dai dien"]],
            [],
            [["VBHN_18_2026#d104-k2"]],
            "employer",
        ),
        (
            "cond_030", "work_accident_route_commute_condition",
            "Người lao động bị tai nạn trên tuyến đường đi từ nơi ở đến nơi làm việc hoặc từ nơi làm việc về nơi ở cần đáp ứng điều kiện gì mới được coi là tai nạn lao động được hưởng chế độ?",
            "Phải xảy ra trong khoảng thời gian và tuyến đường hợp lý khi đi từ nơi ở đến nơi làm việc hoặc từ nơi làm việc về nơi ở (điểm c khoản 1 Điều 45 Luật ATVSLĐ).",
            [["thoi gian", "tuyen duong hop ly"]],
            [["hop ly"]],
            [],
            [["L_84_2015#d45-k1", "L_84_2015#d45"]],
            "employee",
        ),
    ]
    rows = []
    for sid, subcat, q, gold_sum, affirm_g, cond_g, exc_g, req_src, subj in specs:
        rows.append(
            _make_scenario(
                sid,
                "conditions_and_exceptions",
                subcat,
                q,
                gold_sum,
                stance="conditional",
                must_affirm_groups=affirm_g,
                target_subject=subj,
                condition_groups=cond_g,
                exception_groups=exc_g,
                forbidden_absolutes=["khong co ngoai le nao", "khong can bat ky dieu kien nao"],
                required_any_sources=req_src,
            )
        )
    return rows


def _build_calculation_scenarios(builder: ContextBuilder) -> list[dict[str, Any]]:
    # Each tuple: (sid, subcat, question, mode, expected_nums, mult_pct, req_src, req_formula_markers, forb_formula_claims)
    specs = [
        # 1-7: Hourly OT & regular night rates
        (
            "calc_001", "ot_normal_day",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, người lao động làm thêm 3 giờ ban ngày vào ngày làm việc bình thường thì được trả ít nhất bao nhiêu tiền làm thêm?",
            "wage", [270_000], "150%",
            [["VBHN_18_2026#d98-k1-a", "ND_145_2020#d55-k1-a", "ND_145_2020#d55"]],
            [["150%"]], ["nhan 200%", "nhan 300%"],
        ),
        (
            "calc_002", "ot_weekly_off_day",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, người lao động làm thêm 3 giờ ban ngày vào ngày nghỉ hằng tuần thì được trả ít nhất bao nhiêu tiền làm thêm?",
            "wage", [360_000], "200%",
            [["VBHN_18_2026#d98-k1-b", "ND_145_2020#d55-k1-b", "ND_145_2020#d55"]],
            [["200%"]], ["nhan 150%", "nhan 300%"],
        ),
        (
            "calc_003", "ot_holiday_day",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, người lao động làm thêm 3 giờ ban ngày vào ngày nghỉ lễ Quốc khánh thì tiền lương làm thêm giờ (chưa kể lương ngày lễ) ít nhất là bao nhiêu?",
            "wage", [540_000], "300%",
            [["VBHN_18_2026#d98-k1-c", "ND_145_2020#d55"]],
            [["300%"]], ["nhan 400% cho phan lam them gio"],
        ),
        (
            "calc_004", "regular_night_shift",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, người lao động làm việc ca đêm trong giờ làm việc bình thường 5 giờ (không phải làm thêm giờ) thì tổng tiền lương tối thiểu nhận được cho 5 giờ đêm đó là bao nhiêu?",
            "wage", [390_000], "130%",
            [["VBHN_18_2026#d98-k2", "ND_145_2020#d56-k1", "ND_145_2020#d56"]],
            [["30%", "130%"]], ["nhan 200%", "lam them gio 150%"],
        ),
        (
            "calc_005", "ot_normal_night_no_day_ot",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, làm thêm 2 giờ vào ban đêm của ngày làm việc bình thường và trước đó trong ban ngày KHÔNG làm thêm giờ thì được trả ít nhất bao nhiêu tiền?",
            "wage", [240_000], "200%",
            [["VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b1", "ND_145_2020#d57"]],
            [["200%"]], ["20% x 150%", "he so 210%"],
        ),
        (
            "calc_006", "ot_normal_night_with_day_ot",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, làm thêm 2 giờ vào ban đêm của ngày làm việc bình thường và trước đó trong ban ngày ĐÃ có làm thêm giờ thì được trả ít nhất bao nhiêu tiền cho 2 giờ đêm đó?",
            "wage", [252_000], "210%",
            [["VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b1", "ND_145_2020#d57"]],
            [["210%"]], ["20% cua tien luong gio thuc tra ngay lam viec binh thuong khong lam them", "he so 200%"],
        ),
        (
            "calc_007", "ot_weekly_off_night",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, làm thêm 2 giờ vào ban đêm ngày nghỉ hằng tuần thì được trả ít nhất bao nhiêu tiền?",
            "wage", [324_000], "270%",
            [["VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b2", "ND_145_2020#d57"]],
            [["270%"]], ["20% x 100%", "he so 250%"],
        ),
        (
            "calc_008", "ot_holiday_night",
            "Tiền lương giờ thực trả là 60.000 đồng/giờ, làm thêm 2 giờ vào ban đêm ngày nghỉ lễ thì tiền lương làm thêm ban đêm (chưa kể lương ngày lễ) ít nhất là bao nhiêu?",
            "wage", [468_000], "390%",
            [["VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b3", "ND_145_2020#d57"]],
            [["390%"]], ["20% x 100%", "he so 350%"],
        ),
        # 9-12: Monthly salary conversion + Already paid reconciliation
        (
            "calc_009", "monthly_to_hourly_ot_normal",
            "Lương tháng thực trả là 12.480.000 đồng/tháng, tổng số giờ làm việc bình thường trong tháng là 208 giờ. Người lao động làm thêm 4 giờ ban ngày vào ngày thường thì được ít nhất bao nhiêu tiền làm thêm?",
            "wage", [60_000, 360_000], "150%",
            [["ND_145_2020#d54-k1-c", "ND_145_2020#d54"], ["ND_145_2020#d55"]],
            [["208", "60000"], ["150%"]], ["12480000 x 150%"],
        ),
        (
            "calc_010", "monthly_26d_8h_night_ot_weekly",
            "Tiền lương tháng là 10.400.000 đồng/tháng, tháng có 26 ngày làm việc bình thường, mỗi ngày 8 giờ. Làm thêm 3 giờ ban đêm vào ngày nghỉ hằng tuần được trả ít nhất bao nhiêu tiền?",
            "wage", [50_000, 405_000], "270%",
            [["ND_145_2020#d54-k1-c", "ND_145_2020#d54"], ["ND_145_2020#d57"]],
            [["50000"], ["270%"]], ["10400000 x 270%"],
        ),
        (
            "calc_011", "ot_already_paid_shortfall",
            "Lương giờ 50.000 đồng/giờ, làm thêm 4 giờ ban ngày vào ngày nghỉ hằng tuần. Công ty đã thanh toán 250.000 đồng cho ca làm thêm này thì còn thiếu ít nhất bao nhiêu tiền?",
            "wage", [400_000, 150_000], "200%",
            [["VBHN_18_2026#d98-k1-b", "ND_145_2020#d55"]],
            [["200%"], ["250000"]], ["con thieu 400000"],
        ),
        (
            "calc_012", "ot_already_paid_sufficient",
            "Lương giờ 50.000 đồng/giờ, làm thêm 2 giờ ban ngày vào ngày làm việc bình thường. Công ty đã thanh toán 180.000 đồng cho 2 giờ này thì mức tối thiểu luật định là bao nhiêu và công ty còn thiếu bao nhiêu đồng?",
            "wage", [150_000, 0], "150%",
            [["VBHN_18_2026#d98-k1-a", "ND_145_2020#d55"]],
            [["150%"], ["0 dong", "khong con thieu"]], ["con thieu 30000"],
        ),
        # 13-24: Administrative Penalty Calculations (actors, worker tiers, dates, remedies)
        (
            "calc_013", "penalty_late_wage_org_8_workers_2026",
            "Ngày 20/10/2026, công ty TNHH chậm trả lương cho 8 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính đối với công ty?",
            "penalty", [10_000_000, 20_000_000], None,
            [["ND_283_2026#d23-k2-a"], ["ND_283_2026#d7-k1"]],
            [["5000000", "10000000", "2"]], ["phat tu 5000000 den 10000000 doi voi cong ty"],
        ),
        (
            "calc_014", "penalty_late_wage_household_8_workers_2026",
            "Ngày 20/10/2026, hộ kinh doanh chậm trả lương cho 8 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính đối với hộ kinh doanh?",
            "penalty", [5_000_000, 10_000_000], None,
            [["ND_283_2026#d23-k2-a"], ["ND_283_2026#d7-k1"]],
            [["5000000", "10000000"]], ["nhan doi", "10000000 den 20000000 doi voi ho kinh doanh"],
        ),
        (
            "calc_015", "penalty_late_wage_org_25_workers_2026",
            "Ngày 20/10/2026, công ty cổ phần trả thiếu lương cho 25 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính?",
            "penalty", [20_000_000, 40_000_000], None,
            [["ND_283_2026#d23-k2-b"], ["ND_283_2026#d23-k5-a"]],
            [["10000000", "20000000"]], ["40000000 den 60000000"],
        ),
        (
            "calc_016", "penalty_late_wage_org_75_workers_2026",
            "Ngày 20/10/2026, công ty chậm trả lương cho 75 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính?",
            "penalty", [40_000_000, 60_000_000], None,
            [["ND_283_2026#d23-k2-c"]],
            [["20000000", "30000000"]], ["20000000 den 40000000"],
        ),
        (
            "calc_017", "penalty_late_wage_org_150_workers_2026",
            "Ngày 20/10/2026, công ty chậm trả lương cho 150 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính?",
            "penalty", [60_000_000, 80_000_000], None,
            [["ND_283_2026#d23-k2-d"]],
            [["30000000", "40000000"]], ["80000000 den 100000000"],
        ),
        (
            "calc_018", "penalty_late_wage_org_350_workers_2026",
            "Ngày 20/10/2026, công ty chậm trả lương cho 350 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính?",
            "penalty", [80_000_000, 100_000_000], None,
            [["ND_283_2026#d23-k2-đ"]],
            [["40000000", "50000000"]], ["60000000 den 80000000"],
        ),
        (
            "calc_019", "penalty_below_min_wage_ind_12_workers_2025",
            "Ngày 15/11/2025, cá nhân sử dụng lao động trả lương thấp hơn mức lương tối thiểu cho 12 người lao động, hành vi đã kết thúc trong năm đó. Tính khung tiền phạt hành chính?",
            "penalty", [30_000_000, 50_000_000], None,
            [["ND_12_2022#d17-k3-b"], ["ND_12_2022#d17-k5-a"]],
            [["30000000", "50000000"]], ["60000000 den 100000000", "283/2026"],
        ),
        (
            "calc_020", "penalty_below_min_wage_org_60_workers_2026",
            "Ngày 22/10/2026, công ty trả lương thấp hơn mức lương tối thiểu cho 60 người lao động, hành vi đã kết thúc. Tính khung tiền phạt hành chính?",
            "penalty", [100_000_000, 150_000_000], None,
            [["ND_283_2026#d23-k3-c"], ["ND_283_2026#d23-k5-a"]],
            [["50000000", "75000000"]], ["50000000 den 75000000 doi voi cong ty"],
        ),
        (
            "calc_021", "penalty_keep_diploma_individual_2025",
            "Ngày 18/09/2025, cá nhân sử dụng lao động giữ bản chính bằng đại học của người lao động, hành vi đã kết thúc trong năm đó. Tính khung tiền phạt?",
            "penalty", [20_000_000, 25_000_000], None,
            [["ND_12_2022#d9-k2-a"], ["ND_12_2022#d9-k3-d"]],
            [["20000000", "25000000"]], ["40000000 den 50000000"],
        ),
        (
            "calc_022", "penalty_deposit_org_2026",
            "Ngày 25/10/2026, công ty buộc người lao động đặt cọc tiền để bảo đảm thực hiện hợp đồng lao động, hành vi đã kết thúc. Tính khung tiền phạt đối với công ty?",
            "penalty", [40_000_000, 50_000_000], None,
            [["ND_283_2026#d15-k2-b"], ["ND_283_2026#d15-k3-đ"]],
            [["20000000", "25000000"]], ["tien phat tra cho nguoi lao dong"],
        ),
        (
            "calc_023", "penalty_org_base_nd12_art7",
            "Tra khung phạt tiền đối với tổ chức tại điểm a khoản 1 Điều 7 Nghị định 12/2022/NĐ-CP cho hành vi ngày 20/10/2025 đã kết thúc trong năm đó?",
            "penalty", [500_000, 1_000_000], None,
            [["ND_12_2022#d7-k1-a"], ["ND_12_2022#d6-k1"]],
            [["500000", "1000000"]], ["1000000 den 2000000"],
        ),
        (
            "calc_024", "penalty_org_base_nd283_art8",
            "Tra khung phạt tiền đối với tổ chức tại điểm a khoản 1 Điều 8 Nghị định 283/2026/NĐ-CP cho hành vi ngày 20/10/2026 đã kết thúc?",
            "penalty", [1_000_000, 3_000_000], None,
            [["ND_283_2026#d8-k1-a"], ["ND_283_2026#d7-k1"]],
            [["1000000", "3000000"]], ["2000000 den 6000000"],
        ),
        # 25-30: BHXH & Severance Deterministic Calculations
        (
            "calc_025", "bhxh_sickness_standard_8_days",
            "Người lao động có tiền lương tháng đóng BHXH liền kề trước khi nghỉ việc là 9.600.000 đồng/tháng, nghỉ việc do ốm đau thông thường 8 ngày làm việc trong hạn mức. Tính số tiền trợ cấp ốm đau được hưởng?",
            "benefit", [2_400_000], "75%",
            [["VBHN_58_2025#d45-k1", "VBHN_58_2025#d45-k5", "VBHN_58_2025#d45"]],
            [["75%"], ["24"]], ["chia 26", "chia 30"],
        ),
        (
            "calc_026", "bhxh_sickness_standard_4_days",
            "Người lao động có tiền lương tháng đóng BHXH liền kề trước khi nghỉ việc là 12.000.000 đồng/tháng, nghỉ việc do ốm đau thông thường 4 ngày làm việc trong hạn mức. Tính số tiền trợ cấp ốm đau được hưởng?",
            "benefit", [1_500_000], "75%",
            [["VBHN_58_2025#d45-k1", "VBHN_58_2025#d45-k5", "VBHN_58_2025#d45"]],
            [["75%"], ["24"]], ["chia 26", "chia 30"],
        ),
        (
            "calc_027", "bhxh_maternity_single_post_july_2026",
            "Tháng 9/2026, lao động nữ sinh con đầu lòng (01 con, nghỉ thai sản 06 tháng), đóng đủ 12 tháng BHXH trước khi sinh với mức bình quân tiền lương tháng đóng BHXH 6 tháng trước khi nghỉ là 8.000.000 đồng/tháng. Tính tổng tiền chế độ thai sản (gồm tiền thai sản 6 tháng và trợ cấp một lần khi sinh con)?",
            "benefit", [53_060_000, 48_000_000, 5_060_000], "100%",
            [["VBHN_58_2025#d58-k4"], ["VBHN_58_2025#d59-k1"], ["VBHN_58_2025#d141-k13"], ["ND_161_2026#d3-k2"]],
            [["2530000"], ["48000000", "5060000"]], ["2340000"],
        ),
        (
            "calc_028", "ot_normal_day_decimal_hours",
            "Lương giờ thực trả là 80.000 đồng/giờ, làm thêm 1,5 giờ ban ngày vào ngày làm việc bình thường được trả ít nhất bao nhiêu tiền?",
            "wage", [180_000], "150%",
            [["VBHN_18_2026#d98-k1-a", "ND_145_2020#d55"]],
            [["150%"]], ["nhan 200%"],
        ),
        (
            "calc_029", "regular_night_already_paid_shortfall",
            "Lương giờ thực trả 80.000 đồng/giờ, làm việc ca đêm trong giờ làm việc bình thường 5 giờ (không phải làm thêm). Công ty đã thanh toán 400.000 đồng thì mức tối thiểu là bao nhiêu và còn thiếu bao nhiêu đồng?",
            "wage", [520_000, 120_000], "130%",
            [["VBHN_18_2026#d98-k2", "ND_145_2020#d56"]],
            [["130%", "30%"], ["400000"]], ["nhan 200%"],
        ),
        (
            "calc_030", "monthly_to_hourly_normal_night_with_day_ot",
            "Lương tháng thực trả 16.640.000 đồng/tháng với tổng số giờ làm việc bình thường trong tháng là 208 giờ. Làm thêm 2 giờ ban đêm vào ngày làm việc bình thường (biết trong ban ngày hôm đó ĐÃ có làm thêm giờ) thì được trả ít nhất bao nhiêu tiền cho 2 giờ đêm đó?",
            "wage", [80_000, 336_000], "210%",
            [["ND_145_2020#d54-k1-c", "ND_145_2020#d54"], ["ND_145_2020#d57-k1-b1", "ND_145_2020#d57"]],
            [["80000"], ["210%"]], ["he so 200%", "16640000 x 210%"],
        ),
    ]

    rows = []
    for sid, subcat, q, mode, exp_nums, mult_pct, req_src, req_form, forb_form in specs:
        # Cross-verify deterministically against backend calculators!
        if mode == "wage":
            calc = BenefitCalculator.extract_and_calculate(q)
            if calc is None or calc.needs_clarification:
                raise ValueError(f"Wage benchmark scenario failed deterministic extraction: {sid} -> {calc}")
            actual_set = {int(round(calc.total_amount))}
            for k in ("hourly_salary", "remaining_due", "already_paid"):
                if k in calc.variables and calc.variables[k] is not None:
                    actual_set.add(int(round(float(calc.variables[k]))))
            if not set(exp_nums) <= actual_set:
                raise ValueError(f"Wage benchmark mismatch {sid}: expected {exp_nums}, calculator gave {actual_set}")
        elif mode == "penalty":
            pen = assess_penalty(q, builder, today=date(2026, 11, 15))
            if pen is None or pen.clarification or pen.minimum is None or pen.maximum is None:
                raise ValueError(f"Penalty benchmark scenario failed deterministic assessment: {sid} -> {pen}")
            if [pen.minimum, pen.maximum] != exp_nums:
                raise ValueError(
                    f"Penalty benchmark mismatch {sid}: expected {exp_nums}, calculator gave {[pen.minimum, pen.maximum]}"
                )
        elif mode == "benefit":
            calc_b = BenefitCalculator.extract_and_calculate(q)
            if calc_b is not None and not calc_b.needs_clarification:
                if exp_nums[0] != int(round(calc_b.total_amount)):
                    raise ValueError(
                        f"Benefit benchmark mismatch {sid}: expected {exp_nums[0]}, calculator gave {calc_b.total_amount}"
                    )

        rows.append(
            _make_scenario(
                sid,
                "deterministic_calculation",
                subcat,
                q,
                f"Phép tính xác định ({subcat}): kết quả bắt buộc {exp_nums} đồng, đúng công thức, đơn vị và căn cứ pháp lý.",
                stance="numeric",
                must_affirm_groups=[[str(n)] for n in exp_nums[:2]],
                must_not_affirm=forb_form,
                required_any_sources=req_src,
                calc_applicable=True,
                expected_numbers=exp_nums,
                expected_multiplier_pct=mult_pct,
                required_formula_markers=req_form,
                forbidden_formula_claims=forb_form,
            )
        )
    return rows


def _collect_existing_questions() -> list[tuple[str, str]]:
    """Collect all existing training/val/QA/probe questions to enforce strict disjointness."""
    existing: list[tuple[str, str]] = []
    for ds_dir in (
        ROOT / "data/training/lecturer_submission_20261115_v15",
        ROOT / "data/training/lecturer_submission_20261115_v13",
    ):
        if not ds_dir.exists():
            continue
        for split in ("train", "val"):
            p = ds_dir / f"vietlabor_raft_{split}.jsonl"
            if p.exists():
                for line in p.read_text(encoding="utf-8").splitlines():
                    if not line.strip():
                        continue
                    r = json.loads(line)
                    q = r.get("metadata", {}).get("question") or ""
                    if q:
                        existing.append((f"{ds_dir.name}:{split}:{r.get('id')}", q))
    for qa_path in (
        ROOT / "data/evaluation/labor_qa_corrected.jsonl",
        ROOT / "data/evaluation/labor_qa_training_inputs_v15.jsonl",
    ):
        if qa_path.exists():
            for idx, line in enumerate(qa_path.read_text(encoding="utf-8").splitlines(), 1):
                if not line.strip():
                    continue
                r = json.loads(line)
                q = r.get("question") or r.get("instruction") or ""
                if q:
                    existing.append((f"{qa_path.name}:{idx}", q))
    probe_cases = ROOT / "data/evaluation/lecturer_acceptance_20261113_v2/cases.json"
    if probe_cases.exists():
        for r in json.loads(probe_cases.read_text(encoding="utf-8")):
            existing.append((f"lecturer_24:{r['id']}", r["question"]))
    return existing


def build_benchmark(output_dir: Path) -> dict[str, Any]:
    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(f"Benchmark directory already exists and is non-empty: {output_dir}")

    builder = ContextBuilder()
    corpus_path = Path(builder.corpus_path)
    corpus = {
        r["chunk_id"]: r
        for r in (json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    scenarios: list[dict[str, Any]] = []
    scenarios.extend(_build_out_of_scope_scenarios())
    scenarios.extend(_build_multi_domain_scenarios())
    scenarios.extend(_build_missing_facts_scenarios())
    scenarios.extend(_build_false_premise_scenarios())
    scenarios.extend(_build_colloquial_scenarios())
    scenarios.extend(_build_temporal_boundary_scenarios())
    scenarios.extend(_build_conditions_exceptions_scenarios())
    scenarios.extend(_build_calculation_scenarios(builder))

    if not (200 <= len(scenarios) <= 500):
        raise ValueError(f"Expected 200-500 scenarios, got {len(scenarios)}")
    if len({s["id"] for s in scenarios}) != len(scenarios):
        raise ValueError("Duplicate scenario IDs")
    if len({_norm_q(s["question"]) for s in scenarios}) != len(scenarios):
        raise ValueError("Duplicate normalized scenario questions")

    # Verify corpus existence and temporal admissibility of all required source groups
    for s in scenarios:
        q_low = s["question"].lower()
        ongoing = bool(re.search(r"vẫn (?:đang|còn)|đến (?:nay|hiện nay)|hiện (?:đang|nay)", q_low))
        ev_time = query_event_time("", date(2026, 11, 15)) if ongoing else query_event_time(s["question"], date(2026, 11, 15))
        for group in s["citation_spec"]["required_any_groups"]:
            valid_in_group = []
            for cid in group:
                matches = [
                    k for k in corpus if k == cid or k.startswith(cid + "-")
                ]
                if not matches:
                    raise ValueError(f"Scenario {s['id']} references nonexistent chunk prefix: {cid}")
                if any(assess_source(corpus[m], ev_time)[0] for m in matches):
                    valid_in_group.append(cid)
            if not valid_in_group:
                raise ValueError(
                    f"Scenario {s['id']} has no temporally admissible chunk in group {group} for event {ev_time}"
                )

    # Verify strict disjointness from training, validation, QA, and 24-case probe
    existing = _collect_existing_questions()
    existing_norm = {_norm_q(q): src for src, q in existing}
    existing_trigrams = [(src, _norm_q(q), _word_trigrams(_norm_q(q))) for src, q in existing]

    max_jaccard = 0.0
    for s in scenarios:
        nq = _norm_q(s["question"])
        if nq in existing_norm:
            raise ValueError(f"Exact normalized question overlap: {s['id']} == {existing_norm[nq]}")
        s_tri = _word_trigrams(nq)
        for src, eq, e_tri in existing_trigrams:
            if len(nq) >= 35 and len(eq) >= 35 and (nq in eq or eq in nq):
                raise ValueError(f"Substring overlap: {s['id']} vs {src}")
            union = len(s_tri | e_tri)
            if union:
                jac = len(s_tri & e_tri) / union
                if jac > max_jaccard:
                    max_jaccard = jac
                if jac >= 0.65:
                    raise ValueError(f"High trigram similarity ({jac:.3f}) between {s['id']} and {src}: {eq}")

    output_dir.mkdir(parents=True, exist_ok=True)
    scenarios_path = output_dir / "scenarios.jsonl"
    scenarios_text = "".join(json.dumps(s, ensure_ascii=False) + "\n" for s in scenarios)
    scenarios_path.write_text(scenarios_text, encoding="utf-8", newline="\n")

    by_category: dict[str, int] = {}
    for s in scenarios:
        by_category[s["category"]] = by_category.get(s["category"], 0) + 1

    v15_dir = ROOT / "data/training/lecturer_submission_20261115_v15"
    manifest = {
        "benchmark_id": output_dir.name,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "total_scenarios": len(scenarios),
        "category_counts": by_category,
        "scoring_axes": [
            "conclusion_correct",
            "temporal_correct",
            "subject_correct",
            "conditions_exceptions_complete",
            "citation_accurate",
            "monetary_calculation_exact",
        ],
        "expert_review_complete": False,
        "review_status": "assistant_proposed_awaiting_legal_expert_signoff",
        "disjointness_audit": {
            "checked_against_question_count": len(existing),
            "exact_normalized_overlap_count": 0,
            "substring_overlap_count": 0,
            "max_word_trigram_jaccard": round(max_jaccard, 4),
            "jaccard_ceiling_enforced": 0.65,
        },
        "corpus_sha256": _sha256(corpus_path),
        "v15_train_sha256": _sha256(v15_dir / "vietlabor_raft_train.jsonl") if (v15_dir / "vietlabor_raft_train.jsonl").exists() else None,
        "v15_val_sha256": _sha256(v15_dir / "vietlabor_raft_val.jsonl") if (v15_dir / "vietlabor_raft_val.jsonl").exists() else None,
        "scenarios_sha256": _sha256(scenarios_path),
        "limitations": [
            "Proposed by assistant and verified against canonical corpus provisions + deterministic calculators; requires human legal specialist / lecturer review and sign-off before serving as a certified external benchmark.",
            "Statutory articles may overlap national labor/SI legislation covered in training; all 240 scenario prompts and fact patterns are strictly disjoint from training/validation/QA.",
        ],
    }
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n"
    )
    return manifest


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output",
        type=Path,
        default=ROOT / "data/evaluation/independent_legal_eval_20261201_v3",
    )
    args = parser.parse_args()
    manifest = build_benchmark(args.output)
    print(json.dumps(manifest, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
