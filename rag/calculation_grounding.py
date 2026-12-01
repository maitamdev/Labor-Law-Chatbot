"""Complete statutory backing for narrow, explicit arithmetic requests.

Mixed disputes and missing inputs continue through the normal reasoning path.
No fixed benefit amount is served without the required canonical provisions.
"""
from __future__ import annotations

import re

from rag.calculation_inputs import has_holiday_rest_overlap, minimum_wage_units
from rag.legal_calculator import CalculationResult
from rag.overtime_rates import DAY_POINTS
from rag.statutory_lookup import LookupTopic

INSURANCE = "VBHN_58_2025"
LABOR = "VBHN_18_2026"
DECREE = "ND_145_2020"
MIN_WAGE_DECREE = "ND_293_2025"


def _minimum_wage_topic(result: CalculationResult, query: str) -> LookupTopic | None:
    values = result.variables
    document = values.get("document_id", MIN_WAGE_DECREE)
    if document not in {MIN_WAGE_DECREE, "ND_74_2024"} or values.get("unit") not in {"month", "hour"}:
        return None
    historical = document == "ND_74_2024"
    decree = "74/2024/NĐ-CP" if historical else "293/2025/NĐ-CP"
    period = "Từ 01/07/2024 đến hết 31/12/2025" if historical else "Từ 01/01/2026"
    rates = {"month": values.get("monthly_minimum"), "hour": values.get("hourly_minimum")}
    region = values.get("region")
    if not region or None in rates.values():
        return None
    lookup = values.get("mode") == "lookup"
    units = (minimum_wage_units(query) or set(rates)) if lookup else {values["unit"]}
    labels = {"month": "tháng", "hour": "giờ"}
    amounts = [f"{rates[unit]:,.0f} đồng/{label}".replace(",", ".") for unit, label in labels.items() if unit in units]
    guide = f"{period}, mức lương tối thiểu tại Vùng {region} là **{' và '.join(amounts)}** (khoản 1 Điều 3 Nghị định {decree})."
    clauses = tuple(i for i, unit in enumerate(labels, 1) if unit in units)
    sources = ((document, 3, (1,)), (document, 4, clauses), (document, 5, (1,)))
    if not lookup:
        unit = labels[values["unit"]]
        paid = f"{values['paid_wage']:,.0f}".replace(",", ".")
        shortfall = values["shortfall"]
        conclusion = (f"thấp hơn mức tối thiểu **{shortfall:,.0f} đồng/{unit}**".replace(",", ".")
                      if shortfall else "đạt mức tối thiểu")
        guide += f" Với mức lương theo công việc hoặc chức danh là {paid} đồng/{unit}, lương của bạn {conclusion}."
        sources += ((LABOR, 90, (1, 2)), (LABOR, 91, (1,)))
    conditions = []
    if "month" in units:
        conditions.append("Mức tháng áp dụng khi bạn hưởng lương tháng, làm đủ thời giờ làm việc bình thường trong tháng "
                          "và hoàn thành định mức lao động hoặc công việc đã thỏa thuận.")
    if "hour" in units:
        conditions.append("Mức giờ áp dụng khi bạn hưởng lương theo giờ và hoàn thành định mức lao động hoặc công việc "
                          "đã thỏa thuận trong một giờ làm việc.")
    return LookupTopic("calculation_minimum_wage", "", sources, guide + "\n\n" + " ".join(conditions))


def calculation_topic(result: CalculationResult | None, query: str) -> LookupTopic | None:
    if result is None or not result.is_eligible:
        return None
    is_dual_branch_night_ot = (
        result.benefit_type == "OVERTIME_WAGE"
        and result.needs_clarification
        and result.missing_fields == ["daytime_overtime"]
        and "amount_no_day_ot" in result.variables
        and "amount_with_day_ot" in result.variables
    )
    if result.needs_clarification and not is_dual_branch_night_ot:
        return None
    if result.benefit_type == "MATERNITY_PATERNITY" and str(result.variables.get("reference_date", "9999")) < "2026-07-01":
        # The current consolidated source includes the July 2026 amendment.
        # Second-child eligibility additionally needs Decree 168/2026.
        return None
    # These are independent legal issues, not inputs to a benefit formula.
    q_low = query.lower()
    # Prior daytime overtime is an input to the night multiplier, not another
    # legal issue just because it follows 'và'. Remove only that input phrase.
    compound_scan = re.sub(
        r"\bvà\s+(?:trước đó\s+)?(?:(?:trong|vào)\s+ban\s+ngày\s+)?"
        r"(?:có|đã|không|chưa)(?:\s+(?:có|hề))?\s+"
        r"(?:làm thêm|tăng ca)(?:\s+giờ)?(?:\s+(?:trong|vào)?\s*ban\s+ngày)?\b",
        " ",
        q_low,
    )
    if re.search(
        r"sa thải|chấm dứt|tranh chấp|khiếu nại|khởi kiện|hồ sơ|thủ tục|ép buộc|bồi thường|phạt|chậm trả|nợ lương|"
        r"có bắt buộc|có quyền từ chối|có được yêu cầu|\bvà\b.*(?:thai sản|lương hưu|ốm đau|làm thêm)",
        compound_scan,
    ):
        return None
    if result.benefit_type != "MINIMUM_WAGE" and "trái luật" in q_low:
        return None
    if result.benefit_type == "MINIMUM_WAGE":
        return _minimum_wage_topic(result, query)
    provisions = {
        "MATERNITY_PATERNITY": ((INSURANCE, 53, (2, 3)), (INSURANCE, 59, (1, 2))),
        "SICKNESS": ((INSURANCE, 43, (1, 2)), (INSURANCE, 45, (1, 2, 3, 4, 5))),
        "OVERTIME_WAGE": ((DECREE, 55, (1,)),),
        "NIGHT_WAGE": ((LABOR, 98, (2,)), (LABOR, 106, ()), (DECREE, 55, (1,)), (DECREE, 56, (1,))),
        "PENSION": ((INSURANCE, 5, (6,)), (INSURANCE, 64, (1,)), (INSURANCE, 65, (1,)), (INSURANCE, 66, (1, 3)), (INSURANCE, 141, (11,))),
    }.get(result.benefit_type)
    if provisions is None:
        return None
    if result.benefit_type in {"OVERTIME_WAGE", "NIGHT_WAGE"} and result.variables.get("derived_from_monthly_salary"):
        provisions = ((DECREE, 54, (1,)),) + provisions
    exact_ids: tuple[str, ...] = ()
    if result.benefit_type == "OVERTIME_WAGE":
        day = str(result.variables.get("day_type"))
        point = DAY_POINTS.get(day)
        if point is None:
            return None
        if result.variables.get("is_night"):
            provisions += ((LABOR, 98, (1, 2, 3)), (DECREE, 57, (1,)))
            night_point = {"normal": "b1", "weekly_off": "b2", "holiday": "b3"}[day]
            exact_ids = (f"{DECREE}#d57-k1-{night_point}",)
        else:
            exact_ids = (f"{LABOR}#d98-k1-{point}",)
        if has_holiday_rest_overlap(query):
            provisions += ((DECREE, 55, (3,)),)
    if result.benefit_type == "MATERNITY_PATERNITY" and result.variables.get("is_second_child"):
        provisions += (("ND_168_2026", 2, (1,)),)
    conditions = {
        "NIGHT_WAGE": "Áp dụng cho giờ làm việc bình thường vào ban đêm từ 22 giờ đến 06 giờ. Tổng 130% đã bao gồm lương cơ bản 100% và phần trả thêm ít nhất 30%; nếu lương cơ bản đã trả thì chỉ cộng phần trả thêm, tránh tính trùng.",
        "MATERNITY_PATERNITY": "Phép tính dành cho lao động nam đang tham gia BHXH bắt buộc khi vợ sinh con. Tiền lương dùng để tính là bình quân 6 tháng gần nhất; nếu đóng chưa đủ 6 tháng thì lấy bình quân các tháng đã đóng. Trợ cấp một lần khi sinh con là quyền lợi khác, cần kiểm tra điều kiện riêng.",
        "SICKNESS": "Số ngày trên là ngày làm việc nghỉ ốm đủ điều kiện, không bao gồm ngày lễ, tết, nghỉ hằng tuần. Đối chiếu giấy tờ y tế và số ngày đã hưởng trước đó trong cùng năm. Nếu không khai số ngày đã hưởng trước đó, phép tính tạm lấy bằng 0.",
        "OVERTIME_WAGE": "Dùng lương giờ thực trả của công việc làm căn cứ, không cộng tiền thưởng và các khoản hỗ trợ không liên quan đến công việc. Ngày nghỉ hằng tuần phải là ngày nghỉ của chính người lao động; các bên chỉ được thỏa thuận mức trả cao hơn mức tối thiểu pháp luật quy định.",
        "PENSION": "Đây là số tiền theo dữ kiện đã cung cấp khi đáp ứng điều kiện hưởng. Cần kiểm tra riêng tuổi nghỉ hưu, đối tượng tham gia, điều kiện suy giảm nếu nghỉ sớm và điều kiện chuyển tiếp nếu yêu cầu mức sàn.",
    }[result.benefit_type]
    if result.benefit_type == "OVERTIME_WAGE" and has_holiday_rest_overlap(query):
        conditions = ("Khoản 3 Điều 55 Nghị định 145/2020/NĐ-CP quy định giờ làm thêm vào chính ngày lễ trùng "
                      "ngày nghỉ hằng tuần được tính theo ngày lễ. Giờ làm thêm vào ngày nghỉ bù của dịp đó "
                      "được tính theo ngày nghỉ hằng tuần. " + conditions)

    if is_dual_branch_night_ot:
        a200 = float(result.variables["amount_no_day_ot"])
        a210 = float(result.variables["amount_with_day_ot"])
        guide = (
            f"**Kết quả đối chiếu theo 02 trường hợp: {a200:,.0f} VNĐ (200%) hoặc {a210:,.0f} VNĐ (210%)**\n\n"
            + result.explanation
            + "\n\n**Cách tính chi tiết**\n\n"
            + "\n".join("- " + line for line in result.breakdown)
            + "\n\n**Điều kiện áp dụng**\n\n"
            + conditions
        )
        return LookupTopic("calculation_overtime_wage_dual_branch", "", provisions, guide, exact_chunk_ids=exact_ids)

    if "already_paid" in result.variables:
        rem = float(result.variables.get("remaining_due", 0.0))
        paid = float(result.variables.get("already_paid", 0.0))
        header_line = (
            f"**Kết quả đối chiếu: Tối thiểu {result.total_amount:,.0f} VNĐ | Đã thanh toán {paid:,.0f} VNĐ | Còn thiếu {rem:,.0f} VNĐ**"
        )
    else:
        header_line = f"**Kết quả tính: {result.total_amount:,.0f} VNĐ**"
    guide = (header_line + "\n\n"
             + result.explanation + "\n\n**Cách tính**\n\n"
             + "\n".join("- " + line for line in result.breakdown)
             + "\n\n**Điều kiện áp dụng**\n\n" + conditions)
    return LookupTopic("calculation_" + result.benefit_type.lower(), "", provisions, guide, exact_chunk_ids=exact_ids)
