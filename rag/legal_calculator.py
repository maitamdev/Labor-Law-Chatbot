# -*- coding: utf-8 -*-
"""
VietLabor AI - Phase 5H.1 Legal Benefit Calculation Engine
rag/legal_calculator.py

Deterministic calculation engine derived strictly from canonical legal provisions:
1. Chế độ thai sản (Maternity Benefit):
   - Điều 58, 59 Luật BHXH (19/VBHN-VPQH)
2. Chế độ ốm đau (Sickness Benefit):
   - Điều 43, 45 Luật BHXH (19/VBHN-VPQH) & TT 12/2025/TT-BNV
3. BHXH một lần (Lump-sum Social Insurance):
   - Điều 70 Luật BHXH (19/VBHN-VPQH) & Điều 19 NĐ 158/2025/NĐ-CP
4. Chế độ hưu trí (Pension Benefit):
   - Điều 64, 65, 66 Luật BHXH (19/VBHN-VPQH) & Điều 169 Bộ luật Lao động
5. Bồi thường TNLĐ từ người sử dụng lao động (Employer Accident Compensation):
   - Điều 38, 39 Luật ATVSLĐ (84/2015/QH13) & Điều 3 06/VBHN-BNV (2026)
6. Trợ cấp TNLĐ từ Quỹ bảo hiểm TNLĐ-BNN (Insurance Fund Accident Benefit):
   - Điều 48, 49 Luật ATVSLĐ (84/2015/QH13) & 04/VBHN-BNV (2026)
"""
from __future__ import annotations

import math
import re
import unicodedata
from dataclasses import dataclass, field
from datetime import date
from typing import Any, Dict, List, Optional

from rag.calculation_inputs import (
    already_paid_amount,
    asks_allowance_wage_basis,
    asks_formula_only,
    event_date,
    has_asserted_overtime,
    has_regional_minimum_wage_phrase,
    hourly_salary,
    minimum_wage_units,
    monthly_salary_explicit,
    overtime_hours,
    parse_daytime_overtime,
    parse_is_night_overtime,
    parse_minimum_wage_region,
    parse_overtime_day_type,
    parse_salary,
    reference_salary_at,
    standard_monthly_hours,
    vietnam_today,
)
from rag.calculation_inputs import (
    contribution_years as parse_contribution_years,
)

# Compatibility export only. Calculations resolve the rate at call/event time.
CURRENT_REFERENCE_SALARY = reference_salary_at()


def standard_pension_rate(contribution_years: float, is_female: bool) -> tuple[float, str, str]:
    """Rate for an eligible worker, after statutory rounding of the contribution period."""
    if is_female:
        base_years = 15.0
        base_rate = 0.45
        rate = base_rate + max(0.0, contribution_years - base_years) * 0.02
        rate = min(0.75, rate)
        formula_id = "PENSION_FEMALE_STANDARD"
        rate_desc = f"Lao động nữ: 15 năm đầu = 45% + {(contribution_years - 15) * 2:.1f}% ({contribution_years - 15:.1f} năm x 2%) = {rate * 100:.1f}% (tối đa 75%)"
    else:
        if contribution_years >= 20.0:
            base_years = 20.0
            base_rate = 0.45
            rate = base_rate + max(0.0, contribution_years - base_years) * 0.02
            rate = min(0.75, rate)
            formula_id = "PENSION_MALE_STANDARD"
            rate_desc = f"Lao động nam (>=20 năm): 20 năm đầu = 45% + {(contribution_years - 20) * 2:.1f}% ({contribution_years - 20:.1f} năm x 2%) = {rate * 100:.1f}% (tối đa 75%)"
        else:
            base_years = 15.0
            base_rate = 0.40
            rate = base_rate + (contribution_years - 15.0) * 0.01
            formula_id = "PENSION_MALE_15_TO_20Y"
            rate_desc = f"Lao động nam (15-20 năm): 15 năm đầu = 40% + {(contribution_years - 15) * 1:.2f}% ({contribution_years - 15:.1f} năm x 1%) = {rate * 100:.2f}%"
    return rate, formula_id, rate_desc


@dataclass
class FormulaMetadata:
    """Formal metadata registry for statutory benefit formulas."""
    formula_id: str
    domain: str
    legal_source: str
    article: str
    clause: str
    effective_from: str
    effective_to: Optional[str]
    applicability_conditions: str
    required_inputs: List[str]
    formula: str
    rounding_rule: str


FORMULA_REGISTRY: Dict[str, FormulaMetadata] = {
    "SICKNESS_STANDARD_75": FormulaMetadata(
        formula_id="SICKNESS_STANDARD_75",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 45",
        clause="Khoản 2, Khoản 5",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Nghỉ việc do ốm đau thông thường trong giới hạn ngày quy định tại Điều 43",
        required_inputs=["preceding_salary", "sick_days"],
        formula="Tổng tiền = (Tiền lương tháng đóng BHXH liền kề * 75% / 24) * Số ngày nghỉ",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "SICKNESS_LONGTERM_65": FormulaMetadata(
        formula_id="SICKNESS_LONGTERM_65",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 45",
        clause="Khoản 3 Điểm a",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Bệnh dài ngày điều trị hết hạn mức ngày hưởng trong năm tại Điều 43 và có thời gian đóng BHXH từ đủ 30 năm trở lên",
        required_inputs=["preceding_salary", "sick_days", "contribution_years"],
        formula="Tổng tiền = tiền ngày trong hạn mức ở 75% + tiền ngày hưởng tiếp ở 65% (mỗi ngày chia 24)",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "SICKNESS_LONGTERM_55": FormulaMetadata(
        formula_id="SICKNESS_LONGTERM_55",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 45",
        clause="Khoản 3 Điểm b",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Bệnh dài ngày điều trị hết hạn mức ngày hưởng trong năm tại Điều 43 và có thời gian đóng BHXH từ đủ 15 năm đến dưới 30 năm",
        required_inputs=["preceding_salary", "sick_days", "contribution_years"],
        formula="Tổng tiền = tiền ngày trong hạn mức ở 75% + tiền ngày hưởng tiếp ở 55% (mỗi ngày chia 24)",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "SICKNESS_LONGTERM_50": FormulaMetadata(
        formula_id="SICKNESS_LONGTERM_50",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 45",
        clause="Khoản 3 Điểm c",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Bệnh dài ngày điều trị hết hạn mức ngày hưởng trong năm tại Điều 43 và có thời gian đóng BHXH dưới 15 năm",
        required_inputs=["preceding_salary", "sick_days", "contribution_years"],
        formula="Tổng tiền = tiền ngày trong hạn mức ở 75% + tiền ngày hưởng tiếp ở 50% (mỗi ngày chia 24)",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "SICKNESS_ARMED_FORCES_100": FormulaMetadata(
        formula_id="SICKNESS_ARMED_FORCES_100",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 45",
        clause="Khoản 4, Khoản 5",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Sĩ quan, quân nhân chuyên nghiệp, công an nhân dân thuộc diện hưởng 100% lương",
        required_inputs=["preceding_salary", "sick_days"],
        formula="Tổng tiền = (Tiền lương tháng đóng BHXH liền kề * 100% / 24) * Số ngày nghỉ",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "MATERNITY_STANDARD": FormulaMetadata(
        formula_id="MATERNITY_STANDARD",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 58, 59",
        clause="Khoản 1 Điều 59 & Điều 58",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Lao động nữ sinh con đóng đủ từ 6 tháng BHXH trong 12 tháng trước sinh",
        required_inputs=["avg_salary_6m", "leave_months", "children_count"],
        formula="Tổng tiền = (100% * Lương BQ 6 tháng * Số tháng nghỉ) + (2.0 * Mức tham chiếu * Số con)",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "MATERNITY_UNDER_6M": FormulaMetadata(
        formula_id="MATERNITY_UNDER_6M",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 59",
        clause="Khoản 1",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Người lao động đóng BHXH chưa đủ 6 tháng (thuộc trường hợp đặc thù theo quy định)",
        required_inputs=["avg_salary_contributed", "leave_months"],
        formula="Trợ cấp thai sản = Lương bình quân các tháng đã đóng * Số tháng nghỉ",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "MATERNITY_PATERNITY": FormulaMetadata(
        formula_id="MATERNITY_PATERNITY",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 53, 59",
        clause="Khoản 2 Điều 53 & Khoản 2 Điều 59",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Lao động nam đang tham gia BHXH có vợ sinh con; lần nghỉ cuối bắt đầu trong 60 ngày kể từ ngày sinh (Điều 53 khoản 3)",
        required_inputs=["avg_salary_6m", "paternity_days"],
        formula="Trợ cấp thai sản nam = (Lương BQ 6 tháng / 24) * Số ngày nghỉ",
        rounding_rule="Làm tròn đến hàng đơn vị VNĐ",
    ),
    "LUMP_SUM_BHXH_STANDARD": FormulaMetadata(
        formula_id="LUMP_SUM_BHXH_STANDARD",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH & NĐ 158/2025/NĐ-CP",
        article="Điều 70 19/VBHN-VPQH & Điều 19 NĐ 158",
        clause="Khoản 2 Điều 70",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Người lao động đủ điều kiện hưởng BHXH một lần theo Khoản 1 Điều 70",
        required_inputs=["avg_salary", "years_before_2014", "years_from_2014"],
        formula="BHXH một lần = Lương BQ * (1.5 * số năm trước 2014 + 2.0 * số năm từ 2014)",
        rounding_rule="Tháng lẻ: 1-6 tháng = 0.5 năm; 7-11 tháng = 1.0 năm",
    ),
    "PENSION_FEMALE_STANDARD": FormulaMetadata(
        formula_id="PENSION_FEMALE_STANDARD",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 64, Điều 66",
        clause="Khoản 1 Điểm a Điều 66",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Lao động nữ đủ tuổi Điều 169 BLLĐ và có đủ từ 15 năm đóng BHXH trở lên",
        required_inputs=["avg_salary", "contribution_years"],
        formula="Tỷ lệ = 45% (15 năm đầu) + 2% * (số năm - 15), tối đa 75%. Lương hưu = Tỷ lệ * Lương BQ",
        rounding_rule="Tỷ lệ tối đa 75%",
    ),
    "PENSION_MALE_STANDARD": FormulaMetadata(
        formula_id="PENSION_MALE_STANDARD",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 64, Điều 66",
        clause="Khoản 1 Điểm b Điều 66",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Lao động nam đủ tuổi Điều 169 BLLĐ và có đủ từ 20 năm đóng BHXH trở lên",
        required_inputs=["avg_salary", "contribution_years"],
        formula="Tỷ lệ = 45% (20 năm đầu) + 2% * (số năm - 20), tối đa 75%. Lương hưu = Tỷ lệ * Lương BQ",
        rounding_rule="Tỷ lệ tối đa 75%",
    ),
    "PENSION_MALE_15_TO_20Y": FormulaMetadata(
        formula_id="PENSION_MALE_15_TO_20Y",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 64, Điều 66",
        clause="Khoản 1 Điểm b Điều 66",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Lao động nam đủ tuổi Điều 169 BLLĐ và có từ đủ 15 năm đến dưới 20 năm đóng BHXH",
        required_inputs=["avg_salary", "contribution_years"],
        formula="Tỷ lệ = 40% (15 năm đầu) + 1% * (số năm - 15). Lương hưu = Tỷ lệ * Lương BQ",
        rounding_rule="Tỷ lệ phần trăm làm tròn 2 chữ số thập phân",
    ),
    "PENSION_EARLY_IMPAIRMENT": FormulaMetadata(
        formula_id="PENSION_EARLY_IMPAIRMENT",
        domain="SOCIAL_INSURANCE",
        legal_source="19/VBHN-VPQH (Luật BHXH)",
        article="Điều 65, Điều 66",
        clause="Khoản 3 Điều 66",
        effective_from="2025-07-01",
        effective_to=None,
        applicability_conditions="Nghỉ hưu trước tuổi do suy giảm KNLĐ từ 61% trở lên, có đủ từ 20 năm đóng BHXH",
        required_inputs=["avg_salary", "contribution_years", "years_early"],
        formula="Giảm 2% mỗi năm nghỉ sớm; lẻ dưới 6 tháng không giảm, từ đủ 6 đến dưới 12 tháng giảm 1%",
        rounding_rule="Giảm 2%/năm",
    ),
    "EMPLOYER_ACCIDENT_5_TO_10": FormulaMetadata(
        formula_id="EMPLOYER_ACCIDENT_5_TO_10",
        domain="OCCUPATIONAL_SAFETY",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 06/BNV",
        article="Điều 38",
        clause="Khoản 4 Điểm a",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="Suy giảm KNLĐ từ 5% đến 10% do tai nạn lao động thuộc trách nhiệm NSDLĐ",
        required_inputs=["monthly_salary", "impairment_percent"],
        formula="Bồi thường = Ít nhất 1.5 tháng tiền lương hợp đồng",
        rounding_rule="Hệ số cố định 1.5 tháng lương",
    ),
    "EMPLOYER_ACCIDENT_11_TO_80": FormulaMetadata(
        formula_id="EMPLOYER_ACCIDENT_11_TO_80",
        domain="OCCUPATIONAL_SAFETY",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 06/BNV",
        article="Điều 38",
        clause="Khoản 4 Điểm a",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="Suy giảm KNLĐ từ 11% đến 80% do tai nạn lao động thuộc trách nhiệm NSDLĐ",
        required_inputs=["monthly_salary", "impairment_percent"],
        formula="Bồi thường = [1.5 + (Tỷ lệ suy giảm - 10) * 0.4] * Tiền lương tháng",
        rounding_rule="Mỗi 1% tăng thêm cộng 0.4 tháng lương",
    ),
    "EMPLOYER_ACCIDENT_81_PLUS": FormulaMetadata(
        formula_id="EMPLOYER_ACCIDENT_81_PLUS",
        domain="OCCUPATIONAL_SAFETY",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 06/BNV",
        article="Điều 38",
        clause="Khoản 4 Điểm b",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="Suy giảm KNLĐ từ 81% trở lên hoặc chết do TNLĐ thuộc trách nhiệm NSDLĐ",
        required_inputs=["monthly_salary"],
        formula="Bồi thường = Ít nhất 30.0 tháng tiền lương hợp đồng",
        rounding_rule="Hệ số tối thiểu 30 tháng lương",
    ),
    "EMPLOYER_ACCIDENT_FAULT": FormulaMetadata(
        formula_id="EMPLOYER_ACCIDENT_FAULT",
        domain="OCCUPATIONAL_SAFETY",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 06/BNV",
        article="Điều 38",
        clause="Khoản 5",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="TNLĐ xảy ra hoàn toàn do lỗi của chính người lao động",
        required_inputs=["monthly_salary", "impairment_percent"],
        formula="Trợ cấp = Ít nhất 40% của mức bồi thường tương ứng quy định tại Điều 38",
        rounding_rule="Nhân hệ số 0.4 trên mức bồi thường chuẩn",
    ),
    "FUND_ACCIDENT_ONE_TIME": FormulaMetadata(
        formula_id="FUND_ACCIDENT_ONE_TIME",
        domain="OCCUPATIONAL_ACCIDENT_DISEASE",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 04/BNV",
        article="Điều 48",
        clause="Khoản 1 & Khoản 2",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="Suy giảm KNLĐ từ 5% đến 30% do TNLĐ-BNN (chi trả từ Quỹ BH TNLĐ-BNN)",
        required_inputs=["impairment_percent", "reference_salary", "years_insured", "monthly_salary"],
        formula="Trợ cấp = [5.0 + (P - 5) * 0.5] * Mức tham chiếu + [0.5 + (Năm - 1) * 0.3] * Lương đóng BHXH",
        rounding_rule="Chi trả một lần",
    ),
    "FUND_ACCIDENT_MONTHLY": FormulaMetadata(
        formula_id="FUND_ACCIDENT_MONTHLY",
        domain="OCCUPATIONAL_ACCIDENT_DISEASE",
        legal_source="Luật ATVSLĐ 84/2015 & VBHN 04/BNV",
        article="Điều 49",
        clause="Khoản 1 & Khoản 2",
        effective_from="2016-07-01",
        effective_to=None,
        applicability_conditions="Suy giảm KNLĐ từ 31% trở lên do TNLĐ-BNN (chi trả từ Quỹ BH TNLĐ-BNN)",
        required_inputs=["impairment_percent", "reference_salary", "years_insured", "monthly_salary"],
        formula="Trợ cấp tháng = [30% + (P - 31) * 2%] * Mức tham chiếu + [0.5% + (Năm - 1) * 0.3%] * Lương đóng BHXH",
        rounding_rule="Chi trả hàng tháng",
    ),
}


@dataclass
class CalculationResult:
    benefit_type: str
    total_amount: float
    formula_description: str
    legal_basis: str
    variables: Dict[str, Any]
    formula_id: str = ""
    breakdown: List[str] = field(default_factory=list)
    is_eligible: bool = True
    ineligibility_reason: str = ""
    needs_clarification: bool = False
    missing_fields: List[str] = field(default_factory=list)
    explanation: str = ""


class BenefitCalculator:
    """Deterministic, statute-grounded benefit calculator for VietLabor AI."""

    @classmethod
    def get_formula_metadata(cls, formula_id: str) -> Optional[FormulaMetadata]:
        return FORMULA_REGISTRY.get(formula_id)

    @staticmethod
    def _invalid_inputs(benefit_type: str, **fields) -> Optional[CalculationResult]:
        """Reject non-finite, negative, non-numeric and out-of-range inputs."""
        invalid = []
        for name, (value, minimum, maximum, integer) in fields.items():
            if value is None:
                continue  # Required inputs are checked by the individual formula.
            if (isinstance(value, bool) or not isinstance(value, (int, float))
                    or not math.isfinite(value) or value < minimum or value > maximum
                    or (integer and value != int(value))):
                invalid.append(name)
        if not invalid:
            return None
        return CalculationResult(
            benefit_type=benefit_type, total_amount=0.0, formula_description="Chưa thực hiện phép tính",
            legal_basis="", variables={}, needs_clarification=True, missing_fields=invalid,
            explanation="Dữ liệu tính chưa hợp lệ. Cần số tiền dương, thời gian không âm và tỷ lệ suy giảm từ 0 đến 100%; vui lòng kiểm tra lại dữ kiện.",
        )

    # --------------------------------------------------------------------------
    # 1. CHẾ ĐỘ ỐM ĐAU (SICKNESS BENEFIT)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_sickness(
        cls,
        preceding_salary: Optional[float],
        sick_days: Optional[int],
        is_long_term: bool = False,
        contribution_years: Optional[float] = None,
        is_armed_forces: bool = False,
        condition_type: str = "normal",
        sick_days_used: int = 0,
    ) -> CalculationResult:
        """Current Articles 43/45: annual allowance, then long-term continuation.

        Days are working days in the same calendar year. The 2014 law's
        180-day threshold does not apply to the current corpus.
        """
        invalid = cls._invalid_inputs("SICKNESS", preceding_salary=(preceding_salary, 1, 1e15, False),
                                      sick_days=(sick_days, 0.5, 366, False),
                                      sick_days_used=(sick_days_used, 0, 366, False),
                                      contribution_years=(contribution_years, 0, 100, False))
        if invalid:
            return invalid
        missing = []
        if preceding_salary is None or preceding_salary <= 0:
            missing.append("preceding_salary")
        if sick_days is None or sick_days <= 0:
            missing.append("sick_days")
        if not is_armed_forces and contribution_years is None and (is_long_term or (sick_days or 0) + sick_days_used > 30):
            missing.append("contribution_years")
        if missing:
            return CalculationResult(
                benefit_type="SICKNESS", total_amount=0.0, formula_id="SICKNESS_STANDARD_75",
                formula_description="Tính riêng ngày trong hạn mức và ngày hưởng tiếp khi mắc bệnh dài ngày",
                legal_basis="Điều 43, Điều 45 Luật BHXH (19/VBHN-VPQH)",
                variables={"is_long_term": is_long_term, "is_armed_forces": is_armed_forces},
                needs_clarification=True, missing_fields=missing,
                explanation="Cần tiền lương đóng BHXH, số ngày làm việc nghỉ ốm và số năm đóng BHXH để xác định hạn mức hưởng trong năm.",
            )
        assert preceding_salary is not None and sick_days is not None
        years = contribution_years or 0.0
        annual_limit = 60 if years >= 30 else 40 if years >= 15 else 30
        if condition_type in {"hazardous", "heavy_hazardous"}:
            annual_limit += 10
        available = max(0, annual_limit - max(0, sick_days_used))
        standard_days = sick_days if is_armed_forces else min(sick_days, available)
        continued_days = max(0, sick_days - standard_days) if is_long_term and not is_armed_forces else 0
        standard_rate = 1.0 if is_armed_forces else 0.75
        continued_rate = 0.65 if years >= 30 else 0.55 if years >= 15 else 0.50
        formula_id = (f"SICKNESS_LONGTERM_{round(continued_rate * 100)}" if continued_days
                      else "SICKNESS_ARMED_FORCES_100" if is_armed_forces else "SICKNESS_STANDARD_75")
        standard_amount = preceding_salary * standard_rate / 24 * standard_days
        continued_amount = preceding_salary * continued_rate / 24 * continued_days
        total = round(standard_amount + continued_amount, 2)
        rate = continued_rate if continued_days else standard_rate
        breakdown = [
            f"1. Tiền lương làm căn cứ đóng BHXH: {preceding_salary:,.0f} VNĐ/tháng.",
            f"2. Tiền hưởng cho {standard_days} ngày trong hạn mức = "
            f"{preceding_salary:,.0f} × {standard_rate:.0%} / 24 × {standard_days} = {standard_amount:,.0f} VNĐ.",
        ]
        if not is_armed_forces and contribution_years is not None:
            breakdown.append(f"3. Hạn mức trong năm: {annual_limit} ngày làm việc; đã sử dụng trước đợt này: {sick_days_used} ngày.")
        if continued_days:
            breakdown.append(f"4. Bệnh dài ngày hưởng tiếp: {continued_days} ngày × {preceding_salary:,.0f} × {continued_rate:.0%} / 24 = {continued_amount:,.0f} VNĐ.")
        unpaid_days = sick_days - standard_days - continued_days
        if unpaid_days:
            breakdown.append(f"Có {unpaid_days} ngày vượt hạn mức; chưa có căn cứ xác định thuộc bệnh dài ngày để tính hưởng tiếp.")
        return CalculationResult(
            benefit_type="SICKNESS", total_amount=total, formula_id=formula_id,
            formula_description=f"Tổng = (lương × {standard_rate:.0%} × {standard_days} ngày + lương × {continued_rate:.0%} × {continued_days} ngày hưởng tiếp) / 24",
            legal_basis="Điều 43 và các khoản 2, 3, 4, 5 Điều 45 Luật BHXH (19/VBHN-VPQH)",
            variables={"preceding_salary": preceding_salary, "sick_days": sick_days, "rate": rate,
                       "daily_benefit": preceding_salary * rate / 24, "is_long_term": is_long_term,
                       "contribution_years": contribution_years, "is_armed_forces": is_armed_forces,
                       "annual_limit": annual_limit, "standard_days": standard_days,
                       "continued_days": continued_days, "sick_days_used": sick_days_used,
                       "condition_type": condition_type},
            breakdown=breakdown, needs_clarification=False,
            explanation=f"Tiền trợ cấp ốm đau cho số ngày làm việc đủ điều kiện trong đợt này là {total:,.0f} VNĐ. Kết quả tính theo số ngày đã nghỉ trong năm và điều kiện làm việc nêu trên.",
        )

    # --------------------------------------------------------------------------
    # 2. CHẾ ĐỘ THAI SẢN (MATERNITY BENEFIT)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_maternity(
        cls,
        avg_salary_6m: Optional[float],
        contribution_months_in_12m: Optional[int] = None,
        leave_months: Optional[float] = None,
        children_count: int = 1,
        is_paternity: bool = False,
        paternity_case: str = "normal",  # "normal" (5d), "surgery" (7d), "twins" (10d), "twins_surgery" (14d)
        paternity_days: Optional[int] = None,
        reference_salary: Optional[float] = None,
        is_special_condition: bool = False,
        total_contribution_months: Optional[int] = None,
        benefit_date: date | str | None = None,
        is_second_child: bool = False,
        previous_child_alive: bool | None = None,
    ) -> CalculationResult:
        """
        Tính chế độ thai sản theo Điều 50, 53, 58, 59 Luật BHXH (19/VBHN-VPQH).
        Branches:
        - Lao động nữ sinh con: 100% * lương BQ 6 tháng * số tháng nghỉ (sinh 1: 6 tháng, sinh đôi: 7 tháng...)
        - Trợ cấp một lần khi sinh con: 2 lần mức tham chiếu / mỗi con.
        - Trường hợp đóng chưa đủ 6 tháng: tính theo mức bình quân các tháng đã đóng (nếu đủ điều kiện).
        - Lao động nam có vợ sinh con (chế độ thai sản của chồng):
          * Bình thường: 5 ngày
          * Sinh mổ / dưới 32 tuần: 7 ngày
          * Sinh đôi: 10 ngày (+ 3 ngày mỗi con thêm)
          * Sinh đôi sinh mổ: 14 ngày
          * Tiền hưởng = (Lương BQ 6 tháng / 24) * số ngày nghỉ.
        """
        try:
            effective_date = date.fromisoformat(benefit_date) if isinstance(benefit_date, str) else benefit_date or vietnam_today()
        except (ValueError, TypeError):
            return CalculationResult("MATERNITY", 0, "Chưa xác định ngày sinh", "Điều 53 Luật BHXH", {},
                                     needs_clarification=True, missing_fields=["benefit_date"],
                                     explanation="Cần ngày sinh hợp lệ để xác định quy định và mức tham chiếu áp dụng.")
        is_second_child = is_second_child or paternity_case == "second_child"
        second_child_policy = is_second_child and effective_date >= date(2026, 7, 1)
        if second_child_policy and previous_child_alive is None:
            return CalculationResult("MATERNITY_PATERNITY" if is_paternity else "MATERNITY", 0,
                                     "Xác định điều kiện sinh con thứ hai", "Điều 29 Luật Dân số 113/2025/QH15; khoản 1 Điều 2 Nghị định 168/2026/NĐ-CP", {},
                                     needs_clarification=True, missing_fields=["previous_child_alive"],
                                     explanation="Từ 01/07/2026, sinh con thứ hai có chế độ nghỉ 7 tháng cho mẹ, 10 ngày làm việc cho cha. Cần xác nhận: tại thời điểm sinh lần này, người mẹ có một con đẻ còn sống hay không?")
        second_child_policy = second_child_policy and previous_child_alive is True
        if reference_salary is None:
            reference_salary = reference_salary_at(benefit_date)
        invalid = cls._invalid_inputs("MATERNITY", avg_salary_6m=(avg_salary_6m, 1, 1e15, False),
                                      children_count=(children_count, 1, 20, True),
                                      contribution_months_in_12m=(contribution_months_in_12m, 0, 12, True),
                                      total_contribution_months=(total_contribution_months, 0, 1200, True),
                                      leave_months=(leave_months, 0.01, 36, False),
                                      paternity_days=(paternity_days, 1, 100, True),
                                      reference_salary=(reference_salary, 1, 1e15, False))
        if invalid:
            return invalid
        missing: List[str] = []
        if avg_salary_6m is None or avg_salary_6m <= 0:
            missing.append("avg_salary_6m")
        if reference_salary is None and not is_paternity:
            missing.append("reference_salary")
        if (is_special_condition and not is_paternity and contribution_months_in_12m is not None
                and 3 <= contribution_months_in_12m < 6 and total_contribution_months is None):
            missing.append("total_contribution_months")

        if missing:
            return CalculationResult(
                benefit_type="MATERNITY",
                total_amount=0.0,
                formula_id="MATERNITY_STANDARD",
                formula_description="Trợ cấp thai sản = (Lương bình quân * Thời gian nghỉ) + Trợ cấp 1 lần (nếu có)",
                legal_basis="Điều 58, Điều 59 Văn bản hợp nhất 19/VBHN-VPQH",
                variables={"is_paternity": is_paternity, "children_count": children_count},
                needs_clarification=True,
                missing_fields=missing,
                explanation="Cần mức bình quân tiền lương đóng BHXH để tính tiền hưởng; nếu nghỉ dưỡng thai và chỉ đóng 3–5 tháng trong 12 tháng trước sinh, cần thêm tổng thời gian đã đóng BHXH để kiểm tra điều kiện từ đủ 12 tháng.",
            )

        # -- Type narrowing for Pyright --
        assert avg_salary_6m is not None

        # Gate check: contribution threshold (Điều 50)
        if contribution_months_in_12m is not None:
            min_required = 3 if is_special_condition and (total_contribution_months or 0) >= 12 else 6
            if contribution_months_in_12m < min_required and not is_paternity:
                return CalculationResult(
                    benefit_type="MATERNITY",
                    total_amount=0.0,
                    formula_id="MATERNITY_STANDARD",
                    formula_description="Điều kiện: Đóng BHXH từ đủ 6 tháng trở lên trong 12 tháng trước khi sinh (Điều 50)",
                    legal_basis="Khoản 2 Điều 50 Văn bản hợp nhất 19/VBHN-VPQH",
                    variables={"contribution_months_in_12m": contribution_months_in_12m, "min_required": min_required},
                    is_eligible=False,
                    ineligibility_reason=f"Người lao động chỉ đóng {contribution_months_in_12m} tháng, chưa đủ điều kiện tối thiểu {min_required} tháng trong 12 tháng trước khi sinh theo quy định tại Điều 50 Luật BHXH.",
                    needs_clarification=False,
                    explanation=f"Chưa đủ điều kiện hưởng chế độ thai sản khi sinh con do đóng chưa đủ {min_required} tháng BHXH trong 12 tháng trước sinh.",
                )

        # Paternity branch
        if is_paternity:
            days_map = {
                "normal": 5,
                "surgery": 7,
                "c_section": 7,
                "sinh_mo": 7,
                "under_32w": 7,
                "twins": 10,
                "second_child": 10 if second_child_policy else 5,
                "twins_surgery": 14,
                "twins_c_section": 14,
                "sinh_doi_mo": 14,
            }
            if paternity_case not in days_map:
                return CalculationResult("MATERNITY_PATERNITY", 0.0, "Chưa xác định trường hợp sinh", "Điều 53 Luật BHXH", {},
                                         needs_clarification=True, missing_fields=["paternity_case"],
                                         explanation="Cần xác định sinh thường, phẫu thuật, dưới 32 tuần và số con trong lần sinh này.")
            maximum_days = days_map[paternity_case]
            if second_child_policy:
                maximum_days = max(10, maximum_days)
            if children_count >= 2:
                surgery = paternity_case in {"surgery", "c_section", "sinh_mo", "twins_surgery", "twins_c_section", "sinh_doi_mo"}
                maximum_days = (14 if surgery else 10) + (children_count - 2) * 3
            if paternity_days is None:
                paternity_days = maximum_days
            elif paternity_days > maximum_days:
                return CalculationResult("MATERNITY_PATERNITY", 0.0, "Số ngày nghỉ vượt giới hạn", "Điều 53 Luật BHXH", {},
                                         needs_clarification=True, missing_fields=["paternity_days"],
                                         explanation=f"Trường hợp đã khai báo được nghỉ tối đa {maximum_days} ngày làm việc; cần kiểm tra lại số ngày hoặc trường hợp sinh.")

            daily_rate = avg_salary_6m / 24.0
            total = round(daily_rate * paternity_days, 2)
            case_label = {
                "normal": "sinh thường", "surgery": "phẫu thuật", "c_section": "phẫu thuật", "sinh_mo": "phẫu thuật",
                "under_32w": "sinh dưới 32 tuần", "twins": "sinh nhiều con", "second_child": "sinh con thứ hai",
                "twins_surgery": "sinh nhiều con phải phẫu thuật", "twins_c_section": "sinh nhiều con phải phẫu thuật",
                "sinh_doi_mo": "sinh nhiều con phải phẫu thuật",
            }[paternity_case]

            breakdown = [
                "1. Chế độ thai sản của lao động nam khi vợ sinh con (Khoản 2 Điều 53)",
                f"2. Số ngày nghỉ được hưởng theo quy định: {paternity_days} ngày làm việc (trường hợp: {case_label})",
                f"3. Mức hưởng 01 ngày làm việc: {avg_salary_6m:,.0f} / 24 = {daily_rate:,.0f} VNĐ/ngày",
                f"-> Tổng mức hưởng trợ cấp thai sản của chồng: {daily_rate:,.0f} x {paternity_days} = {total:,.0f} VNĐ",
                "Ngày bắt đầu nghỉ của lần cuối phải trong 60 ngày kể từ ngày vợ sinh con (khoản 3 Điều 53).",
            ]
            if is_second_child:
                breakdown.append("Áp dụng chế độ sinh con thứ hai từ 01/07/2026: đã xác nhận người mẹ có một con đẻ còn sống tại thời điểm sinh, theo khoản 1 Điều 2 Nghị định 168/2026/NĐ-CP."
                                 if second_child_policy else "Không áp dụng chế độ tăng thời gian nghỉ khi sinh con thứ hai: ngày sinh trước 01/07/2026 hoặc không có một con đẻ còn sống tại thời điểm sinh.")

            return CalculationResult(
                benefit_type="MATERNITY_PATERNITY",
                total_amount=total,
                formula_id="MATERNITY_PATERNITY",
                formula_description="Trợ cấp thai sản cho nam = (Lương BQ 6 tháng / 24) * Số ngày nghỉ",
                legal_basis="Điều 53 Khoản 2 & Điều 59 Khoản 2 Văn bản hợp nhất 19/VBHN-VPQH",
                variables={
                    "avg_salary_6m": avg_salary_6m,
                    "paternity_days": paternity_days,
                    "paternity_case": paternity_case,
                    "daily_rate": daily_rate,
                    "is_second_child": is_second_child,
                    "previous_child_alive": previous_child_alive,
                    "reference_date": effective_date.isoformat(),
                },
                breakdown=breakdown,
                needs_clarification=False,
                explanation=f"Lao động nam được cơ quan BHXH chi trả chế độ thai sản khi vợ sinh con là {total:,.0f} VNĐ.",
            )

        # Standard female leave branch
        if leave_months is None:
            # 6 months for 1 child, + 1 month per additional child (Khoản 1 Điều 53)
            leave_months = (7.0 if second_child_policy else 6.0) + max(0, children_count - 1) * 1.0

        assert reference_salary is not None
        monthly_benefit = avg_salary_6m * leave_months
        lump_sum_allowance = 2.0 * reference_salary * children_count
        total = monthly_benefit + lump_sum_allowance

        breakdown = [
            f"1. Trợ cấp thai sản hàng tháng ({leave_months} tháng): {avg_salary_6m:,.0f} x {leave_months} = {monthly_benefit:,.0f} VNĐ (Khoản 1 Điều 59)",
            f"2. Trợ cấp một lần khi sinh con ({children_count} con): 2.0 x {reference_salary:,.0f} x {children_count} = {lump_sum_allowance:,.0f} VNĐ (Điều 58)",
            f"-> Tổng số tiền chế độ thai sản nhận được: {total:,.0f} VNĐ",
        ]
        if second_child_policy:
            breakdown.insert(0, "Sinh con thứ hai khi có một con đẻ còn sống: 7 tháng và thêm thời gian nếu sinh nhiều con theo Điều 29 Luật Dân số 113/2025/QH15, khoản 1 Điều 2 Nghị định 168/2026/NĐ-CP, áp dụng từ 01/07/2026.")

        return CalculationResult(
            benefit_type="MATERNITY",
            total_amount=total,
            formula_id="MATERNITY_STANDARD",
            formula_description="Mức hưởng = (100% lương BQ 6 tháng x số tháng nghỉ) + (2.0 x mức tham chiếu x số con)",
            legal_basis="Điều 58, Điều 59 Văn bản hợp nhất 19/VBHN-VPQH",
            variables={
                "avg_salary_6m": avg_salary_6m,
                "leave_months": leave_months,
                "children_count": children_count,
                "reference_salary": reference_salary,
                "reference_date": str(benefit_date or vietnam_today()),
                "monthly_benefit": monthly_benefit,
                "lump_sum_allowance": lump_sum_allowance,
            },
            breakdown=breakdown,
            needs_clarification=False,
            explanation=f"Người lao động đủ điều kiện nghỉ thai sản được nhận tổng cộng {total:,.0f} VNĐ từ cơ quan BHXH.",
        )

    # --------------------------------------------------------------------------
    # 3. BHXH MỘT LẦN (LUMP-SUM SOCIAL INSURANCE)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_lump_sum_bhxh(
        cls,
        avg_salary: Optional[float] = None,
        years_before_2014: float = 0.0,
        years_from_2014: float = 0.0,
        months_before_2014: int = 0,
        months_from_2014: int = 0,
        is_eligible: bool = True,
        ineligibility_reason: str = "",
        avg_salary_all: Optional[float] = None,
    ) -> CalculationResult:
        """
        Tính BHXH một lần theo Điều 70 Luật BHXH (19/VBHN-VPQH) & Điều 19 NĐ 158/2025/NĐ-CP.
        Rounding rules:
        - Tháng lẻ 1 đến 6 tháng = 0.5 năm; 7 đến 11 tháng = 1.0 năm.
        - Trước 2014: 1.5 tháng mức BQ / năm.
        - Từ 2014 trở đi: 2.0 tháng mức BQ / năm.
        - Đóng dưới 1 năm: tính bằng số tiền đã đóng, tối đa bằng 2 tháng mức bình quân.
        """
        effective_salary = avg_salary if avg_salary is not None else avg_salary_all
        invalid = cls._invalid_inputs("LUMP_SUM_BHXH", avg_salary=(effective_salary, 1, 1e15, False),
                                      years_before_2014=(years_before_2014, 0, 100, False),
                                      years_from_2014=(years_from_2014, 0, 100, False),
                                      months_before_2014=(months_before_2014, 0, 11, True),
                                      months_from_2014=(months_from_2014, 0, 11, True))
        if invalid:
            return invalid

        # Check eligibility gate
        if not is_eligible:
            reason = ineligibility_reason or "Người lao động chưa đáp ứng các điều kiện rút BHXH một lần theo Khoản 1 Điều 70 Luật BHXH (như sau 12 tháng nghỉ việc, ra nước ngoài định cư, hoặc mắc bệnh hiểm nghèo)."
            return CalculationResult(
                benefit_type="LUMP_SUM_BHXH",
                total_amount=0.0,
                formula_id="LUMP_SUM_BHXH_STANDARD",
                formula_description="Điều kiện rút BHXH một lần: Khoản 1 Điều 70 19/VBHN-VPQH",
                legal_basis="Điều 70 Văn bản hợp nhất 19/VBHN-VPQH & Nghị định 158/2025/NĐ-CP",
                variables={"is_eligible": False},
                is_eligible=False,
                ineligibility_reason=reason,
                needs_clarification=False,
                explanation=reason,
            )

        if effective_salary is None or effective_salary <= 0:
            return CalculationResult(
                benefit_type="LUMP_SUM_BHXH",
                total_amount=0.0,
                formula_id="LUMP_SUM_BHXH_STANDARD",
                formula_description="BHXH một lần = Lương bình quân * (1.5 * năm trước 2014 + 2.0 * năm từ 2014)",
                legal_basis="Điều 70 Văn bản hợp nhất 19/VBHN-VPQH & Điều 19 Nghị định 158/2025/NĐ-CP",
                variables={"years_before_2014": years_before_2014, "years_from_2014": years_from_2014},
                needs_clarification=True,
                missing_fields=["avg_salary"],
                explanation="Cần cung cấp mức bình quân tiền lương tháng đóng BHXH của toàn bộ quá trình đóng để tính chính xác số tiền BHXH một lần.",
            )

        before_months = round(years_before_2014 * 12) + months_before_2014
        after_months = round(years_from_2014 * 12) + months_from_2014
        actual_months = before_months + after_months
        if actual_months == 0:
            return CalculationResult("LUMP_SUM_BHXH", 0.0, "Chưa đủ dữ kiện thời gian đóng", "Điều 70 Luật BHXH", {},
                                     needs_clarification=True, missing_fields=["contribution_months"],
                                     explanation="Cần tổng số tháng/năm đã đóng BHXH, tách thời gian trước và từ năm 2014.")
        # Carry pre-2014 remainder to the later period, retaining whole years
        # when the two remainders together exceed twelve months.
        tot_years_before, remainder_before = divmod(before_months, 12)
        tot_years_from, extra_months = divmod(after_months + remainder_before, 12)
        tot_years_from += 0.5 if 1 <= extra_months <= 6 else 1.0 if extra_months >= 7 else 0.0

        # Under 1 year contribution rule (Điểm c Khoản 2 Điều 70)
        if actual_months < 12:
            # 22% of total contribution salaries, capped at 2 * avg_salary
            # Estimated based on months contributed (e.g., 0.5 year = 6 months * 0.22 * avg = 1.32 avg)
            months_multiplier = min(2.0, actual_months * 0.22)
            total = round(months_multiplier * effective_salary, 2)
            formula_id = "LUMP_SUM_BHXH_STANDARD"
            breakdown = [
                f"1. Thời gian đóng BHXH dưới 01 năm ({actual_months} tháng đóng): Điểm c Khoản 2 Điều 70 19/VBHN-VPQH",
                "2. Mức hưởng bằng số tiền đã đóng vào quỹ (22% x tổng tiền lương đóng), tối đa bằng 02 tháng mức bình quân",
                f"3. Hệ số hưởng áp dụng: {months_multiplier:.2f} tháng lương bình quân",
                f"-> Tổng số tiền BHXH một lần nhận được: {total:,.0f} VNĐ",
            ]
        else:
            months_multiplier = (tot_years_before * 1.5) + (tot_years_from * 2.0)
            total = round(months_multiplier * effective_salary, 2)
            formula_id = "LUMP_SUM_BHXH_STANDARD"
            breakdown = [
                f"1. Thời gian đóng trước 2014 ({tot_years_before:.1f} năm): {tot_years_before:.1f} x 1.5 = {tot_years_before * 1.5:.2f} tháng",
                f"2. Thời gian đóng từ 2014 trở đi ({tot_years_from:.1f} năm): {tot_years_from:.1f} x 2.0 = {tot_years_from * 2.0:.2f} tháng",
                f"3. Tổng số tháng hưởng trợ cấp: {months_multiplier:.2f} tháng lương bình quân",
                f"-> Tổng số tiền BHXH một lần nhận được: {months_multiplier:.2f} x {effective_salary:,.0f} = {total:,.0f} VNĐ",
            ]

        return CalculationResult(
            benefit_type="LUMP_SUM_BHXH",
            total_amount=total,
            formula_id=formula_id,
            formula_description="BHXH một lần = Lương bình quân x (1.5 x số năm trước 2014 + 2.0 x số năm từ 2014)",
            legal_basis="Điều 70 Văn bản hợp nhất 19/VBHN-VPQH & Điều 19 Nghị định 158/2025/NĐ-CP",
            variables={
                "avg_salary": effective_salary,
                "years_before_2014": tot_years_before,
                "years_from_2014": tot_years_from,
                "months_multiplier": months_multiplier,
                "actual_contribution_months": actual_months,
            },
            breakdown=breakdown,
            needs_clarification=False,
            explanation=f"Với {actual_months} tháng đóng BHXH, số tiền tính được là {total:,.0f} VNĐ, nếu đáp ứng điều kiện hưởng BHXH một lần.",
        )

    # --------------------------------------------------------------------------
    # 4. CHẾ ĐỘ HƯU TRÍ (PENSION BENEFIT)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_pension(
        cls,
        avg_salary: Optional[float],
        gender: Optional[str],  # "female" or "male"
        contribution_years: Optional[float],
        years_early: float = 0.0,
        reference_salary: Optional[float] = None,
        minimum_pension_eligible: bool = False,
    ) -> CalculationResult:
        """
        Tính mức lương hưu hằng tháng theo Điều 64, 65, 66 Luật BHXH (19/VBHN-VPQH).
        Branches:
        - Nữ: 15 năm = 45%, mỗi năm sau + 2%, tối đa 75% (đạt tại 30 năm).
        - Nam:
          * Đóng >= 20 năm: 20 năm = 45%, mỗi năm sau + 2%, tối đa 75% (đạt tại 35 năm).
          * Đóng từ 15 đến dưới 20 năm: 15 năm = 40%, mỗi năm sau + 1%.
        - Nghỉ hưu sớm do suy giảm KNLĐ (Điều 65): giảm 2% cho mỗi năm nghỉ hưu trước tuổi.
        - Chỉ áp sàn mức tham chiếu khi xác nhận đủ điều kiện chuyển tiếp tại khoản 11 Điều 141.
        """
        invalid = cls._invalid_inputs("PENSION", avg_salary=(avg_salary, 1, 1e15, False),
                                      contribution_years=(contribution_years, 0, 100, False),
                                      years_early=(years_early, 0, 50, False),
                                      reference_salary=(reference_salary, 1, 1e15, False))
        if invalid:
            return invalid
        missing: List[str] = []
        if avg_salary is None or avg_salary <= 0:
            missing.append("avg_salary")
        if not isinstance(gender, str) or gender.lower() not in ["female", "male", "nu", "nam", "nữ"]:
            missing.append("gender")
        if contribution_years is None or contribution_years <= 0:
            missing.append("contribution_years")

        if missing:
            labels = {"avg_salary": "mức bình quân tiền lương tháng đóng BHXH", "gender": "giới tính",
                      "contribution_years": "tổng số năm đã đóng BHXH"}
            return CalculationResult(
                benefit_type="PENSION",
                total_amount=0.0,
                formula_id="PENSION_FEMALE_STANDARD",
                formula_description="Lương hưu hằng tháng = Tỷ lệ hưởng (%) * Mức bình quân tiền lương tháng đóng BHXH",
                legal_basis="Điều 64, Điều 66 Văn bản hợp nhất 19/VBHN-VPQH (Luật BHXH)",
                variables={"years_early": years_early},
                needs_clarification=True,
                missing_fields=missing,
                explanation=("Lương hưu hằng tháng bằng tỷ lệ hưởng nhân với mức bình quân tiền lương tháng đóng BHXH. "
                             "Để tính số tiền của bạn, bạn cho biết " + " và ".join(labels[name] for name in missing) + " được không?"),
            )

        # -- Type narrowing for Pyright --
        assert avg_salary is not None
        assert gender is not None
        assert contribution_years is not None

        if years_early > 0 and contribution_years < 20:
            return CalculationResult("PENSION", 0.0, "Điều kiện nghỉ hưu do suy giảm khả năng lao động", "Điều 65 Luật BHXH", {},
                                     is_eligible=False, ineligibility_reason="Chưa đủ 20 năm đóng BHXH theo Điều 65.",
                                     explanation="Nghỉ hưu trước tuổi do suy giảm khả năng lao động cần từ đủ 20 năm đóng BHXH và các điều kiện tuổi, suy giảm tương ứng.")

        g = gender.lower()
        is_female = g in ["female", "nu", "nữ"]

        # Minimum tenure gate under current law (Điều 64)
        if contribution_years < 15.0:
            return CalculationResult(
                benefit_type="PENSION",
                total_amount=0.0,
                formula_id="PENSION_FEMALE_STANDARD" if is_female else "PENSION_MALE_STANDARD",
                formula_description="Điều kiện hưởng lương hưu: Đóng BHXH từ đủ 15 năm trở lên (Điều 64)",
                legal_basis="Điều 64 Văn bản hợp nhất 19/VBHN-VPQH",
                variables={"contribution_years": contribution_years},
                is_eligible=False,
                ineligibility_reason=f"Thời gian đóng BHXH là {contribution_years:.1f} năm, chưa đủ điều kiện tối thiểu 15 năm đóng BHXH để hưởng lương hưu theo Điều 64 19/VBHN-VPQH.",
                needs_clarification=False,
                explanation=f"Người lao động chưa đủ điều kiện hưởng lương hưu hàng tháng vì thời gian đóng BHXH mới đạt {contribution_years:.1f} năm (yêu cầu từ đủ 15 năm).",
            )

        # Eligibility uses actual months; only the benefit rate rounds partial
        # contribution years (Article 5(6)), after the minimum-tenure gates.
        actual_contribution_years = contribution_years
        full_years, extra_months = divmod(round(contribution_years * 12), 12)
        contribution_years = full_years + (0.5 if 0 < extra_months <= 6 else 1 if extra_months > 6 else 0)
        rate, formula_id, rate_desc = standard_pension_rate(contribution_years, is_female)

        # Early retirement deduction (Khoản 3 Điều 66); whole months, not
        # linear interpolation of the yearly 2% rate.
        deduction = 0.0
        if years_early > 0:
            whole_years, remaining_months = divmod(round(years_early * 12), 12)
            deduction = whole_years * 0.02 + (0.01 if remaining_months >= 6 else 0.0)
            rate = max(0.0, rate - deduction)
            formula_id = "PENSION_EARLY_IMPAIRMENT"

        monthly_pension = round(rate * avg_salary, 2)
        reference_salary = reference_salary if reference_salary is not None else reference_salary_at()
        apply_floor = minimum_pension_eligible is True and actual_contribution_years >= 20 and reference_salary is not None
        effective_pension = max(monthly_pension, reference_salary) if apply_floor and reference_salary is not None else monthly_pension

        breakdown = [
            f"1. Giới tính: {'Nữ' if is_female else 'Nam'}, Thời gian đóng BHXH thực tế: {round(actual_contribution_years * 12)} tháng; tính mức hưởng: {contribution_years:.1f} năm theo khoản 6 Điều 5.",
            f"2. Tỷ lệ hưởng lương hưu tiêu chuẩn: {rate_desc}",
        ]
        if years_early > 0:
            breakdown.append(f"3. Giảm trừ nghỉ hưu trước tuổi ({years_early} năm): -{deduction * 100:.1f}% (Khoản 3 Điều 66)")
            breakdown.append(f"4. Tỷ lệ hưởng sau giảm trừ: {rate * 100:.2f}%")
        breakdown.append(f"-> Mức lương hưu theo tỷ lệ: {rate * 100:.2f}% x {avg_salary:,.0f} = {monthly_pension:,.0f} VNĐ/tháng")
        breakdown.append(f"Áp dụng mức sàn {reference_salary:,.0f} VNĐ theo khoản 11 Điều 141." if apply_floor
                         else "Chưa áp dụng mức sàn: cần kiểm tra riêng điều kiện chuyển tiếp tại khoản 11 Điều 141. Phép tính chưa xác nhận điều kiện về tuổi và suy giảm khả năng lao động.")

        return CalculationResult(
            benefit_type="PENSION",
            total_amount=effective_pension,
            formula_id=formula_id,
            formula_description="Lương hưu = Tỷ lệ hưởng (%) * Lương bình quân đóng BHXH (Khoản 1, 3 Điều 66)",
            legal_basis="Điều 64, Điều 66 Văn bản hợp nhất 19/VBHN-VPQH",
            variables={
                "avg_salary": avg_salary,
                "gender": "female" if is_female else "male",
                "contribution_years": actual_contribution_years,
                "benefit_contribution_years": contribution_years,
                "years_early": years_early,
                "pension_rate": rate,
                "monthly_pension": effective_pension,
                "minimum_pension_applied": apply_floor,
            },
            breakdown=breakdown,
            needs_clarification=False,
            explanation=f"Mức lương hưu hàng tháng của người lao động được xác định là {effective_pension:,.0f} VNĐ/tháng.",
        )

    # --------------------------------------------------------------------------
    # 5. BỒI THƯỜNG TNLĐ TỪ NSDLĐ (EMPLOYER ACCIDENT COMPENSATION)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_employer_accident_compensation(
        cls,
        monthly_salary: Optional[float],
        impairment_percent: Optional[int],
        is_employee_fault: bool = False,
    ) -> CalculationResult:
        """
        Tính bồi thường/trợ cấp TNLĐ của người sử dụng lao động theo Điều 38, 39 Luật ATVSLĐ & Điều 3 06/VBHN-BNV.
        Thresholds:
        - 5% - 10%: ít nhất 1.5 tháng tiền lương.
        - 11% - 80%: 1.5 + (P - 10) * 0.4 tháng tiền lương.
        - >= 81% hoặc chết: ít nhất 30.0 tháng tiền lương.
        - Lỗi do người lao động: ít nhất 40% mức bồi thường tương ứng.
        """
        invalid = cls._invalid_inputs("EMPLOYER_ACCIDENT_COMPENSATION", monthly_salary=(monthly_salary, 1, 1e15, False),
                                      impairment_percent=(impairment_percent, 0, 100, True))
        if invalid:
            return invalid
        missing: List[str] = []
        if monthly_salary is None or monthly_salary <= 0:
            missing.append("monthly_salary")
        if impairment_percent is None or impairment_percent < 5:
            missing.append("impairment_percent")

        if missing:
            return CalculationResult(
                benefit_type="EMPLOYER_ACCIDENT_COMPENSATION",
                total_amount=0.0,
                formula_id="EMPLOYER_ACCIDENT_5_TO_10",
                formula_description="Bồi thường TNLĐ = Hệ số tháng lương theo mức suy giảm * Tiền lương tháng",
                legal_basis="Điều 38, Điều 39 Luật An toàn, vệ sinh lao động 84/2015/QH13 & Văn bản hợp nhất 06/VBHN-BNV",
                variables={"is_employee_fault": is_employee_fault},
                needs_clarification=True,
                missing_fields=missing,
                explanation="Cần cung cấp mức tiền lương theo hợp đồng lao động và tỷ lệ suy giảm KNLĐ (từ 5% trở lên) để tính mức bồi thường của công ty.",
            )

        # -- Type narrowing for Pyright --
        assert monthly_salary is not None
        assert impairment_percent is not None

        # Base multiplier
        if impairment_percent <= 10:
            months = 1.5
            formula_id = "EMPLOYER_ACCIDENT_5_TO_10"
            rule_desc = f"Suy giảm {impairment_percent}% (từ 5% đến 10%): Ít nhất 1.5 tháng tiền lương (Điểm a Khoản 4 Điều 38)"
        elif impairment_percent >= 81:
            months = 30.0
            formula_id = "EMPLOYER_ACCIDENT_81_PLUS"
            rule_desc = f"Suy giảm {impairment_percent}% (từ 81% trở lên hoặc tử vong): Ít nhất 30.0 tháng tiền lương (Điểm b Khoản 4 Điều 38)"
        else:
            months = 1.5 + (impairment_percent - 10) * 0.4
            formula_id = "EMPLOYER_ACCIDENT_11_TO_80"
            rule_desc = f"Suy giảm {impairment_percent}% (từ 11% đến 80%): 1.5 + ({impairment_percent} - 10) x 0.4 = {months:.1f} tháng lương (Điểm a Khoản 4 Điều 38)"

        # Check fault
        if is_employee_fault:
            base_months = months
            months = round(months * 0.4, 4)
            formula_id = "EMPLOYER_ACCIDENT_FAULT"
            regime = f"Trợ cấp TNLĐ do lỗi của người lao động: 40% của mức bồi thường {base_months:.1f} tháng = {months:.2f} tháng lương (khoản 5 Điều 38)"
            article_cite = "Khoản 5 Điều 38 Luật 84/2015/QH13"
        else:
            regime = f"Bồi thường TNLĐ thuộc trách nhiệm NSDLĐ: {months:.1f} tháng lương (Điều 38)"
            article_cite = "Điều 38 Luật 84/2015/QH13 & Điều 3 06/VBHN-BNV"

        total = round(months * monthly_salary, 2)

        breakdown = [
            f"1. Tỷ lệ suy giảm khả năng lao động: {impairment_percent}%",
            f"2. Căn cứ tính mức bồi thường: {rule_desc}",
            f"3. Chế độ áp dụng: {regime} ({article_cite})",
            f"-> Tổng tiền NSDLĐ phải chi trả: {months:.2f} x {monthly_salary:,.0f} = {total:,.0f} VNĐ",
            "Lưu ý: NSDLĐ còn phải trả 100% tiền lương trong thời gian điều trị và chi trả toàn bộ chi phí y tế phần ngoài BHYT (Điều 38).",
        ]

        return CalculationResult(
            benefit_type="EMPLOYER_ACCIDENT_COMPENSATION",
            total_amount=total,
            formula_id=formula_id,
            formula_description=f"Hệ số tháng lương = {months:.2f} tháng lương",
            legal_basis="Điều 38, Điều 39 Luật An toàn, vệ sinh lao động 84/2015/QH13 & Văn bản hợp nhất 06/VBHN-BNV",
            variables={
                "monthly_salary": monthly_salary,
                "impairment_percent": impairment_percent,
                "is_employee_fault": is_employee_fault,
                "months_multiplier": months,
            },
            breakdown=breakdown,
            needs_clarification=False,
            explanation=f"Doanh nghiệp có trách nhiệm chi trả bồi thường/trợ cấp TNLĐ tối thiểu là {total:,.0f} VNĐ.",
        )

    # --------------------------------------------------------------------------
    # 6. TRỢ CẤP TỪ QUỸ BH TNLĐ-BNN (INSURANCE FUND ACCIDENT BENEFIT)
    # --------------------------------------------------------------------------
    @classmethod
    def calculate_fund_accident_benefit(
        cls,
        impairment_percent: Optional[int],
        years_insured: float = 1.0,
        monthly_salary: Optional[float] = None,
        reference_salary: Optional[float] = None,
        benefit_date: date | str | None = None,
    ) -> CalculationResult:
        """
        Tính trợ cấp từ Quỹ BH TNLĐ-BNN theo Điều 48, 49 Luật ATVSLĐ & 04/VBHN-BNV.
        - 5% đến 30% (Trợ cấp một lần - Điều 48):
          * Tham chiếu: 5% = 5 lần mức tham chiếu; mỗi 1% thêm = 0.5 lần.
          * Thâm niên: < 1 năm = 0.5 tháng lương; mỗi năm thêm = 0.3 tháng lương.
        - Từ 31% trở lên (Trợ cấp hàng tháng - Điều 49):
          * Tham chiếu: 31% = 30% mức tham chiếu; mỗi 1% thêm = 2% mức tham chiếu.
          * Thâm niên: < 1 năm = 0.5% tháng lương; mỗi năm thêm = 0.3% tháng lương.
        """
        reference_salary = reference_salary if reference_salary is not None else reference_salary_at(benefit_date)
        invalid = cls._invalid_inputs("FUND_ACCIDENT_BENEFIT", monthly_salary=(monthly_salary, 1, 1e15, False),
                                      impairment_percent=(impairment_percent, 0, 100, True),
                                      years_insured=(years_insured, 0, 100, False),
                                      reference_salary=(reference_salary, 1, 1e15, False))
        if invalid:
            return invalid
        if impairment_percent is None or impairment_percent < 5:
            return CalculationResult(
                benefit_type="FUND_ACCIDENT_BENEFIT",
                total_amount=0.0,
                formula_id="FUND_ACCIDENT_ONE_TIME",
                formula_description="Trợ cấp Quỹ TNLĐ-BNN: 5%-30% nhận một lần; từ 31% trở lên nhận hàng tháng",
                legal_basis="Điều 48, Điều 49 Luật An toàn, vệ sinh lao động 84/2015/QH13 & 04/VBHN-BNV",
                variables={"reference_salary": reference_salary},
                needs_clarification=True,
                missing_fields=["impairment_percent"],
                explanation="Cần cung cấp tỷ lệ suy giảm khả năng lao động (từ 5% trở lên) để xác định mức trợ cấp từ Quỹ TNLĐ-BNN.",
            )

        missing = [name for name, value in (("monthly_salary", monthly_salary), ("years_insured", years_insured),
                                            ("reference_salary", reference_salary)) if value is None]
        if missing:
            return CalculationResult("FUND_ACCIDENT_BENEFIT", 0.0, "Chưa đủ dữ kiện tính tổng trợ cấp", "Điều 48, 49 Luật ATVSLĐ", {},
                                     needs_clarification=True, missing_fields=missing,
                                     explanation="Cần tiền lương đóng bảo hiểm, thời gian đóng và mức lương cơ sở tại thời điểm hưởng để tính đủ cả hai phần trợ cấp.")
        assert reference_salary is not None and monthly_salary is not None

        if impairment_percent <= 30:
            # Trợ cấp một lần (Điều 48)
            base_ref_multiplier = 5.0 + (impairment_percent - 5) * 0.5
            lump_ref_part = base_ref_multiplier * reference_salary

            seniority_months = 0.5 if years_insured <= 1.0 else 0.5 + (years_insured - 1.0) * 0.3
            salary_part = (seniority_months * monthly_salary) if monthly_salary else 0.0

            total = round(lump_ref_part + salary_part, 2)
            breakdown = [
                f"1. Trợ cấp một lần theo mức suy giảm ({impairment_percent}%): [5.0 + ({impairment_percent} - 5) x 0.5] x {reference_salary:,.0f} = {lump_ref_part:,.0f} VNĐ",
                f"2. Trợ cấp tính theo thời gian đóng BHXH ({years_insured} năm): {seniority_months:.1f} tháng lương = {salary_part:,.0f} VNĐ",
                f"-> Tổng trợ cấp một lần từ Quỹ TNLĐ-BNN: {total:,.0f} VNĐ",
            ]

            return CalculationResult(
                benefit_type="FUND_ACCIDENT_ONE_TIME",
                total_amount=total,
                formula_id="FUND_ACCIDENT_ONE_TIME",
                formula_description="Trợ cấp 1 lần = [5.0 + (P-5)*0.5]*Mức tham chiếu + [0.5 + (Năm-1)*0.3]*Lương đóng BHXH",
                legal_basis="Điều 48 Luật An toàn, vệ sinh lao động 84/2015/QH13 & Văn bản hợp nhất 04/VBHN-BNV",
                variables={
                    "impairment_percent": impairment_percent,
                    "reference_salary": reference_salary,
                    "years_insured": years_insured,
                    "monthly_salary": monthly_salary,
                },
                breakdown=breakdown,
                needs_clarification=False,
                explanation=f"Người lao động suy giảm {impairment_percent}% KNLĐ được Quỹ TNLĐ-BNN chi trả trợ cấp một lần là {total:,.0f} VNĐ.",
            )
        else:
            # Trợ cấp hàng tháng (Điều 49)
            monthly_ref_rate = 0.30 + (impairment_percent - 31) * 0.02
            monthly_from_ref = monthly_ref_rate * reference_salary

            seniority_rate = 0.005 if years_insured <= 1.0 else 0.005 + (years_insured - 1.0) * 0.003
            monthly_from_salary = (seniority_rate * monthly_salary) if monthly_salary else 0.0

            total_monthly = round(monthly_from_ref + monthly_from_salary, 2)
            breakdown = [
                f"1. Trợ cấp hàng tháng theo mức suy giảm ({impairment_percent}%): [30% + ({impairment_percent} - 31) x 2%] x {reference_salary:,.0f} = {monthly_from_ref:,.0f} VNĐ/tháng",
                f"2. Trợ cấp theo thời gian đóng BHXH ({years_insured} năm): {seniority_rate * 100:.1f}% tháng lương = {monthly_from_salary:,.0f} VNĐ/tháng",
                f"-> Tổng trợ cấp hàng tháng từ Quỹ TNLĐ-BNN: {total_monthly:,.0f} VNĐ/tháng",
            ]

            return CalculationResult(
                benefit_type="FUND_ACCIDENT_MONTHLY",
                total_amount=total_monthly,
                formula_id="FUND_ACCIDENT_MONTHLY",
                formula_description="Trợ cấp hàng tháng = [30% + (P-31)*2%]*Mức tham chiếu + [0.5% + (Năm-1)*0.3%]*Lương đóng BHXH",
                legal_basis="Điều 49 Luật An toàn, vệ sinh lao động 84/2015/QH13 & Văn bản hợp nhất 04/VBHN-BNV",
                variables={
                    "impairment_percent": impairment_percent,
                    "reference_salary": reference_salary,
                    "years_insured": years_insured,
                    "monthly_salary": monthly_salary,
                },
                breakdown=breakdown,
                needs_clarification=False,
                explanation=f"Người lao động suy giảm {impairment_percent}% KNLĐ được Quỹ TNLĐ-BNN chi trả trợ cấp hàng tháng là {total_monthly:,.0f} VNĐ/tháng.",
            )

    # --------------------------------------------------------------------------
    # 7. NATURAL LANGUAGE PARSER & MATCHER
    # --------------------------------------------------------------------------
    @classmethod
    def extract_and_calculate(
        cls,
        query: str,
        facts: Optional[Dict[str, Any]] = None,
    ) -> Optional[CalculationResult]:
        """Automatically parses natural language query or structured facts and calculates benefits deterministically."""
        t = unicodedata.normalize("NFC", query).lower()
        facts = facts or {}
        if asks_formula_only(query, facts):
            return None
        from rag.benefit_evidence import benefit_request
        requested_benefit = benefit_request(query)
        if requested_benefit and requested_benefit.purpose != "amount":
            # An amount or contribution history can be given as a circumstance.
            # Being asked whether a person qualifies never requires a wage input.
            return None
        when = event_date(t)
        if re.search(r"\d{1,2}[/-]\d{1,2}[/-]20\d{2}", t) and when is None:
            return None  # Invalid or multiple event dates require legal reasoning.
        if any(k in t for k in ["tự nguyện", "chăm sóc con ốm", "con bị ốm", "con ốm", "điều trị vô sinh", "mang thai hộ", "nhận nuôi"]):
            return None  # Separate regimes, not the standard compulsory formulas.

        # 0. Check if query or facts indicate calculation intent
        has_facts = bool(facts)
        is_age_or_duration_lookup = any(k in t for k in [
            "tuổi nghỉ hưu", "bao nhiêu tuổi", "mấy tuổi", "tính tuổi",
            "tuổi thấp nhất", "nghỉ ở tuổi thấp hơn", "nghỉ hưu sớm",
            "nghỉ tối đa bao nhiêu ngày", "được nghỉ bao nhiêu ngày", "nghỉ mấy ngày",
            "được nghỉ bao nhiêu tháng", "nghỉ mấy tháng", "đóng bhxh bao nhiêu năm thì",
        ]) and not any(m in t for m in [
            "bao nhiêu tiền", "tính tiền", "tính lương hưu", "tính trợ cấp",
            "mức lương hưu", "tiền thai sản", "tiền ốm đau",
        ])
        if is_age_or_duration_lookup and not bool(re.search(r"\d+\s*(?:triệu|tr|đồng|vnđ)", t)):
            return None

        is_calc_query = any(k in t for k in [
            "bao nhiêu tiền", "được bao nhiêu tiền", "tính như thế nào", "tính sao", "tính tiền",
            "nhận được bao nhiêu tiền", "nhận bao nhiêu", "được bao nhiêu", "hưởng bao nhiêu",
            "bồi thường bao nhiêu", "trợ cấp bao nhiêu", "cách tính", "công thức tính",
            "tính lương hưu", "tính trợ cấp", "tính thai sản", "tính ốm đau", "tính bảo hiểm một lần",
            "tính làm thêm", "tính lương làm thêm", "tiền làm thêm là bao nhiêu",
            "tiền làm thêm giờ là bao nhiêu", "lương làm thêm là bao nhiêu", "được trả bao nhiêu",
            "tổng tiền làm thêm", "tổng tiền lương làm thêm", "tiền công làm thêm là bao nhiêu",
            "chi trả bao nhiêu", "tổng cộng bao nhiêu", "rút được bao nhiêu", "rút bao nhiêu"
        ]) or bool(re.search(r"\b(?:tính|chốt)(?:\s+(?:chính xác|tổng|số|giúp|giùm|dùm|cho tôi|cho mình)){0,3}\s+(?:tiền|lương|trợ cấp)\b", t))
        is_calc_query = is_calc_query or bool(re.search(r"\b(?:số tiền|khoản tiền|mức tiền)\b[^.!?;\n]{0,95}\b(?:bao nhiêu|mấy triệu)\b", t))
        is_calc_query = is_calc_query or bool(re.search(
            r"\btiền\s+(?:lương|công)\b[^.!?;\n]{0,100}\bbao\s+nhiêu"
            r"(?!\s+(?:giờ|tiếng|ngày|tháng|năm|tuổi)\b)", t,
        ) and (
            re.search(r"\btổng\s+(?:số\s+)?tiền\s+(?:lương|công)\b", t)
            or overtime_hours(t) is not None
        ))
        if (
            (has_asserted_overtime(t) or parse_is_night_overtime(t))
            and re.search(r"hệ\s+số|bao\s+nhiêu\s*(?:%|phần\s+trăm)", t)
            and not re.search(r"bao nhiêu (?:tiền|đồng)|(?:tính|tổng(?: số)?) (?:số )?tiền|còn thiếu bao nhiêu", t)
        ):
            return None  # Statutory percentage lookup, not a personal wage calculation.
        has_numeric_salary = bool(re.search(r"\d+\s*(?:triệu|tr|đồng|vnđ)", t))
        has_numeric_days = bool(re.search(r"\d+\s*ngày", t)) and any(k in t for k in ["ốm", "thai sản", "nghỉ", "vợ sinh", "bệnh"])
        has_numeric_impairment = bool(re.search(r"\d+\s*%", t)) and any(k in t for k in ["tai nạn", "tnlđ", "suy giảm"])
        has_numeric_years = bool(re.search(r"\d+\s*năm", t)) and any(k in t for k in ["đóng bhxh", "rút", "một lần", "hưu"])

        # 0A. Statutory Regional Minimum Wage lookup / comparison (Nghị định 293/2025/NĐ-CP, effective 01/01/2026)
        has_min_wage_intent = has_regional_minimum_wage_phrase(t) or bool(facts.get("minimum_wage_query"))
        mw_region = facts.get("region") if "region" in facts else (parse_minimum_wage_region(t) if has_min_wage_intent else None)
        if (
            has_min_wage_intent
            and (mw_region in {"I", "II", "III", "IV"} or
                 (parse_salary(t) is not None and re.search(r"thấp hơn|đủ mức|đúng (?:luật|mức)|có đạt|trả thiếu", t)))
            and not any(k in t for k in [
                "tiền lương là gì", "khái niệm tiền lương", "sa thải", "chấm dứt", "báo trước",
                "thử việc", "trợ cấp thôi việc", "trợ cấp thất nghiệp", "thai sản", "ốm đau",
                "tai nạn", "kỷ luật", "làm thêm", "tăng ca", "xử phạt", "bị phạt",
                "thuộc vùng nào", "thuộc vùng mấy", "phụ lục địa bàn",
            ])
        ):
            from rag.labor_calculations import calculate_minimum_wage_comparison

            h_wage = hourly_salary(t)
            mw_unit = facts.get("unit") or (
                "hour"
                if (
                    minimum_wage_units(t) == {"hour"}
                    or (h_wage is not None and "tối thiểu tháng" not in t)
                )
                else "month"
            )
            if "paid_wage" in facts:
                paid_w = facts["paid_wage"]
            elif mw_unit == "hour":
                paid_w = h_wage
            else:
                paid_w = parse_salary(t) if h_wage is None else None
            from rag.legal_time import query_event_time
            wage_time = query_event_time(query)
            alternatives = re.search(r"\d[\d., ]*(?:đồng|triệu)?\s+(?:hay|hoặc)\s+\d", t)
            unknown_period = re.search(r"(?:chưa (?:nêu|rõ|biết)|không (?:nêu|rõ|biết)) (?:thời điểm|kỳ lương|năm)", t)
            if not wage_time.explicit and (alternatives or unknown_period):
                return CalculationResult("MINIMUM_WAGE", 0, "", "", {}, needs_clarification=True,
                    missing_fields=["reference_date"], explanation="Bạn muốn đối chiếu kỳ lương tháng và năm nào? Mức lương tối thiểu của từng vùng thay đổi theo thời điểm áp dụng.")
            if alternatives:
                paid_w = None  # The candidate statutory rates are not an employee's actual pay.
            if wage_time.error or wage_time.start < date(2026, 1, 1) <= wage_time.end:
                return CalculationResult("MINIMUM_WAGE", 0, "", "", {}, needs_clarification=True,
                    missing_fields=["reference_date"], explanation="Cần xác định kỳ lương cụ thể vì thời gian đã khai có nhiều mức lương tối thiểu.")
            return calculate_minimum_wage_comparison(mw_region, unit=mw_unit, paid_wage=paid_w,
                                                    reference_date=wage_time.start)

        has_convertible_monthly_rate = (
            ("monthly_salary" in facts or monthly_salary_explicit(t) is not None)
            and ("standard_monthly_hours" in facts or standard_monthly_hours(t) is not None)
        )
        has_explicit_wage_arithmetic = (
            (has_asserted_overtime(t) or parse_is_night_overtime(t))
            and ("hourly_salary" in facts or hourly_salary(t) is not None or has_convertible_monthly_rate)
            and ("overtime_hours" in facts or overtime_hours(t) is not None)
            and not any(k in t for k in (
                "tối đa", "quá bao nhiêu", "giới hạn", "có được yêu cầu", "có bắt buộc",
                "có quyền từ chối", "bị phạt", "xử phạt", "đồng ý", "sa thải", "chấm dứt",
            ))
        )

        # If facts are not provided, filter out pure procedural questions
        from rag.query_processor import is_scenario_or_legal_consultation
        is_scenario = is_scenario_or_legal_consultation(query)
        if is_scenario and not (is_calc_query or has_explicit_wage_arithmetic):
            return None

        if not has_facts:
            is_pure_substantive = any(k in t for k in [
                "hồ sơ", "thủ tục", "thời hạn giải quyết", "nguyên tắc"
            ]) and not (is_calc_query or has_numeric_salary or has_explicit_wage_arithmetic)
            if is_pure_substantive:
                return None
            if not (is_calc_query or has_explicit_wage_arithmetic or has_numeric_salary or has_numeric_days or has_numeric_impairment or has_numeric_years):
                return None

        # Helper for days
        def parse_days(text: str) -> Optional[int]:
            matches = re.findall(r"(?:nghỉ\s*(?:ốm|bệnh)?|ốm)\s*(\d+)\s*ngày", text)
            if len(set(matches)) == 1:
                return int(matches[0])
            matches = re.findall(r"(?<![\d.,/-])(\d+)\s*ngày", text)
            return int(matches[0]) if len(set(matches)) == 1 else None

        # Helper for impairment
        def parse_impairment(text: str) -> Optional[int]:
            matches = re.findall(r"(?:suy giảm|thương tật|mất sức)(?:\s+(?:khả năng lao động|knlđ|là|tỷ lệ))*\s*(\d+)\s*%", text)
            return int(matches[0]) if len(set(matches)) == 1 else None

        # Regular night work is separate from overtime, including explicit negation.
        regular_night = parse_is_night_overtime(t) and not has_asserted_overtime(t)
        if regular_night and (is_calc_query or hourly_salary(t) is not None or has_convertible_monthly_rate):
            from rag.labor_calculations import calculate_night_wage

            return calculate_night_wage(
                facts.get("hourly_salary", hourly_salary(t)),
                facts.get("night_hours", overtime_hours(t)),
                monthly_salary=facts.get("monthly_salary", monthly_salary_explicit(t)),
                standard_monthly_hours=facts.get("standard_monthly_hours", standard_monthly_hours(t)),
                already_paid=facts.get("already_paid", already_paid_amount(t)),
            )

        # 1. Overtime & Severance
        if (is_calc_query or has_explicit_wage_arithmetic) and has_asserted_overtime(t):
            from rag.labor_calculations import calculate_overtime_wage

            day_type = facts["day_type"] if "day_type" in facts else parse_overtime_day_type(t)
            day_ot = facts["daytime_overtime"] if "daytime_overtime" in facts else parse_daytime_overtime(t)
            is_night_flag = facts["is_night"] if "is_night" in facts else parse_is_night_overtime(t)
            h_sal = facts["hourly_salary"] if "hourly_salary" in facts else hourly_salary(t)
            ot_h = facts["overtime_hours"] if "overtime_hours" in facts else overtime_hours(t)
            m_sal = facts["monthly_salary"] if "monthly_salary" in facts else monthly_salary_explicit(t)
            std_h = facts["standard_monthly_hours"] if "standard_monthly_hours" in facts else standard_monthly_hours(t)
            paid_amt = facts["already_paid"] if "already_paid" in facts else already_paid_amount(t)
            return calculate_overtime_wage(
                h_sal,
                ot_h,
                day_type,
                is_night=is_night_flag,
                daytime_overtime=day_ot,
                monthly_salary=m_sal,
                standard_monthly_hours=std_h,
                already_paid=paid_amt,
            )
        if ("trợ cấp thôi việc" in t or "trợ cấp mất việc" in t) and re.search(
                r"(?:có|có được) (?:được )?tính vào|(?:có được tính|có tính) (?:khi|để) (?:xác định |tính )?thời gian", t):
            if not re.search(r"(?:tổng |số )?tiền (?:trợ cấp |nhận được )?(?:là )?bao nhiêu|(?:tính|chốt) (?:số |tổng )?tiền", t):
                return None
        if is_calc_query and "trợ cấp thôi việc" in t:
            from rag.conversational import fold_vietnamese
            if asks_allowance_wage_basis(fold_vietnamese(query)):
                return None
            from rag.labor_calculations import calculate_severance_allowance

            return calculate_severance_allowance(
                facts.get("worked_months"), facts.get("insured_months"), facts.get("paid_months"),
                facts.get("avg_salary_6m", parse_salary(t)), eligible_termination=facts.get("eligible_termination"),
            )

        # Benefit formulas below belong to the 2024 Social Insurance Law.
        # Keep this gate after labor wage calculations, which have older bases.
        from rag.legal_time import query_event_time
        benefit_time = query_event_time(query)
        if benefit_time.error or benefit_time.start < date(2025, 7, 1):
            return None
        broad_date = when is None and bool(re.search(r"(?:sinh con|nghỉ sinh|nghỉ hưu|nghỉ ốm).{0,25}\b(?:năm|tháng)\s+\d", t))
        from rag.benefit_evidence import pension_amount_requested
        is_pension = pension_amount_requested(query, facts)
        if is_pension:
            avg_sal = facts.get("avg_salary", parse_salary(t))
            years = facts.get("contribution_years", parse_contribution_years(t))
            gender = facts.get("gender")
            if not gender:
                if re.search(r"\b(?:nữ|chị|bà)\b|\bcô\s+(?!ng|ty)", t):
                    gender = "female"
                elif re.search(r"\b(?:nam|anh|ông)\b", t):
                    gender = "male"
            y_early = facts.get("years_early", 0.0)
            if not y_early:
                m_early = re.search(r"(?:nghỉ hưu sớm|trước tuổi)\s*(\d+)\s*năm", t)
                if m_early:
                    y_early = float(m_early.group(1))
            pension = cls.calculate_pension(
                avg_salary=avg_sal,
                gender=gender,
                contribution_years=years,
                years_early=y_early,
                minimum_pension_eligible=facts.get("minimum_pension_eligible", False),
                reference_salary=facts.get("reference_salary", reference_salary_at(when)),
            )
            # A year may cross a reference-rate change, but cannot supply a
            # missing contribution period or decide the person's pension rate.
            return pension if pension.needs_clarification or not broad_date else None

        if broad_date:
            return None

        # 2. Sickness domain
        is_sickness = any(k in t for k in ["nghỉ ốm", "ốm đau", "chăm sóc con ốm", "bệnh dài ngày", "bị ốm", "ốm"]) or "sick_days" in facts
        if is_sickness:
            preceding_sal = facts.get("preceding_salary", parse_salary(t))
            days = facts.get("sick_days", parse_days(t))
            is_lt = facts.get("is_long_term", bool(re.search(r"\b(?:bệnh dài ngày|bệnh cần chữa trị dài ngày|ung thư|bệnh lao|lao phổi)\b", t))
                              and not bool(re.search(r"không\s+(?:phải|thuộc|mắc)\s+(?:là\s+)?(?:bệnh\s+)?dài ngày", t)))
            years = facts.get("contribution_years", parse_contribution_years(t))
            is_af = facts.get("is_armed_forces", False) or any(k in t for k in ["sĩ quan", "quân đội", "công an", "lực lượng vũ trang"])
            return cls.calculate_sickness(
                preceding_salary=preceding_sal,
                sick_days=days,
                is_long_term=is_lt,
                contribution_years=years,
                is_armed_forces=is_af,
                condition_type=facts.get("condition_type", "hazardous" if any(k in t for k in ["nặng nhọc", "độc hại", "nguy hiểm"]) else "normal"),
                sick_days_used=facts.get("sick_days_used", 0),
            )

        # 3. Maternity domain
        is_maternity = any(k in t for k in ["thai sản", "nghỉ sinh", "sinh con", "sinh đôi", "sinh ba", "sinh một con", "vợ sinh"]) or "avg_salary_6m" in facts or "children_count" in facts or "paternity_case" in facts or "contribution_months_in_12m" in facts
        if is_maternity:
            avg_sal = facts.get("avg_salary_6m", parse_salary(t))
            is_pat = facts.get("is_paternity", bool(re.search(r"\b(?:chồng|lao động nam|vợ sinh|người cha|tôi là nam)\b", t)))
            pat_case = facts.get("paternity_case", "normal")
            if "paternity_case" not in facts:
                if "mổ" in t or "phẫu thuật" in t:
                    pat_case = "twins_surgery" if re.search(r"sinh\s+(?:đôi|ba|tư|[2-9]\s*con)", t) else "surgery"
                elif "đôi" in t or "2 con" in t:
                    pat_case = "twins"
                elif any(k in t for k in ["con thứ hai", "con thứ 2"]):
                    pat_case = "second_child"

            leave_m = facts.get("leave_months")
            if leave_m is None:
                m_leave = re.search(r"nghỉ\s*(\d+)\s*tháng", t)
                if m_leave:
                    leave_m = float(m_leave.group(1))

            children = facts.get("children_count")
            if children is None:
                if "sinh ba" in t or "3 con" in t:
                    children = 3
                elif "sinh đôi" in t or "2 con" in t:
                    children = 2
                else:
                    m_children = re.search(r"sinh\s*(\d+)\s*con", t)
                    children = int(m_children.group(1)) if m_children else 1

            second_child = facts.get("is_second_child", bool(re.search(r"con thứ (?:hai|2)\b", t)))
            previous_alive = facts.get("previous_child_alive")
            if previous_alive is None:
                if re.search(r"con (?:đầu|đầu tiên|thứ nhất|thứ 1).{0,15}(?:đã mất|đã chết|không còn sống)", t):
                    previous_alive = False
                elif re.search(r"(?:con (?:đầu|đầu tiên|thứ nhất|thứ 1)|một con đẻ|1 con đẻ).{0,15}(?:còn sống|đang sống)", t):
                    previous_alive = True

            contributed = facts.get("contribution_months_in_12m")
            if contributed is None:
                match = re.search(r"đóng\s*(?:bhxh|bảo hiểm xã hội)?\s*(?:được\s*)?(\d+)\s*tháng\s*(?:trong|trên)\s*12\s*tháng", t)
                if match:
                    contributed = int(match.group(1))

            return cls.calculate_maternity(
                avg_salary_6m=avg_sal,
                contribution_months_in_12m=contributed,
                leave_months=leave_m,
                children_count=children,
                is_paternity=is_pat,
                paternity_case=pat_case,
                paternity_days=facts.get("paternity_days"),
                is_special_condition=facts.get("is_special_condition", False),
                total_contribution_months=facts.get("total_contribution_months"),
                reference_salary=facts.get("reference_salary"),
                benefit_date=when,
                is_second_child=second_child,
                previous_child_alive=previous_alive,
            )

        # 4. Lump-sum BHXH
        is_lump_sum_bhxh = any(k in t for k in [
            "bhxh một lần", "bhxh 1 lần", "bảo hiểm xã hội một lần", "rút bhxh", "lấy bhxh một lần",
            "rút một lần", "rút tiền bhxh", "rút được bhxh", "lấy một lần", "hưởng bhxh một lần"
        ]) or ("bhxh" in t and "rút bao nhiêu" in t) or "years_before_2014" in facts or "years_from_2014" in facts or "months_from_2014" in facts
        if is_lump_sum_bhxh:
            avg_sal = facts.get("avg_salary", facts.get("avg_salary_all", parse_salary(t)))
            m_before = re.search(r"(\d+)\s*năm(?:[^\d]+)?trước(?:\s*năm)?\s*2014", t)
            m_from = re.search(r"(\d+)\s*năm(?:[^\d]+)?(?:từ|sau)(?:\s*năm)?\s*2014", t)
            y_before: float = float(facts["years_before_2014"]) if "years_before_2014" in facts else (float(m_before.group(1)) if m_before else 0.0)
            y_from: float = float(facts["years_from_2014"]) if "years_from_2014" in facts else (float(m_from.group(1)) if m_from else 0.0)
            if "years_from_2014" not in facts and not m_before and not m_from:
                # Without the before/from-2014 split a total tenure is not
                # enough to determine the multiplier for every year.
                if parse_contribution_years(t) is not None:
                    return CalculationResult("LUMP_SUM_BHXH", 0.0, "Cần phân kỳ thời gian đóng", "Điều 70 Luật BHXH", {},
                                             needs_clarification=True, missing_fields=["contribution_periods"],
                                             explanation="Cần biết thời gian đóng trước năm 2014 và từ năm 2014; không thể mặc định toàn bộ thời gian được tính theo mức 2 tháng lương/năm.")

            m_b: int = int(facts.get("months_before_2014", 0))
            m_f: int = int(facts.get("months_from_2014", 0))
            if not m_b and not m_f:
                m_extra_months = re.search(r"(?:đóng\s*(?:bhxh)?\s*|\d+\s*năm\s*)(\d+)\s*tháng", t)
                if m_extra_months and "trước sinh" not in t and "liền kề" not in t:
                    m_f = int(m_extra_months.group(1))

            eligible = facts.get("is_eligible", True)
            if "đang đi làm" in t or "chưa nghỉ việc" in t:
                eligible = False

            return cls.calculate_lump_sum_bhxh(
                avg_salary=avg_sal,
                years_before_2014=y_before,
                years_from_2014=y_from,
                months_before_2014=m_b,
                months_from_2014=m_f,
                is_eligible=eligible,
            )

        # 5. Employer Accident compensation
        has_accident_kw = any(k in t for k in [
            "tai nạn", "tnlđ", "bị thương", "chấn thương", "thương tật", "gãy chân", "gãy tay", "mất sức lao động"
        ])
        is_accident_employer = (
            any(k in t for k in [
                "bồi thường tai nạn lao động", "tai nạn ở công ty", "tai nạn lao động công ty",
                "công ty phải bồi thường tai nạn", "doanh nghiệp bồi thường tai nạn", "công ty bồi thường tai nạn"
            ])
            or (has_accident_kw and any(c in t for c in ["công ty", "doanh nghiệp", "người sử dụng lao động"]) and any(bt in t for bt in ["bồi thường", "trợ cấp", "chi trả", "thanh toán", "đền bù"]))
            or ("is_employee_fault" in facts and has_accident_kw)
        )
        if is_accident_employer:
            sal = facts.get("monthly_salary", parse_salary(t))
            imp = facts.get("impairment_percent", parse_impairment(t))
            fault_denied = bool(re.search(r"không\s+(?:phải\s+)?(?:hoàn toàn\s+)?(?:do\s+)?lỗi", t))
            is_fault = facts.get("is_employee_fault")
            if is_fault is None:
                is_fault = not fault_denied and any(k in t for k in ["lỗi của chính", "lỗi do người lao động", "lỗi hoàn toàn do", "vi phạm quy chuẩn", "tự ý vi phạm"])
            return cls.calculate_employer_accident_compensation(
                impairment_percent=imp,
                monthly_salary=sal,
                is_employee_fault=is_fault,
            )

        # 6. Fund Accident benefit
        is_accident_fund = (
            has_accident_kw and any(k in t for k in [
                "quỹ bảo hiểm tai nạn", "quỹ tnlđ", "quỹ trợ cấp tai nạn", "bảo hiểm tai nạn chi trả",
                "quỹ tnld-bnn", "quỹ bảo hiểm xã hội trợ cấp tai nạn"
            ])
        ) or ("years_insured" in facts and has_accident_kw)
        if is_accident_fund or (has_accident_kw and "suy giảm" in t and "%" in t and ("quỹ" in t or "hưởng gì" in t or "trợ cấp" in t)):
            imp = facts.get("impairment_percent", parse_impairment(t))
            sal = facts.get("monthly_salary", parse_salary(t))
            y_ins = facts.get("years_insured", parse_contribution_years(t))
            return cls.calculate_fund_accident_benefit(
                impairment_percent=imp,
                years_insured=y_ins,
                monthly_salary=sal,
                reference_salary=facts.get("reference_salary"),
                benefit_date=when,
            )

        return None

