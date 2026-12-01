"""Adversarial factual parsing and current-law arithmetic regressions."""
import math
from datetime import date

import pytest

from rag.calculation_inputs import contribution_years, parse_salary, reference_salary_at
from rag.legal_calculator import BenefitCalculator as Calc


@pytest.mark.parametrize("text,expected", [
    ("Lương 10 triệu", 10_000_000), ("lương 10,5 triệu", 10_500_000),
    ("lương 10.500.000 đồng", 10_500_000), ("lương 10,500,000 VND", 10_500_000),
    ("lương 10500000 đồng", 10_500_000), ("lương 10 500 000 đồng", 10_500_000),
    ("lương 500 nghìn", 500_000), ("lương 50k/giờ", 50_000),
    ("thưởng 2 triệu; lương đóng bhxh 12 triệu", 12_000_000),
    ("lương 15 triệu, lương đóng bhxh 12 triệu", 12_000_000),
    ("lương của tôi 10 triệu, lương vợ 12 triệu", None),
    ("phạt 10 triệu, trợ cấp 12 triệu", None),
])
def test_salary_formats_and_unrelated_amounts(text, expected):
    assert parse_salary(text.lower()) == expected


@pytest.mark.parametrize("text,expected", [
    ("năm 2026 nghỉ hưu, đóng bhxh 20 năm", 20),
    ("nghỉ hưu trước tuổi 2 năm, đã đóng bhxh 25 năm 6 tháng", 25.5),
    ("đóng 15 năm bhxh", 15), ("hợp đồng 3 năm", None),
    ("đóng bhxh bắt buộc 15 năm", 15),
    ("đóng bhxh 25 năm, vợ đóng bhxh 20 năm", None),
])
def test_only_contribution_duration_is_used(text, expected):
    assert contribution_years(text) == expected


def test_lao_dong_is_not_tuberculosis():
    result = Calc.extract_and_calculate("Người lao động đóng BHXH 10 năm, nghỉ ốm 35 ngày, lương 12 triệu được bao nhiêu tiền?")
    assert result is not None and not result.needs_clarification
    assert result.variables["is_long_term"] is False
    assert result.variables["continued_days"] == 0
    assert result.total_amount == 11_250_000


@pytest.mark.parametrize("query", [
    "Tính tiền nghỉ chăm sóc con ốm 10 ngày, lương 12 triệu",
    "Tính tiền thai sản BHXH tự nguyện khi sinh con",
    "Tính tiền nghỉ ốm 20 ngày từ 01/06/2024, lương 12 triệu",
    "Tính tiền thai sản sinh con ngày 31/02/2026, lương 10 triệu",
    "Tính tiền thai sản sinh con tháng 6/2026, lương 10 triệu",
    "Tính tiền thai sản điều trị vô sinh, lương 12 triệu",
])
def test_separate_regimes_and_uncertain_dates_use_reasoning(query):
    assert Calc.extract_and_calculate(query) is None


@pytest.mark.parametrize("query,days", [
    ("Vợ sinh con thứ hai, con đầu còn sống", 10), ("Vợ sinh đôi", 10), ("Vợ sinh ba", 13),
    ("Vợ sinh ba phải phẫu thuật", 17), ("Vợ sinh đôi phải phẫu thuật", 14),
])
def test_paternity_birth_order_and_multiple_births(query, days):
    result = Calc.extract_and_calculate(query + ", lương 12 triệu, được bao nhiêu tiền?")
    assert result is not None and result.benefit_type == "MATERNITY_PATERNITY"
    assert result.variables["paternity_days"] == days
    assert result.total_amount == 500_000 * days


@pytest.mark.parametrize("when,alive,expected", [
    ("2026-06-30", None, 5), ("2026-07-01", True, 10), ("2026-07-01", False, 5),
])
def test_second_child_paternity_amendment_date_and_eligibility(when, alive, expected):
    result = Calc.calculate_maternity(12_000_000, is_paternity=True, paternity_case="second_child",
                                      benefit_date=when, previous_child_alive=alive)
    assert result.variables["paternity_days"] == expected


@pytest.mark.parametrize("when,alive,children,months", [
    ("2026-06-30", None, 1, 6), ("2026-07-01", True, 1, 7),
    ("2026-07-01", False, 1, 6), ("2026-07-01", True, 2, 8),
])
def test_second_child_maternity_amendment(when, alive, children, months):
    result = Calc.calculate_maternity(10_000_000, is_second_child=True, benefit_date=when,
                                      previous_child_alive=alive, children_count=children)
    assert result.variables["leave_months"] == months


@pytest.mark.parametrize("is_paternity", [True, False])
def test_second_child_unknown_previous_child_requires_clarification(is_paternity):
    result = Calc.calculate_maternity(10_000_000, is_second_child=True, is_paternity=is_paternity,
                                      benefit_date="2026-07-01")
    assert result.needs_clarification and "previous_child_alive" in result.missing_fields


def test_second_child_surgery_does_not_reduce_new_ten_day_entitlement():
    result = Calc.extract_and_calculate("Vợ sinh con thứ hai phải phẫu thuật, con đầu còn sống, lương 12 triệu, tính tiền thai sản")
    assert result is not None and result.variables["paternity_days"] == 10


def test_invalid_structured_birth_date_requests_valid_date():
    assert Calc.calculate_maternity(10_000_000, benefit_date="2026-02-31").needs_clarification


def test_female_birth_question_not_misread_from_cham_soc():
    result = Calc.extract_and_calculate("Tôi là lao động nữ sinh con, nghỉ chăm sóc bé, lương 10 triệu, được bao nhiêu tiền?")
    assert result is not None and result.benefit_type == "MATERNITY"


@pytest.mark.parametrize("month,expected", [(1, 2_200_000), (2, 4_400_000), (6, 13_200_000), (7, 15_400_000), (9, 19_800_000), (10, 20_000_000), (11, 20_000_000)])
def test_under_year_lump_sum_uses_actual_months_before_rounding(month, expected):
    result = Calc.calculate_lump_sum_bhxh(avg_salary=10_000_000, months_from_2014=month)
    assert result.total_amount == expected


def test_lump_sum_carries_two_remainders_without_losing_a_year():
    result = Calc.calculate_lump_sum_bhxh(avg_salary=10_000_000, years_before_2014=2, months_before_2014=11, years_from_2014=3, months_from_2014=11)
    assert result.total_amount == 130_000_000  # 2 * 1.5 + 5 * 2 months salary


def test_unknown_lump_sum_period_does_not_assign_all_years_to_after_2014():
    result = Calc.extract_and_calculate("Đóng BHXH 20 năm, lương 10 triệu, rút bao nhiêu tiền?")
    assert result is not None and result.needs_clarification


@pytest.mark.parametrize("early_months,deduction", [(0, 0), (5, 0), (6, .01), (11, .01), (12, .02), (17, .02), (18, .03), (24, .04)])
def test_early_pension_month_boundaries(early_months, deduction):
    result = Calc.calculate_pension(10_000_000, "male", 25, years_early=early_months / 12)
    assert result.variables["pension_rate"] == pytest.approx(.55 - deduction)


def test_pension_floor_requires_confirmed_transitional_eligibility():
    ordinary = Calc.calculate_pension(3_000_000, "male", 15)
    assert ordinary.total_amount == 1_200_000
    assert not ordinary.variables["minimum_pension_applied"]
    transition = Calc.calculate_pension(3_000_000, "male", 20, reference_salary=2_530_000, minimum_pension_eligible=True)
    assert transition.total_amount == 2_530_000


@pytest.mark.parametrize("when,expected", [("2026-06-30", 2_340_000), ("2026-07-01", 2_530_000), (date(2026, 10, 29), 2_530_000), ("2024-06-30", None)])
def test_reference_salary_date_boundary(when, expected):
    assert reference_salary_at(when) == expected


def test_birth_event_date_changes_lump_sum_even_when_asked_later():
    before = Calc.extract_and_calculate("Sinh con ngày 30/06/2026, lương 10 triệu, tính tiền thai sản")
    after = Calc.extract_and_calculate("Sinh con ngày 01/07/2026, lương 10 triệu, tính tiền thai sản")
    assert before is not None and after is not None
    assert before.total_amount == 64_680_000
    assert after.total_amount == 65_060_000


@pytest.mark.parametrize("invalid", [-1, math.nan, math.inf, True, "10000000"])
@pytest.mark.parametrize("method,kwargs,field", [
    (Calc.calculate_sickness, {"sick_days": 5}, "preceding_salary"),
    (Calc.calculate_maternity, {}, "avg_salary_6m"),
    (Calc.calculate_pension, {"gender": "male", "contribution_years": 20}, "avg_salary"),
    (Calc.calculate_employer_accident_compensation, {"impairment_percent": 25}, "monthly_salary"),
    (Calc.calculate_fund_accident_benefit, {"impairment_percent": 25}, "monthly_salary"),
    (Calc.calculate_lump_sum_bhxh, {"years_from_2014": 5}, "avg_salary"),
])
def test_invalid_numeric_input_never_produces_payment(method, kwargs, field, invalid):
    result = method(**kwargs, **{field: invalid})
    assert result.needs_clarification
    assert result.total_amount == 0


def test_explicit_zero_is_not_replaced_with_number_from_question():
    result = Calc.extract_and_calculate("Lương 12 triệu, nghỉ ốm 5 ngày được bao nhiêu tiền?", {"preceding_salary": 0})
    assert result is not None and result.needs_clarification


def test_accident_fund_missing_salary_is_not_a_complete_total():
    result = Calc.calculate_fund_accident_benefit(25)
    assert result.needs_clarification and "monthly_salary" in result.missing_fields


@pytest.mark.parametrize("gender,years,extra_months,rate", [
    ("female", 15, 1, .46), ("female", 15, 6, .46), ("female", 15, 7, .47),
    ("male", 15, 1, .405), ("male", 19, 7, .45), ("male", 20, 7, .47),
])
def test_pension_rounds_months_only_for_benefit(gender, years, extra_months, rate):
    result = Calc.calculate_pension(10_000_000, gender, years + extra_months / 12)
    assert result.variables["pension_rate"] == pytest.approx(rate)
    assert not Calc.calculate_pension(10_000_000, gender, 14 + 11 / 12).is_eligible


def test_accident_fault_negation_and_explicit_false_are_preserved():
    query = "Công ty bồi thường tai nạn lao động, suy giảm 25%, lương 10 triệu, không phải lỗi do người lao động. Tính tiền."
    result = Calc.extract_and_calculate(query)
    assert result is not None and result.total_amount == 75_000_000
    explicit = Calc.extract_and_calculate(query.replace("không phải ", ""), {"is_employee_fault": False})
    assert explicit is not None and explicit.total_amount == 75_000_000
    own_fault = Calc.calculate_employer_accident_compensation(10_000_000, 25, is_employee_fault=True)
    assert "Khoản 5 Điều 38" in " ".join(own_fault.breakdown)


@pytest.mark.parametrize("value", [101, -1, 25.5])
def test_invalid_impairment_cannot_create_compensation(value):
    assert Calc.calculate_employer_accident_compensation(10_000_000, value).needs_clarification
    assert Calc.calculate_fund_accident_benefit(value, monthly_salary=10_000_000).needs_clarification
def test_symbolic_calculation_does_not_request_operands_but_personal_amount_keeps_them():
    from rag.calculation_inputs import asks_formula_only
    from rag.legal_calculator import BenefitCalculator
    method = "Mức hưởng một ngày nghỉ khi vợ sinh con được tính như thế nào?"
    assert asks_formula_only(method, {}) and BenefitCalculator.extract_and_calculate(method) is None
    assert asks_formula_only("Cách tính trợ cấp 1 ngày nghỉ khám thai?", {})
    assert not asks_formula_only(method, {"avg_salary_6m": 8_000_000})
    assert not asks_formula_only("Cách tính tổng số tiền của tôi, lương 8 triệu đồng?", {})

