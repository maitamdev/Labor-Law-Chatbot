"""Article 46 tenure qualification is distinct from time eligible for payment."""
import pytest

from rag.labor_calculations import calculate_severance_allowance
from rag.legal_calculator import BenefitCalculator


@pytest.mark.parametrize("worked,insured,paid,expected", [
    (36, 0, 0, 15_000_000), (11, 0, 0, 0), (12, 0, 0, 5_000_000),
    (24, 24, 0, 0), (24, 23, 0, 2_500_000), (24, 18, 0, 2_500_000),
    (24, 17, 0, 5_000_000), (48, 24, 12, 5_000_000),
])
def test_eligible_period_and_rounding(worked, insured, paid, expected):
    result = calculate_severance_allowance(worked, insured, paid, 10_000_000, eligible_termination=True)
    assert result.total_amount == expected
    assert not result.needs_clarification


def test_inconsistent_or_missing_periods_need_clarification():
    assert calculate_severance_allowance(24, 23, 12, 10_000_000, eligible_termination=True).needs_clarification
    assert calculate_severance_allowance(24, None, 0, 10_000_000, eligible_termination=True).needs_clarification
    assert calculate_severance_allowance(24, 0, 0, 10_000_000).needs_clarification


def test_structured_severance_inputs_use_production_path():
    result = BenefitCalculator.extract_and_calculate("Tính trợ cấp thôi việc", {
        "worked_months": 24, "insured_months": 23, "paid_months": 0,
        "avg_salary_6m": 10_000_000, "eligible_termination": True,
    })
    assert result is not None and result.total_amount == 2_500_000
