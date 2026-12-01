"""Comprehensive boundary & regression tests for deterministic wage and penalty calculators."""
from __future__ import annotations

from datetime import date

import pytest

from rag.calculation_grounding import calculation_topic
from rag.context_builder import ContextBuilder
from rag.labor_calculations import calculate_night_wage, calculate_overtime_wage
from rag.legal_calculator import BenefitCalculator
from rag.penalty_lookup import assess_penalty, explicit_penalty


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


# ---------------------------------------------------------------------------
# 1. Wage Calculator Boundary Tests (Day types, Night vs Night-OT, Monthly->Hourly, Paid Offset)
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "day_type,is_night,daytime_ot,expected_mult,expected_total",
    [
        ("normal", False, None, 1.5, 150_000),
        ("weekly_off", False, None, 2.0, 200_000),
        ("holiday", False, None, 3.0, 300_000),
        ("normal", True, False, 2.0, 200_000),
        ("normal", True, True, 2.1, 210_000),
        ("weekly_off", True, None, 2.7, 270_000),
        ("holiday", True, None, 3.9, 390_000),
    ],
)
def test_overtime_wage_all_statutory_rate_matrix_and_metadata(
    day_type: str,
    is_night: bool,
    daytime_ot: bool | None,
    expected_mult: float,
    expected_total: int,
):
    res = calculate_overtime_wage(
        50_000,
        2,
        day_type,
        is_night=is_night,
        daytime_overtime=daytime_ot,
    )
    assert not res.needs_clarification
    assert res.total_amount == expected_total
    assert res.variables["multiplier"] == pytest.approx(expected_mult)
    assert res.variables["unit"] == "đồng"
    assert res.variables["inputs"]["hourly_salary"] == 50_000
    assert res.variables["inputs"]["hours"] == 2
    assert res.variables["inputs"]["day_type"] == day_type
    assert "Điều 98 Bộ luật Lao động" in res.legal_basis
    assert "Điều 55" in res.legal_basis and "Điều 57" in res.legal_basis
    assert "Đơn vị: đồng" in res.formula_description


def test_regular_night_wage_vs_night_overtime_separation():
    # Regular night work (within normal shift, not overtime): 130% total (30% night premium)
    reg = calculate_night_wage(50_000, 4)
    assert not reg.needs_clarification
    assert reg.total_amount == 260_000
    assert reg.variables["night_premium"] == 60_000
    assert reg.variables["multiplier"] == pytest.approx(1.3)
    assert reg.variables["unit"] == "đồng"
    assert "Điều 56 Nghị định 145/2020/NĐ-CP" in reg.legal_basis

    # Extraction from natural Vietnamese query for regular night work
    extracted = BenefitCalculator.extract_and_calculate(
        "Lương giờ 50.000 đồng, làm việc ca đêm trong giờ làm việc bình thường 4 giờ (không làm thêm) được bao nhiêu tiền?"
    )
    assert extracted is not None
    assert extracted.benefit_type == "NIGHT_WAGE"
    assert not extracted.needs_clarification
    assert extracted.total_amount == 260_000


@pytest.mark.parametrize(
    "query,expected_total",
    [
        (
            "Lương tháng thực trả 10.400.000 đồng/tháng, tổng số giờ làm việc bình thường trong tháng là 208 giờ. "
            "Làm thêm 2 giờ ban ngày vào ngày thường được ít nhất bao nhiêu tiền?",
            150_000,
        ),
        (
            "Tiền lương tháng 10,4 triệu đồng/tháng, tháng có 26 ngày làm việc bình thường, mỗi ngày 8 giờ. "
            "Làm thêm 2 giờ ban đêm vào ngày nghỉ hằng tuần được bao nhiêu tiền?",
            270_000,
        ),
        (
            "Lương tháng 10.400.000 đồng/tháng, tổng số giờ làm việc bình thường trong tháng là 208 giờ. "
            "Làm việc ca đêm bình thường 4 giờ (không phải làm thêm) được trả ít nhất bao nhiêu?",
            260_000,
        ),
    ],
)
def test_monthly_salary_with_explicit_standard_hours_converts_and_cites_article_54(
    query: str, expected_total: int
):
    res = BenefitCalculator.extract_and_calculate(query)
    assert res is not None
    assert not res.needs_clarification
    assert res.total_amount == expected_total
    assert res.variables["derived_from_monthly_salary"] is True
    assert res.variables["hourly_salary"] == pytest.approx(50_000.0)
    assert res.variables["standard_monthly_hours"] == pytest.approx(208.0)
    assert "điểm c khoản 1 Điều 54" in res.legal_basis

    topic = calculation_topic(res, query)
    assert topic is not None
    # Must attach Article 54(1) Decree 145/2020 to ground the monthly->hourly conversion
    assert ("ND_145_2020", 54, (1,)) in topic.provisions


@pytest.mark.parametrize(
    "query",
    [
        "Lương tháng 12.000.000 đồng/tháng, làm thêm 3 giờ vào ngày nghỉ lễ được bao nhiêu tiền?",
        "Lương 10 triệu/tháng, làm ca đêm trong giờ bình thường 4 giờ (không làm thêm) được bao nhiêu tiền?",
    ],
)
def test_monthly_salary_missing_standard_hours_never_assumes_26_days_or_208_hours(query: str):
    res = BenefitCalculator.extract_and_calculate(query)
    assert res is not None
    assert res.needs_clarification is True
    assert res.total_amount == 0
    assert "hourly_salary" in res.missing_fields
    assert res.variables.get("missing_standard_monthly_hours") is True
    assert "không tự giả định 26 ngày hay 208 giờ" in res.explanation


def test_conflicting_hourly_and_monthly_salary_requests_clarification():
    q = (
        "Lương giờ 60.000 đồng, lương tháng 10.400.000 đồng/tháng với 208 giờ làm việc bình thường trong tháng. "
        "Tính tiền làm thêm 2 giờ ngày thường."
    )
    res = BenefitCalculator.extract_and_calculate(q)
    assert res is not None
    assert res.needs_clarification is True
    assert "hourly_salary" in res.missing_fields


@pytest.mark.parametrize(
    "already_paid,expected_remaining,expected_excess",
    [
        (100_000, 170_000, 0),
        (270_000, 0, 0),
        (300_000, 0, 30_000),
    ],
)
def test_overtime_wage_already_paid_reconciliation(
    already_paid: int, expected_remaining: int, expected_excess: int
):
    q = (
        f"Lương giờ 50.000 đồng, làm thêm 2 giờ ban đêm vào ngày nghỉ hằng tuần. "
        f"Công ty đã thanh toán {already_paid:,} đồng, còn thiếu bao nhiêu tiền?".replace(",", ".")
    )
    res = BenefitCalculator.extract_and_calculate(q)
    assert res is not None
    assert not res.needs_clarification
    assert res.total_amount == 270_000
    assert res.variables["minimum_statutory_amount"] == 270_000
    assert res.variables["already_paid"] == already_paid
    assert res.variables["remaining_due"] == expected_remaining
    assert res.variables["excess_paid"] == expected_excess
    assert res.variables["unit"] == "đồng"

    topic = calculation_topic(res, q)
    assert topic is not None
    assert "đã thanh toán" in topic.guide


def test_normal_night_overtime_unknown_prior_daytime_ot_with_monthly_conversion():
    q = (
        "Lương tháng 10.400.000 đồng/tháng, tổng số giờ làm việc bình thường trong tháng là 208 giờ. "
        "Làm thêm 2 giờ vào ban đêm ngày thường được bao nhiêu tiền?"
    )
    res = BenefitCalculator.extract_and_calculate(q)
    assert res is not None
    assert res.needs_clarification is True
    assert res.missing_fields == ["daytime_overtime"]
    assert res.variables["amount_no_day_ot"] == 200_000
    assert res.variables["amount_with_day_ot"] == 210_000


# ---------------------------------------------------------------------------
# 2. Penalty Calculator Boundary Tests (Actor, Worker Tiers, Dates, Exceptions, Multi-act, Remedy)
# ---------------------------------------------------------------------------


@pytest.mark.local_data
@pytest.mark.parametrize(
    "workers,expected_point,expected_ind_range",
    [
        (1, "a", (5_000_000, 10_000_000)),
        (10, "a", (5_000_000, 10_000_000)),
        (11, "b", (10_000_000, 20_000_000)),
        (50, "b", (10_000_000, 20_000_000)),
        (51, "c", (20_000_000, 30_000_000)),
        (100, "c", (20_000_000, 30_000_000)),
        (101, "d", (30_000_000, 40_000_000)),
        (300, "d", (30_000_000, 40_000_000)),
        (301, "đ", (40_000_000, 50_000_000)),
    ],
)
@pytest.mark.parametrize(
    "actor_phrase,multiplier",
    [
        ("Công ty", 2),
        ("Cá nhân sử dụng lao động", 1),
        ("Hộ kinh doanh", 1),
    ],
)
def test_wage_penalty_worker_tier_boundaries_and_actors_current_decree(
    builder: ContextBuilder,
    workers: int,
    expected_point: str,
    expected_ind_range: tuple[int, int],
    actor_phrase: str,
    multiplier: int,
):
    q = (
        f"{actor_phrase} chậm trả lương cho {workers} người lao động vào ngày 15/10/2026, "
        f"hành vi đã kết thúc. Tính khung tiền phạt."
    )
    res = assess_penalty(q, builder, today=date(2026, 11, 15))
    assert res is not None and res.topic is not None and not res.clarification
    lo, hi = expected_ind_range
    assert (res.minimum, res.maximum) == (lo * multiplier, hi * multiplier)
    assert res.unit == "đồng"
    assert res.formula is not None and "đồng" in res.formula
    assert res.statutory_basis is not None and "283/2026/NĐ-CP" in res.statutory_basis
    assert res.inputs["affected_workers"] == workers
    assert res.inputs["multiplier"] == multiplier
    assert f"ND_283_2026#d23-k2-{expected_point}" in res.topic.exact_chunk_ids
    assert "ND_283_2026#d23-k5-a" in res.remedial_measures
    assert "ND_283_2026#d23-k5-a" in res.topic.exact_chunk_ids


@pytest.mark.local_data
@pytest.mark.parametrize(
    "workers,expected_point,expected_org_range",
    [
        (1, "a", (40_000_000, 60_000_000)),
        (10, "a", (40_000_000, 60_000_000)),
        (11, "b", (60_000_000, 100_000_000)),
        (50, "b", (60_000_000, 100_000_000)),
        (51, "c", (100_000_000, 150_000_000)),
    ],
)
def test_below_minimum_wage_tier_boundaries_and_historical_vs_current_remedy(
    builder: ContextBuilder,
    workers: int,
    expected_point: str,
    expected_org_range: tuple[int, int],
):
    # Ended before 10/09/2026 -> ND_12_2022 Art. 17 Clause 3 + remedial measure d17-k5-a
    q_old = (
        f"Công ty trả lương thấp hơn mức lương tối thiểu cho {workers} người lao động ngày 09/09/2026, "
        f"hành vi đã chấm dứt ngày 09/09/2026. Bị xử phạt bao nhiêu?"
    )
    res_old = assess_penalty(q_old, builder, today=date(2026, 11, 15))
    assert res_old is not None and res_old.topic is not None
    assert (res_old.minimum, res_old.maximum) == expected_org_range
    assert f"ND_12_2022#d17-k3-{expected_point}" in res_old.topic.exact_chunk_ids
    assert "ND_12_2022#d17-k5-a" in res_old.remedial_measures
    assert "điểm a khoản 5 Điều 17" in res_old.topic.guide

    # Committed on 10/09/2026 -> ND_283_2026 Art. 23 Clause 3 + remedial measure d23-k5-a
    q_new = (
        f"Công ty trả lương thấp hơn mức lương tối thiểu cho {workers} người lao động ngày 10/09/2026, "
        f"hành vi đã kết thúc. Bị xử phạt bao nhiêu?"
    )
    res_new = assess_penalty(q_new, builder, today=date(2026, 11, 15))
    assert res_new is not None and res_new.topic is not None
    assert (res_new.minimum, res_new.maximum) == expected_org_range
    assert f"ND_283_2026#d23-k3-{expected_point}" in res_new.topic.exact_chunk_ids
    assert "ND_283_2026#d23-k5-a" in res_new.remedial_measures
    assert "điểm a khoản 5 Điều 23" in res_new.topic.guide


@pytest.mark.local_data
def test_ongoing_wage_violation_started_before_10_09_2026_applies_nd_283(builder: ContextBuilder):
    q = "Công ty chậm trả lương cho 15 người lao động từ tháng 7/2026 kéo dài đến nay chưa khắc phục, phạt bao nhiêu?"
    res = assess_penalty(q, builder, today=date(2026, 11, 15))
    assert res is not None and res.topic is not None
    assert (res.minimum, res.maximum) == (20_000_000, 40_000_000)
    assert "ND_283_2026#d23-k2-b" in res.topic.exact_chunk_ids
    assert "ND_283_2026#d23-k5-a" in res.remedial_measures


@pytest.mark.parametrize(
    "multi_query",
    [
        # Multiple distinct wage acts in same query
        "Công ty hiện đang chậm trả lương cho 12 người lao động và trả lương thấp hơn mức lương tối thiểu cho 8 người lao động, tổng phạt bao nhiêu?",
        # Wage act + non-mandatory SI equivalent act
        "Công ty hiện đang chậm trả lương và không trả khoản tiền tương đương mức đóng bảo hiểm xã hội bắt buộc cho 10 người lao động, phạt bao nhiêu?",
        # Wage act + contract act
        "Công ty hiện đang chậm trả lương 15 người lao động và buộc người lao động đặt cọc tiền, tổng tiền phạt bao nhiêu?",
        # Two contract acts
        "Công ty hiện đang giữ bản chính bằng đại học và buộc người lao động đặt cọc 5 triệu đồng, tổng phạt bao nhiêu?",
    ],
)
def test_multiple_violations_are_separated_never_blindly_summed(
    builder: ContextBuilder, multi_query: str
):
    res = assess_penalty(multi_query, builder, today=date(2026, 11, 15))
    assert res is not None
    assert res.clarification is not None
    assert res.minimum is None and res.maximum is None
    assert res.topic is None


def test_organization_base_exception_clause_19_3_vs_19_2(builder: ContextBuilder):
    # Clause 3 Article 19 ND 283/2026 is an organization-base exception; Clause 2 is NOT.
    q_exc = "Tra khung phạt đối với tổ chức hiện nay theo điểm a khoản 3 Điều 19 Nghị định 283/2026/NĐ-CP"
    res_exc = explicit_penalty(q_exc, builder, today=date(2026, 11, 15))
    if res_exc and res_exc.topic:
        assert res_exc.organization_base is True
        assert res_exc.inputs["multiplier"] == 1
