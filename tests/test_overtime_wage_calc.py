"""Test production arithmetic, including Article 57's two normal-night rates."""
import re

import pytest

from rag.labor_calculations import calculate_overtime_wage
from rag.legal_calculator import BenefitCalculator


@pytest.mark.parametrize("day,night,daytime,expected", [
    ("normal", False, None, 150_000), ("weekly_off", False, None, 200_000),
    ("holiday", False, None, 300_000), ("normal", True, False, 200_000),
    ("normal", True, True, 210_000), ("weekly_off", True, None, 270_000),
    ("holiday", True, None, 390_000),
])
def test_overtime_actual_wage(day, night, daytime, expected):
    result = calculate_overtime_wage(50_000, 2, day, is_night=night, daytime_overtime=daytime)
    assert result.total_amount == expected
    assert not result.needs_clarification


def test_night_work_on_normal_day_requires_daytime_status():
    result = calculate_overtime_wage(50_000, 2, "normal", is_night=True)
    assert result.needs_clarification and "daytime_overtime" in result.missing_fields


def test_hourly_query_uses_production_calculator():
    result = BenefitCalculator.extract_and_calculate("Lương 50.000 đồng/giờ, làm thêm 2 giờ ban đêm ngày nghỉ hằng tuần được bao nhiêu tiền?")
    assert result is not None and result.total_amount == 270_000


def test_monthly_salary_is_not_silently_used_as_hourly_salary():
    result = BenefitCalculator.extract_and_calculate("Lương 10 triệu/tháng, làm thêm 2 giờ ngày thường được bao nhiêu tiền?")
    assert result is not None and result.needs_clarification
    assert "hourly_salary" in result.missing_fields


def test_sunday_is_not_assumed_to_be_weekly_rest_day():
    result = BenefitCalculator.extract_and_calculate("Lương 50.000 đồng/giờ, làm thêm 2 giờ chủ nhật được bao nhiêu tiền?")
    assert result is not None and "day_type" in result.missing_fields


@pytest.mark.parametrize("hourly", ["Lương giờ 50.000 đồng", "Lương theo giờ là 50 nghìn", "Lương 50k/giờ"])
def test_labelled_hourly_pay_and_night_hours(hourly):
    result = BenefitCalculator.extract_and_calculate(
        hourly + ", làm thêm ban đêm 2 giờ ngày nghỉ hằng tuần được bao nhiêu tiền?"
    )
    assert result is not None and not result.needs_clarification
    assert result.total_amount == 270_000


@pytest.mark.parametrize("details,missing", [
    ("Lương giờ 50.000 đồng, lương giờ 60.000 đồng; làm thêm 2 giờ ngày thường", "hourly_salary"),
    ("Lương giờ 50.000 đồng; làm thêm 2 giờ và làm thêm 3 giờ ngày thường", "hours"),
    ("Lương giờ 10 triệu/tháng; làm thêm 2 giờ ngày thường", "hourly_salary"),
])
def test_ambiguous_overtime_inputs_are_not_chosen_arbitrarily(details, missing):
    result = BenefitCalculator.extract_and_calculate("Tính tiền " + details)
    assert result is not None and result.needs_clarification
    assert missing in result.missing_fields


@pytest.mark.local_data
def test_attachment_overtime_question_uses_grounded_calculation_without_model():
    from types import SimpleNamespace

    from app.chat_service import ChatService
    from rag.chain import VietLaborRAGChain

    def unexpected(*args, **kwargs):
        pytest.fail("Complete arithmetic must not fall back to retrieval/model guessing")

    chain = VietLaborRAGChain(hybrid_retriever=SimpleNamespace(retrieve=unexpected, bm25_retriever=SimpleNamespace()),
                              llm_manager=SimpleNamespace(get_llm=unexpected))
    query = (
        "Tính tiền làm thêm ban đêm trong tài liệu kiểm thử đính kèm: lương giờ 50.000 đồng, "
        "2 giờ vào ngày nghỉ hằng tuần.\n\n"
        "--- NỘI DUNG TÀI LIỆU ĐÍNH KÈM (contract-test.txt) ---\n"
        "Tài liệu kiểm thử giả lập. Tiền lương giờ là 50.000 đồng. "
        "Làm thêm 2 giờ ban đêm vào ngày nghỉ hằng tuần.\n--- HẾT NỘI DUNG TÀI LIỆU ---"
    )
    result = ChatService(chain=chain).ask(query, bypass_cache=True)
    assert result["is_fully_grounded"]
    assert "270,000" in result["answer"]
    assert re.search(r"270(?:\.0+)?%", result["answer"])
    assert not result["needs_clarification"]
    assert any(c["article"] == "57" for c in result["citations"])
