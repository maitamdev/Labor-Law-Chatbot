"""Natural wage wording observed through the real local chat interface."""
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.calculation_inputs import hourly_salary
from rag.chain import ConversationMemory, VietLaborRAGChain
from rag.legal_calculator import BenefitCalculator
from rag.query_router import QueryRouter

NIGHT_QUERY = (
    "Ngày 20/10/2026, một người lao động làm thêm 2 giờ ban đêm vào ngày làm việc bình thường, "
    "không làm thêm giờ ban ngày. Tiền lương giờ thực trả của công việc đang làm là 50.000 đồng. "
    "Tổng tiền lương tối thiểu cho 2 giờ này là bao nhiêu?"
)


@pytest.mark.parametrize("label", [
    "Tiền lương giờ thực trả của công việc đang làm là",
    "Lương giờ theo chức danh là",
    "Lương giờ thực trả theo công việc là",
])
def test_hourly_work_basis_labels_are_amounts_per_hour(label):
    assert hourly_salary(label + " 50.000 đồng.") == 50_000


@pytest.mark.parametrize("text", [
    "Lương giờ thực trả của công việc đang làm là 10 triệu/tháng.",
    "Lương giờ thực trả theo công việc là 400.000 đồng/ngày.",
    "Lương giờ thực trả của công việc đang làm là 50.000 đồng, lương giờ là 60.000 đồng.",
    "Lương giờ thực trả chưa biết; phụ cấp công việc là 50.000 đồng/giờ.",
])
def test_work_basis_does_not_override_period_conflict_or_non_salary(text):
    assert hourly_salary(text) is None


@pytest.mark.local_data
def test_total_night_wage_uses_canonical_service_without_model_guessing():
    def unexpected(*args, **kwargs):
        pytest.fail("Complete wage inputs must use the verified calculator")

    chain = VietLaborRAGChain(
        hybrid_retriever=cast(Any, SimpleNamespace(retrieve=unexpected, bm25_retriever=SimpleNamespace())),
        llm_manager=cast(Any, SimpleNamespace(get_llm=unexpected)),
    )
    result = ChatService(chain=chain).ask(NIGHT_QUERY, bypass_cache=True)
    assert result["is_fully_grounded"] and not result["needs_clarification"]
    assert "200,000" in result["answer"]
    assert "30%" in result["answer"] and "20%" in result["answer"]
    assert {"98", "57"} <= {citation["article"] for citation in result["citations"]}
    assert "293/2025" not in result["answer"]


def test_total_night_wage_missing_hourly_pay_requests_input():
    query = NIGHT_QUERY.replace(
        "Tiền lương giờ thực trả của công việc đang làm là 50.000 đồng. ", ""
    )
    result = BenefitCalculator.extract_and_calculate(query)
    assert result is not None and result.needs_clarification
    assert "hourly_salary" in result.missing_fields


def test_minimum_total_for_overtime_does_not_become_regional_floor_topic():
    route = QueryRouter().route(NIGHT_QUERY)
    assert route.augmented_query is not None
    assert "293/2025" not in route.augmented_query
    memory = ConversationMemory()
    memory.add_turn(NIGHT_QUERY, "Đã kiểm tra.")
    facts = memory.history[-1].facts
    assert facts["hourly_salary"] == 50_000
    assert facts.get("topic") != "mức lương tối thiểu"
    assert "min_wage_unit" not in facts


def test_separate_regional_floor_question_survives_overtime_context():
    query = NIGHT_QUERY + " Ngoài ra, mức lương tối thiểu tháng vùng II là bao nhiêu?"
    augmented = QueryRouter().route(query).augmented_query
    assert augmented is not None and "293/2025" in augmented
    memory = ConversationMemory()
    memory.add_turn(query, "Đã ghi nhận hai câu hỏi.")
    assert memory.history[-1].facts["min_wage_unit"] == "tháng"


def test_hour_limit_question_is_not_a_total_pay_request():
    query = (
        "Tiền lương giờ thực trả của công việc đang làm là 50.000 đồng. "
        "Tôi làm thêm 2 giờ ban đêm; giới hạn làm thêm tối đa bao nhiêu giờ trong tháng?"
    )
    assert BenefitCalculator.extract_and_calculate(query) is None


@pytest.mark.parametrize("query", [
    "Theo điểm b1 khoản 1 Điều 57 Nghị định 145/2020, mức tiền lương giờ ban ngày dùng trong công thức làm thêm đêm ngày thường là bao nhiêu khi có và không có làm thêm ban ngày?",
    "Tiền lương giờ ban ngày dùng làm căn cứ tính làm thêm ban đêm bằng bao nhiêu phần trăm?",
    "Tiền lương làm thêm ban đêm có hệ số bao nhiêu theo quy định?",
])
def test_statutory_wage_basis_question_does_not_require_personal_salary(query):
    assert BenefitCalculator.extract_and_calculate(query) is None
