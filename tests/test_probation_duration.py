"""The duration branch must read the applicable clause, not memorize answers."""
from dataclasses import replace
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.probation_duration import probation_duration, probation_result
from rag.statutory_lookup import complete_topic_context, probation_wage_floor


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


@pytest.mark.local_data
@pytest.mark.parametrize("salary,expected", [
    ("7,5 triệu đồng/tháng", "6.375.000 đồng/tháng"),
    ("12.000.000 đồng/tháng", "10.200.000 đồng/tháng"),
])
def test_probation_floor_uses_wage_for_the_same_job_and_period(builder, salary, expected):
    ask = "Mức lương thử việc thấp nhất theo luật là bao nhiêu?"
    topic = probation_wage_floor(f"Lương của vị trí chính thức là {salary}. {ask}", builder)
    assert topic and expected in topic.guide and "85%" in topic.guide
    for other in ("Khoản thưởng của tôi", "Mức đóng bảo hiểm của công ty"):
        assert probation_wage_floor(f"{other} là {salary}. {ask}", builder) is None


def test_probation_outcome_does_not_swallow_an_insurance_dispute():
    assert probation_result("Đạt yêu cầu thử việc nhưng công ty không đóng BHXH thì phải làm gì?") is None


@pytest.mark.local_data
@pytest.mark.parametrize("days,conclusion", [(150, "nằm trong giới hạn"), (185, "vượt giới hạn")])
def test_trial_of_executive_uses_actual_limit_and_preserves_job_qualification(builder, days, conclusion):
    reply = probation_duration(f"Doanh nghiệp thử việc giám đốc điều hành trong {days} ngày có đúng không?", builder)
    assert reply and reply.topic and conclusion in reply.topic.guide.split("**")[1]
    assert "180 ngày" in reply.topic.guide and "tên chức danh nội bộ" in reply.topic.guide


@pytest.mark.local_data
@pytest.mark.parametrize("question,clause,expected", [
    ("Công việc yêu cầu đại học, không phải người quản lý doanh nghiệp. Thử việc 90 ngày đúng không?", 2, "60 ngày"),
    ("Giám đốc yêu cầu tôi thử việc 180 ngày, công việc chỉ cần trung cấp, có đúng không?", 3, "30 ngày"),
    ("Tôi thử việc vị trí người quản lý doanh nghiệp theo Luật Doanh nghiệp, thời gian tối đa là bao nhiêu ngày?", 1, "180 ngày"),
    ("Công việc của tôi là lao động phổ thông. Thời gian thử việc tối đa bao nhiêu ngày làm việc?", 4, "6 ngày làm việc"),
])
def test_service_answers_known_tier_without_generation(builder, question, clause, expected):
    def unexpected(*args, **kwargs):
        pytest.fail("A complete duration lookup must not generate or retrieve semantically")
    chain = VietLaborRAGChain(
        hybrid_retriever=cast(Any, SimpleNamespace(
            retrieve=unexpected, bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path),
            dense_ready=False, graph_available=False)),
        llm_manager=cast(Any, SimpleNamespace(get_llm=unexpected, model_name="unused")),
    )
    chain._resolve_followup = lambda q, *args: (q, False)
    payload = ChatService(chain).ask(question, update_memory=False, bypass_cache=True)
    assert expected in payload["answer"]
    assert payload["is_fully_grounded"] and not payload["needs_clarification"]
    assert f"VBHN_18_2026#d25-k{clause}" in str(payload["citations"])


@pytest.mark.parametrize("question", [
    "Tôi có bằng đại học. Thử việc 90 ngày đúng không?",
    "Công việc cần đại học, thử việc 60 ngày và tiền lương thế nào?",
    "Công việc cần đại học, hợp đồng dưới 1 tháng có được thử việc 20 ngày?",
    "Công việc cần đại học, thử việc lần hai 30 ngày được không?",
    "Công việc cần đại học, thử việc 90 ngày bị phạt bao nhiêu?",
])
def test_other_conditions_keep_the_full_pipeline(builder, question):
    assert probation_duration(question, builder) is None


@pytest.mark.local_data
def test_calendar_days_not_compared_with_working_days(builder):
    r = probation_duration("Công việc lao động phổ thông, thử việc 8 ngày đúng không?", builder)
    assert r and r.topic
    assert "6 ngày làm việc" in r.topic.guide and "vượt giới hạn" not in r.topic.guide


def test_unavailable_historical_version_requires_clarification(builder):
    r = probation_duration("Năm 2010, công việc yêu cầu đại học, thử việc tối đa bao lâu?", builder)
    assert r and r.clarification and r.topic is None


@pytest.mark.local_data
def test_duration_is_read_from_the_source(monkeypatch, builder):
    query = "Công việc yêu cầu đại học. Thử việc 90 ngày đúng không?"
    original = probation_duration(query, builder)
    assert original and original.topic
    context = complete_topic_context(builder, original.topic, query)
    assert context
    context.evidence_blocks = [replace(b, content=b.content.replace("60 ngày", "61 ngày"))
                               if b.chunk_id.endswith("#d25-k2") else b for b in context.evidence_blocks]
    monkeypatch.setattr("rag.probation_duration.complete_topic_context", lambda *a: context)
    changed = probation_duration(query, builder)
    assert changed and changed.topic and "61 ngày" in changed.topic.guide
    monkeypatch.setattr("rag.probation_duration.complete_topic_context", lambda *a: None)
    missing = probation_duration(query, builder)
    assert missing and missing.clarification and missing.topic is None
