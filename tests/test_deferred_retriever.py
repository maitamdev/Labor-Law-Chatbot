"""Fast source lookups must not wait for expensive retrieval initialization."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever


@pytest.mark.local_data
def test_fast_lookups_work_while_index_loader_is_unavailable():
    def unavailable():
        raise AssertionError('Source lookup unexpectedly waited for retrieval')
    deferred = DeferredHybridRetriever(unavailable)
    chain = VietLaborRAGChain(hybrid_retriever=deferred)
    service = ChatService(chain=chain)
    for query in ['Thử việc tối đa bao nhiêu ngày?', 'Công ty chậm trả lương bao lâu thì phải trả thêm tiền lãi cho nhân viên?']:
        result = service.ask(query, update_memory=False, bypass_cache=True)
        assert result['citations'] and result['is_fully_grounded']
    assert deferred._resolved is None


def test_deferred_retrieval_shares_one_index_and_preserves_query_arguments():
    calls = []
    backend = SimpleNamespace(bm25_retriever=SimpleNamespace(retrieve=lambda query, **kw: (query, kw)), retrieve=lambda query, **kw: (query, kw))
    def loader():
        calls.append('load')
        return cast(Any, backend)
    deferred = DeferredHybridRetriever(loader)
    with ThreadPoolExecutor(max_workers=4) as executor:
        results = list(executor.map(lambda _: deferred.retrieve('lương', top_k=7), range(8)))
    assert calls == ['load']
    assert all(r == ('lương', {'top_k': 7}) for r in results)
    assert deferred.bm25_retriever.retrieve('Điều 97', top_k=2) == ('Điều 97', {'top_k': 2})


@pytest.mark.local_data
@pytest.mark.parametrize("query,amount,articles", [
    ("Tôi là lao động nam đang đóng BHXH, vợ sinh ba phẫu thuật, lương 12 triệu. Tính tiền nghỉ thai sản của chồng.", "8,500,000", {53, 59}),
    ("Đóng BHXH 10 năm, nghỉ ốm 35 ngày, lương 12 triệu, công việc bình thường. Được bao nhiêu tiền?", "11,250,000", {43, 45}),
    ("Nam đã đủ tuổi nghỉ hưu, đóng BHXH bắt buộc 15 năm, lương bình quân 3 triệu. Tính lương hưu.", "1,200,000", {64, 65, 66, 141}),
    ("Lương 50.000 đồng/giờ. Tôi làm thêm 2 giờ ban đêm vào ngày nghỉ hằng tuần. Tính tiền làm thêm.", "270,000", {98, 55, 57}),
    ("Vợ sinh con thứ hai ngày 01/07/2026, con đầu còn sống, lương bình quân 12 triệu. Tính tiền nghỉ thai sản của chồng.", "5,000,000", {2, 53, 59}),
])
def test_calculations_include_full_sources_without_retrieval_or_model(query, amount, articles):
    def unavailable():
        raise AssertionError("A fully supported calculation must not load retrieval")
    deferred = DeferredHybridRetriever(unavailable)
    service = ChatService(VietLaborRAGChain(hybrid_retriever=deferred))
    result = service.ask(query, update_memory=False, bypass_cache=True)
    assert amount in result["answer"]
    assert result["retrieval_method"] == "Canonical verified calculation"
    assert not result["needs_clarification"]
    assert result["is_fully_grounded"]
    assert {int(c["article_number"]) for c in result["citations"]} >= articles
    assert deferred._resolved is None


def test_calculation_source_gate_rejects_incomplete_corpus(tmp_path):
    from rag.calculation_grounding import calculation_topic
    from rag.context_builder import ContextBuilder
    from rag.legal_calculator import BenefitCalculator
    from rag.statutory_lookup import complete_topic_context

    path = tmp_path / "empty.jsonl"
    path.write_text("", encoding="utf-8")
    calc = BenefitCalculator.calculate_maternity(12_000_000, is_paternity=True)
    topic = calculation_topic(calc, "Tính tiền nghỉ thai sản của chồng")
    assert topic is not None
    assert complete_topic_context(ContextBuilder(corpus_path=str(path)), topic) is None


def test_mixed_disputes_are_not_short_circuited_by_calculation():
    from rag.calculation_grounding import calculation_topic
    from rag.legal_calculator import BenefitCalculator

    calc = BenefitCalculator.calculate_sickness(12_000_000, 5)
    assert calculation_topic(calc, "Tính tiền ốm đau và công ty sa thải có đúng không?") is None


def test_second_child_question_requests_new_policy_eligibility():
    deferred = DeferredHybridRetriever(lambda: (_ for _ in ()).throw(AssertionError("missing eligibility needs no retrieval")))
    result = ChatService(VietLaborRAGChain(hybrid_retriever=deferred)).ask(
        "Tôi là lao động nam, vợ sinh con thứ hai, lương bình quân 12 triệu. Tính tiền nghỉ thai sản.",
        update_memory=False, bypass_cache=True,
    )
    assert result["needs_clarification"] and "con đẻ còn sống" in result["answer"]


@pytest.mark.local_data
def test_pregnancy_discipline_uses_protection_absence_and_hearing_sources():
    deferred = DeferredHybridRetriever(lambda: (_ for _ in ()).throw(AssertionError("retrieval not needed")))
    result = ChatService(VietLaborRAGChain(hybrid_retriever=deferred)).ask(
        "Tôi là lao động nữ đang mang thai 5 tháng. Công ty muốn sa thải tôi vì tự ý nghỉ 5 ngày trong tháng, không tổ chức họp kỷ luật. Công ty có được làm vậy không?",
        update_memory=False, bypass_cache=True,
    )
    ids = {c["chunk_id"] for c in result["citations"]}
    assert result["is_fully_grounded"]
    assert "VBHN_18_2026#d122-k4" in ids and "VBHN_18_2026#d125" in ids
    assert "ND_145_2020#d70" in ids
    assert result["answer"].startswith("**Công ty không được xử lý kỷ luật")
    excerpts = {c["chunk_id"]: c["excerpt"] for c in result["citations"]}
    assert "d) Người lao động nữ mang thai" in excerpts["VBHN_18_2026#d122-k4"]
    assert "05 ngày cộng dồn trong thời hạn 30 ngày" in excerpts["VBHN_18_2026#d125"]
    assert not any("#d35" in cid or "#d40" in cid for cid in ids)
    assert "30 ngày" in result["answer"] and "365 ngày" in result["answer"]
    assert "không đồng nghĩa miễn mọi trách nhiệm vĩnh viễn" in result["answer"]


@pytest.mark.parametrize("query", [
    "Tôi không còn đang mang thai, công ty muốn sa thải.",
    "Tôi đang mang thai nhưng công ty đã sa thải tôi trước khi có thai.",
    "Năm 2018 tôi đang mang thai thì công ty sa thải.",
    "Tôi đang mang thai, sa thải phải bồi thường bao nhiêu?",
    "Tôi đang mang thai, công ty giải thể và thông báo sa thải.",
    "Tôi đang mang thai, hết hạn hợp đồng có bị sa thải không?",
    "Tôi đang mang thai, công ty sa thải và khấu trừ lương.",
    "Tôi là lao động nam, vợ đang mang thai. Công ty muốn sa thải tôi.",
    "Tôi không phải là đang mang thai, công ty muốn sa thải.",
    "Tôi đang mang thai, công ty đã sa thải tháng trước.",
])
def test_protection_fast_path_does_not_decide_other_or_historical_claims(query):
    from rag.statutory_lookup import protected_discipline_topic
    assert protected_discipline_topic(query) is None
