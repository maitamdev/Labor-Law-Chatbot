"""Prevent algebra inversion despite a correct citation being present."""
import json
from pathlib import Path
from types import SimpleNamespace
from typing import Any, cast

import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.voluntary_formulas import formula_identity, voluntary_formula_reading

CASES = json.loads((Path(__file__).parent / "fixtures/voluntary_formulas.json").read_text(encoding='utf-8'))


@pytest.fixture(scope='module')
def builder():
    return ContextBuilder()


@pytest.mark.local_data
@pytest.mark.parametrize('case', CASES, ids=lambda c: c['id'])
def test_formula_service_does_not_let_model_invert_operators(builder, case):
    def unexpected(*args, **kwargs):
        pytest.fail('Reviewed symbolic lookup must not ask the model to reinterpret the equation')
    chain = VietLaborRAGChain(
        hybrid_retriever=cast(Any, SimpleNamespace(retrieve=unexpected, bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path), dense_ready=False, graph_available=False)),
        llm_manager=cast(Any, SimpleNamespace(get_llm=unexpected, model_name='unused')),
    )
    payload = ChatService(chain).ask(case['question'], update_memory=False, bypass_cache=True)
    assert payload['is_fully_grounded'] and not payload['needs_clarification']
    assert 'Verified symbolic' in payload['retrieval_method']
    assert case['sources'][0] in str(payload['citations'])
    if case['id']=='refund_support_outside_sum':
        assert 'rồi trừ M một lần' in payload['answer']
        assert 'Không trừ M ở từng số hạng' in payload['answer']


@pytest.mark.parametrize('query', [
    'Công thức khoản 3 Điều 8 Nghị định 159/2025 và thủ tục khiếu nại ra sao?',
    'Theo Điều 14 Nghị định 159/2025, công thức thế nào?',
    'Theo Điều 6 và Điều 7 Nghị định 159/2025, công thức thế nào?',
    'Công thức Điều 8 Nghị định 134/2015 có gì?',
    'Theo công thức khoản 3 Điều 8 Nghị định 159/2025, tính giúp tôi tiền hoàn trả.',
])
def test_ambiguous_compound_or_calculation_query_is_not_silently_replaced(query):
    assert formula_identity(query) is None


def test_historical_period_does_not_use_new_formula(builder):
    result=voluntary_formula_reading('Sự kiện tháng 5/2025 áp dụng công thức khoản 3 Điều 8 Nghị định 159/2025 thế nào?',builder)
    assert result and result.clarification and result.topic is None


@pytest.mark.local_data
def test_missing_or_changed_equation_prevents_reading(builder):
    original=builder._get_chunk_by_id('ND_159_2025#d8-k3')
    assert original
    altered=dict(original,content=original['content'].replace(')) - M.', ') - M).'))
    result=voluntary_formula_reading(CASES[-1]['question'],cast(Any,SimpleNamespace(_get_chunk_by_id=lambda _:altered)))
    assert result and result.clarification and result.topic is None
