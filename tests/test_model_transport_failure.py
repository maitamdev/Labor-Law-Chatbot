"""An interrupted model response must never expose or cache a partial claim."""
from types import SimpleNamespace
from typing import Any, cast

import httpx
import pytest
import requests
from ollama import ResponseError

from app.answer_cache import is_cacheable
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder


def test_model_health_rechecks_a_temporary_failure_without_hiding_a_real_outage(monkeypatch):
    from unittest.mock import MagicMock

    from models.local_llm import check_ollama_health
    response = MagicMock()
    response.__enter__.return_value = response
    response.status_code = 200
    response.json.return_value = {"models": [{"name": "local"}]}
    probe = MagicMock(side_effect=[requests.Timeout(), response])
    monkeypatch.setattr(requests, "get", probe)
    assert check_ollama_health()["models"] == ["local"] and probe.call_count == 2
    probe.reset_mock(side_effect=True)
    probe.side_effect = requests.ConnectionError()
    assert not check_ollama_health()["online"] and probe.call_count == 2


@pytest.mark.parametrize("status,expected_calls", [(502, 2), (503, 2), (404, 1), (400, 1)])
def test_temporary_local_model_availability_restarts_one_complete_answer(status, expected_calls):
    from rag.chain import _read_model_answer
    calls = []
    def stream(_):
        calls.append(1)
        if len(calls) == 1:
            yield SimpleNamespace(content="partial")
            raise ResponseError("upstream", status)
        yield SimpleNamespace(content="complete")
    model = SimpleNamespace(stream=stream)
    if expected_calls == 2:
        assert _read_model_answer(model, [], stream=True) == "complete"
    else:
        with pytest.raises(ResponseError):
            _read_model_answer(model, [], stream=True)
    assert len(calls) == expected_calls


@pytest.mark.local_data
@pytest.mark.parametrize("streaming", [False, True])
@pytest.mark.parametrize("error", [httpx.ReadTimeout("private transport detail"), httpx.ConnectError("private endpoint"),
                                   FileNotFoundError("private model path"), ResponseError("private server error", 500)])
def test_transport_failure_abstains_and_discards_partial_tokens(streaming, error):
    builder = ContextBuilder()
    chunks = [builder._get_chunk_by_id("VBHN_18_2026#d91-k1")]
    chunks = [c for c in chunks if c]
    def invoke(_):
        raise error
    def stream(_):
        yield SimpleNamespace(content='{"answer":"UNVERIFIED CLAIM')
        raise error
    model = SimpleNamespace(invoke=invoke, stream=stream)
    manager = SimpleNamespace(get_llm=lambda: model, model_name="test")
    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path),
                                dense_ready=False, graph_available=False)
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, retriever), llm_manager=cast(Any, manager))
    q = "Thế nào là mức lương tối thiểu theo Điều 91 Bộ luật Lao động?"
    issues = chain.decomposer.decompose(q)
    emitted = []
    generated = chain._generate_and_validate(
        q, q, chain.router.route(q), chain.premise_gate.evaluate(chain.issue_parser.parse(q)),
        chunks, [c["chunk_id"] for c in chunks], {}, issues,
        chain.case_analyzer.analyze(q, issues), {}, on_token=emitted.append if streaming else None,
    )
    result = generated["validated_resp"]
    assert result.abstain and not result.is_fully_grounded and not result.cited_chunk_ids
    assert not generated["raw_llm_output"]
    assert "UNVERIFIED" not in str(emitted) and "private" not in str(emitted)
    assert "Chưa có kết luận pháp lý" in result.final_answer
    assert not is_cacheable({"answer": result.final_answer, "abstain": True, "is_fully_grounded": False})
