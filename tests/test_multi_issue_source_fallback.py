"""A numeric hallucination fallback must preserve each issue's own evidence."""
import json
from types import SimpleNamespace
from typing import Any, cast

import pytest

from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.output_validator import LegalFinding, OutputValidator, ValidatedResponse
from rag.statutory_constraints import StatutoryConstraintEngine


@pytest.mark.local_data
@pytest.mark.parametrize("recover", [True, False])
def test_bounded_revision_targets_only_issues_with_available_sources(recover):
    builder = ContextBuilder()
    chunks = [builder._get_chunk_by_id("VBHN_18_2026#" + cid) for cid in ("d91-k1", "d94-k1")]
    query = "Mức lương tối thiểu được hiểu như thế nào? Người sử dụng lao động phải trả lương theo nguyên tắc nào?"
    first = dict(issue_id="issue_1", issue="Mức lương tối thiểu",
                 conclusion="Mức lương tối thiểu là mức lương thấp nhất trả cho người lao động làm công việc giản đơn nhất trong điều kiện lao động bình thường [E1].",
                 evidence_ids=["E1"])
    second = dict(issue_id="issue_2", issue="Nguyên tắc trả lương",
                  conclusion="Người sử dụng lao động phải trả lương trực tiếp, đầy đủ, đúng hạn cho người lao động [E2].",
                  evidence_ids=["E2"])
    calls = []

    def invoke(messages):
        calls.append(messages)
        findings = [first]
        if len(calls) == 2:
            findings = [first, second] if recover else [dict(second, evidence_ids=["E999"])]
        return SimpleNamespace(content=json.dumps(dict(findings=findings, answer=" ".join(f["conclusion"] for f in findings)),
                                                  ensure_ascii=False))

    model = SimpleNamespace(invoke=invoke)
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, SimpleNamespace(
        bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path))),
        llm_manager=cast(Any, SimpleNamespace(get_llm=lambda: model)))
    issues = chain.decomposer.decompose(query)
    result = chain._generate_and_validate(query, query, chain.router.route(query),
        chain.premise_gate.evaluate(chain.issue_parser.parse(query)), chunks, [c["chunk_id"] for c in chunks],
        {"issue_1": chunks[:1], "issue_2": chunks[1:]}, issues, chain.case_analyzer.analyze(query, issues), {})
    response = result["validated_resp"]
    assert len(calls) == 2 and "issue_2" in calls[1][-1].content
    assert response.evidence_coverage["revision_accepted"] is recover
    assert chunks[0]["chunk_id"] in response.cited_chunk_ids and "E999" not in response.final_answer
    if recover:
        assert response.is_fully_grounded and response.unresolved_issue_ids == []


@pytest.mark.local_data
def test_grounded_fallback_does_not_drop_second_issue_or_borrow_its_sources():
    builder = ContextBuilder()
    chunks = [builder._get_chunk_by_id(cid) for cid in ["VBHN_18_2026#d91-k1", "VBHN_18_2026#d94-k1"]]
    assert all(chunks)
    chunks = [c for c in chunks if c is not None]
    bad = json.dumps({
        "answer": "Mức lương là 3.870.000 đồng [E1]. Công ty trả 3.870.000 đồng [E2].",
        "findings": [
            {"issue_id": "issue_1", "issue": "Lương tối thiểu", "conclusion": "Mức lương là 3.870.000 đồng [E1].", "evidence_ids": ["E1"]},
            {"issue_id": "issue_2", "issue": "Nguyên tắc trả lương", "conclusion": "Công ty trả 3.870.000 đồng [E2].", "evidence_ids": ["E2"]},
        ],
    }, ensure_ascii=False)
    llm = SimpleNamespace(invoke=lambda _: SimpleNamespace(content=bad))
    manager = SimpleNamespace(get_llm=lambda: llm, get_aux_llm=lambda **_: llm, model_name="fake")
    retriever = SimpleNamespace(
        bm25_retriever=SimpleNamespace(corpus_path=builder.corpus_path, retrieve=lambda *a, **kw: chunks),
        retrieve=lambda *a, **kw: chunks, dense_ready=True, graph_available=False,
    )
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, retriever), llm_manager=cast(Any, manager))
    query = "Mức lương tối thiểu được hiểu như thế nào? Người sử dụng lao động phải trả lương theo nguyên tắc nào?"
    issues = chain.decomposer.decompose(query)
    assert len(issues) == 2
    generated = chain._generate_and_validate(
        query, query, chain.router.route(query), chain.premise_gate.evaluate(chain.issue_parser.parse(query)),
        chunks, [c["chunk_id"] for c in chunks],
        {"issue_1": [chunks[0]], "issue_2": [chunks[1]]},
        issues, chain.case_analyzer.analyze(query, issues), {},
    )
    result = generated["validated_resp"]
    assert "3.870.000" not in result.final_answer
    assert result.is_fully_grounded and not result.abstain
    assert not result.unresolved_issue_ids
    findings = {f.issue_id: f for f in result.legal_findings}
    assert "VBHN_18_2026#d91-k1" in findings["issue_1"].supporting_chunk_ids
    assert "VBHN_18_2026#d94-k1" in findings["issue_2"].supporting_chunk_ids
    assert "VBHN_18_2026#d94-k1" not in findings["issue_1"].supporting_chunk_ids
    assert "VBHN_18_2026#d91-k1" not in findings["issue_2"].supporting_chunk_ids


@pytest.mark.local_data
def test_partial_answer_never_reuses_an_unverified_conclusion_or_its_sources():
    chain = VietLaborRAGChain.__new__(VietLaborRAGChain)
    chain.constraint_engine = StatutoryConstraintEngine()
    chain.validator = OutputValidator()
    builder = ContextBuilder()
    cid = 'VBHN_18_2026#d94-k1'
    chunk = builder._get_chunk_by_id(cid)
    assert chunk is not None
    ctx = builder.build_context([chunk], expand_siblings=False, enforce_statutory_bridge=False)
    issues = [SimpleNamespace(issue_id='issue_1', raw_issue_text='Nguyên tắc trả lương'),
              SimpleNamespace(issue_id='issue_2', raw_issue_text='Quyền lợi khác')]
    good = LegalFinding(issue_id='issue_1', issue='Nguyên tắc trả lương', finding='Công ty phải trả lương đầy đủ.',
                        supporting_chunk_ids=[cid])
    bad = LegalFinding(issue_id='issue_2', issue='Quyền lợi khác', finding='Bạn được thưởng 100 triệu.',
                       grounding_status='insufficient')
    response = ValidatedResponse(raw_answer=bad.finding, final_answer=bad.finding, legal_findings=[good, bad],
                                 unresolved_issue_ids=['issue_2'], is_fully_grounded=False,
                                 cited_chunk_ids=[cid], rejected_chunk_ids=[], formatted_citations='')
    plan = chain.constraint_engine.plan('Nguyên tắc trả lương?')
    assert chain._retain_verified_issues(response, issues, {'issue_1':[chunk]}, ctx, plan)
    assert good.finding in response.final_answer and '100 triệu' not in response.final_answer
    assert 'Quyền lợi khác' in response.final_answer and response.unresolved_issue_ids == ['issue_2']
    assert not chain._retain_verified_issues(response, issues, {'issue_2':[chunk]}, ctx, plan)
