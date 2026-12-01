# -*- coding: utf-8 -*-
"""Generic anchor hard-lock gates — avoid hijacking novel questions."""
from __future__ import annotations

import json

import pytest

from config.settings import PROJECT_ROOT
from rag.anchor_lock_policy import evaluate_anchor_hard_lock
from rag.qa_anchor import QuestionLawAnchorIndex


@pytest.mark.local_data
def test_similar_wording_cannot_reuse_an_anchor_with_a_different_material_fact(tmp_path):
    cases = [
        ("đã đóng 14 năm", "đã đóng 15 năm"),
        ("chưa đủ tuổi", "đã đủ tuổi"),
        ("BHXH bắt buộc", "BHXH tự nguyện"),
        ("đang đóng bảo hiểm", "đang hưởng bảo hiểm"),
        ("đã mất 15%", "đã mất 15"),
    ]
    for before, after in cases:
        question = f"Người lao động {before} và đã nghỉ việc thì gia đình có thể yêu cầu giải quyết chế độ nào?"
        variant = question.replace(before, after)
        row = {"question": question, "law_anchors": [{"doc_id": "VBHN_58_2025", "article_number": "89"}]}
        path = tmp_path / "anchors.jsonl"
        path.write_text(json.dumps(row, ensure_ascii=False), encoding="utf8")
        index = QuestionLawAnchorIndex(anchor_path=path)
        assert index.matching_question(question + "!")["question"] == question
        assert index.matching_question(variant) is None


@pytest.mark.local_data
def test_exact_cantho_question_can_hard_lock_with_agreeing_retrieval():
    index = QuestionLawAnchorIndex()
    sit_path = PROJECT_ROOT / "data/processed/cantho_legal_situations.json"
    sit1 = next(s for s in json.loads(sit_path.read_text(encoding="utf-8")) if s["number"] == 1)
    q = sit1["question"]
    ranked = index.ranked_question_matches(q, top_n=2)
    assert ranked
    row, score, seq_sim = ranked[0]
    chunks = index.nominate(q, limit=4)
    locked = index.chunks_for_confident_statutory_lock(q, retrieval_candidates=chunks)
    assert seq_sim >= 0.94
    assert locked, "near-duplicate official scenario should lock when retrieval agrees"


def test_different_discipline_question_must_not_hard_lock_cantho():
    index = QuestionLawAnchorIndex()
    q = "Tôi bị công ty sa thải vì nghỉ không phép 3 ngày, có đúng luật không?"
    locked = index.chunks_for_confident_statutory_lock(q, retrieval_candidates=[])
    assert locked == []


def test_short_thoa_thuan_query_must_not_hard_lock_long_cantho_scenario():
    index = QuestionLawAnchorIndex()
    q = (
        "Chủ cửa hàng nói thỏa thuận công việc không phải hợp đồng lao động "
        "nên không trả tiền, đúng không?"
    )
    locked = index.chunks_for_confident_statutory_lock(q, retrieval_candidates=[])
    assert locked == []


@pytest.mark.local_data
def test_contrastive_spec_no_false_locks():
    spec_path = PROJECT_ROOT / "data/evaluation/anchor_lock_contrastive.json"
    cases = json.loads(spec_path.read_text(encoding="utf-8"))
    index = QuestionLawAnchorIndex()
    for case in cases:
        if not case.get("should_hard_lock"):
            assert index.chunks_for_confident_statutory_lock(case["query"]) == [], case["id"]


def test_policy_rejects_retrieval_disagreement():
    row = {
        "question": "X",
        "law_anchors": [{"doc_id": "VBHN_18_2026", "article_number": "13"}],
        "reviewed_chunk_ids": ["VBHN_18_2026#d13-k1"],
    }
    retrieval = [{"metadata": {"article_number": "35", "doc_id": "VBHN_18_2026"}}]
    long_q = " ".join(["tình huống"] * 30)
    d = evaluate_anchor_hard_lock(
        long_q,
        row,
        match_score=0.95,
        sequence_similarity=0.96,
        runner_up_score=None,
        retrieval_candidates=retrieval,
    )
    assert not d.allow_lock
    assert "retrieval_disagrees" in d.reason


@pytest.mark.local_data
def test_multi_article_hint_requires_independent_evidence_for_each_article():
    q = "Thủ tục đăng ký và điều kiện thành lập tổ chức của người lao động tại doanh nghiệp là gì?"
    index = QuestionLawAnchorIndex()
    two = index.nominate(q, limit=2)
    assert {str(c["metadata"]["article_number"]) for c in two} == {"172", "173"}
    assert index.chunks_for_confident_statutory_lock(q, retrieval_candidates=two[:1]) == []


def test_hints_cannot_verify_themselves_or_match_another_laws_article(monkeypatch):
    index = QuestionLawAnchorIndex()
    question = "Điều kiện để người lao động được nghỉ phép là gì?"
    provision = {"doc_id": "LABOR", "article_number": "113"}
    hint = {"chunk_id": "LABOR#d113-k1", "metadata": provision}
    other = {"chunk_id": "INSURANCE#d113", "metadata": dict(provision, doc_id="INSURANCE")}
    monkeypatch.setattr(index, "nominate", lambda query, limit: [hint])
    anchor = {"question": question, "law_anchors": [provision]}
    for hits in ([], [other], [{"chunk_id": "missing_metadata"}]):
        assert index.enrich(question, hits) == hits
        assert not evaluate_anchor_hard_lock(question, anchor, 1, 1, None, hits).allow_lock
    actual = dict(hint, dense_rank=2, rerank_score=0.81)
    assert index.enrich(question, [other, actual]) == [actual, other]
    assert evaluate_anchor_hard_lock(question, anchor, 1, 1, None, [actual]).allow_lock


def test_clause_introduction_cannot_displace_the_evidence_for_its_condition(monkeypatch):
    index = QuestionLawAnchorIndex()
    meta = {"doc_id": "LAW", "article_number": "2", "clause_number": "1"}
    intro = {"chunk_id": "LAW#d2-k1", "metadata": meta, "content": "1. Đối tượng bao gồm:"}
    point = {"chunk_id": "LAW#d2-k1-a", "metadata": dict(meta, point="a"), "content": "a) Từ đủ 01 tháng."}
    unrelated = dict(point, chunk_id="OTHER#d2-k1-a", metadata=dict(meta, doc_id="OTHER", point="a"))
    monkeypatch.setattr(index, "nominate", lambda query, limit: [intro])
    assert index.enrich("Đối tượng nào?", [unrelated, intro, point]) == [point, unrelated, intro]
    assert index.enrich("Đối tượng nào?", [unrelated, intro]) == [unrelated, intro]
    article = dict(intro, chunk_id="LAW#d2", content="Điều 2. Đối tượng\nĐối tượng áp dụng như sau:")
    monkeypatch.setattr(index, "nominate", lambda query, limit: [article])
    assert index.enrich("Đối tượng nào?", [unrelated, intro, article, point])[0] == point


@pytest.mark.local_data
def test_verified_point_cannot_lock_siblings_for_a_different_person():
    index = QuestionLawAnchorIndex()
    q = ("Hợp đồng lao động xác định thời hạn 2 tháng có thuộc diện tham gia bảo hiểm xã hội bắt buộc không, "
         "hay chỉ hợp đồng từ 3 tháng trở lên mới phải đóng?")
    target, wrong = index.lookup_chunk_ids(["VBHN_58_2025#d2-k1-a", "VBHN_58_2025#d2-k3"])
    assert index.chunks_for_confident_statutory_lock(q, retrieval_candidates=[wrong]) == []
    locked = index.chunks_for_confident_statutory_lock(q, retrieval_candidates=[wrong, target])
    assert [item["chunk_id"] for item in locked] == [target["chunk_id"]]
