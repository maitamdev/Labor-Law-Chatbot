# -*- coding: utf-8 -*-
"""Comprehensive regression and verification suite for rag-core-validator fixes.

Covers:
1. Alphanumeric article/clause parsing & natural sort keys ('8a', '21a').
2. QaAnchorIndex full clause coverage, EvidenceSelector max_locked_blocks & companion bridges
   (ND_293_2025#d3-k1 minimum wage table, minor workers, domestic workers, elderly workers,
   early maternity return, union officer extension, emergency overtime safety refusal),
   and ContextBuilder safe sibling expansion without primary eviction.
3. StatutoryConstraintEngine scoping (TERMINATION_SETTLEMENT, DISCIPLINE_PROCEDURE,
   OVERTIME_RULES), polarity contradiction rules, and statutory_lookup _CASE guard.
4. OutputValidator entailment polarity & numeric currency grounding checks, plus
   CitationSanitizer verbatim cross-reference preservation, cross-doc stripping,
   and non-mangling of statutory article lists ('các Điều 42, 43, 44').
5. ConversationMemory & VietLaborRAGChain multi-turn clarification merge (S091),
   hourly wage retention (S092), current-turn fact recognition (S100), numeric
   calculator clarification preservation on scenarios (S083), attachment_context
   prompt isolation, entailment fallback, and LocalLLMManager request timeout.
"""
from __future__ import annotations

import json
from types import SimpleNamespace
from typing import Any, Dict, List, cast
from unittest.mock import patch

import pytest

from models.local_llm import DEFAULT_REQUEST_TIMEOUT, LocalLLMManager
from rag.context_builder import ContextBuilder
from rag.evidence_mapper import (
    CitationSanitizer,
    EvidenceBlock,
    EvidenceMapper,
    extract_cross_referenced_articles,
    extract_cross_referenced_doc_articles,
    parse_statutory_num,
    statutory_num_int,
    statutory_sort_key,
)
from rag.evidence_selector import EvidenceSelector
from rag.legal_calculator import BenefitCalculator
from rag.legal_issue_parser import LegalIssueParser
from rag.output_validator import (
    LegalAnswer,
    LegalFinding,
    OutputValidator,
    check_entailment_and_numbers,
    extract_monetary_amounts_vnd,
)
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from rag.qa_anchor import QuestionLawAnchorIndex
from rag.statutory_constraints import StatutoryConstraintEngine
from rag.statutory_lookup import (
    LookupTopic,
    complete_source_guide,
    complete_topic_context,
    lookup_topic,
    primary_coverage_ids,
)

# ---------------------------------------------------------------------------
# 1. Alphanumeric Article & Clause Support ('8a', '21a')
# ---------------------------------------------------------------------------


def test_alphanumeric_statutory_parsing_and_natural_sorting():
    assert parse_statutory_num("8") == 8
    assert parse_statutory_num("8a") == "8a"
    assert parse_statutory_num("21a") == "21a"
    assert parse_statutory_num(None) is None
    assert parse_statutory_num("None") is None

    assert statutory_num_int("21a") == 21
    assert statutory_num_int("8a") == 8
    assert statutory_num_int(154) == 154
    assert statutory_num_int(None) is None

    raw_clauses = ["10", "8a", "2", "8", "1", "21a", "21"]
    sorted_clauses = sorted(raw_clauses, key=statutory_sort_key)
    assert sorted_clauses == ["1", "2", "8", "8a", "10", "21", "21a"]


def test_context_builder_and_selector_handle_alphanumeric_provisions_without_crash():
    cb = ContextBuilder(max_context_chars=6000, max_chunks=6)
    synthetic_chunks: List[Dict[str, Any]] = [
        {
            "chunk_id": "SYNTH_VBHN#d21a-k8",
            "content": "8. Quy định tại khoản 8 Điều 21a về chế độ chuyển tiếp.",
            "metadata": {
                "chunk_id": "SYNTH_VBHN#d21a-k8",
                "doc_id": "SYNTH_VBHN",
                "effective_from": "2021-01-01",
                "status": "CURRENT",
                "document_no": "99/VBHN-VPQH",
                "document_title": "Văn bản hợp nhất thử nghiệm",
                "article_number": "21a",
                "article_title": "Điều khoản bổ sung",
                "clause_number": "8",
            },
        },
        {
            "chunk_id": "SYNTH_VBHN#d21a-k8a",
            "content": "8a. Quy định bổ sung tại khoản 8a Điều 21a sửa đổi.",
            "metadata": {
                "chunk_id": "SYNTH_VBHN#d21a-k8a",
                "doc_id": "SYNTH_VBHN",
                "effective_from": "2021-01-01",
                "status": "CURRENT",
                "document_no": "99/VBHN-VPQH",
                "document_title": "Văn bản hợp nhất thử nghiệm",
                "article_number": "21a",
                "article_title": "Điều khoản bổ sung",
                "clause_number": "8a",
            },
        },
    ]

    ctx = cb.build_context(
        retrieved_chunks=synthetic_chunks,
        enforce_statutory_bridge=False,
        expand_siblings=False,
        query="Quy định tại Điều 21a khoản 8a",
    )
    assert len(ctx.evidence_blocks) == 2
    assert ctx.evidence_blocks[0].article_number == "21a"
    assert ctx.evidence_blocks[0].clause_number == 8
    assert ctx.evidence_blocks[1].article_number == "21a"
    assert ctx.evidence_blocks[1].clause_number == "8a"
    assert "Điều 21a" in ctx.prompt_context and "Khoản 8a" in ctx.prompt_context

    # Also verify real corpus alphanumeric clause VBHN_18_2026#d154-k8a
    real_k8a = cb._get_chunk_by_id("VBHN_18_2026#d154-k8a")
    if real_k8a is not None:
        ctx_real = cb.build_context([real_k8a], enforce_statutory_bridge=False, expand_siblings=True)
        clauses_154 = [b.clause_number for b in ctx_real.evidence_blocks if b.article_number == 154]
        assert "8a" in clauses_154

    parser = LegalIssueParser()
    issue = parser.parse("Quy định tại khoản 8a Điều 21a", issue_id="issue_alpha")
    sel = EvidenceSelector().select_evidence(issue, synthetic_chunks, max_locked_blocks=2)
    assert len(sel.locked_evidence_blocks) >= 1
    assert any(b.article_number == "21a" for b in sel.locked_evidence_blocks)

    # Also verify statutory_lookup alphanumeric clause matching via synthetic topic
    orig_by_art = (cb._corpus_cache or {}).get("by_article", {}).get(("SYNTH_VBHN", "21a"))
    try:
        if cb._corpus_cache is not None:
            cb._corpus_cache.setdefault("by_article", {})[("SYNTH_VBHN", "21a")] = [
                {**c, **c["metadata"]} for c in synthetic_chunks
            ]
        alpha_topic = LookupTopic(
            "alpha_test",
            "",
            (("SYNTH_VBHN", "21a", ("8", "8a")),),
            "Hướng dẫn thử nghiệm.",
        )
        alpha_ctx = complete_topic_context(cb, alpha_topic)
        assert alpha_ctx is not None
        assert [b.clause_number for b in alpha_ctx.evidence_blocks] == [8, "8a"]
    finally:
        if cb._corpus_cache is not None and orig_by_art is None:
            cb._corpus_cache.get("by_article", {}).pop(("SYNTH_VBHN", "21a"), None)


# ---------------------------------------------------------------------------
# 2. Clause Coverage, ND_293_2025#d3-k1 Minimum Wage & Special Worker Bridges
# ---------------------------------------------------------------------------


@pytest.mark.local_data
def test_qa_anchor_nominate_preserves_complete_multi_clause_articles():
    anchor = QuestionLawAnchorIndex()

    # S048: Disciplinary forms under Điều 124 BLLĐ (all 4 clauses must be preserved)
    nom_124 = anchor.nominate(
        "Pháp luật lao động hiện hành quy định bao nhiêu hình thức xử lý kỷ luật lao động và đó là những hình thức nào?",
        limit=10,
    )
    art124_clauses = {
        str((c.get("metadata") or c).get("clause_number"))
        for c in nom_124
        if (c.get("metadata") or c).get("doc_id") == "VBHN_18_2026"
        and str((c.get("metadata") or c).get("article_number")) == "124"
    }
    assert {"1", "2", "3", "4"}.issubset(art124_clauses)

    # S071: Work permit expiration on contract termination under Điều 156 BLLĐ (must include clause 2!)
    nom_156 = anchor.nominate(
        "Trường hợp người lao động nước ngoài làm việc tại Việt Nam chấm dứt hợp đồng lao động mà giấy phép lao động vẫn còn thời hạn thì có được hiểu rằng giấy phép này vẫn còn hiệu lực hay không?",
        limit=10,
    )
    art156_clauses = {
        str((c.get("metadata") or c).get("clause_number"))
        for c in nom_156
        if (c.get("metadata") or c).get("doc_id") == "VBHN_18_2026"
        and str((c.get("metadata") or c).get("article_number")) == "156"
    }
    assert "2" in art156_clauses and len(art156_clauses) >= 6


@pytest.mark.local_data
def test_minimum_wage_always_locks_nd293_d3_k1_table_even_from_appendix_chunks():
    cb = ContextBuilder()
    selector = EvidenceSelector()
    parser = LegalIssueParser()

    # Simulate retrieval returning ONLY an appendix locality chunk of ND_293_2025 (article_number=None)
    all_nd293 = [
        ch for cid, ch in (cb._corpus_cache or {}).get("by_id", {}).items()
        if str(cid).startswith("ND_293_2025#")
    ]
    appendix_chunks = [
        ch for ch in all_nd293
        if (ch.get("metadata") or ch).get("article_number") in (None, "None", "")
    ][:3]
    assert appendix_chunks, "Expected locality appendix chunks in ND_293_2025"

    q = "Công ty tôi ở quận Ninh Kiều, Cần Thơ trả lương 4.200.000 đồng/tháng cho nhân viên mới có thấp hơn lương tối thiểu vùng không?"
    issue = parser.parse(q, issue_id="issue_mw")
    sel = selector.select_evidence(issue, appendix_chunks)
    assert "ND_293_2025#d3-k1" in sel.selected_chunk_ids

    ctx = cb.build_context(retrieved_chunks=appendix_chunks, query=q)
    assert "ND_293_2025#d3-k1" in ctx.available_chunk_ids
    assert "5.310.000" in ctx.prompt_context or "4.730.000" in ctx.prompt_context


@pytest.mark.local_data
def test_special_worker_statutory_selection_and_bridges():
    cb = ContextBuilder()
    selector = EvidenceSelector()
    parser = LegalIssueParser()

    # 1) Minor under 15 (S061): must select Điều 146 Khoản 1 (no overtime / night work)
    q_minor = "Em 14 tuổi vừa đi học vừa xin đi làm thêm ở quán ăn, chủ quán bảo làm thêm tối tăng ca có được không?"
    cands_minor = [
        cb._get_chunk_by_id(cid)
        for cid in ("VBHN_18_2026#d107-k2-b", "VBHN_18_2026#d145-k1", "VBHN_18_2026#d146-k1")
    ]
    sel_minor = selector.select_evidence(
        parser.parse(q_minor, issue_id="m1"),
        [c for c in cands_minor if c is not None],
    )
    assert "VBHN_18_2026#d146-k1" in sel_minor.selected_chunk_ids

    # 2) Elderly worker fixed-term renewals (S064): must lock Điều 149 Khoản 1
    q_elderly = "Tôi 63 tuổi đang hưởng lương hưu, công ty bảo người cao tuổi chỉ được ký hợp đồng xác định thời hạn thêm một lần có đúng không?"
    cands_elderly = [
        cb._get_chunk_by_id(cid)
        for cid in ("VBHN_18_2026#d20-k2", "VBHN_18_2026#d148-k1", "VBHN_18_2026#d149-k1")
    ]
    sel_elderly = selector.select_evidence(
        parser.parse(q_elderly, issue_id="e1"),
        [c for c in cands_elderly if c is not None],
    )
    assert "VBHN_18_2026#d149-k1" in sel_elderly.selected_chunk_ids

    # 3) Early return from maternity leave (S056): must bridge Điều 139k4 BLLĐ + Điều 53k1/63 VBHN_58_2025
    q_mat_early = "Tôi nghỉ thai sản được 4 tháng rồi xin đi làm sớm thì ngoài tiền lương có còn được hưởng trợ cấp thai sản không?"
    seed_mat = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d139-k4")] if c is not None]
    ctx_mat = cb.build_context(retrieved_chunks=seed_mat, query=q_mat_early)
    assert "VBHN_18_2026#d139-k4" in ctx_mat.available_chunk_ids
    assert any(cid.startswith("VBHN_58_2025#") for cid in ctx_mat.available_chunk_ids)

    # 4) Emergency overtime safety refusal (S039 / S098): Điều 108 + Điều 5k1d
    q_emerg = "Công ty huy động làm thêm khẩn cấp để khắc phục sự cố hỏa hoạn nhưng khu vực có nguy cơ sập mái đe dọa tính mạng, tôi từ chối được không?"
    seed_emerg = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d108-k1")] if c is not None]
    ctx_emerg = cb.build_context(retrieved_chunks=seed_emerg, query=q_emerg)
    assert "VBHN_18_2026#d108-k2" in ctx_emerg.available_chunk_ids
    assert "VBHN_18_2026#d5-k1-d" in ctx_emerg.available_chunk_ids

    # 5) Part-time union officer contract extension (S017): Điều 177 Khoản 4
    q_union = "Tôi là cán bộ công đoàn không chuyên trách, hợp đồng lao động sắp hết hạn giữa nhiệm kỳ công đoàn thì có được gia hạn không?"
    seed_union = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d36-k1")] if c is not None]
    ctx_union = cb.build_context(retrieved_chunks=seed_union, query=q_union)
    assert "VBHN_18_2026#d177-k4" in ctx_union.available_chunk_ids

    # 6) Domestic worker contract & notice (S075 / S076): Điều 162 + NĐ 145 Điều 89
    q_dom = "Tôi làm giúp việc gia đình, chủ nhà cho nghỉ việc ngay không báo trước 15 ngày có đúng không?"
    seed_dom = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d162-k1")] if c is not None]
    ctx_dom = cb.build_context(retrieved_chunks=seed_dom, query=q_dom)
    assert any(cid.startswith("ND_145_2020#d89") for cid in ctx_dom.available_chunk_ids)


# ---------------------------------------------------------------------------
# 3. StatutoryConstraintEngine Scoping, Polarity Checks & _CASE Lookup Guard
# ---------------------------------------------------------------------------


def test_statutory_constraints_do_not_overtrigger_on_false_positive_contexts():
    engine = StatutoryConstraintEngine()

    # S005: 'quyết toán thuế' / accounting side-job must NOT fire TERMINATION_SETTLEMENT or OVERTIME_RULES
    plan_s005 = engine.plan(
        "Tôi đang làm kế toán chính thức ở công ty A, buổi tối nhận làm thêm quyết toán thuế cho công ty B có hợp pháp không?",
        issues=[],
        selected_chunks=[],
    )
    check_ids_s005 = {f.check.check_id for f in plan_s005.fired}
    assert "TERMINATION_SETTLEMENT" not in check_ids_s005
    assert "OVERTIME_RULES" not in check_ids_s005

    # S048: enumerating disciplinary forms must NOT fire DISCIPLINE_PROCEDURE
    plan_s048 = engine.plan(
        "Pháp luật lao động hiện hành quy định có mấy hình thức xử lý kỷ luật lao động?",
        issues=[],
        selected_chunks=[],
    )
    assert "DISCIPLINE_PROCEDURE" not in {f.check.check_id for f in plan_s048.fired}

    # S050: expungement of reprimand ('xóa kỉ luật') must NOT fire DISCIPLINE_PROCEDURE
    plan_s050 = engine.plan(
        "Tôi bị xử lý kỉ luật khiển trách thì sau bao lâu được xóa kỉ luật?",
        issues=[],
        selected_chunks=[],
    )
    assert "DISCIPLINE_PROCEDURE" not in {f.check.check_id for f in plan_s050.fired}

    # S039: emergency mobilization ('huy động khẩn cấp ... hỏa hoạn') must NOT fire normal OVERTIME_RULES
    plan_s039 = engine.plan(
        "Doanh nghiệp huy động khẩn cấp người lao động làm thêm giờ để khắc phục sự cố hỏa hoạn có cần người lao động đồng ý không?",
        issues=[],
        selected_chunks=[],
    )
    assert "OVERTIME_RULES" not in {f.check.check_id for f in plan_s039.fired}

    # S060/S061: student seeking part-time job ('xin đi làm thêm') must NOT fire OVERTIME_RULES
    plan_s061 = engine.plan(
        "Em 14 tuổi vừa đi học vừa xin đi làm thêm dịp tết có được không?",
        issues=[],
        selected_chunks=[],
    )
    assert "OVERTIME_RULES" not in {f.check.check_id for f in plan_s061.fired}

    # Positive controls: genuine termination settlement & dismissal procedure still fire!
    plan_term = engine.plan(
        "Tôi đã nghỉ việc chấm dứt hợp đồng 20 ngày mà công ty vẫn chưa chốt sổ BHXH và thanh toán lương.",
        issues=[],
        selected_chunks=[],
    )
    assert "TERMINATION_SETTLEMENT" in {f.check.check_id for f in plan_term.fired}

    plan_dismiss = engine.plan(
        "Công ty ra quyết định kỷ luật sa thải tôi mà không tổ chức họp xử lý kỷ luật.",
        issues=[],
        selected_chunks=[],
    )
    assert "DISCIPLINE_PROCEDURE" in {f.check.check_id for f in plan_dismiss.fired}


def test_statutory_lookup_case_guard_blocks_s056_early_maternity_return():
    cb = ContextBuilder()
    q_s056 = (
        "Chị Lan sinh con và nghỉ hưởng chế độ thai sản được 4 tháng, do hoàn cảnh gia đình "
        "nên chị xin đi làm trở lại sớm trước khi hết thời gian nghỉ sinh con. Hỏi ngoài tiền lương "
        "những ngày làm việc, chị Lan có còn được hưởng trợ cấp thai sản không?"
    )
    assert lookup_topic(q_s056) is None
    d139 = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d139-k4")] if c is not None]
    cov_ids = primary_coverage_ids(cb, q_s056, d139)
    assert not any("d50" in cid for cid in cov_ids)
    ctx = cb.build_context(retrieved_chunks=d139, query=q_s056)
    assert complete_source_guide(cb, q_s056, ctx.evidence_blocks) is None


# ---------------------------------------------------------------------------
# 4. OutputValidator Entailment Polarity, Numeric Grounding & CitationSanitizer
# ---------------------------------------------------------------------------


@pytest.mark.local_data
@pytest.mark.parametrize(
    "chunk_id,bad_answer",
    [
        (
            "VBHN_18_2026#d19-k1",
            "Người lao động chỉ được giao kết một hợp đồng lao động duy nhất, việc ký thêm hợp đồng với công ty khác là trái pháp luật [E1].",
        ),
        (
            "VBHN_18_2026#d149-k1",
            "Người lao động cao tuổi chỉ được phép ký một lần hợp đồng lao động xác định thời hạn [E1].",
        ),
        (
            "VBHN_18_2026#d156-k2",
            "Sau khi chấm dứt hợp đồng lao động, giấy phép lao động vẫn còn hiệu lực đến hết thời hạn ghi trên giấy phép [E1].",
        ),
        (
            "VBHN_18_2026#d146-k1",
            "Người lao động 14 tuổi được phép làm thêm giờ nếu có sự đồng ý của cha mẹ [E1].",
        ),
        (
            "VBHN_18_2026#d14-k1",
            "Hợp đồng lao động điện tử không có giá trị như hợp đồng lao động bằng văn bản [E1].",
        ),
    ],
)
def test_output_validator_rejects_polarity_contradictions(chunk_id: str, bad_answer: str):
    cb = ContextBuilder()
    ch = cb._get_chunk_by_id(chunk_id)
    assert ch is not None
    ctx = cb.build_context([ch], enforce_statutory_bridge=False, expand_siblings=False)
    validator = OutputValidator()

    resp = validator.validate_and_format(
        legal_answer=LegalAnswer(
            answer=bad_answer,
            findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue="Kiểm tra hiệu lực quy định",
                    finding=bad_answer,
                    evidence_ids=["E1"],
                )
            ],
        ),
        available_chunk_ids=ctx.available_chunk_ids,
        chunk_registry=ctx.chunk_metadata_registry,
        evidence_mapper=ctx.evidence_mapper,
        locked_chunk_ids=list(ctx.available_chunk_ids),
    )
    assert resp.is_fully_grounded is False
    assert resp.legal_findings[0].grounding_status == "contradicted"
    assert resp.abstain_reason is not None


@pytest.mark.local_data
def test_output_validator_rejects_ungrounded_currency_and_allows_grounded_amounts():
    cb = ContextBuilder()
    d98 = cb._get_chunk_by_id("VBHN_18_2026#d98-k1")
    assert d98 is not None
    ctx = cb.build_context([d98], enforce_statutory_bridge=False, expand_siblings=False)
    validator = OutputValidator()

    # Hallucinated 15 triệu đồng (S083) or 3.870.000 đồng (S093) must FAIL grounding!
    bad_ot = "Lương làm thêm 3 giờ ngày thường bằng 150%, tương đương 15.000.000 đồng [E1]."
    resp_bad = validator.validate_and_format(
        legal_answer=LegalAnswer(
            answer=bad_ot,
            findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue="Tính lương làm thêm",
                    finding=bad_ot,
                    evidence_ids=["E1"],
                )
            ],
        ),
        available_chunk_ids=ctx.available_chunk_ids,
        chunk_registry=ctx.chunk_metadata_registry,
        evidence_mapper=ctx.evidence_mapper,
        locked_chunk_ids=list(ctx.available_chunk_ids),
        query_text="Lương tôi 10 triệu/tháng, làm thêm 3 giờ ngày thường được bao nhiêu tiền?",
    )
    assert resp_bad.is_fully_grounded is False
    assert "15.000.000 đồng" in (resp_bad.abstain_reason or "")

    # Grounded calculator amount + '2019. Đồng thời' prose must PASS grounding!
    good_ot = (
        "Theo Bộ luật Lao động 2019. Đồng thời căn cứ mức tính 150%, tiền lương làm thêm "
        "cho 2 giờ là 150.000 đồng [E1]."
    )
    assert 2019 not in extract_monetary_amounts_vnd(good_ot)
    resp_good = validator.validate_and_format(
        legal_answer=LegalAnswer(
            answer=good_ot,
            findings=[
                LegalFinding(
                    issue_id="issue_1",
                    issue="Tính lương làm thêm",
                    finding=good_ot,
                    evidence_ids=["E1"],
                )
            ],
        ),
        available_chunk_ids=ctx.available_chunk_ids,
        chunk_registry=ctx.chunk_metadata_registry,
        evidence_mapper=ctx.evidence_mapper,
        locked_chunk_ids=list(ctx.available_chunk_ids),
        query_text="Lương 50.000 đồng/giờ, làm thêm 2 giờ ngày thường.",
        calculator_context="150,000 VNĐ",
    )
    assert resp_good.is_fully_grounded is True


def test_citation_sanitizer_preserves_verbatim_cross_refs_lists_and_strips_cross_doc_hallucinations():
    mapper = EvidenceMapper()
    mapper.register_blocks(
        [
            EvidenceBlock(
                evidence_id="E1",
                chunk_id="VBHN_18_2026#d34-k9",
                document_no="18/VBHN-VPQH",
                document_title="Bộ luật Lao động",
                article_number=34,
                article_title="Các trường hợp chấm dứt hợp đồng lao động",
                clause_number=9,
                point=None,
                content="9. Người sử dụng lao động đơn phương chấm dứt hợp đồng lao động theo quy định tại Điều 36 của Bộ luật này; cho thôi việc theo các Điều 42, 43, 44 và 45 của Bộ luật này.",
            ),
            EvidenceBlock(
                evidence_id="E2",
                chunk_id="ND_283_2026#d15-k2",
                document_no="283/2026/NĐ-CP",
                document_title="Nghị định 283/2026/NĐ-CP",
                article_number=15,
                article_title="Vi phạm quy định về giao kết hợp đồng",
                clause_number=2,
                point=None,
                content="2. Phạt tiền từ 20.000.000 đồng đến 25.000.000 đồng.",
            ),
        ]
    )

    xref_arts = extract_cross_referenced_articles(list(mapper._registry.values()))
    assert {"36", "42", "43", "44", "45"}.issubset(xref_arts)
    xref_doc_arts = extract_cross_referenced_doc_articles(list(mapper._registry.values()))
    assert ("BLLD", "42") in xref_doc_arts

    allowed_nums = {"34", "15"} | xref_arts
    allowed_doc_arts = {("BLLD", "34"), ("ND_283_2026", "15")} | xref_doc_arts

    # 1) Grounded list reference 'các Điều 42, 43, 44' is preserved verbatim (fixes S014/S018/S022)
    text_list_ok = "Trường hợp cho thôi việc theo các Điều 42, 43, 44 của Bộ luật Lao động."
    san_ok, ph_list_ok = CitationSanitizer.sanitize(
        text_list_ok,
        allowed_nums,
        evidence_mapper=mapper,
        allowed_doc_articles=allowed_doc_arts,
    )
    assert "các Điều 42, 43, 44" in san_ok
    assert "quy định pháp luật, 43" not in san_ok
    assert ph_list_ok == []

    # 2) Ungrounded list reference 'các Điều 99, 100, 101' is replaced cleanly without ', 100, 101' mangling
    text_list_bad = "Áp dụng theo các Điều 99, 100, 101 của Bộ luật Lao động."
    san_bad, ph_list_bad = CitationSanitizer.sanitize(
        text_list_bad,
        allowed_nums,
        evidence_mapper=mapper,
        allowed_doc_articles=allowed_doc_arts,
    )
    assert len(ph_list_bad) >= 1
    assert ", 100, 101" not in san_bad
    assert "quy định pháp luật" in san_bad

    # 3) Cross-document hallucination: article 34 belongs to BLLD, NOT Nghị định 283/2026/NĐ-CP!
    text_cross_doc = "Hành vi này bị phạt theo Điều 34 Nghị định 283/2026/NĐ-CP."
    san_xdoc, ph_list_xdoc = CitationSanitizer.sanitize(
        text_cross_doc,
        allowed_nums,
        evidence_mapper=mapper,
        allowed_doc_articles=allowed_doc_arts,
    )
    assert len(ph_list_xdoc) >= 1
    assert "Điều 34" not in san_xdoc

    # 4) Backward-compatible 2-arg call used by ChatService
    san_compat, ph_compat = CitationSanitizer.sanitize("Theo Điều 35 và Điều 99.", {"35"})
    assert len(ph_compat) == 1
    assert "Điều 35" in san_compat and "Điều 99" not in san_compat


# ---------------------------------------------------------------------------
# 5. Multi-Turn Memory, Calculator Clarification, Attachment Context & Timeout
# ---------------------------------------------------------------------------


def test_conversation_memory_merges_pending_clarification_s091_and_respects_topic_switch():
    from rag.chain import ConversationMemory

    mem = ConversationMemory(max_turns=3)
    mem.add_turn(
        user_query="Em muốn nghỉ việc thì phải báo trước bao lâu?",
        assistant_response="Thời hạn báo trước phụ thuộc vào loại hợp đồng. Bạn vui lòng cho biết loại hợp đồng đang áp dụng?",
        needs_clarification=True,
    )
    assert mem.pending_clarification is True
    assert mem.pending_question == "Em muốn nghỉ việc thì phải báo trước bao lâu?"

    # S091 Turn 2: user supplies contract facts without repeating 'báo trước bao lâu'
    turn2 = "Em là nhân viên bán hàng, hợp đồng 8 tháng, nghỉ vì có việc mới chứ công ty không vi phạm gì."
    resolved = mem.resolve_context(turn2)
    assert "báo trước bao lâu" in resolved.lower()
    assert "hợp đồng 8 tháng" in resolved.lower()

    # Topic switch after clarification must NOT merge old pending question
    switched = mem.resolve_context("Câu hỏi khác: tôi kết hôn thì được nghỉ mấy ngày hưởng nguyên lương?")
    assert "báo trước" not in switched.lower()

    # Answering without clarification clears pending_clarification
    mem.add_turn(turn2, "Bạn cần báo trước ít nhất 03 ngày làm việc.", needs_clarification=False)
    assert mem.pending_clarification is False
    assert mem.pending_question is None


def test_conversation_memory_retains_hourly_salary_across_overtime_followup_s092():
    from rag.chain import ConversationMemory

    mem = ConversationMemory(max_turns=3)
    t1 = "Lương 50.000 đồng/giờ, tôi làm thêm 2 giờ ban ngày ngày thường. Tính tiền làm thêm."
    mem.add_turn(t1, "Kết quả tính: 150,000 VNĐ", needs_clarification=False)
    assert mem.accumulated_facts.get("hourly_salary") == 50_000.0
    assert mem.accumulated_facts.get("overtime_hours") == 2.0

    t2 = "Cũng 2 giờ đó nhưng làm thêm ban đêm ngày thường thì sao? Ban ngày hôm đó tôi không làm thêm."
    resolved_t2 = mem.resolve_context(t2)
    assert "50.000 đồng/giờ" in resolved_t2

    effective_facts = {**mem.accumulated_facts, **mem._extract_facts(t2)}
    calc = BenefitCalculator.extract_and_calculate(resolved_t2, effective_facts)
    assert calc is not None
    assert calc.needs_clarification is False
    assert calc.total_amount == 200_000


@pytest.mark.local_data
def test_chain_preserves_numeric_calculator_clarification_on_s083_and_recognizes_turn1_facts_s100():
    from rag.chain import VietLaborRAGChain

    cb = ContextBuilder()
    fake_llm = SimpleNamespace(
        invoke=lambda _msgs: SimpleNamespace(
            content=json.dumps(
                {
                    "answer": "Người lao động ký hợp đồng 24 tháng nghỉ việc phải báo trước ít nhất 30 ngày [E1].",
                    "findings": [
                        {
                            "issue_id": "issue_1",
                            "issue": "Thời hạn báo trước",
                            "conclusion": "Báo trước ít nhất 30 ngày đối với hợp đồng xác định thời hạn 24 tháng [E1].",
                            "evidence_ids": ["E1"],
                        }
                    ],
                    "needs_clarification": False,
                    "clarification_question": None,
                    "out_of_scope": False,
                },
                ensure_ascii=False,
            )
        )
    )
    d35 = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d35-k1-b"), cb._get_chunk_by_id("VBHN_18_2026#d35-k1")] if c is not None]
    fake_retriever = SimpleNamespace(
        bm25_retriever=SimpleNamespace(corpus_path=cb.corpus_path, retrieve=lambda *_a, **_kw: d35),
        retrieve=lambda *_a, **_kw: d35,
        dense_ready=True,
        graph_available=False,
    )
    fake_mgr = SimpleNamespace(get_llm=lambda: fake_llm, get_aux_llm=lambda **_kw: fake_llm, model_name="fake")
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, fake_retriever), llm_manager=cast(Any, fake_mgr))

    # 1) S083: monthly salary only + explicit OT money question -> deterministic calculator clarification (never 15M!)
    q_s083 = (
        "Lương tôi 10 triệu/tháng. Làm thêm 3 giờ ngày thường thì được chính xác bao nhiêu tiền? "
        "Tôi chưa cho số ngày và giờ làm việc bình thường trong tháng."
    )
    res_s083 = chain.run(q_s083, update_memory=False)
    assert res_s083.validated_response.needs_clarification is True
    assert "15 triệu" not in res_s083.answer.lower()
    assert "15.000.000" not in res_s083.answer
    assert "tiền lương giờ thực trả" in res_s083.answer.lower()
    assert "ND_145_2020#d55-k1" in res_s083.cited_chunk_ids

    # 2) S100 Turn 1: user already gave 'hợp đồng 24 tháng' -> must NOT append redundant clarification!
    q_s100 = "Tôi ký hợp đồng 24 tháng, nghỉ việc đúng luật phải báo trước bao lâu?"
    res_s100 = chain.run(q_s100, update_memory=True)
    assert res_s100.validated_response.needs_clarification is False
    assert "cần làm rõ thêm" not in res_s100.answer.lower()
    assert chain.memory.pending_clarification is False


@pytest.mark.local_data
def test_attachment_context_injected_into_prompt_without_polluting_query_or_routing():
    from rag.chain import VietLaborRAGChain

    cb = ContextBuilder()
    captured_prompts: List[str] = []

    def _capture_invoke(msgs: List[Any]) -> Any:
        captured_prompts.append(str(msgs[-1].content))
        return SimpleNamespace(
            content=json.dumps(
                {
                    "answer": "Có. Hợp đồng lao động giao kết qua phương tiện điện tử dưới hình thức thông điệp dữ liệu có giá trị như hợp đồng lao động bằng văn bản [E1].",
                    "findings": [
                        {
                            "issue_id": "issue_1",
                            "issue": "Giá trị pháp lý hợp đồng điện tử",
                            "conclusion": "Có giá trị như hợp đồng lao động bằng văn bản [E1].",
                            "evidence_ids": ["E1"],
                        }
                    ],
                    "needs_clarification": False,
                    "clarification_question": None,
                    "out_of_scope": False,
                },
                ensure_ascii=False,
            )
        )

    d14 = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d14-k1")] if c is not None]
    fake_llm = SimpleNamespace(invoke=_capture_invoke)
    fake_retriever = SimpleNamespace(
        bm25_retriever=SimpleNamespace(corpus_path=cb.corpus_path, retrieve=lambda *_a, **_kw: d14),
        retrieve=lambda *_a, **_kw: d14,
        dense_ready=True,
        graph_available=False,
    )
    fake_mgr = SimpleNamespace(get_llm=lambda: fake_llm, get_aux_llm=lambda **_kw: fake_llm, model_name="fake")
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, fake_retriever), llm_manager=cast(Any, fake_mgr))

    q = "Hợp đồng lao động điện tử có giá trị như hợp đồng bằng văn bản không?"
    att = "ĐIỀU 1 HỢP ĐỒNG MẪU ĐÍNH KÈM: Các bên ký kết thông qua chữ ký số hợp lệ."
    res = chain.run(q, update_memory=False, attachment_context=att)

    assert att not in res.resolved_query
    assert captured_prompts and "[TÀI LIỆU NGƯỜI DÙNG ĐÍNH KÈM]" in captured_prompts[0]
    assert att in captured_prompts[0]
    assert "Có." in SYSTEM_PROMPT

    # Direct build_user_prompt check with >4000 char truncation
    long_att = "X" * 5000
    built = build_user_prompt(query=q, context_str="[E1] Nội dung", attachment_context=long_att)
    assert "[TÀI LIỆU NGƯỜI DÙNG ĐÍNH KÈM]" in built
    assert "X" * 4000 in built
    assert "X" * 4001 not in built


@pytest.mark.local_data
def test_chain_entailment_fallback_replaces_persistent_ungrounded_numbers():
    from rag.chain import VietLaborRAGChain

    cb = ContextBuilder()
    d91 = [c for c in [cb._get_chunk_by_id("VBHN_18_2026#d91-k1")] if c is not None]
    # Simulate an LLM that stubbornly hallucinates '3.870.000 đồng' even on retry
    stubborn_bad_json = json.dumps(
        {
            "answer": "Mức lương tối thiểu hiện hành là 3.870.000 đồng/tháng [E1].",
            "findings": [
                {
                    "issue_id": "issue_1",
                    "issue": "Mức lương tối thiểu",
                    "conclusion": "Mức lương tối thiểu là 3.870.000 đồng/tháng [E1].",
                    "evidence_ids": ["E1"],
                }
            ],
            "needs_clarification": False,
            "clarification_question": None,
            "out_of_scope": False,
        },
        ensure_ascii=False,
    )
    fake_llm = SimpleNamespace(invoke=lambda _msgs: SimpleNamespace(content=stubborn_bad_json))
    fake_retriever = SimpleNamespace(
        bm25_retriever=SimpleNamespace(corpus_path=cb.corpus_path, retrieve=lambda *_a, **_kw: d91),
        retrieve=lambda *_a, **_kw: d91,
        dense_ready=True,
        graph_available=False,
    )
    fake_mgr = SimpleNamespace(get_llm=lambda: fake_llm, get_aux_llm=lambda **_kw: fake_llm, model_name="fake")
    chain = VietLaborRAGChain(hybrid_retriever=cast(Any, fake_retriever), llm_manager=cast(Any, fake_mgr))

    q = "Thế nào là mức lương tối thiểu theo Điều 91 Bộ luật Lao động?"
    issues = chain.decomposer.decompose(q)
    gen = chain._generate_and_validate(
        q,
        q,
        chain.router.route(q),
        chain.premise_gate.evaluate(chain.issue_parser.parse(q)),
        d91,
        [c["chunk_id"] for c in d91],
        {},
        issues,
        chain.case_analyzer.analyze(q, issues),
        {},
    )
    final_ans = gen["validated_resp"].final_answer
    assert "3.870.000" not in final_ans
    assert gen["validated_resp"].is_fully_grounded is True


def test_local_llm_manager_configures_request_timeout(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.delenv("OLLAMA_REQUEST_TIMEOUT", raising=False)
    mgr_default = LocalLLMManager(model_name="qwen2.5:7b-instruct")
    assert mgr_default.request_timeout == DEFAULT_REQUEST_TIMEOUT == 150.0

    monkeypatch.setenv("OLLAMA_REQUEST_TIMEOUT", "45")
    mgr_env = LocalLLMManager(model_name="qwen2.5:7b-instruct")
    assert mgr_env.request_timeout == 45.0

    captured_kwargs: List[Dict[str, Any]] = []

    class _DummyChatOllama:
        def __init__(self, **kwargs: Any):
            captured_kwargs.append(kwargs)

    with (
        patch("models.local_llm.ChatOllama", _DummyChatOllama),
        patch(
            "models.local_llm.check_ollama_health",
            lambda *_a, **_kw: {"online": True, "models": ["qwen2.5:7b-instruct"]},
        ),
    ):
        mgr_env.get_llm()
        mgr_env.get_aux_llm()

    assert len(captured_kwargs) == 2
    assert captured_kwargs[0]["client_kwargs"] == {"timeout": 45.0}
    assert captured_kwargs[1]["client_kwargs"] == {"timeout": 45.0}


def test_check_entailment_and_numbers_unit():
    contra, nums = check_entailment_and_numbers(
        "Mức lương tối thiểu vùng III là 3.870.000 đồng.",
        ["Mức lương tối thiểu tháng: Vùng I là 5.310.000 đồng; Vùng III là 4.140.000 đồng."],
        [],
    )
    assert contra is None
    assert nums == [3_870_000]


@pytest.mark.local_data
def test_evidence_selector_max_locked_blocks_and_constraint_contradiction_audit():
    cb = ContextBuilder()
    selector = EvidenceSelector()
    parser = LegalIssueParser()

    # Multi-clause enumeration query locks multiple sibling clauses up to max_locked_blocks
    q_enum = "Pháp luật quy định có mấy hình thức xử lý kỷ luật lao động theo Điều 124 Bộ luật Lao động?"
    d124_chunks = [
        c
        for c in (
            cb._get_chunk_by_id("VBHN_18_2026#d124-k1"),
            cb._get_chunk_by_id("VBHN_18_2026#d124-k2"),
            cb._get_chunk_by_id("VBHN_18_2026#d124-k3"),
            cb._get_chunk_by_id("VBHN_18_2026#d124-k4"),
        )
        if c is not None
    ]
    sel = selector.select_evidence(parser.parse(q_enum, issue_id="enum_124"), d124_chunks, max_locked_blocks=4)
    assert len(sel.locked_evidence_blocks) >= 2

    # StatutoryConstraintEngine contradiction_pattern audit on all 5 new polarity checks
    engine = StatutoryConstraintEngine()
    polarity_cases = [
        (
            "Tôi làm kế toán ở công ty A, nhận làm thêm cho công ty khác có được ký nhiều hợp đồng không?",
            "Người lao động không được giao kết nhiều hợp đồng lao động cùng lúc (Điều 19).",
            "MULTIPLE_CONTRACTS_ALLOWED",
        ),
        (
            "Người lao động cao tuổi 62 tuổi được ký hợp đồng xác định thời hạn mấy lần?",
            "Người lao động cao tuổi chỉ được ký thêm một lần hợp đồng theo Điều 149.",
            "ELDERLY_MULTIPLE_FIXED_TERM",
        ),
        (
            "Người nước ngoài chấm dứt hợp đồng lao động thì giấy phép lao động có hết hiệu lực không?",
            "Theo Điều 156, giấy phép lao động vẫn còn hiệu lực đến hết hạn ghi trên giấy phép.",
            "WORK_PERMIT_EXPIRES_ON_CONTRACT_END",
        ),
        (
            "Em 14 tuổi đi làm có được tăng ca làm thêm giờ không?",
            "Người lao động 14 tuổi được phép làm thêm giờ nếu tự nguyện theo Điều 146.",
            "MINOR_UNDER_15_NO_OVERTIME",
        ),
        (
            "Hợp đồng lao động điện tử qua thông điệp dữ liệu có giá trị pháp lý không?",
            "Hợp đồng điện tử không có giá trị như hợp đồng lao động bằng văn bản theo Điều 14.",
            "ELECTRONIC_CONTRACT_VALIDITY",
        ),
    ]
    for q_text, bad_ans, expected_cid in polarity_cases:
        plan = engine.plan(q_text, issues=[], selected_chunks=[])
        violated = engine.audit(plan, bad_ans)
        contradicted = engine.contradicted(violated, bad_ans)
        assert expected_cid in {f.check.check_id for f in contradicted}


@pytest.mark.local_data
def test_context_builder_sibling_expansion_preserves_primaries_and_default_compat():
    cb = ContextBuilder(max_chunks=4)
    k1 = cb._get_chunk_by_id("VBHN_18_2026#d124-k1")
    d35 = cb._get_chunk_by_id("VBHN_18_2026#d35-k1")
    assert k1 is not None and d35 is not None

    # Default expand_siblings=False keeps exact deduplicated input chunks
    ctx_default = cb.build_context([k1], enforce_statutory_bridge=False)
    assert ctx_default.available_chunk_ids == {"VBHN_18_2026#d124-k1"}

    # Smart expand_siblings=True (used by VietLaborRAGChain) expands sibling clauses without evicting primary d35
    ctx_expanded = cb.build_context([k1, d35], enforce_statutory_bridge=False, expand_siblings=True)
    assert "VBHN_18_2026#d124-k1" in ctx_expanded.available_chunk_ids
    assert "VBHN_18_2026#d35-k1" in ctx_expanded.available_chunk_ids
    assert len(ctx_expanded.available_chunk_ids) == 4


