"""Regression of a real answer claiming immediate effect from dossier-only evidence."""
from types import SimpleNamespace

import pytest

from rag.context_builder import ContextBuilder
from rag.evidence_selector import EvidenceSelector
from rag.internal_rules import evidence_ids, grounded_answer, registration_request, source_gap
from rag.legal_issue_parser import LegalIssueParser
from rag.legal_time import assess_source, query_event_time
from rag.output_validator import LegalFinding, OutputValidator

CURRENT = "Ngày 15/11/2026, doanh nghiệp có 18 lao động đăng ký nội quy lao động ở cấp tỉnh hay cấp xã? Nội quy có hiệu lực ngay khi nộp hồ sơ không?"
OLD = "Ngày 15/05/2025, nội quy lao động đăng ký ở cấp huyện hay cấp xã và có hiệu lực khi nào?"


@pytest.mark.local_data
@pytest.mark.parametrize("q", [CURRENT, OLD])
def test_retrieval_cannot_answer_authority_with_dossier_only(q):
    issue = LegalIssueParser().parse(q)
    builder = ContextBuilder()
    candidate = builder._get_chunk_by_id("VBHN_18_2026#d120-k1")
    result = EvidenceSelector().select_evidence(issue, [candidate])
    assert set(evidence_ids(q)) <= set(result.selected_chunk_ids)
    for cid in result.selected_chunk_ids:
        assert assess_source(builder._get_chunk_by_id(cid), query_event_time(q))[0]
    if q == OLD:
        assert "ND_129_2025#d67" not in result.selected_chunk_ids


def test_registered_authority_is_conditional_and_complete_dossier_starts_wait():
    answer = grounded_answer(CURRENT, evidence_ids(CURRENT))
    assert answer and "trường hợp được" in answer and "ủy quyền" in answer
    assert "15 ngày" in answer and "đầy đủ hồ sơ" in answer
    assert "không có hiệu lực ngay" in answer
    assert "dưới 10 lao động" in answer
    assert grounded_answer(CURRENT, ["VBHN_18_2026#d120-k1"]) is None
    assert grounded_answer(CURRENT, evidence_ids(CURRENT)[:2]) is None


def test_historical_rule_is_not_overwritten_by_new_commune_authority():
    answer = grounded_answer(OLD, evidence_ids(OLD))
    assert answer and "cấp huyện" in answer and "Nghị định 129" not in answer


def test_under_ten_written_rules_need_commencement_source_only():
    q = "Công ty có 8 lao động ban hành nội quy bằng văn bản, nội quy có hiệu lực khi nào?"
    assert evidence_ids(q) == ("VBHN_18_2026#d121",)
    answer = grounded_answer(q, evidence_ids(q))
    assert answer and "do người sử dụng lao động quyết định" in answer
    assert "Đối với nội quy thuộc diện phải đăng ký" in answer
    assert "cấp xã" not in answer


@pytest.mark.local_data
def test_unverified_future_authority_and_missing_evidence_fail_before_generation():
    builder = ContextBuilder()
    assert source_gap(CURRENT, builder._get_chunk_by_id) is None
    assert source_gap(CURRENT, lambda _: None)
    assert source_gap("Ngày 01/03/2027 cơ quan cấp xã đăng ký nội quy lao động được không?", builder._get_chunk_by_id)
    assert source_gap("Năm 2025 đăng ký nội quy lao động tại cơ quan nào?", builder._get_chunk_by_id)
    assert source_gap("Công ty trả lương vào lúc nào?", lambda _: None) is None


@pytest.mark.parametrize("q", [
    "Năm 2025 đăng ký nội quy lao động ở cấp xã hay cấp huyện?",
    "Ngày 01/03/2027 đăng ký nội quy lao động tại cơ quan nào?",
    "Ngày 31/02/2026 nội quy có hiệu lực không?",
])
def test_unverified_interval_cannot_trigger_current_rule_even_with_ids(q):
    assert grounded_answer(q, evidence_ids(q)) is None


def test_missing_model_findings_still_get_source_bound_correction():
    issue = LegalIssueParser().parse(CURRENT, issue_id="one")
    case = SimpleNamespace(facts=[], issue_profiles=[SimpleNamespace(
        issue_id="one", issue_text=CURRENT, legal_events=issue.legal_events, missing_material_facts=[])])
    findings = []
    assert OutputValidator._apply_deterministic_case_guards(findings, case, {"one": list(evidence_ids(CURRENT))})
    assert len(findings) == 1 and "không có hiệu lực ngay" in findings[0].finding
    bad = [LegalFinding(issue_id="one", issue=CURRENT, finding="Có hiệu lực ngay")]
    assert not OutputValidator._apply_deterministic_case_guards(bad, case, {"one": ["VBHN_18_2026#d120-k1"]})


@pytest.mark.parametrize("q", ["Hồ sơ đăng ký nội quy lao động gồm giấy tờ gì?", "Cơ quan nào đăng ký kinh doanh?", "Nội quy có được phạt tiền người lao động không?"])
def test_other_registration_or_discipline_questions_keep_own_rules(q):
    assert not registration_request(q)


@pytest.mark.local_data
@pytest.mark.parametrize("q", [
    "Người sử dụng lao động sử dụng từ 10 người lao động trở lên phải đăng ký nội quy lao động tại cơ quan nhà nước nào để có hiệu lực?",
    "Cong ty dang ky noi quy lao dong o dau?",
])
def test_registration_reaches_the_existing_date_checked_rule_in_chat(q):
    from scripts.audit_question_bank import create_service

    result = create_service().ask(q, bypass_cache=True)
    assert result['is_fully_grounded'] and not result['needs_clarification']
    assert 'cấp tỉnh nơi' in result['answer'] and 'ủy quyền' in result['answer'] and '15 ngày' in result['answer']
    assert {c['chunk_id'] for c in result['citations']} == set(evidence_ids(q))
