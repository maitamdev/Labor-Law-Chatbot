"""Employee resignation must not become employer liability or unconditional relief."""
from types import SimpleNamespace

import pytest

from rag.issue_decomposer import IssueDecomposer
from rag.legal_issue_parser import determine_required_evidence_roles
from rag.output_validator import LegalFinding, OutputValidator


@pytest.mark.parametrize("question", [
    "Chị Trang đã nghỉ việc mà không báo trước, có phải bồi thường không?",
    "Anh Nam tự ý chấm dứt hợp đồng lao động có phải bồi thường không?",
    "Người lao động đơn phương chấm dứt trái luật phải bồi thường gì?",
    "Trong trường hợp tự ý chấm dứt hợp đồng lao động chị Trang có phải bồi thường không?",
    "Tôi nghỉ việc không báo trước, phải bồi thường gì?",
])
def test_employee_exit_does_not_require_employer_compensation(question):
    roles = determine_required_evidence_roles(["TERMINATION"], question.lower())
    assert "UNLAWFUL_TERMINATION_COMPENSATION" not in roles
    assert "EMPLOYEE_UNLAWFUL_TERMINATION_LIABILITY" in roles


@pytest.mark.parametrize("question", [
    "Công ty đơn phương chấm dứt trái luật phải bồi thường gì?",
    "Người sử dụng lao động đơn phương chấm dứt, tôi được bồi thường gì?",
])
def test_employer_exit_retains_employer_compensation(question):
    roles = determine_required_evidence_roles(["TERMINATION"], question.lower())
    assert "UNLAWFUL_TERMINATION_COMPENSATION" in roles


def test_resignation_context_survives_issue_decomposition():
    query = (
        "Chị Trang phải làm công nhân bốc vác thay vì kiểm tra chất lượng. "
        "Chị đã nghỉ việc mà không báo trước. "
        "Hỏi: Việc tự ý nghỉ việc của chị Trang có trái pháp luật không? "
        "Trong trường hợp tự ý chấm dứt hợp đồng lao động chị Trang có phải bồi thường không?"
    )
    issues = IssueDecomposer().decompose(query)
    assert len(issues) == 2
    assert all("UNLAWFUL_TERMINATION_COMPENSATION" not in i.required_evidence_roles for i in issues)


def _guard(owned, *, compensation=False, other_owned=(), event=True):
    title = "Có phải bồi thường không?" if compensation else "Việc nghỉ có trái pháp luật không?"
    finding = LegalFinding(issue_id="issue_1", issue=title, finding="MODEL_SENTINEL")
    case = SimpleNamespace(facts=[], issue_profiles=[SimpleNamespace(
        issue_id="issue_1", issue_text=title,
        legal_events=["MISASSIGNED_WORK_TERMINATION"] if event else ["WAGE_AND_SALARY"],
        missing_material_facts=[],
    ), SimpleNamespace(issue_id="issue_2", legal_events=["MISASSIGNED_WORK_TERMINATION"])])
    OutputValidator._apply_deterministic_case_guards(
        [finding], case, {"issue_1": list(owned), "issue_2": list(other_owned)}
    )
    return finding


def test_misassignment_guard_keeps_article29_exception_conditional():
    f = _guard(["VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1"])
    assert "Nếu" in f.finding and "Điều 29" in f.finding
    assert "chưa thể" in f.finding.lower() or "cần đối chiếu" in f.finding.lower()
    assert not f.finding.startswith("**Việc tự ý nghỉ việc")


def test_compensation_guard_cannot_use_article40_clause1_for_clause2_amounts():
    f = _guard(["VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1", "VBHN_18_2026#d40-k1"], compensation=True)
    assert "nửa tháng" not in f.finding and "bất kỳ khoản tiền" not in f.finding
    assert "Điều 40" not in f.finding


def test_compensation_guard_requires_own_exact_compensation_clause():
    owned = ["VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1", "VBHN_18_2026#d40-k2"]
    f = _guard(owned, compensation=True)
    assert "Nếu" in f.finding and "Khoản 2 Điều 40" in f.finding
    assert "không phải bồi thường" in f.finding.lower()
    assert "bất kỳ khoản tiền" not in f.finding
    assert set(f.supporting_chunk_ids) <= set(owned)


@pytest.mark.parametrize("own,other,event", [
    (["VBHN_18_2026#d35-k2-a"], ["VBHN_18_2026#d29-k1"], True),
    (["VBHN_18_2026#d29-k1"], ["VBHN_18_2026#d35-k2-a"], True),
    (["VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1"], [], False),
])
def test_guard_does_not_borrow_other_issue_sources_or_events(own, other, event):
    assert _guard(own, other_owned=other, event=event).finding == "MODEL_SENTINEL"


def test_unrelated_issue_does_not_inherit_misassignment_event():
    events, roles = ["WAGE_AND_SALARY"], ["WAGE_PAYMENT_RULE"]
    IssueDecomposer._add_contextual_roles(events, roles, "Tôi làm công việc khác và muốn nghỉ việc, có phải bồi thường không?")
    assert "MISASSIGNED_WORK_TERMINATION" not in events


@pytest.mark.local_data
def test_selection_locks_exact_exception_and_liability_clause_for_own_issue():
    from rag.context_builder import ContextBuilder
    from rag.evidence_selector import EvidenceSelector
    from rag.legal_issue_parser import LegalIssueParser

    builder = ContextBuilder()
    issue = LegalIssueParser().parse("Tôi không được bố trí đúng công việc nên nghỉ không báo trước, phải bồi thường gì?", issue_id="comp")
    candidate = builder._get_chunk_by_id("VBHN_18_2026#d40-k1")
    assert candidate is not None
    selection = EvidenceSelector().select_evidence(issue, [candidate])
    assert {"VBHN_18_2026#d35-k2-a", "VBHN_18_2026#d29-k1", "VBHN_18_2026#d40-k2"} <= set(selection.selected_chunk_ids)
