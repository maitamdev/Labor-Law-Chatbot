"""Adversarial contract/stoppage cases discovered outside the training labels."""
from types import SimpleNamespace

import pytest

from rag.context_builder import ContextBuilder
from rag.evidence_selector import EvidenceSelector
from rag.issue_decomposer import IssueDecomposer
from rag.legal_issue_parser import LegalIssueParser, detect_legal_events
from rag.output_validator import LegalFinding, OutputValidator


@pytest.mark.parametrize("query", [
    "Tạm chuyển làm công việc khác quá 60 ngày tôi không đồng ý nên phải ngừng việc, có được trả lương không?",
    "Tôi không đồng ý tạm chuyển quá 60 ngày cộng dồn nên phải ngừng việc thì xử lý lương thế nào?",
    "Công ty cho tôi làm công việc khác 50 ngày rồi thêm15 ngày, tôi không đồng ý và bị ngừng việc. Tôi có tự động có lỗi không?",
])
def test_stoppage_is_not_employee_resignation(query):
    issue = LegalIssueParser().parse(query)
    assert "WORK_REASSIGNMENT_STOPPAGE" in issue.legal_events
    assert "MISASSIGNED_WORK_TERMINATION" not in issue.legal_events
    assert "EMPLOYEE_NO_NOTICE_FOR_MISASSIGNED_WORK" not in issue.required_evidence_roles
    assert all("MISASSIGNED_WORK_TERMINATION" not in i.legal_events for i in IssueDecomposer().decompose(query))


def test_actual_resignation_after_reassignment_still_gets_its_own_rule():
    events = detect_legal_events("Tôi phải làm công việc khác nên nghỉ việc không báo trước, có trái luật không?")
    assert "MISASSIGNED_WORK_TERMINATION" in events


@pytest.mark.local_data
@pytest.mark.parametrize("query,expected,unrelated", [
    ("Hai bên ký phụ lục tăng lương và kéo dài thời hạn hợp đồng thêm6 tháng được không?",
     {"VBHN_18_2026#d22-k2", "VBHN_18_2026#d33-k2"}, "VBHN_18_2026#d124-k2"),
    ("Không đồng ý làm công việc khác quá60 ngày mà phải ngừng việc thì được trả lương không?",
     {"VBHN_18_2026#d29-k1", "VBHN_18_2026#d29-k4"}, "VBHN_18_2026#d35-k2-a"),
])
def test_selection_recovers_exact_sources_despite_irrelevant_lexical_candidate(query, expected, unrelated):
    builder = ContextBuilder()
    issue = LegalIssueParser().parse(query, issue_id="one")
    candidate = builder._get_chunk_by_id(unrelated)
    assert candidate is not None
    selection = EvidenceSelector().select_evidence(issue, [candidate])
    assert expected <= set(selection.selected_chunk_ids)


def guard(event, owned, text="Question", initial="MODEL_WRONG_SENTINEL"):
    finding = LegalFinding(issue_id="one", issue=text, finding=initial)
    case = SimpleNamespace(facts=[], issue_profiles=[SimpleNamespace(
        issue_id="one", issue_text=text, legal_events=[event], missing_material_facts=[])])
    OutputValidator._apply_deterministic_case_guards([finding], case, {"one": owned})
    return finding


def test_signing_guard_does_not_erase_prior_valid_oral_agreement():
    f = guard("CONTRACT_SIGNING_TIMING", ["VBHN_18_2026#d13-k2", "VBHN_18_2026#d14-k2"])
    assert "không đủ để kết luận" in f.finding
    assert "Nếu đã giao kết bằng lời nói hợp lệ trước" in f.finding
    assert "nếu trước đó chưa giao kết bằng bất kỳ hình thức nào" in f.finding


@pytest.mark.parametrize("event,required,expected", [
    ("CONTRACT_APPENDIX", ["VBHN_18_2026#d22-k2", "VBHN_18_2026#d33-k2"], "không được sửa đổi thời hạn"),
    ("WORK_REASSIGNMENT_STOPPAGE", ["VBHN_18_2026#d29-k1", "VBHN_18_2026#d29-k4"], "phải trả lương ngừng việc"),
])
def test_guards_need_all_exact_owned_sources(event, required, expected):
    f = guard(event, required)
    assert expected in f.finding
    assert set(f.supporting_chunk_ids) == set(required)
    assert guard(event, required[:1]).finding == "MODEL_WRONG_SENTINEL"
    assert guard("UNRELATED", required).finding == "MODEL_WRONG_SENTINEL"


def test_electronic_appendix_id_is_not_a_duration_amendment_question():
    assert "CONTRACT_APPENDIX" not in detect_legal_events("Phụ lục HĐLĐ điện tử phải có cùng ID với hợp đồng gốc không?")


@pytest.mark.parametrize("query", [
    "Tạm chuyển làm công việc khác phải báo trước mấy ngày?",
    "Sửa đổi bổ sung hợp đồng phải báo trước bao lâu?",
])
def test_notice_of_change_is_not_notice_of_resignation(query):
    events = detect_legal_events(query)
    assert "TERMINATION" not in events
    assert "MISASSIGNED_WORK_TERMINATION" not in events
