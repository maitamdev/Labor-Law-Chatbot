"""Article25 depends on the job, not a diploma or the employer's title."""
import pytest

from rag.chain import ConversationMemory
from rag.legal_issue_parser import LegalIssueParser
from rag.probation_facts import is_contract_under_one_month
from rag.query_router import QueryRouter
from rag.statutory_constraints import StatutoryConstraintEngine


@pytest.mark.parametrize("question,short", [
    ("HĐLĐ có thời hạn 25 ngày có được thử việc không?", True),
    ("Ký hợp đồng 3 tuần có được thỏa thuận thử việc không?", True),
    ("Hợp đồng có thời hạn 28 ngày, công ty có được thử việc không?", False),
    ("Hợp đồng 25 ngày làm việc thì có được áp dụng thử việc không?", False),
    ("Tôi ký hợp đồng 12 tháng, thời gian thử việc dưới 1 tháng thì sao?", False),
])
def test_contract_duration_is_measured_in_calendar_time_and_belongs_to_contract(question, short):
    assert is_contract_under_one_month(question) == short
    fired = StatutoryConstraintEngine().plan(question).fired
    assert any(f.check.check_id == "SHORT_CONTRACT_NO_PROBATION" for f in fired) == short


@pytest.mark.parametrize("question", [
    "Tôi có bằng đại học, làm nhân viên văn phòng, công ty thử việc 90 ngày đúng không?",
    "Tôi tốt nghiệp cao đẳng, công ty thử việc 2 tháng đúng không?",
    "Em là kỹ sư nhưng chưa rõ yêu cầu của công việc, thử việc 90 ngày được không?",
])
def test_personal_diploma_is_not_a_job_requirement(question):
    issue = LegalIssueParser().parse(question)
    assert not any(q in issue.qualifiers for q in ("probation_college_degree", "probation_enterprise_manager"))
    assert QueryRouter().route(question).needs_clarification
    memory = ConversationMemory()
    memory.add_turn(question, "Cần biết yêu cầu công việc.")
    assert "qualification" not in memory.accumulated_facts


@pytest.mark.parametrize("question,expected", [
    ("Công việc yêu cầu đại học, không phải người quản lý doanh nghiệp. Thử việc 90 ngày đúng không?", "probation_college_degree"),
    ("Giám đốc yêu cầu tôi thử việc 180 ngày, công việc chỉ cần trung cấp, có đúng không?", "probation_intermediate"),
    ("Tôi thử việc vị trí người quản lý doanh nghiệp theo Luật Doanh nghiệp, 180 ngày được không?", "probation_enterprise_manager"),
    ("Tôi không làm vị trí giám đốc, công việc chỉ cần trung cấp. Thử việc 60 ngày được không?", "probation_intermediate"),
])
def test_job_requirement_and_actual_subject_choose_the_tier(question, expected):
    issue = LegalIssueParser().parse(question)
    tiers = {q for q in issue.qualifiers if q in {"probation_college_degree", "probation_enterprise_manager", "probation_intermediate", "probation_other_work"}}
    assert tiers == {expected}
    assert not QueryRouter().route(question).needs_clarification


def test_followup_requires_job_requirement_before_memory_anchors_it():
    memory = ConversationMemory()
    memory.add_turn("Tôi có bằng đại học, thử việc 90 ngày đúng không?", "Công việc yêu cầu trình độ gì?")
    assert "qualification" not in memory.accumulated_facts
    memory.add_turn("Công việc chỉ yêu cầu trung cấp, không phải quản lý doanh nghiệp.", "Đã rõ.")
    assert memory.accumulated_facts["qualification"] == "trung cấp"


def test_short_answer_to_job_tier_question_still_works():
    memory = ConversationMemory()
    memory.add_turn("Thử việc tối đa bao lâu?", "Công việc yêu cầu trình độ nào?")
    memory.add_turn("Cao đẳng trở lên", "Đã rõ.")
    assert memory.accumulated_facts["qualification"] == "cao đẳng trở lên"
