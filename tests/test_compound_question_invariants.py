"""An independent question must keep its conclusion and provenance when another is added."""
from itertools import permutations

import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever
from rag.issue_decomposer import IssueDecomposer
from rag.legal_issue_parser import _detect_minor_worker_flags

QUESTIONS = (
    ("Khi chuyển sang ca làm việc khác, người lao động được nghỉ tối thiểu bao nhiêu giờ?", "12 giờ"),
    ("Người lao động kết hôn được nghỉ hưởng nguyên lương mấy ngày?", "03 ngày"),
    ("Hợp đồng lao động có những loại nào?", "36 tháng"),
    ("Công việc có mức lương 9.000.000 đồng/tháng. Nếu hai bên thỏa thuận thử việc thì tiền lương thấp nhất "
     "mỗi tháng em phải được trả là bao nhiêu?", "7.650.000"),
)


@pytest.fixture(scope="module")
def service():
    def unexpected_retrieval():
        pytest.fail("These individual questions already have verified statutory answers")
    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(unexpected_retrieval)))


@pytest.fixture(scope="module")
def standalone_sources(service):
    result = []
    for question, conclusion in QUESTIONS:
        reply = service.ask(question, bypass_cache=True, update_memory=False)
        assert reply["is_fully_grounded"] and conclusion in reply["answer"]
        result.append({c["chunk_id"] for c in reply["citations"]})
    return result


@pytest.mark.local_data
@pytest.mark.parametrize("order", list(permutations(range(len(QUESTIONS)), 2)))
def test_reordering_independent_questions_preserves_each_conclusion_and_source(service, standalone_sources, order):
    question = " ".join(QUESTIONS[i][0] for i in order)
    reply = service.ask(question, bypass_cache=True, update_memory=False)
    assert reply["is_fully_grounded"] and len(reply["findings"]) == len(order)
    for i, finding in zip(order, reply["findings"], strict=True):
        assert QUESTIONS[i][1] in finding["text"]
        assert {c["chunk_id"] for c in finding["citations"]} == standalone_sources[i]


@pytest.mark.local_data
def test_a_false_citation_in_one_question_cannot_replace_the_other_answer(service):
    reply = service.ask("Nghe nói Điều 950 Bộ luật Lao động cho mọi nhân viên 27 ngày phép năm. Có đúng không? "
                        + QUESTIONS[0][0], bypass_cache=True, update_memory=False)
    assert len(reply["findings"]) == 2 and "không khớp" in reply["findings"][0]["text"]
    assert QUESTIONS[0][1] in reply["findings"][1]["text"]
    assert all("950" not in c["chunk_id"] for c in reply["citations"])


@pytest.mark.local_data
@pytest.mark.parametrize("joiner", ["; ", " và ", " & ", "? 2. "])
def test_independent_questions_allow_chat_punctuation(service, joiner):
    left, right = (QUESTIONS[i][0].rstrip("?") for i in (0, 2))
    question = ("1. " if "2." in joiner else "") + left + joiner + right + "?"
    reply = service.ask(question, bypass_cache=True, update_memory=False)
    assert [f["citations"][0]["article"] for f in reply["findings"]] == ["110", "20"]


@pytest.mark.parametrize("query", [
    "Tôi 16 tuổi có được ký hợp đồng không? Tôi được làm thêm giờ như người lớn không?",
    "Công ty chậm trả lương 20 ngày có đúng luật không? Tôi muốn nghỉ việc thì có phải báo trước không?",
    "Nhân viên có hợp đồng 12 tháng và đã làm 5 tháng thì được nghỉ mấy ngày phép?",
    "Người lao động được hưởng trợ cấp này khi nào? Nếu không thực hiện việc đó thì bị phạt thế nào?",
])
def test_shared_premises_are_not_sent_to_isolated_branches(query):
    assert not IssueDecomposer.standalone_questions(query)


@pytest.mark.local_data
@pytest.mark.parametrize("question,articles", [
    ("Chủ hộ kinh doanh có đăng ký kinh doanh và nộp thuế theo phương pháp kê khai có thuộc đối tượng "
     "tham gia BHXH bắt buộc không? Nếu có thì áp dụng từ thời điểm nào?", {"2", "3", "44"}),
    ("Một người đồng thời ký hợp đồng lao động với hai doanh nghiệp thì tham gia BHXH bắt buộc theo hợp đồng nào? "
     "Nếu hợp đồng đang dùng làm căn cứ đóng bị tạm hoãn thì xử lý ra sao?", {"2"}),
    ("Người lao động có được bảo đảm nhận lại công việc cũ sau khi hết thời gian nghỉ thai sản không "
     "và mức lương được giải quyết như thế nào?", {"140"}),
])
def test_followup_predicate_preserves_the_subject_and_its_sources(service, question, articles):
    service.reset_conversation()
    assert not IssueDecomposer.standalone_questions(question)
    result = service.ask(question, bypass_cache=True)
    assert not result["needs_clarification"] and {c["article"] for c in result["citations"]} == articles


@pytest.mark.parametrize(("query", "minor"), [
    ("tôi 16 tuổi có được ký hợp đồng không?", True),
    ("mình vừa tròn 14 tuổi có được đi làm không?", True),
    ("con tôi 16 tuổi bị ốm, tôi có được nghỉ không?", False),
    ("tôi có con 14 tuổi và muốn nghỉ phép", False),
])
def test_age_belongs_to_the_speaker(query, minor):
    assert _detect_minor_worker_flags(query)[2] is minor


@pytest.mark.local_data
@pytest.mark.parametrize("restore", [False, True])
def test_one_missing_input_leaves_the_other_answer_available(service, restore):
    service.reset_conversation()
    leave = "Cùng một kỳ phép, em đã dùng 3 ngày nhưng chưa biết tổng số ngày công ty ghi nhận. Em còn chính xác mấy ngày phép"
    query = leave + "? " + QUESTIONS[0][0]
    try:
        emitted = []
        reply = service.ask(query, bypass_cache=True, on_token=emitted.append)
        assert reply["needs_clarification"] and not reply["is_fully_grounded"]
        assert reply["unresolved_issue_ids"] == ["issue_1"]
        assert not reply["findings"][0]["citations"] and "tổng số ngày" in reply["clarification_question"]
        assert "12 giờ" in reply["findings"][1]["text"] and len(emitted) == 1
        assert len(service.chain.memory.history) == 1
        if restore:
            service.restore_conversation([
                {"role": "user", "content": query},
                {"role": "assistant", "content": reply["answer"], "structured_data": reply},
            ])
        assert service.chain.memory.pending_question == leave
        follow = service.ask("Công ty đã xác nhận tổng cộng là 17 ngày phép cho kỳ này.", bypass_cache=True)
        assert "14 ngày phép" in follow["answer"] and not follow["needs_clarification"]
    finally:
        service.reset_conversation()
