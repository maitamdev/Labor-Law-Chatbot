import pytest

from app.chat_service import ChatService
from rag.absence_discipline import absence_discipline_topics
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever
from ui.components.approved_layout import render_messages

CASE = """Anh Minh là thợ vận hành máy, làm theo hợp đồng không xác định thời hạn và là đoàn viên công đoàn cơ sở. Trong tháng 10/2026, anh vắng mặt 5 ngày đều có lịch làm việc: ngày 5, 6, 12, 19 và 26. Hai ngày đầu anh phải nhập viện cấp cứu. Vợ anh đã nhắn cho quản đốc ngay sáng ngày 5; khi trở lại anh nộp giấy của bệnh viện xác nhận anh điều trị nội trú đúng hai ngày đó. Ba ngày còn lại anh tự nghỉ đi giải quyết việc cá nhân, không xin phép và thừa nhận không có lý do chính đáng. Ngoài 5 ngày kể trên, anh không vắng ngày nào trong 12 tháng trước đó. Nội quy công ty ghi rằng mọi ngày nghỉ chưa được duyệt trên ứng dụng đều tính là bỏ việc.

Ngày 28/10, giám đốc ký quyết định sa thải vì “bỏ việc 5 ngày trong 30 ngày”. Công ty không thông báo họp, không tổ chức họp và không mời anh hoặc công đoàn tham gia. Bảng lương tháng 10 còn ghi khoản trừ thêm 2 triệu đồng từ tiền lương của những ngày anh đã làm, với nội dung “phạt tự ý nghỉ”; công ty không cho rằng anh gây thiệt hại tài sản.

Công ty được tính mấy ngày để xét sa thải trong trường hợp này? Quyết định sa thải và khoản trừ 2 triệu có đúng luật không? Nếu muốn yêu cầu hủy quyết định và nhận lại tiền, anh Minh có bắt buộc phải qua hòa giải viên lao động trước khi khởi kiện tranh chấp sa thải không?"""


@pytest.fixture
def service():
    def unexpected():
        pytest.fail("A documented case must be answerable from the statute corpus")
    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(unexpected)))


@pytest.mark.local_data
def test_documented_days_hearing_fine_and_mediation(service):
    result = service.ask(CASE, bypass_cache=True)
    assert result["is_fully_grounded"] and not result["abstain"]
    answer = result["answer"]
    for term in ("Chỉ 3 ngày", "không đủ căn cứ sa thải", "sai thủ tục", "5 ngày làm việc",
                 "hoàn trả 2 triệu đồng", "khởi kiện trực tiếp"):
        assert term in answer
    html = render_messages([{"role":"assistant","content":answer,"structured_data":result}], False)
    assert "2/2" not in html
    assert html.count("<h3>") == 4
    for index, finding in enumerate(result["findings"], 1):
        assert f"<h3>{index}. {finding['issue']}</h3>" in html
    assert result["evidence_coverage"]["complete_issue_count"] == 4
    assert {str(c["article"]) for c in result["citations"]} == {"125", "122", "70", "127", "188", "25"}
    assert "ND_283_2026#d25-k4-d" in {c["chunk_id"] for c in result["findings"][2]["citations"]}
    assert all(c["excerpt"].strip() for c in result["citations"])


@pytest.mark.local_data
def test_only_unverified_issue_is_withheld(service, monkeypatch):
    builder = service.chain.context_builder
    original = builder._get_chunk_by_id
    monkeypatch.setattr(builder, "_get_chunk_by_id", lambda cid: None if cid.endswith("#d188-k1") else original(cid))
    result = service.ask(CASE, bypass_cache=True)
    assert "hoàn trả 2 triệu" in result["answer"] and "khởi kiện trực tiếp" not in result["answer"]
    assert "hòa giải trước khi khởi kiện" in result["answer"]
    assert not result["is_fully_grounded"] and not result["abstain"]
    assert result["unresolved_issue_ids"] == ["issue_4"]
    assert result["evidence_coverage"]["complete_issue_count"] == 3


@pytest.mark.local_data
def test_unstructured_summary_uses_all_verified_findings(service, monkeypatch):
    run = service.chain.run(CASE, update_memory=False)
    run.validated_response.final_answer = "Cần đối chiếu ngày vắng mặt, thủ tục kỷ luật và quyền khởi kiện."
    monkeypatch.setattr(service.chain, "run", lambda *args, **kwargs: run)
    result = service.ask(CASE, bypass_cache=True)
    for index, finding in enumerate(result["findings"], 1):
        assert f"### {index}. {finding['issue']}\n\n{finding['text']}" in result["answer"]


@pytest.mark.local_data
def test_count_depends_on_the_documented_facts(service):
    question = (CASE.replace("Minh", "An").replace("5 ngày", "6 ngày").replace("19 và 26", "19, 23 và 26")
                .replace("Ba ngày còn lại", "Bốn ngày còn lại"))
    question = question.replace("2 triệu", "3,5 triệu")
    result = service.ask(question, bypass_cache=True)
    assert "Chỉ 4 ngày" in result["answer"] and "hoàn trả 3,5 triệu đồng" in result["answer"]
    disputed = CASE.replace("anh nộp giấy", "anh chưa có giấy")
    guide = absence_discipline_topics(disputed)[0].guide
    assert "Chỉ 3 ngày" not in guide and "Nếu đủ xác nhận" in guide


def test_additional_disputes_use_the_full_pipeline():
    assert not absence_discipline_topics(CASE + " Tôi phải bồi thường thiệt hại tài sản bao nhiêu?")
    assert not absence_discipline_topics(CASE.replace("10/2026", "10/2018"))


@pytest.mark.local_data
def test_related_remedies_get_separate_provisions_even_without_salary(service):
    reply = service.ask(CASE + " Công ty phải bồi thường bao nhiêu? Thời hiệu khởi kiện là bao lâu?", bypass_cache=True)
    assert not reply["abstain"] and reply["evidence_coverage"]["complete_issue_count"] == 6
    remedy, deadline = reply["findings"][-2:]
    assert "2 tháng tiền lương" in remedy["text"] and "cần biết lương" in remedy["text"]
    assert {c["article"] for c in remedy["citations"]} == {"73", "41", "46"}
    assert "1 năm" in deadline["text"] and {c["article"] for c in deadline["citations"]} == {"190"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,expected", [
    ("Em tự ý nghỉ 3 ngày không có lý do chính đáng. Công ty được sa thải em không?", "chỉ xét 3 ngày"),
    ("Nhân viên nghỉ không phép nhiều hôm, công ty có được sa thải không?", "từng ngày"),
    ("Trong tháng 10/2026, Lan nghỉ 5 ngày làm việc trong 30 ngày, trong đó 2 ngày nhập viện có giấy xác nhận của bệnh viện và 3 ngày nghỉ việc riêng không có lý do chính đáng. Công ty có được sa thải Lan không?", "Chỉ 3 ngày"),
    ("Nếu nhân viên bỏ việc 5 ngày liên tiếp thì công ty đương nhiên được sa thải phải không?", "lý do chính đáng"),
    ("Nhân viên nghỉ 5 ngày do mẹ nằm viện. Công ty được sa thải không?", "thân nhân"),
    ("Nhân viên bỏ việc mấy ngày thì có thể sa thải?", "20 ngày cộng dồn"),
])
def test_variants_answer_without_model_or_unrelated_offences(service, question, expected):
    reply = service.ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and not reply["abstain"]
    assert expected in reply["answer"] and "trộm cắp" not in reply["answer"].lower()
    assert any(c["chunk_id"].endswith("#d125-k4") for c in reply["citations"])


@pytest.mark.local_data
def test_reassigned_worker_asks_about_compensation_in_same_turn(service):
    from tests.test_scenario_misassigned_work import SCENARIO_QUERY

    reply = service.ask(SCENARIO_QUERY, bypass_cache=True)
    assert reply["is_fully_grounded"] and not reply["abstain"]
    assert "### 2." in reply["answer"] and "không phải bồi thường" in reply["answer"]
    assert "nửa tháng" in reply["answer"] and "ngày thiếu báo trước" in reply["answer"]
    assert {"29", "35", "39", "40", "62"} == {str(c["article"]) for c in reply["citations"]}


@pytest.mark.local_data
def test_distinct_absence_and_dismissal_dates_in_same_month(service):
    dated = CASE.replace("ngày 5, 6, 12, 19 và 26", "05/10/2026, 06/10/2026, 12/10/2026, 19/10/2026 và 26/10/2026").replace("Ngày 28/10,", "Ngày 28/10/2026,")
    reply = service.ask(dated, bypass_cache=True)
    assert not reply["needs_clarification"] and not reply["abstain"]
    assert "Chỉ 3 ngày" in reply["answer"] and "hoàn trả 2 triệu" in reply["answer"]
    assert reply["evidence_coverage"]["complete_issue_count"] == 4


@pytest.mark.local_data
@pytest.mark.parametrize("question, article, expected", [
    ("Vậy tôi có cần hòa giải trước khi khởi kiện không?", "188", "khởi kiện trực tiếp"),
    ("Còn thời hiệu khởi kiện là bao lâu?", "190", "1 năm"),
    ("Công ty phải bồi thường bao nhiêu?", "41", "Muốn tính số tiền cụ thể"),
])
def test_short_followup_only_answers_requested_issue(service, question, article, expected):
    service.ask(CASE, bypass_cache=True)
    reply = service.ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and not reply["abstain"]
    assert expected in reply["answer"] and "Chỉ 3 ngày" not in reply["answer"]
    assert article in {str(c["article"]) for c in reply["citations"]}


@pytest.mark.local_data
def test_consecutive_followups_do_not_cross_an_unrelated_turn(service):
    from rag.absence_discipline import absence_followup

    service.ask(CASE, bypass_cache=True)
    service.ask("Có phải hòa giải không?", bypass_cache=True)
    reply = service.ask("Còn thời hiệu khởi kiện là bao lâu?", bypass_cache=True)
    assert reply["is_fully_grounded"] and "Điều 190" in reply["answer"]
    assert absence_followup("Còn tiền bồi thường thì sao?", ["Nghỉ phép năm thế nào?", CASE]) is None


@pytest.mark.local_data
def test_colloquial_dismissal_distinguishes_separate_employer_options(service):
    reply = service.ask("Tôi nghỉ không phép 5 ngày rải rác và bị đuổi việc. Công ty có được đơn phương chấm dứt luôn không?", bypass_cache=True)
    assert reply["is_fully_grounded"] and not reply["abstain"]
    first, second = reply["findings"]
    assert "cộng dồn" in first["text"] and "5 ngày làm việc liên tục" in second["text"]
    assert {c["article"] for c in second["citations"]} == {"36"}


@pytest.mark.local_data
def test_current_sick_leave_is_also_a_bar_to_discipline(service):
    reply = service.ask("Tôi bị cho là bỏ việc 5 ngày. Công ty muốn sa thải khi tôi đang nghỉ ốm được không?", bypass_cache=True)
    assert reply["is_fully_grounded"] and "trong thời gian đó" in reply["answer"]
    assert {c["article"] for c in reply["findings"][1]["citations"]} == {"122", "123"}


def test_abstention_hides_evidence_pool_badge_in_stored_turn():
    data = {"abstain": True, "evidence_coverage": {"total_issue_count": 2, "complete_issue_count": 2}}
    html = render_messages([{"role":"assistant","content":"Chưa đủ căn cứ.","structured_data":data}], False)
    assert '2/2' not in html
