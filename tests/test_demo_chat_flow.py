from unittest.mock import Mock

import pytest

from app import main as launcher
from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever
from rag.output_validator import LegalFinding
from rag.query_router import is_out_of_scope_query
from rag.statutory_lookup import lookup_topic, retirement_schedule_topic


@pytest.fixture
def service():
    def unavailable():
        pytest.fail("A complete source or a missing fact must not require the model or search indexes")
    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(unavailable)))


@pytest.mark.local_data
def test_citation_tokens_keep_the_original_clause_when_display_order_changes(service, monkeypatch):
    question = "Quy định về số ngày nghỉ phép năm và chế độ bảo hiểm xã hội?"
    result = service.chain.run(question, update_memory=False)
    mapper = result.formatted_context.evidence_mapper
    leave, insurance = "VBHN_18_2026#d113-k1", "VBHN_58_2025#d4-k2"
    leave_id = mapper.get_evidence_id_by_chunk(leave)
    insurance_id = mapper.get_evidence_id_by_chunk(insurance)
    assert leave_id and insurance_id and leave_id != insurance_id
    claim = f"Bạn được nghỉ phép hưởng lương [{leave_id}]."
    val = result.validated_response
    val.cited_chunk_ids = [insurance, leave]
    val.final_answer = claim
    val.legal_findings = [LegalFinding(issue="Phép năm", finding=f"Bạn được nghỉ phép [{leave_id}, {insurance_id}].",
                                       supporting_chunk_ids=[leave])]
    monkeypatch.setattr(service.chain, "run", lambda *args, **kwargs: result)
    answer = service.ask(question, bypass_cache=True, update_memory=False)
    assert [c["chunk_id"] for c in answer["citations"]] == [insurance, leave]
    for rendered in (answer["answer"], answer["findings"][0]["text"]):
        assert "Điều 113" in rendered and "Điều 4" not in rendered and "[E" not in rendered


@pytest.mark.local_data
@pytest.mark.parametrize("restore", [False, True])
def test_date_then_eligibility_resolves_pending_question(service, restore):
    first = "Tôi sinh con thứ hai năm 2026. Cần chốt chính xác số tháng nghỉ thai sản."
    history = []
    for q, expected in [(first, "ngày sinh"), ("Ngày 01/08/2026.", "một con đẻ còn sống")]:
        answer = service.ask(q)
        assert answer["needs_clarification"] and expected in answer["answer"]
        assert not any("Hợp đồng" in option for option in answer["suggested_followups"])
        history.extend([{"role": "user", "content": q},
                        {"role": "assistant", "content": answer["answer"], "structured_data": answer}])
        if restore:
            service.restore_conversation(history)
    answer = service.ask("Tôi đã có một con đẻ còn sống và đủ điều kiện BHXH.")
    assert answer["citations"] and "7 tháng" in answer["answer"] and not answer["needs_clarification"]
    assert not service.chain.memory.pending_clarification


def test_read_only_clarification_does_not_start_a_conversation(service):
    service.ask("Tôi sinh con thứ hai năm 2026. Cần chốt chính xác số tháng nghỉ thai sản.", update_memory=False)
    assert not service.chain.memory.history
    assert is_out_of_scope_query("Ngày 01/08/2026.")
    assert is_out_of_scope_query("1 / 2 bằng mấy?", has_history=True)


@pytest.mark.local_data
def test_plain_article_request_is_read_from_the_requested_source(service):
    payload = service.ask("Tra cứu khoản 1 Điều 98 Bộ luật Lao động 2019")
    assert "150%" in payload["answer"]
    assert {c["chunk_id"] for c in payload["citations"]} == {"VBHN_18_2026#d98-k1"}
    missing = service.ask("Điều 999 Bộ luật Lao động quy định gì?")
    assert missing["needs_clarification"] and not missing["citations"]
    assert lookup_topic("Theo khoản 1 Điều 98 Bộ luật Lao động, tôi được trả bao nhiêu?") is None


@pytest.mark.local_data
def test_misassigned_worker_gets_direct_answer_and_populated_exact_sources(service):
    q = ("Chị Hiền được tuyển vào vị trí KCS theo hợp đồng lao động thời hạn 36 tháng. "
         "Chị phải làm công việc của công nhân cắt chỉ thừa. Chị nghỉ việc không báo trước có trái luật không?")
    drafts = []
    result = service.ask(q, on_token=drafts.append)
    assert result["answer"].startswith("**Chị Hiền có cơ sở")
    assert all(f"\n{i}. **" in result["answer"] for i in (1, 2, 3))
    assert q not in result["answer"] and q not in "".join(drafts)
    assert "03 ngày làm việc" in result["answer"] and "30 ngày" in result["answer"]
    assert "Nguyên văn" not in result["answer"]
    assert {c["chunk_id"].split("#")[1] for c in result["citations"]} == {"d29-k1", "d29-k2", "d35-k2-a", "d35-k1-b", "d39"}
    assert all(c["excerpt"].strip() for c in result["citations"])
    followup = service.ask("Nếu công ty điều chuyển hợp lệ thì chị Hiền phải báo trước bao lâu?")
    assert "ít nhất 30 ngày" in followup["answer"]
    assert followup["retrieval_method"] == "Canonical complete-provision lookup"


@pytest.mark.local_data
def test_probation_duration_follows_up_on_job_requirement(service):
    service.ask("Chị Hiền được tuyển vào vị trí KCS theo hợp đồng lao động thời hạn 36 tháng. "
                "Chị phải làm công việc của công nhân cắt chỉ thừa. Chị nghỉ việc không báo trước có trái luật không?")
    service.ask("Tra cứu khoản 1 Điều 98 Bộ luật Lao động 2019")
    question = "Công ty yêu cầu tôi thử việc 45 ngày như vậy là đúng hay sai luật?"
    assert service.ask(question)["needs_clarification"]
    result = service.ask("Cao đẳng trở lên")
    assert not result["needs_clarification"] and "60 ngày" in result["answer"] and result["citations"]
    assert "45 ngày nằm trong giới hạn" in result["answer"]


@pytest.mark.local_data
def test_accident_lookup_identifies_both_payers_without_generation(service):
    q = "Bị tai nạn lao động, bồi thường của doanh nghiệp và trợ cấp một lần từ quỹ theo điều khoản nào?"
    result = service.ask(q)
    assert {c["article"] for c in result["citations"]} == {"38", "45", "48"}
    assert lookup_topic(q.replace("theo điều khoản nào", "thủ tục khiếu nại theo điều khoản nào")) is None


@pytest.mark.local_data
def test_fall_without_details_gives_conditions_and_verified_sources(service):
    q = "Tôi làm cho công ty và tôi bị ngã thì có được bồi thường không?"
    result = service.ask(q)
    assert result["answer"].startswith("Bạn có thể được bồi thường nếu")
    assert {"38", "45"} == {c["article"] for c in result["citations"]}
    assert lookup_topic(q.replace("bị ngã", "bị ngã trên đường về nhà")) is None


@pytest.mark.local_data
def test_negative_question_about_two_employers_gets_an_unambiguous_answer(service):
    q = "Đã có hợp đồng lao động rồi, em có bị cấm làm cho hai công ty không?"
    result = service.ask(q)
    assert "được giao kết hợp đồng" in result["answer"]
    assert {c["article"] for c in result["citations"]} == {"19"}
    assert lookup_topic(q + " Đóng BHXH ở công ty nào?") is None


@pytest.mark.local_data
def test_recruiting_apprentices_and_staff_training_are_distinct(service):
    q = ("Doanh nghiệp tuyển người vào học nghề để làm việc cho mình có được thu học phí không? "
         "Nếu đào tạo nâng cao từ kinh phí của doanh nghiệp, hợp đồng đào tạo phải có mấy bản?")
    result = service.ask(q)
    assert "không được thu học phí" in result["answer"] and "02 bản" in result["answer"]
    assert {c["article"] for c in result["citations"]} == {"61", "62"}
    assert lookup_topic(q + " Khi nghỉ việc thì phải bồi thường ra sao?") is None


@pytest.mark.local_data
@pytest.mark.parametrize("when,fee_id", [
    ("Tháng 10/2025", "L_45_2019#d61-k3"), ("Tháng 10/2026", "VBHN_18_2026#d61-k3")])
def test_period_and_fees_resolve_each_clause_on_the_work_date(service, when, fee_id):
    q = (f"{when}, công ty tuyển người vào học nghề, tập nghề để làm việc cho mình. "
         "Thời gian tập nghề tối đa bao lâu và công ty có được thu học phí không?")
    r = service.ask(q, bypass_cache=True)
    assert "3 tháng" in r["answer"] and "không được thu học phí" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d61-k2", fee_id}


def test_agreed_termination_still_requires_insurance_history_for_exact_severance(service):
    q = ("Tôi làm ở công ty 6 năm, lương bình quân 6 tháng cuối 12 triệu đồng. "
         "Hai bên thỏa thuận chấm dứt hợp đồng, số tiền trợ cấp thôi việc tôi được nhận là bao nhiêu?")
    result = service.ask(q)
    assert result["needs_clarification"] and "bảo hiểm thất nghiệp" in result["answer"]


@pytest.mark.local_data
def test_retirement_appendix_distinguishes_age_from_pension_start(service):
    result = service.ask("Lao động nữ sinh tháng 6 năm 1970, điều kiện lao động bình thường, đủ tuổi nghỉ hưu khi nào?")
    assert "57 tuổi 4 tháng" in result["answer"] and "10/2027" in result["answer"] and "11/2027" in result["answer"]
    assert "ND_135_2020#pl-i-2" in {c["chunk_id"] for c in result["citations"]}


@pytest.mark.local_data
@pytest.mark.parametrize("year,male,female", [
    (2026, "61 tuổi 6 tháng", "57 tuổi"), (2027, "61 tuổi 9 tháng", "57 tuổi 4 tháng"),
    (2036, "62 tuổi", "60 tuổi"),
])
def test_ordinary_retirement_age_reads_corresponding_table_row(service, year, male, female):
    q = f"Năm {year}, tuổi nghỉ hưu trong điều kiện lao động bình thường là bao nhiêu?"
    topic = retirement_schedule_topic(q, service.chain.context_builder)
    assert topic and male in topic.guide and female in topic.guide
    assert retirement_schedule_topic(q + " Nếu nghỉ sớm do suy giảm khả năng lao động?", service.chain.context_builder) is None


@pytest.mark.parametrize("question,outside", [
    ("Công ty cổ phần muốn chuyển nhượng cổ phần phải làm sao?", True),
    ("Công ty chuyển nhượng cổ phần rồi nợ lương của tôi, tôi đòi lương thế nào?", False),
    ("Tôi có lệnh gọi nhập ngũ thì có được tạm hoãn hợp đồng lao động không?", False),
    ("Theo luật liên bang Hoa Kỳ, tiền làm thêm được tính thế nào?", True),
    ("Người Mỹ làm việc ở Việt Nam có cần giấy phép lao động không?", False),
])
def test_other_jurisdictions_and_employment_consequences(question, outside):
    assert is_out_of_scope_query(question) is outside


def test_windows_launcher_starts_installed_daemon_only_if_closed(monkeypatch):
    spawn = Mock()
    monkeypatch.setattr(launcher, "OLLAMA_BASE_URL", "http://127.0.0.1:11434")
    monkeypatch.setattr(launcher.shutil, "which", lambda _: "ollama.exe")
    monkeypatch.setattr(launcher.subprocess, "Popen", spawn)
    monkeypatch.setattr(launcher.socket, "create_connection", Mock(side_effect=ConnectionRefusedError))
    assert launcher._start_local_ollama() is spawn.return_value
    assert spawn.call_args.args[0] == ["ollama.exe", "serve"]
    assert spawn.call_args.kwargs["env"]["OLLAMA_HOST"] == "127.0.0.1:11434"
    from contextlib import nullcontext
    monkeypatch.setattr(launcher.socket, "create_connection", lambda *a, **kw: nullcontext())
    assert launcher._start_local_ollama() is None
    monkeypatch.setattr(launcher, "OLLAMA_BASE_URL", "http://ollama:11434")
    assert launcher._start_local_ollama() is None
    spawn.assert_called_once()
