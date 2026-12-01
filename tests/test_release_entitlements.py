import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever
from rag.employee_questions import employee_question
from rag.evidence_mapper import matches_document_reference
from rag.social_insurance_boundaries import boundary_kind


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("VIETLABOR_ANSWER_CACHE", "0")
    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(
        lambda: pytest.fail("All applicable provisions are in the local corpus."))))


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Quyền lợi khi chấm dứt hợp đồng lao động",
    "Khi hợp đồng lao động chấm dứt thì công ty phải thanh toán cho tôi những khoản nào?",
    "Cho mình hỏi, sau khi nghỉ việc, người lao động được hưởng những quyền lợi gì?",
    "Cham dut HDLD toi duoc nhan nhung gi?",
    "Nếu em xin nghỉ việc thì được gì ạ?",
    "Nghỉ việc thì tôi nhận được những khoản gì?",
    "Công ty phải trả những gì cho tôi khi nghỉ việc?",
])
def test_end_of_employment_rights_include_money_records_and_distinct_conditional_benefits(service, question):
    from ui.utils.session import generate_title_from_query

    result = service.ask(question, update_memory=False)
    assert result["evidence_coverage"]["topic"] == "termination_entitlements"
    assert not result["needs_clarification"]
    references = {c["chunk_id"] for c in result["citations"]}
    assert {"VBHN_18_2026#d48-k1", "VBHN_18_2026#d113-k3", "VBHN_18_2026#d46-k1",
            "VBHN_18_2026#d47-k1", "VBHN_18_2026#d48-k3-a", "LVL_74_2025#d38-k1"} <= references
    assert all(c["article"] != "37" and c["source_url"].startswith("https://") for c in result["citations"])
    assert all(text in result["answer"] for text in ("14 ngày làm việc", "30 ngày", "đủ 12 tháng",
               "nửa tháng tiền lương", "2 tháng tiền lương", "3 tháng", "bản chính giấy tờ"))
    assert "30 ngày làm việc" not in result["answer"]
    assert generate_title_from_query(question) == "Quyền lợi khi nghỉ việc"
    assert all("thử việc" not in q and "báo trước" not in q for q in result["suggested_followups"])


@pytest.mark.parametrize("question", [
    "Thời hạn báo trước khi tôi xin nghỉ việc là bao lâu?",
    "Người sử dụng lao động có những quyền lợi gì khi chấm dứt hợp đồng lao động?",
    "Tôi có quyền lợi gì khi công ty đơn phương chấm dứt hợp đồng trái pháp luật?",
    "Nếu người lao động đang mang thai, công ty có được đơn phương chấm dứt HĐLĐ không?",
    "Quyền lợi khi nghỉ việc riêng để kết hôn là gì?",
    "Quyền lợi khi chấm dứt hợp đồng lao động và nếu thiếu 10 ngày báo trước thì phải bồi thường bao nhiêu?",
])
def test_termination_overview_does_not_replace_specific_cases(question):
    from rag.query_processor import asks_termination_entitlements

    assert not asks_termination_entitlements(question)


@pytest.mark.local_data
def test_home_card_and_its_followups_open_the_promised_provisions(service):
    from bs4 import BeautifulSoup

    from ui.components.approved_layout import news_cards
    from ui.utils.session import generate_title_from_query

    page = BeautifulSoup(news_cards(), "html.parser")
    heading = page.find("strong", string="Quyền lợi khi chấm dứt hợp đồng lao động")
    question = heading.find_parent("button")["data-query"]
    result = service.ask(question)
    assert result["evidence_coverage"]["topic"] == "termination_entitlements"
    followups = result["suggested_followups"]
    expected = ["VBHN_18_2026#d46-k3", "VBHN_18_2026#d113-k3", "VBHN_18_2026#d48-k3-a"]
    assert len(followups) == len(expected)
    for followup, source in zip(followups, expected, strict=True):
        answer = service.ask(followup, update_memory=False)
        assert source in {c["chunk_id"] for c in answer["citations"]}
        assert "báo trước" not in generate_title_from_query(followup).lower()


def test_termination_overview_with_missing_source_does_not_fall_back_to_another_article(service, monkeypatch):
    builder = service.chain.context_builder
    get_chunk = builder._get_chunk_by_id
    monkeypatch.setattr(builder, "_get_chunk_by_id", lambda cid: None if cid == "VBHN_18_2026#d46-k1" else get_chunk(cid))
    result = service.ask("Quyền lợi khi chấm dứt hợp đồng lao động")
    assert result["needs_clarification"] and not result["citations"]
    assert "chưa đủ căn cứ" in result["answer"] and "Điều 37" not in result["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize(("years", "days"), [(14, 30), (15, 40), (29, 40), (30, 60)])
def test_sickness_entitlement_includes_both_limits_and_rate(service, years, days):
    result = service.ask(f"Em làm việc trong điều kiện bình thường và đã đóng BHXH được {years} năm. "
                         "Khi nghỉ ốm thông thường, hạn mức ngày nghỉ và tỷ lệ trợ cấp của em là bao nhiêu?")
    assert f"{days} ngày làm việc" in result["answer"] and "75%" in result["answer"]
    assert "sa thải" not in result["answer"] and not result["needs_clarification"]
    refs = {r["chunk_id"] for r in result["citations"]}
    assert {"VBHN_58_2025#d43-k1", "VBHN_58_2025#d45-k2"} <= refs


@pytest.mark.local_data
def test_two_protections_are_independent_of_consent(service):
    result = service.ask("Em có thai tháng thứ 7, vẫn đang nuôi con 9 tháng tuổi và em đã đồng ý làm ca đêm. "
                         "Xưởng được xếp ca không, họ có thể xử lý kỷ luật em trong thời gian này không?")
    assert "kể cả khi bạn đồng ý" in result["answer"] and "không được xử lý kỷ luật" in result["answer"]
    assert not result["needs_clarification"]
    assert {c["article"] for c in result["citations"]} == {"122", "137"}


@pytest.mark.local_data
def test_ordinary_retirement_uses_supplied_birth_and_only_asks_for_missing_fields(service):
    first = service.ask("Em làm việc văn phòng, em đủ tuổi về hưu vào tháng nào?")
    assert first["needs_clarification"] and "tháng và năm sinh" in first["clarification_question"]
    assert "điều kiện làm việc" not in first["clarification_question"]
    second = service.ask("Tôi là nữ, sinh tháng 06/1970.")
    assert "10/2027" in second["answer"] and "11/2027" in second["answer"]
    assert not second["needs_clarification"]


@pytest.mark.local_data
def test_factory_does_not_establish_annual_leave_class(service):
    start = service.ask("Em đã làm đủ 12 tháng trong nhà máy. Số ngày nghỉ phép năm tiêu chuẩn của em là bao nhiêu?")
    assert start["needs_clarification"] and all(x in start["answer"] for x in ("12 ngày", "14 ngày", "16 ngày"))
    end = service.ask("Em làm công việc đặc biệt nặng nhọc.")
    assert not end["needs_clarification"] and "**16 ngày làm việc hưởng nguyên lương**" in end["answer"]


@pytest.mark.local_data
def test_pending_details_and_distinct_shift_intervals(service):
    from app.smalltalk import answer_out_of_scope_fast
    assert answer_out_of_scope_fast("Tôi là nữ, sinh tháng 06/1970.", True, awaiting_details=True) is None
    p = service.ask("Tôi làm ca từ 21 giờ đến 5 giờ sáng và chỉ được nghỉ giữa ca 17 phút. "
                    "Giữa hai ca tôi được nghỉ 9 giờ. Mỗi khoảng còn thiếu bao nhiêu?")
    assert "thiếu 28 phút" in p["answer"] and "thiếu 3 giờ" in p["answer"]


@pytest.mark.local_data
def test_annual_entitlement_and_payout_both_survive(service):
    result = service.ask("Tôi làm đủ 12 tháng trong điều kiện bình thường. Tôi có bao nhiêu ngày nghỉ hằng năm "
                         "và nếu mất việc thì công ty phải thanh toán phần phép còn dư không?")
    assert "12 ngày làm việc" in result["answer"] and "phải thanh toán" in result["answer"]
    assert {c["clause"] for c in result["citations"] if c["article"] == "113"} >= {"1", "3"}


@pytest.mark.local_data
def test_reference_to_same_number_in_other_instrument_cannot_supply_contract_answer(service):
    result = service.ask("Theo Điều 19 Bộ luật Lao động, tôi ký hợp đồng lao động với hai công ty có được không "
                         "và điều này nói gì về bảo hiểm xã hội, bảo hiểm y tế?")
    assert "từng hợp đồng" in result["answer"] and "Khoản 2 Điều 19" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d19-k1", "VBHN_18_2026#d19-k2"}


def test_unrelated_requests_are_not_cut_off():
    assert boundary_kind("Tôi nghỉ ốm thông thường, muốn kiện công ty vì sa thải. Mức trợ cấp ra sao?") is None
    assert employee_question("Tôi mang thai tháng thứ 8 và bị sa thải vì không làm đêm, bồi thường thế nào?") is None


@pytest.mark.local_data
def test_two_family_events_do_not_turn_childs_wedding_into_employees_wedding(service):
    p = service.ask("Con tôi kết hôn và ông ngoại tôi mất thì mỗi lần nghỉ có hưởng lương không?")
    assert "01 ngày hưởng nguyên lương" in p["answer"] and "01 ngày không hưởng lương" in p["answer"]
    assert "k1-a" not in str(p["citations"])


@pytest.mark.parametrize("event", ["Con trai của chị tôi kết hôn", "Em của chồng tôi kết hôn", "Bạn tôi kết hôn"])
def test_another_relatives_wedding_does_not_become_the_workers_own(event):
    topic = employee_question(event + ", tôi nghỉ hưởng nguyên lương mấy ngày?")
    assert topic is None or topic.key != "family_leave"


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "phrases", "sources"), [
    ("Ngày Quốc khánh được nghỉ hưởng lương bao nhiêu ngày, và nếu làm thêm ban ngày lễ này thì tính bao nhiêu phần trăm?",
     ("2 ngày", "300%"), ("VBHN_18_2026#d112-k1-đ", "VBHN_18_2026#d98-k1-c")),
    ("Chỉ làm ca đêm vào giờ làm việc bình thường, không tăng ca, tiền lương tối thiểu là 200% à?",
     ("30%", "130%"), ("VBHN_18_2026#d98-k2",)),
    ("Hợp đồng xác định thời hạn hết hạn, tôi vẫn đi làm và sau 30 ngày chưa ký hợp đồng mới thì có chuyển thành vô thời hạn không?",
     ("hết 30 ngày", "vẫn làm việc", "trở thành hợp đồng lao động không xác định thời hạn", "theo hợp đồng cũ"),
     ("VBHN_18_2026#d20-k2-a", "VBHN_18_2026#d20-k2-b")),
    ("Nếu vô ý làm hỏng thiết bị của xưởng thì giới hạn bồi thường và mức trừ lương tối đa là bao nhiêu?",
     ("10 tháng", "3 tháng", "30%"), ("VBHN_18_2026#d129-k1", "VBHN_18_2026#d102-k3")),
])
def test_each_requested_entitlement_has_its_own_provision(service, question, phrases, sources):
    result = service.ask(question)
    assert all(p in result["answer"] for p in phrases)
    assert set(sources) <= {r["chunk_id"] for r in result["citations"]}


def test_pension_cannot_equal_the_salary_by_default(service):
    result = service.ask("Lương bình quân đóng BHXH của em là 11 triệu đồng/tháng. Khi nghỉ hưu năm 2026, "
                         "em sẽ lĩnh bao nhiêu tiền lương hưu mỗi tháng?")
    assert result["needs_clarification"] and "giới tính" in result["clarification_question"]
    assert "tổng số năm" in result["clarification_question"]
    assert "cho biết mức bình quân" not in result["clarification_question"]


def test_numbered_document_cannot_match_another_containing_the_same_digits():
    unrelated = {"metadata": {"doc_id": "ND_158_2025", "document_no": "158/2025/NĐ-CP"}}
    assert not matches_document_reference(unrelated, "58/VBHN-VPQH")
    assert not matches_document_reference({"doc_id": "ND_118_2021"}, "18/VBHN-VPQH")
    assert matches_document_reference({"chunk_id": "VBHN_18_2026#d19-k1"}, "18/VBHN-VPQH")
    assert not matches_document_reference({"doc_id": "L_58_2014"}, "41/2024/QH15")


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "phrases", "cid", "clarify"), [
    ("Anh là lao động nam sinh tháng 3 năm 1965, làm việc trong điều kiện bình thường. Anh đủ tuổi nghỉ hưu vào năm nào?",
     ("61 tuổi 6 tháng", "9/2026", "10/2026"), "ND_135_2020#pl-i-1", False),
    ("Danh mục địa bàn ở Phụ lục III Nghị định 135/2020/NĐ-CP còn hiệu lực sau ngày 01/07/2025 không?",
     ("khai thác than", "bị bãi bỏ", "26/2025/TT-BNV"), "ND_158_2025#d44-k2-c", False),
    ("Công ty khóa thẻ ra vào sáng nay thì có được xem là tạm đình chỉ hợp pháp không?",
     ("chưa đủ", "xác minh", "90 ngày"), "VBHN_18_2026#d128-k1", True),
    ("Em đã làm cho cùng một công ty tròn 15 năm. Ngoài phép năm cơ bản, thâm niên được cộng thêm mấy ngày?",
     ("15 năm", "3 ngày phép thâm niên"), "VBHN_18_2026#d114", False),
    ("Tôi gắn bó với một công ty đã 10 năm, ngoài phép năm cơ bản được cộng thêm mấy ngày phép thâm niên?",
     ("10 năm", "2 ngày phép thâm niên"), "VBHN_18_2026#d114", False),
    ("Tôi đóng BHXH lần đầu từ tháng 8/2025. Có được rút BHXH một lần chỉ do nghỉ đủ 12 tháng không?",
     ("8/2025", "không được rút", "trước ngày 01/07/2025"), "VBHN_58_2025#d70-k1", False),
    ("Ai chịu phí ngân hàng khi công ty trả lương qua tài khoản?",
     ("người sử dụng lao động", "trả các loại phí"), "VBHN_18_2026#d96-k2", False),
    ("Điều kiện hưởng chế độ khi tôi bị tai nạn trên đường về từ chỗ làm là gì?",
     ("thời gian", "tuyến đường hợp lý", "5%"), "L_84_2015#d45-k1-c", False),
])
def test_current_effective_sources_and_case_facts(service, question, phrases, cid, clarify):
    result = service.ask(question)
    assert all(phrase.lower() in result["answer"].lower() for phrase in phrases), result["answer"]
    assert cid in {c["chunk_id"] for c in result["citations"]}
    assert result["needs_clarification"] is clarify


@pytest.mark.local_data
def test_contract_label_does_not_override_paid_supervised_work(service):
    grounded = service.ask("Em ký hợp đồng khoán nhưng công ty trả lương hằng tháng và trực tiếp giám sát công việc. Bản chất hợp đồng của em là gì?")
    assert "đây là hợp đồng lao động" in grounded["answer"]
    assert {c["chunk_id"] for c in grounded["citations"]} == {"VBHN_18_2026#d13-k1"}
    from rag.service_contract_vs_labor_contract import employment_nature_topic
    independent = employment_nature_topic("Tôi ký hợp đồng khoán và tự quyết cách làm, không chịu giám sát. Đây có phải là hợp đồng lao động?")
    assert independent.clarification and "đây là hợp đồng lao động" not in independent.guide.lower()
    assert employment_nature_topic("Công ty ký hợp đồng khoán trả lương và giám sát tôi. Tôi muốn khởi kiện để truy đóng BHXH.") is None


@pytest.mark.local_data
def test_notice_followup_keeps_the_party_and_uses_stated_term(service):
    first = service.ask("Tôi muốn nộp đơn xin nghỉ việc vào tuần tới thì tôi phải báo trước cho công ty mấy ngày?")
    assert first["needs_clarification"] and "45 ngày" in first["answer"] and "30 ngày" in first["answer"]
    second = service.ask("Hợp đồng 18 tháng, công việc văn phòng.")
    assert not second["needs_clarification"] and "ít nhất **30 ngày**" in second["answer"]
    employer = service.ask("Doanh nghiệp đơn phương chấm dứt hợp đồng vì nhân viên thường xuyên không hoàn thành công việc thì phải báo trước mấy ngày?")
    assert employer["needs_clarification"] and "quy chế" in employer["answer"]
    assert "VBHN_18_2026#d36-k1-a" in {c["chunk_id"] for c in employer["citations"]}


@pytest.mark.local_data
def test_owned_contract_term_is_not_asked_again(service):
    response = service.ask("Hợp đồng lao động của em có thời hạn là 8 tháng, em muốn nghỉ việc đúng luật thì phải báo trước mấy ngày làm việc?")
    assert not response["needs_clarification"] and "ít nhất **3 ngày làm việc**" in response["answer"]
    assert {c["article"] for c in response["citations"]} >= {"35"}


@pytest.mark.local_data
def test_birth_total_uses_month_of_birth_and_quotes_both_components(service):
    p = service.ask("Tháng 9/2026, tôi sinh con đầu lòng, đóng đủ 12 tháng BHXH trước khi sinh, nghỉ thai sản 06 tháng. "
                    "Mức bình quân tiền lương đóng BHXH 6 tháng trước khi nghỉ là 9.000.000 đồng/tháng. Tổng số tiền chế độ thai sản là bao nhiêu?")
    assert all(s in p["answer"] for s in ("54.000.000", "5.060.000", "59.060.000"))
    unknown = service.ask("Vợ tôi đóng đủ 12 tháng BHXH trước khi sinh một con tháng 9/2026, vậy tổng số tiền chế độ thai sản là bao nhiêu?")
    assert unknown["needs_clarification"] and "mức bình quân" in unknown["clarification_question"]
    assert "5.060.000" in unknown["answer"] and "59.060.000" not in unknown["answer"]


@pytest.mark.local_data
def test_two_independently_worded_rights_cannot_lose_the_second_question(service):
    result = service.ask("Tạm đình chỉ công việc tối đa bao lâu? Nghỉ phép năm được bao nhiêu ngày?")
    assert "90 ngày" in result["answer"] and "16 ngày" in result["answer"]
    assert {"113", "128"} <= {str(c["article"]) for c in result["citations"]}
    assert len(result["findings"]) == 2


@pytest.mark.local_data
def test_emergency_overtime_and_pregnancy_protections_both_survive(service):
    answer = service.ask("Những ngoại lệ nào buộc người lao động làm thêm giờ, và với lao động mang thai hoặc nuôi con nhỏ thì cần sự đồng ý khi nào?")
    assert all(s in answer["answer"] for s in ("quốc phòng", "thiên tai", "sức khỏe", "tháng thứ 7", "12 tháng"))
    assert {c["article"] for c in answer["citations"]} >= {"107", "108", "137"}


@pytest.mark.local_data
def test_suspension_duration_and_wage_are_covered_by_the_same_article(service):
    a = service.ask("Công ty tạm đình chỉ công việc để xác minh tối đa bao nhiêu ngày, và có phải tạm ứng tiền lương cho tôi không?")
    assert all(x in a["answer"] for x in ("15 ngày", "90 ngày", "50%"))
    assert {c["article"] for c in a["citations"]} == {"128"}


@pytest.mark.local_data
def test_actual_assignment_contrasts_with_role_in_contract(service):
    a = service.ask("Anh Minh ký hợp đồng lao động 36 tháng ở vị trí kế toán, nhưng từ ngày đầu xưởng bắt anh đóng thùng. "
                    "Anh nhiều lần kiến nghị. Anh nghỉ việc không báo trước thì có trái pháp luật không?")
    assert "Anh Minh có cơ sở" in a["answer"] and "nếu công ty" in a["answer"] and "30 ngày" in a["answer"]
    assert {c["article"] for c in a["citations"]} >= {"29", "35", "39"}
