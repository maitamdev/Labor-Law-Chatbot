"""Paired cases differ only in the legal condition that selects the rate."""
from types import SimpleNamespace

import pytest

from app.chat_service import ChatService
from rag.calculation_inputs import parse_overtime_day_type
from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.output_validator import check_entailment_and_numbers
from rag.overtime_rates import daytime_overtime_rate, overtime_lookup, source_day_floors


@pytest.fixture
def service():
    def unexpected(*args, **kwargs):
        pytest.fail("A complete source lookup or wage calculation should not call a model")

    retriever = SimpleNamespace(bm25_retriever=SimpleNamespace(), retrieve=unexpected)
    return ChatService(VietLaborRAGChain(hybrid_retriever=retriever, llm_manager=SimpleNamespace(get_llm=unexpected)))


@pytest.mark.local_data
@pytest.mark.parametrize("description,point,total", [
    ("ngày nghỉ bù do ngày lễ trùng ngày nghỉ hằng tuần", "b", "200.000"),
    ("chính ngày lễ trùng với ngày nghỉ hàng tuần", "c", "300.000"),
    ("ngày nghỉ bù vì ngày nghỉ hằng tuần trùng với ngày nghỉ lễ", "b", "200.000"),
])
def test_coincident_days_use_the_correct_wage_and_source(service, description, point, total):
    q = f"Lương giờ 50.000 đồng, tôi làm thêm 2 giờ ban ngày vào {description}. Tính tiền làm thêm."
    reply = service.ask(q)
    assert reply["is_fully_grounded"] and f"{total} đồng" in reply["answer"]
    ids = {c["chunk_id"] for c in reply["citations"]}
    assert {"ND_145_2020#d55-k3", f"VBHN_18_2026#d98-k1-{point}"} <= ids
    assert not any(cid.startswith("ND_145_2020#d57") for cid in ids)


@pytest.mark.parametrize("text,expected", [
    ("Ngày lễ trùng vào ngày nghỉ hằng tuần. Hôm sau tôi làm thêm vào ngày nghỉ bù.", "weekly_off"),
    ("Làm thêm vào chính ngày lễ trùng ngày nghỉ hằng tuần, sau đó tôi được nghỉ bù.", "holiday"),
    ("Tôi làm thêm vào ngày nghỉ có hưởng lương.", "holiday"),
    ("Làm thêm vào ngày nghỉ bù theo lịch đổi ca của công ty.", None),
    ("Tháng trước có ngày lễ. Hôm nay tôi tăng ca vào ngày làm việc bình thường.", "normal"),
    ("Tôi làm thêm vào ngày thường và ngày lễ, tổng cộng 4 giờ.", None),
    ("Tôi tăng ca ngày thường; tôi cũng tăng ca ngày nghỉ hằng tuần.", None),
    ("Làm thêm Chủ nhật; ngày nghỉ hằng tuần của tôi là thứ Tư.", None),
    ("Tôi tăng ca vào ngày nghỉ bù, không phải ngày nghỉ bù vì ngày lễ trùng ngày nghỉ hằng tuần.", None),
    ("Tôi làm thêm vào ngày lễ (không phải vào ngày nghỉ bù).", "holiday"),
    ("Tôi làm thêm ngày thường, không phải ngày lễ.", "normal"),
])
def test_day_of_work_is_separate_from_context_and_schedule(text, expected):
    assert parse_overtime_day_type(text) == expected


@pytest.mark.local_data
@pytest.mark.parametrize("question,point,rate", [
    ("Làm thêm ban ngày vào ngày nghỉ hàng tuần được trả bao nhiêu phần trăm?", "b", "200%"),
    ("Tăng ca ngày thường thì được trả tối thiểu 300% đúng không?", "a", "150%"),
    ("Công ty trả 150% lương cho giờ làm thêm ban ngày vào ngày lễ. Như vậy có đúng không?", "c", "300%"),
    ("Làm thêm vào ngày nghỉ bù do ngày lễ trùng ngày nghỉ hằng tuần được bao nhiêu phần trăm?", "b", "200%"),
    ("Người lao động làm thêm giờ vào ngày nghỉ bù khi ngày lễ trùng vào ngày nghỉ hằng tuần thì tiền lương "
     "làm thêm giờ được tính theo tỷ lệ của ngày nào?", "b", "200%"),
])
def test_rate_questions_read_the_matching_point(service, question, point, rate):
    reply = service.ask(question)
    ids = {c["chunk_id"] for c in reply["citations"]}
    assert reply["is_fully_grounded"] and rate in reply["answer"]
    assert f"VBHN_18_2026#d98-k1-{point}" in ids
    assert not any(i.startswith("VBHN_18_2026#d111-k1") for i in ids)
    assert "24 giờ liên tục" not in reply["answer"]


@pytest.mark.local_data
def test_weekend_rate_is_conditional_on_the_schedule(service):
    reply = service.ask("Tăng ca ban ngày vào Chủ nhật có mặc định được 200% không?")
    assert all(word in reply["answer"] for word in ("150%", "200%", "300%", "nội quy"))
    assert "VBHN_18_2026#d111-k2" in {c["chunk_id"] for c in reply["citations"]}


@pytest.mark.local_data
@pytest.mark.parametrize("day,rate,point", [
    ("ngày làm việc bình thường", "150%", "a"),
    ("ngày nghỉ hằng tuần", "200%", "b"),
    ("ngày lễ", "300%", "c"),
])
def test_employer_payment_rate_is_specific_to_the_day(service, day, rate, point):
    question = (f"Tiền lương làm thêm giờ vào ban ngày của {day} được người sử dụng lao động "
                "chi trả với tỷ lệ ít nhất là bao nhiêu phần trăm?")
    reply = service.ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and rate in reply["answer"]
    assert all(other not in reply["answer"] for other in {"150%", "200%", "300%"} - {rate})
    assert {c["chunk_id"] for c in reply["citations"]} == {f"VBHN_18_2026#d98-k1-{point}"}


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Công ty có được quy đổi giờ làm thêm thành giờ nghỉ bù thay cho việc thanh toán tiền lương không?",
    "Tôi đã tăng ca, công ty cho nghỉ bù thì có phải trả tiền tăng ca nữa không?",
])
def test_rest_does_not_discharge_overtime_pay(service, question):
    reply = service.ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and "vẫn phải trả tiền" in reply["answer"].split(".")[0]
    assert "nghỉ bù" in reply["answer"] and "150%" not in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d98-k1"}


@pytest.mark.local_data
@pytest.mark.parametrize("day,rate,point", [
    ("ngày làm việc bình thường", "150%", "a"),
    ("ngày nghỉ hằng tuần", "200%", "b"),
    ("ngày lễ", "300%", "c"),
])
def test_piecework_uses_product_unit_price_and_only_the_applicable_day(service, day, rate, point):
    question = (f"Người lao động hưởng lương theo sản phẩm khi làm thêm giờ vào ban ngày của {day} "
                "thì đơn giá tiền lương sản phẩm làm thêm được tính như thế nào?")
    reply = service.ask(question, bypass_cache=True)
    assert reply["is_fully_grounded"] and rate in reply["answer"]
    assert all(other not in reply["answer"] for other in {"150%", "200%", "300%"} - {rate})
    assert "đơn giá tiền lương sản phẩm" in reply["answer"] and "số sản phẩm làm thêm" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"ND_145_2020#d55-k2", f"VBHN_18_2026#d98-k1-{point}"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,first,second", [
    ("Tiền lương làm thêm ban ngày vào ngày nghỉ hằng tuần được trả bao nhiêu phần trăm, "
     "và công ty có quyền bắt buộc tôi tăng ca không?", "Tiền lương", "Quyền từ chối"),
    ("Tôi có quyền từ chối tăng ca không? Làm thêm ngày nghỉ hằng tuần được bao nhiêu phần trăm?",
     "Quyền từ chối", "Tiền lương"),
])
def test_rate_and_consent_answer_both_issues_in_order(service, question, first, second):
    reply = service.ask(question)
    answer = reply["answer"]
    assert f"1. {first}" in answer and f"2. {second}" in answer
    assert "200%" in answer and "khi bạn đồng ý" in answer and "sức khỏe" in answer
    assert {"VBHN_18_2026#d98-k1-b", "VBHN_18_2026#d107-k2-a", "VBHN_18_2026#d108-k2"} <= {
        c["chunk_id"] for c in reply["citations"]
    }


@pytest.mark.local_data
@pytest.mark.parametrize("question", [
    "Tôi có quyền từ chối tăng ca không?",
    "Tôi có bắt buộc phải tăng ca không?",
    "Quyền từ chối làm thêm",
    "Công ty có được ép buộc nhân viên tăng ca không và quyền từ chối làm thêm giờ?",
])
def test_consent_leads_with_the_rule_and_separates_both_exceptions(service, question):
    result = service.ask(question, bypass_cache=True)
    opening, _, exceptions = result["answer"].partition("\n\n1. ")
    assert opening.startswith("**Thông thường, bạn có quyền từ chối tăng ca.**")
    assert "giao hàng gấp" in opening and "khi bạn đồng ý" in opening
    defence, _, emergency = exceptions.partition("\n2. ")
    assert "lệnh động viên hoặc huy động" in defence and "quốc phòng, an ninh" in defence
    assert "tính mạng hoặc tài sản" in emergency and "Bạn vẫn được từ chối" in emergency and "sức khỏe" in emergency
    assert {c["chunk_id"] for c in result["citations"]} == {
        "VBHN_18_2026#d107-k2-a", "VBHN_18_2026#d108", "VBHN_18_2026#d108-k1", "VBHN_18_2026#d108-k2",
    }


def test_consent_shortcut_preserves_personal_conditions(service):
    question = "Tôi đang mang thai, công ty có được bắt tôi tăng ca không?"
    assert overtime_lookup(question, service.chain.context_builder) is None


@pytest.mark.local_data
@pytest.mark.parametrize("facts,activity", [
    ("Lao động nữ đang trong thời gian nuôi con dưới 12 tháng tuổi", "làm thêm giờ"),
    ("Tôi đang nuôi con 8 tháng", "đi công tác xa"),
    ("Con tôi chưa đủ một tuổi, tôi", "làm việc ban đêm"),
])
def test_parent_of_infant_gets_the_specific_consent_provision(service, facts, activity):
    reply = service.ask(f"{facts} có được phép {activity} theo yêu cầu của công ty không?", bypass_cache=True)
    assert reply["is_fully_grounded"] and f"{activity} nếu bạn đồng ý" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d137-k1-b"}


def test_parental_scheduling_does_not_infer_or_extend_child_age():
    from rag.conversational import fold_vietnamese
    from rag.employee_questions import nursing_child_scheduling
    for question in ("Con tôi đã 13 tháng, tôi phải tăng ca không?",
                     "Tôi không nuôi con dưới 12 tháng, công ty được ép tăng ca không?",
                     "Tôi nuôi con 8 tháng, lương làm thêm giờ bao nhiêu?"):
        assert nursing_child_scheduling(question, fold_vietnamese(question)) is None


@pytest.mark.local_data
def test_disabled_workers_overtime_is_conditional_on_the_workers_consent(service):
    reply = service.ask("Người khuyết tật suy giảm khả năng lao động từ 51 phần trăm trở lên có được bố trí làm thêm không?",
                        bypass_cache=True)
    assert reply["is_fully_grounded"] and "chính người lao động đồng ý" in reply["answer"]
    assert all(word in reply["answer"] for word in ("nhẹ", "51%", "đặc biệt nặng", "từ chối"))
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d160-k1"}


@pytest.mark.local_data
def test_clock_window_to_calculate_night_wages_does_not_request_overtime_rates(service):
    from rag.legal_issue_parser import LegalIssueParser
    q = "Khoảng thời gian nào trong ngày được quy định là giờ làm việc ban đêm để làm cơ sở tính tiền lương?"
    reply = service.ask(q, bypass_cache=True)
    assert reply["is_fully_grounded"] and "22 giờ" in reply["answer"] and "6 giờ sáng" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {"VBHN_18_2026#d106"}
    assert "night_work_hours" in LegalIssueParser().parse(q).qualifiers


@pytest.mark.local_data
def test_night_premium_is_direct_when_no_overtime_is_asserted(service):
    q = "Khi làm việc vào ban đêm tôi được công ty trả thêm phụ cấp ít nhất bao nhiêu phần trăm so với làm việc ban ngày?"
    r = service.ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "trả thêm ít nhất 30%" in r["answer"].split(".")[0]
    assert "150%" not in r["answer"] and {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d98-k2"}


@pytest.mark.local_data
def test_ordinary_night_piecework_uses_the_product_price_and_count(service):
    q = "Tôi hưởng lương theo sản phẩm, khi làm việc ban đêm thì đơn giá sản phẩm cộng thêm bao nhiêu phần trăm?"
    r = service.ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "cộng thêm ít nhất 30% đơn giá sản phẩm" in r["answer"]
    assert "số sản phẩm làm vào ban đêm" in r["answer"] and {c["chunk_id"] for c in r["citations"]} == {
        "VBHN_18_2026#d98-k2", "ND_145_2020#d56-k2",
    }


@pytest.mark.local_data
def test_night_overtime_premium_base_is_not_a_request_to_calculate_money(service):
    q = "Khi tính tiền lương làm thêm giờ vào ban đêm, khoản trả thêm 20 phần trăm tính trên mức lương nào?"
    reply = service.ask(q, bypass_cache=True)
    assert reply["is_fully_grounded"] and not reply["needs_clarification"]
    assert "ban ngày" in reply["answer"] and all(n in reply["answer"] for n in ("100%", "150%", "200%", "300%"))
    assert {c["chunk_id"] for c in reply["citations"]} >= {"VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b1"}


@pytest.mark.local_data
@pytest.mark.parametrize("prior,used,excluded", [("không", "100%", "150%"), ("đã", "150%", "100%")])
def test_night_premium_wage_base_uses_the_prior_daytime_fact(service, prior, used, excluded):
    q = f"Tôi {prior} làm thêm giờ vào ban ngày. Khi làm thêm vào ban đêm, khoản 20% tính trên cơ sở nào?"
    reply = service.ask(q, bypass_cache=True)
    assert reply["is_fully_grounded"] and used in reply["answer"] and excluded not in reply["answer"]
    assert "200%" in reply["answer"] and "300%" in reply["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("day,prior,totals,detail", [
    ("ngày làm việc bình thường", "", ["200%", "210%"], "b1"),
    ("ngày thường", "Trước đó tôi không tăng ca ban ngày.", ["200%"], "b1"),
    ("ngày thường", "Trước đó tôi đã tăng ca ban ngày.", ["210%"], "b1"),
    ("ngày nghỉ hằng tuần", "", ["270%"], "b2"),
    ("ngày lễ", "", ["390%"], "b3"),
])
def test_night_overtime_total_is_computed_with_the_known_day_facts(service, day, prior, totals, detail):
    q = f"{prior} Tôi làm thêm giờ vào ban đêm của {day} thì tổng tiền lương ít nhất bao nhiêu phần trăm?"
    reply = service.ask(q.strip(), bypass_cache=True)
    assert reply["is_fully_grounded"] and all(f"**{total}**" in reply["answer"] for total in totals)
    assert {c["chunk_id"] for c in reply["citations"]} >= {"VBHN_18_2026#d98-k3", f"ND_145_2020#d57-k1-{detail}"}
    if len(totals) == 1 and day == "ngày thường":
        assert ("**210%**" in reply["answer"]) == (totals == ["210%"])


@pytest.mark.local_data
@pytest.mark.parametrize("who,expected,clauses", [
    ("người chưa đủ 15 tuổi", "không được làm thêm", [1]),
    ("nhân viên 16 tuổi", "nghề, công việc thuộc danh mục", [2]),
    ("người chưa thành niên", "20 giờ mỗi tuần", [1, 2]),
])
def test_age_specific_overtime_rules_are_kept_together(service, who, expected, clauses):
    q = f"Theo luật, {who} được làm thêm tối đa mấy giờ, kể cả trong trường hợp đặc biệt?"
    reply = service.ask(q, bypass_cache=True)
    assert reply["is_fully_grounded"] and expected in reply["answer"]
    sources = {f"VBHN_18_2026#d146-k{i}" for i in clauses}
    if 2 in clauses:
        sources.add("TT_09_2020#d10")
        assert "Phụ lục V" in reply["answer"] and "40 giờ mỗi tuần" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == sources


@pytest.mark.local_data
def test_delivery_deadline_applies_the_consent_rule_to_this_order(service):
    reply = service.ask("Công ty có quyền ép tôi tăng ca để kịp giao hàng không?", bypass_cache=True)
    assert "Bạn có quyền từ chối tăng ca để kịp giao hàng" in reply["answer"].split(".")[0]
    assert "1. " in reply["answer"] and "2. " in reply["answer"] and "sức khỏe" in reply["answer"]
    assert {c["article"] for c in reply["citations"]} == {"107", "108"}
    assert overtime_lookup("Công ty ép tăng ca để giao hàng cứu trợ sau bão, có được từ chối không?",
                           service.chain.context_builder) is None


def test_rate_is_read_from_the_applicable_point(monkeypatch):
    from rag import overtime_rates
    cid = "VBHN_18_2026#d98-k1-b"
    block = SimpleNamespace(chunk_id=cid, content="b) Vào ngày nghỉ hằng tuần, ít nhất bằng 215%;")
    monkeypatch.setattr(overtime_rates, "complete_topic_context",
                        lambda *args: SimpleNamespace(evidence_blocks=[block]))
    topic = daytime_overtime_rate("Làm thêm ngày nghỉ hằng tuần được bao nhiêu phần trăm?", None)
    assert "215%" in topic.guide and "200%" not in topic.guide


@pytest.mark.local_data
def test_decree_formula_reads_event_day_after_wage_basis():
    builder = ContextBuilder()
    clause = builder._get_chunk_by_id("ND_145_2020#d55-k1")
    source = builder.build_context([clause], expand_siblings=False, enforce_statutory_bridge=False).evidence_blocks[0].content
    assert source_day_floors(source) == {"normal": {150}, "weekly_off": {200}, "holiday": {300}}


@pytest.mark.local_data
@pytest.mark.parametrize("claim,valid", [
    ("Vào ngày thường, lương làm thêm ít nhất bằng 300%.", False),
    ("Làm thêm vào ngày lễ được trả tối thiểu 150%.", False),
    ("Tiền làm thêm được trả ít nhất 200% vào ngày thường.", False),
    ("Lương làm thêm ngày nghỉ hàng tuần tối thiểu là 200%.", True),
    ("Làm thêm ngày lễ được trả ít nhất bằng 300% lương của ngày làm việc bình thường.", True),
    ("Hợp đồng của bạn cam kết trả ít nhất 300% khi làm thêm ngày thường.", True),
    ("Công ty đã trả 150% cho giờ làm thêm ngày lễ. Mức sàn của ngày lễ là 300%.", True),
])
def test_one_points_rate_does_not_establish_another_points_floor(claim, valid):
    builder = ContextBuilder()
    clause = builder._get_chunk_by_id("VBHN_18_2026#d98-k1")
    source = builder.build_context([clause], enforce_statutory_bridge=False).evidence_blocks[0].content
    error, _ = check_entailment_and_numbers(claim, [source], [claim])
    assert (error is None) == valid
