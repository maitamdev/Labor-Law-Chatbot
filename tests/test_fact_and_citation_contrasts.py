"""Closely related facts must select the right entitlement and its actual statutory text."""
import pytest

from app.chat_service import ChatService
from ingestion.cleaner import strip_gazette_signature_details
from rag.chain import VietLaborRAGChain
from rag.claim_condition_guard import check_cross_issue_citation_support
from rag.context_builder import ContextBuilder
from rag.deferred_retriever import DeferredHybridRetriever
from rag.statutory_lookup import LABOR


@pytest.fixture
def service():
    retriever = DeferredHybridRetriever(lambda: pytest.fail("The necessary legal provision is available in the corpus"))
    return ChatService(VietLaborRAGChain(hybrid_retriever=retriever))


def check_evidence(service, reply, *sources):
    assert reply["is_fully_grounded"] and not reply["out_of_scope"]
    cites = {c["chunk_id"]: c for c in reply["citations"]}
    assert set(sources) <= cites.keys()
    for chunk_id, citation in cites.items():
        parents = citation["source_chunk_ids"]
        assert chunk_id in parents
        parts = [service.chain.context_builder._get_chunk_by_id(key)["content"].strip() for key in parents]
        assert citation["excerpt"].split() == strip_gazette_signature_details("\n".join(parts)).split()


@pytest.mark.local_data
@pytest.mark.parametrize(("term", "deadline", "point"), [
    ("xác định thời hạn 11 tháng", "03 ngày làm việc", "c"),
    ("xác định thời hạn đúng 12 tháng", "30 ngày", "b"),
    ("xác định thời hạn đúng 36 tháng", "30 ngày", "b"),
    ("không xác định thời hạn", "45 ngày", "a"),
])
def test_employee_notice_selects_only_applicable_threshold(service, term, deadline, point):
    reply = service.ask(f"Tôi làm việc văn phòng, hợp đồng {term}. Để tự nghỉ việc vì muốn đổi việc, "
                        "bình thường tôi phải báo trước bao lâu?", bypass_cache=True)
    assert deadline in reply["answer"]
    assert [c["chunk_id"] for c in reply["citations"]] == [f"{LABOR}#d35-k1-{point}"]
    check_evidence(service, reply, f"{LABOR}#d35-k1-{point}")


@pytest.mark.local_data
@pytest.mark.parametrize(("relation", "entitlement", "clause"), [
    ("con gái ruột của tôi", "01 ngày hưởng nguyên lương", "k1-b"),
    ("con nuôi của tôi", "01 ngày hưởng nguyên lương", "k1-b"),
    ("con gái của chị ruột tôi", "không đương nhiên được nghỉ", "k3"),
])
def test_guest_at_a_relatives_wedding(service, relation, entitlement, clause):
    reply = service.ask(f"Tôi đi dự lễ cưới của {relation}. Tôi được nghỉ mấy ngày hưởng lương?", bypass_cache=True)
    assert entitlement in reply["answer"]
    assert "03 ngày hưởng nguyên lương" not in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d115-{clause}")


@pytest.mark.local_data
@pytest.mark.parametrize(("period", "conclusion", "clause"), [
    ("hai tuần", "không được thỏa thuận thử việc", "d24-k3"),
    ("đúng một tháng", "nằm trong giới hạn", "d25-k4"),
])
def test_probation_contract_term_is_not_the_proposed_trial(service, period, conclusion, clause):
    reply = service.ask(f"Tôi ký hợp đồng lao động {period}, làm công việc khác không yêu cầu bằng cấp. "
                        "Hai bên có thể thỏa thuận thử việc 6 ngày làm việc không?", bypass_cache=True)
    assert conclusion in reply["answer"] and not reply["needs_clarification"]
    check_evidence(service, reply, f"{LABOR}#{clause}")


@pytest.mark.local_data
def test_shift_day_is_resolved_in_the_same_conversation(service):
    first = service.ask("Tôi tan ca lúc 22 giờ và bắt đầu ca khác lúc 9 giờ. Chưa rõ ngày bắt đầu ca sau. "
                        "Giữa hai ca đã nghỉ đủ chưa?", bypass_cache=True)
    assert first["needs_clarification"] and "thiếu 1 giờ" not in first["answer"]
    reply = service.ask("Sáng hôm sau.", bypass_cache=True)
    assert "11 giờ" in reply["answer"] and "thiếu 1 giờ" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d110")


@pytest.mark.local_data
@pytest.mark.parametrize(("nationality", "conclusion"), [
    ("Việt Nam", "không làm phát sinh quyền nghỉ"),
    ("Hàn Quốc", "1 ngày Quốc khánh"),
    ("Nhật Bản", "đang hỏi ngày Quốc khánh của nước khác"),
])
def test_holiday_is_personal_and_a_reply_can_supply_nationality(service, nationality, conclusion):
    first = service.ask("Tôi làm việc ở Việt Nam cho công ty Hàn Quốc. Tôi có được nghỉ thêm ngày Quốc khánh "
                        "Hàn Quốc không?", bypass_cache=True)
    assert first["needs_clarification"] and "quốc tịch" in first["clarification_question"]
    reply = service.ask(f"Tôi mang quốc tịch {nationality}.", bypass_cache=True)
    assert conclusion in reply["answer"] and not reply["needs_clarification"]
    check_evidence(service, reply, f"{LABOR}#d112-k2")


@pytest.mark.local_data
@pytest.mark.parametrize(("employment", "days", "extra_source"), [
    ("Tôi đã làm đủ 10 năm tại cùng một công ty.", 14, None),
    ("Tôi làm 5 năm ở công ty cũ rồi làm đủ 5 năm ở công ty mới độc lập.", 13, "ND_145_2020#d66-k3"),
    ("Tôi làm 5 năm ở doanh nghiệp nhà nước A, rồi tiếp tục làm đủ 5 năm ở doanh nghiệp nhà nước B.", 14, "ND_145_2020#d66-k3"),
])
def test_service_is_attributed_to_the_correct_employer(service, employment, days, extra_source):
    reply = service.ask(f"{employment} Tôi làm việc trong điều kiện bình thường. Tôi được bao nhiêu ngày phép năm?",
                        bypass_cache=True)
    assert f"{days} ngày làm việc hưởng nguyên lương" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d113-k1", f"{LABOR}#d114", *([extra_source] if extra_source else []))


@pytest.mark.local_data
def test_correct_only_the_leave_amount_that_the_worker_changed(service):
    reply = service.ask("Kỳ này tôi có 14 ngày phép, đã dùng 3 ngày. Tôi đính chính là đã dùng 4,5 ngày. "
                        "Tôi còn bao nhiêu ngày phép?", bypass_cache=True)
    assert "9,5 ngày phép" in reply["answer"] and not reply["needs_clarification"]
    check_evidence(service, reply, f"{LABOR}#d113-k1")


@pytest.mark.local_data
def test_citation_guard_rejects_an_unrelated_payment_article_and_wrong_notice_number():
    builder = ContextBuilder()
    advance = builder._get_chunk_by_id(f"{LABOR}#d101-k1")
    assert check_cross_issue_citation_support("Bạn được nghỉ việc riêng khi con gái của bạn kết hôn.", [advance])
    issue = "Tôi làm việc văn phòng, hợp đồng 11 tháng. Tôi muốn nghỉ việc thì phải báo trước bao lâu?"
    notice = builder._get_chunk_by_id(f"{LABOR}#d35-k1-c")
    assert check_cross_issue_citation_support("Trong trường hợp của bạn, bạn phải báo trước ít nhất 30 ngày.",
                                             [notice], issue_text=issue)
    assert not check_cross_issue_citation_support("Bạn phải báo trước ít nhất 03 ngày làm việc.", [notice], issue_text=issue)
    assert not check_cross_issue_citation_support("Bạn không cần báo trước 30 ngày.", [notice], issue_text=issue)


@pytest.mark.local_data
def test_three_days_off_do_not_satisfy_three_working_days(service):
    reply = service.ask("Tôi ký hợp đồng 8 tháng, làm việc văn phòng. Tôi muốn nghỉ việc và có thể tự chọn báo trước "
                        "3 ngày theo lịch dù cả ba ngày đều là ngày nghỉ hay không?", bypass_cache=True)
    assert "chưa có đủ 03 ngày làm việc" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d35-k1-c")


@pytest.mark.local_data
def test_nationality_and_named_holiday_can_vary_independently(service):
    reply = service.ask("Em là công dân Canada làm việc tại Việt Nam. Em có được nghỉ thêm ngày Quốc khánh của "
                        "nước em không?", bypass_cache=True)
    assert "1 ngày Quốc khánh" in reply["answer"] and not reply["needs_clarification"]
    check_evidence(service, reply, f"{LABOR}#d112-k2")
    reply = service.ask("Tôi là người Việt Nam làm việc ở Việt Nam cho công ty Nhật. Ngoài các ngày lễ Việt Nam, "
                        "tôi có quyền nghỉ thêm ngày Tết cổ truyền Nhật Bản theo luật không?", bypass_cache=True)
    assert "không làm phát sinh quyền nghỉ hưởng nguyên lương vào ngày Tết cổ truyền" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d112-k2")


@pytest.mark.local_data
def test_unknown_leave_credit_is_not_replaced_by_the_statutory_baseline(service):
    initial = service.ask("Cùng một kỳ phép, em đã dùng 2 ngày nhưng chưa biết tổng số ngày công ty ghi nhận. "
                          "Em còn chính xác mấy ngày phép?", bypass_cache=True)
    assert initial["needs_clarification"] and "tổng số ngày" in initial["clarification_question"]
    assert "10 ngày" not in initial["answer"] and not initial["citations"]
    final = service.ask("Công ty đã xác nhận tổng cộng là 13 ngày phép cho kỳ này.", bypass_cache=True)
    assert "11 ngày phép" in final["answer"] and not final["needs_clarification"]
    check_evidence(service, final, f"{LABOR}#d113-k1")


@pytest.mark.local_data
@pytest.mark.parametrize(("hours", "minutes", "conclusion"), [(6, 20, "thiếu 10 phút"), (8, 30, "đã được nghỉ đủ")])
def test_reported_day_shift_gets_an_applied_conclusion(service, hours, minutes, conclusion):
    reply = service.ask(f"Em làm đúng {hours} giờ ban ngày ở xưởng, chỉ được nghỉ giữa ca {minutes} phút liên tục. "
                        "Như vậy đủ chưa?", bypass_cache=True)
    assert conclusion in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d109-k1", "ND_145_2020#d64-k1")


@pytest.mark.local_data
@pytest.mark.parametrize(("salary", "minimum"), [("8.000.000", "6.800.000"), ("12.000.000", "10.200.000")])
def test_probation_floor_uses_the_jobs_monthly_salary(service, salary, minimum):
    reply = service.ask(f"Công việc có mức lương {salary} đồng/tháng. Nếu hai bên thỏa thuận thử việc thì "
                        "tiền lương thấp nhất mỗi tháng em phải được trả là bao nhiêu?", bypass_cache=True)
    assert minimum + " đồng/tháng" in reply["answer"] and "85%" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d26")


@pytest.mark.local_data
def test_two_contract_questions_bind_two_independent_terms(service):
    reply = service.ask("Công ty có thể ký hợp đồng xác định thời hạn 48 tháng với nhân viên văn phòng không? "
                        "Nếu chỉ ký hợp đồng 3 tuần thì có được thử việc không?", bypass_cache=True)
    assert all(x in reply["answer"] for x in ("48 tháng", "36 tháng", "không được thỏa thuận thử việc"))
    assert len(reply["findings"]) == 2
    assert [{c["chunk_id"] for c in f["citations"]} for f in reply["findings"]] == [
        {f"{LABOR}#d20-k1-b"}, {f"{LABOR}#d24-k3"},
    ]
    check_evidence(service, reply, f"{LABOR}#d20-k1-b", f"{LABOR}#d24-k3")


@pytest.mark.local_data
def test_deposit_and_original_qualification_are_separate_obligations(service):
    reply = service.ask("Xưởng may bảo em nộp bản chính bằng tốt nghiệp và đặt cọc 3 triệu mới cho ký HĐLĐ. "
                        "Họ được yêu cầu cả hai việc đó không?", bypass_cache=True)
    assert "từ chối giao bản chính" in reply["answer"] and "từ chối đặt cọc" in reply["answer"]
    assert {c["chunk_id"] for c in reply["citations"]} == {f"{LABOR}#d17-k1", f"{LABOR}#d17-k2"}
    check_evidence(service, reply, f"{LABOR}#d17-k1", f"{LABOR}#d17-k2")


@pytest.mark.local_data
@pytest.mark.parametrize(("balance", "used", "left"), [(15, 4, "10,5"), (18, 6, "11,5")])
def test_opening_ledger_and_half_day_are_separate_facts(service, balance, used, left):
    q = f"Sổ phép của em đầu kỳ có {balance} ngày. Em đã nghỉ {used} ngày rưỡi trong kỳ đó. Em còn lại mấy ngày phép?"
    reply = service.ask(q, bypass_cache=True)
    assert left + " ngày phép" in reply["answer"] and not reply["needs_clarification"]
    check_evidence(service, reply, f"{LABOR}#d113-k1")


@pytest.mark.local_data
@pytest.mark.parametrize(("pay", "result"), [("9", "thiếu 1.200.000"), ("10,2", "đạt sàn"), ("11", "đạt sàn")])
def test_monthly_trial_offer_uses_actual_gap(service, pay, result):
    reply = service.ask("Lương chính thức của vị trí này là 12 triệu/tháng. "
                        f"Cty cho em thử việc ăn {pay} triệu một tháng. Như vậy đủ chưa, còn thiếu bao nhiêu?", bypass_cache=True)
    assert result in reply["answer"] and "10.200.000" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d26")


@pytest.mark.local_data
@pytest.mark.parametrize(("start", "end", "fact"), [("22h", "7h", "thiếu 3 giờ"), ("19h30", "7h30", "đã đạt")])
def test_clock_times_for_two_consecutive_days(service, start, end, fact):
    reply = service.ask(f"Hôm qua em ra ca lúc {start}, nay {end} sáng đã phải vào ca khác. Em được nghỉ đủ chưa?", bypass_cache=True)
    assert fact in reply["answer"] and "12 giờ" in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d110")


@pytest.mark.local_data
@pytest.mark.parametrize(("days", "conclusion", "point"), [(29, "vẫn còn", "a"), (30, "vẫn còn", "a"), (31, "đã trở thành", "b")])
def test_unsigned_expired_fixed_term_applies_calendar_days(service, days, conclusion, point):
    reply = service.ask("HĐ 18 tháng hết hạn rồi. "
                        f"Em vẫn đi làm suốt {days} ngày kể từ ngày hết hạn, công ty chưa ký lại. Hợp đồng giờ là loại nào?", bypass_cache=True)
    assert conclusion in reply["answer"] and str(days) in reply["answer"]
    check_evidence(service, reply, f"{LABOR}#d20-k2-{point}")


@pytest.mark.local_data
def test_unexplained_job_change_does_not_establish_employee_liability(service):
    q = ("Hợp đồng ghi tôi làm kế toán nhưng thực tế quản đốc bắt tôi đóng hàng. Sau ba tháng tôi nghỉ hẳn. "
         "Tôi có phải bồi thường vì không báo trước không?")
    reply = service.ask(q, bypass_cache=True)
    assert "nếu công ty" in reply["answer"].lower() and "nửa tháng" in reply["answer"]
    assert "số ngày làm việc thực tế" in reply["answer"]
    check_evidence(service, reply, *(f"{LABOR}#{part}" for part in ("d35-k2-a", "d29-k1", "d29-k2", "d39", "d40-k2")))
    employer_clause = service.chain.context_builder._get_chunk_by_id(f"{LABOR}#d36-k1")
    employee_clause = service.chain.context_builder._get_chunk_by_id(f"{LABOR}#d35-k2-a")
    assert service.chain._eligible_candidates([employer_clause, employee_clause], q) == [employee_clause]
    assert check_cross_issue_citation_support("Em không phải bồi thường vì không báo trước.", [employer_clause], issue_text=q)


@pytest.mark.local_data
def test_employer_termination_and_temporary_absence_keep_distinct_actors(service):
    from rag.query_processor import contrasting_job_assignments, employee_initiates_exit
    from rag.statutory_lookup import reassignment_resignation_topic
    mixed = ("Hợp đồng ghi em làm thủ kho nhưng xưởng chỉ cho đóng hàng. Xưởng cho em nghỉ việc "
             "mà không báo trước. Em có phải bồi thường không?")
    assert reassignment_resignation_topic(mixed) is None
    assert not employee_initiates_exit(mixed)
    assert not employee_initiates_exit("Em nghỉ luôn tuần này để chăm con. Có phải báo trước không?")
    assert not contrasting_job_assignments("Hợp đồng ghi em làm kế toán nhưng xưởng chỉ cho em làm kế toán buổi sáng.")
    employer = service.chain.context_builder._get_chunk_by_id(f"{LABOR}#d36-k1")
    assert service.chain._eligible_candidates([employer], mixed) == [employer]


def test_ambiguous_amounts_are_not_computed(service):
    from rag.leave_ledger import leave_balance
    from rag.statutory_lookup import probation_wage_floor
    for q in ("Đầu kỳ em có 15 ngày công tác. Em đã dùng 4 ngày phép. Em còn lại mấy ngày phép?",
              "Sổ phép của em đầu kỳ có khoảng 15 ngày. Em đã dùng 4 ngày phép. Em còn lại mấy ngày phép?"):
        reply = leave_balance(q)
        assert reply and reply[0] is None and reply[1]
    for subject in ("phụ cấp thử việc", "lương thử việc của đồng nghiệp"):
        q = f"Lương chính thức là 12 triệu/tháng. Công ty trả 9 triệu một tháng cho {subject}. Mức đó đủ chưa?"
        assert probation_wage_floor(q, service.chain.context_builder) is None


@pytest.mark.local_data
def test_week_as_wedding_date_does_not_select_weekly_rest(service):
    q = "Em đi làm được 4 tháng, tuần tới chính em kết hôn. Em được nghỉ mấy ngày hưởng nguyên lương?"
    result = service.ask(q, bypass_cache=True)
    assert "03 ngày hưởng nguyên lương" in result["answer"]
    assert [c["chunk_id"] for c in result["citations"]] == [f"{LABOR}#d115-k1-a"]
    check_evidence(service, result, f"{LABOR}#d115-k1-a")


@pytest.mark.local_data
def test_short_contract_distinguishes_its_term_from_the_trial_days(service):
    q = "Em ký hợp đồng lao động chỉ 20 ngày. Cửa hàng còn được cho em thử việc 6 ngày đầu không?"
    result = service.ask(q, bypass_cache=True)
    assert "không được thỏa thuận thử việc" in result["answer"]
    assert [c["chunk_id"] for c in result["citations"]] == [f"{LABOR}#d24-k3"]
    check_evidence(service, result, f"{LABOR}#d24-k3")


@pytest.mark.local_data
def test_overtime_consent_from_a_description_of_work_after_shift(service):
    result = service.ask("Xưởng có đơn hàng gấp nên bắt em ở lại thêm hai tiếng sau giờ làm. "
                         "Em không đồng ý thì vẫn phải ở lại hả?", bypass_cache=True)
    assert "quyền từ chối" in result["answer"] and "Điều 108" in result["answer"]
    check_evidence(service, result, f"{LABOR}#d107-k2-a", f"{LABOR}#d108-k1", f"{LABOR}#d108-k2")


@pytest.mark.local_data
@pytest.mark.parametrize(("years", "days"), [(9, 13), (10, 14)])
def test_annual_frequency_does_not_change_employer(service, years, days):
    q = (f"Tôi làm việc trong điều kiện bình thường, đã làm tròn {years} năm cho cùng một công ty. "
         "Mỗi năm tôi có bao nhiêu ngày phép?")
    result = service.ask(q, bypass_cache=True)
    assert f"{days} ngày làm việc hưởng nguyên lương" in result["answer"]
    check_evidence(service, result, f"{LABOR}#d114", f"{LABOR}#d113-k1")
