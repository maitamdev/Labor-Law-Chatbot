import pytest

from app.chat_service import ChatService
from rag.chain import VietLaborRAGChain
from rag.deferred_retriever import DeferredHybridRetriever
from rag.leave_ledger import leave_balance
from rag.shift_rest import shift_rest_topics
from rag.statutory_lookup import lookup_topic


@pytest.fixture
def service(monkeypatch):
    monkeypatch.setenv("VIETLABOR_ANSWER_CACHE", "0")

    def unexpected_search():
        pytest.fail("These questions have complete provisions in the local corpus.")

    return ChatService(VietLaborRAGChain(hybrid_retriever=DeferredHybridRetriever(unexpected_search)))


@pytest.mark.local_data
@pytest.mark.parametrize(("query", "minimum"), [
    ("Tôi làm ca 8 tiếng ban ngày thì giữa ca phải được nghỉ ít nhất bao nhiêu phút?", 30),
    ("Tôi làm ca 8 giờ, trong đó có 2 giờ làm ban đêm. Tôi được nghỉ giữa ca bao lâu?", 30),
    ("Tôi làm ca 6 giờ, trong đó có 3 giờ làm ban đêm. Tôi được nghỉ giữa ca bao lâu?", 45),
    ("Ca của tôi từ 19h00 đến 01h00 hôm sau. Tôi được nghỉ giữa ca mấy phút?", 45),
    ("Ca của tôi từ 17h00 đến 00h30. Tôi được nghỉ giữa ca mấy phút?", 30),
    ("Tôi làm ca từ 10 giờ tối đến 6 giờ sáng. Tôi được nghỉ giữa giờ bao lâu?", 45),
    ("Tôi làm ca từ 1 giờ đêm đến 8 giờ sáng. Nghỉ giữa giờ bao lâu?", 45),
])
def test_mid_shift_uses_real_night_hours_and_verified_provisions(service, query, minimum):
    response = service.ask(query, bypass_cache=True)
    assert f"ít nhất {minimum} phút liên tục" in response["answer"]
    assert {c["article"] for c in response["citations"]} == {"109", "64"}
    assert not response["needs_clarification"]


@pytest.mark.local_data
def test_short_unspecified_night_shift_does_not_get_an_unconditional_45_minutes(service):
    q = "Làm việc vào ban đêm thì thời gian nghỉ giữa giờ tối thiểu là bao nhiêu phút?"
    reply = service.ask(q, bypass_cache=True)
    opening = reply["answer"].split(".")[0]
    assert all(text in opening for text in ("ít nhất 45 phút liên tục", "từ 6 giờ", "ít nhất 3 giờ"))
    assert "dưới 3 giờ" in reply["answer"] and {c["article"] for c in reply["citations"]} == {"109", "64", "106"}


@pytest.mark.local_data
def test_shift_comparisons_survive_correction_with_separate_sources(service):
    question = ("Tôi làm ca từ 22h đến 6h. Tôi chỉ được nghỉ giữa ca 20 phút, "
                "rồi 8 giờ sau bắt đầu ca khác. Thời gian nghỉ giữa ca và nghỉ chuyển ca đã đủ chưa?")
    p = service.ask(question)
    assert [set(c["article"] for c in f["citations"]) for f in p["findings"]] == [{"109", "64"}, {"110"}]
    assert all(c["chunk_id"] != "ND_145_2020#d64-k3" for c in p["citations"])
    assert "thiếu 25 phút" in p["findings"][0]["text"] and "thiếu 4 giờ" in p["findings"][1]["text"]
    p = service.ask("Nếu nghỉ giữa ca 45 phút chia thành 3 lần, còn khoảng nghỉ giữa hai ca vẫn chỉ 8 giờ thì sao?")
    assert "một lần nghỉ liên tục đủ 45 phút" in p["findings"][0]["text"]
    assert "thiếu 4 giờ" in p["findings"][1]["text"]
    p = service.ask("Còn nếu đổi sang ca ban ngày và được nghỉ giữa ca 35 phút thì sao?")
    assert "ít nhất 30 phút" in p["answer"] and "nghỉ đủ" in p["answer"]
    assert "45 phút" not in p["answer"] and "12 giờ" not in p["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize(("query", "outcome"), [
    ("Thời gian nghỉ giữa hai ca làm việc tối thiểu bao nhiêu giờ?", "ít nhất 12 giờ"),
    ("Người lao động làm việc theo ca, thời gian nghỉ ngơi ít nhất giữa hai ca làm việc liền kề là bao nhiêu giờ?", "ít nhất 12 giờ"),
    ("Hai ca làm việc liên tiếp của cùng một người phải cách nhau bao nhiêu giờ?", "ít nhất 12 giờ"),
    ("Tôi được nghỉ giữa hai ca 11 giờ 30 phút trước khi chuyển sang ca khác. Như vậy đủ chưa?", "thiếu 30 phút"),
    ("Khi chuyển sang ca làm việc khác, giữa hai ca tôi chỉ được nghỉ 12 giờ. Có đủ chưa?", "đạt mức tối thiểu"),
])
def test_change_of_shift_is_not_weekly_hours(service, query, outcome):
    result = service.ask(query)
    assert outcome in result["answer"] and "48 giờ" not in result["answer"]
    assert {c["article"] for c in result["citations"]} == {"110"}


@pytest.mark.local_data
def test_short_shift_and_paid_break_have_their_own_conditions(service):
    short = service.ask("Tôi làm ca 5 tiếng ban ngày, nghỉ giữa ca bao lâu?")
    assert "trong ngày" in short["answer"] and "ngắn hơn 6 giờ" in short["answer"]
    paid = service.ask("Nghỉ giữa ca có được tính vào giờ làm việc không?")
    assert {"109", "63", "64"} <= {c["article"] for c in paid["citations"]}
    assert "giờ làm việc có hưởng lương" in paid["answer"] and "ND_145_2020#d58-k1" in {c["chunk_id"] for c in paid["citations"]}
    assert "chuyển tiếp" in paid["answer"] and "không quá 45 phút" in paid["answer"]
    assert not shift_rest_topics("Công ty không cho nghỉ giữa ca, tôi muốn hỏi mức xử phạt thế nào?")
    assert lookup_topic("Nghỉ chuyển ca làm việc bao nhiêu giờ?") is None


@pytest.mark.local_data
def test_interrupted_schedule_pay_question_is_answered_before_break_duration(service):
    q = "Tôi làm theo giờ hành chính bị gián đoạn. Thời gian nghỉ giữa giờ có được tính là giờ làm việc hưởng lương không?"
    reply = service.ask(q, bypass_cache=True)
    assert "không mặc nhiên" in reply["answer"].split(".")[0] and "thỏa thuận" in reply["answer"]
    ids = {c["chunk_id"] for c in reply["citations"]}
    assert {"ND_145_2020#d64-k2", "ND_145_2020#d64-k4"} <= ids and "VBHN_18_2026#d106" not in ids


@pytest.mark.local_data
def test_criteria_for_continuous_shifts_are_three_numbered_conditions(service):
    r = service.ask("Tiêu chí nào để xác định ca liên tục khi tính lương cho thời gian nghỉ giữa ca?", bypass_cache=True)
    assert all(t in r["answer"] for t in ("1. Trong 24 giờ", "2. Ca làm việc", "3. Thời gian chuyển tiếp"))
    assert {c["article"] for c in r["citations"]} == {"109", "63"}


@pytest.mark.local_data
@pytest.mark.parametrize("holiday,days,point", [("Tết Nguyên đán", 5, "b"), ("Tết Dương lịch", 1, "a"),
                                                ("Quốc khánh", 2, "đ")])
def test_holiday_count_only_returns_the_holiday_requested(service, holiday, days, point):
    r = service.ask(f"Người lao động được nghỉ hưởng nguyên lương dịp {holiday} bao nhiêu ngày?", bypass_cache=True)
    assert r["is_fully_grounded"] and f"{days} ngày hưởng nguyên lương" in r["answer"]
    ids = {f"VBHN_18_2026#d112-k1-{point}"}
    if point in {"b", "đ"}:
        ids.add("VBHN_18_2026#d112-k3")
        assert "Thủ tướng" in r["answer"]
    assert ids == {c["chunk_id"] for c in r["citations"]}


@pytest.mark.local_data
def test_extra_foreign_holidays_do_not_prepend_the_domestic_calendar(service):
    q = "Lao động nước ngoài làm việc ở Việt Nam ngoài các ngày nghỉ lễ chung còn được nghỉ thêm những ngày nào?"
    r = service.ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "nghỉ thêm 2 ngày hưởng nguyên lương" in r["answer"]
    assert "1 ngày Tết cổ truyền dân tộc" in r["answer"] and "1 ngày Quốc khánh" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d112-k2"}


@pytest.mark.local_data
def test_general_annual_leave_seniority_request_explains_the_increment(service):
    q = "Pháp luật quy định tăng thêm số ngày nghỉ hằng năm theo thâm niên làm việc như thế nào?"
    r = service.ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and "cứ đủ 5 năm" in r["answer"] and "thêm 2 ngày phép" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d114"}


@pytest.mark.local_data
def test_partial_year_formula_request_includes_how_to_count_partial_months(service):
    q = "Nếu làm việc chưa đủ 12 tháng cho một người sử dụng lao động thì số ngày nghỉ hằng năm được tính toán như thế nào?"
    r = service.ask(q, bypass_cache=True)
    assert "chia cho 12" in r["answer"] and "ít nhất 50%" in r["answer"] and "ngày làm việc bình thường trong tháng" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} >= {"VBHN_18_2026#d113-k2", "ND_145_2020#d66-k1", "ND_145_2020#d66-k2"}


@pytest.mark.local_data
@pytest.mark.parametrize("q,clause,phrase", [
    ("Mỗi tuần tôi được nghỉ ngơi tối thiểu bao nhiêu giờ liên tục?", 1, "24 giờ liên tục"),
    ("Công ty có bắt buộc phải xếp ngày nghỉ hằng tuần vào Chủ nhật không?", 2, "một ngày xác định khác"),
    ("Ngày nghỉ hằng tuần trùng với ngày lễ thì tôi được nghỉ bù khi nào?", 3, "ngày làm việc kế tiếp"),
])
def test_weekly_rest_question_selects_its_own_clause(service, q, clause, phrase):
    r = service.ask(q, bypass_cache=True)
    assert r["is_fully_grounded"] and phrase in r["answer"]
    if clause == 1:
        assert "bình quân ít nhất 4 ngày" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {f"VBHN_18_2026#d111-k{clause}"}


@pytest.mark.local_data
@pytest.mark.parametrize("period,phrase,clause", [
    ("thời gian nghỉ hưởng chế độ thai sản theo quy định của pháp luật về bảo hiểm xã hội", "được tính là thời gian làm việc", 7),
    ("các đợt nghỉ do ốm đau", "2 tháng cộng dồn trong một năm", 6),
    ("thời gian nghỉ không hưởng lương", "công ty đồng ý", 4),
    ("thời gian nghỉ do tai nạn lao động", "6 tháng cộng dồn", 5),
    ("thời gian thử việc", "tiếp tục làm việc", 2),
])
def test_work_equivalent_periods_for_annual_leave(service, period, phrase, clause):
    result = service.ask(f"Có tính {period} để tính số ngày nghỉ hằng năm không?", bypass_cache=True)
    assert result["is_fully_grounded"] and phrase in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {f"ND_145_2020#d65-k{clause}"}


@pytest.mark.local_data
def test_partial_month_explains_inclusive_threshold_with_example(service):
    result = service.ask("Để tính phép năm, số ngày làm việc và ngày nghỉ có hưởng lương phải đạt bao nhiêu phần trăm số ngày làm việc bình thường trong tháng?", bypass_cache=True)
    assert "ít nhất 50%" in result["answer"] and "từ 11 ngày" in result["answer"] and "theo thỏa thuận" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"ND_145_2020#d66-k2"}


@pytest.mark.local_data
def test_followup_within_sick_leave_question_asks_for_limit_of_the_same_credit(service):
    result = service.ask("Thời gian nghỉ ốm có được cộng dồn để tính số ngày nghỉ hằng năm không và giới hạn tối đa là bao lâu?", bypass_cache=True)
    assert "2 tháng cộng dồn trong một năm" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"ND_145_2020#d65-k6"}


@pytest.mark.local_data
def test_annual_leave_can_be_taken_together_by_agreement(service):
    result = service.ask("Tôi có được nghỉ gộp ngày phép năm của nhiều năm không?", bypass_cache=True)
    assert "thỏa thuận" in result["answer"] and "3 năm một lần" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d113-k4"}


@pytest.mark.local_data
@pytest.mark.parametrize("family,phrases,clauses", [
    ("cha đẻ, mẹ đẻ, con đẻ hoặc con nuôi của người lao động", ["03 ngày hưởng nguyên lương"], ["k1", "k1-c"]),
    ("ông ngoại hoặc cha đẻ của tôi", ["01 ngày không hưởng lương", "03 ngày hưởng nguyên lương"], ["k1", "k1-c", "k2"]),
    ("ông nội, bà nội, anh, chị, em ruột", ["01 ngày không hưởng lương"], ["k2"]),
])
def test_named_family_members_sharing_one_event_get_relevant_right(service, family, phrases, clauses):
    result = service.ask(f"Khi {family} qua đời, người lao động có được nghỉ việc riêng hưởng nguyên lương không?", bypass_cache=True)
    assert all(p in result["answer"] for p in phrases) and "thông báo" in result["answer"]
    assert "kết hôn" not in result["answer"]
    assert {cid for c in result["citations"] for cid in c["source_chunk_ids"]} == {f"VBHN_18_2026#d115-{c}" for c in clauses}


@pytest.mark.local_data
def test_job_break_and_personal_needs_have_distinct_paid_time_conditions(service):
    q = "Nghỉ giải lao theo tính chất công việc và nghỉ do nhu cầu sinh lý tự nhiên có được tính là giờ làm việc hưởng lương không?"
    r = service.ask(q, bypass_cache=True)
    assert "1. " in r["answer"] and "2. " in r["answer"] and "đã được tính trong định mức lao động" in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"ND_145_2020#d58-k2", "ND_145_2020#d58-k3"}
    assert "liên tục" not in r["answer"]


@pytest.mark.local_data
@pytest.mark.parametrize("activity,clause,phrase", [
    ("tôi tham gia hội họp, học tập, tập huấn do công ty yêu cầu", 6, "đồng ý cho bạn tham gia"),
    ("tôi đi khám sức khỏe do công ty bố trí", 9, "công ty bố trí hoặc yêu cầu"),
    ("tôi đi khám sức khỏe nghĩa vụ quân sự", 10, "pháp luật về nghĩa vụ quân sự"),
])
def test_paid_time_selects_the_reported_activity_instead_of_weekly_hours(service, activity, clause, phrase):
    r = service.ask(f"Thời gian {activity} có được tính là thời giờ làm việc hưởng lương không?", bypass_cache=True)
    assert phrase in r["answer"] and "48 giờ" not in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {f"ND_145_2020#d58-k{clause}"}


@pytest.mark.local_data
@pytest.mark.parametrize("topic,minutes,clause,other", [
    ("trong thời gian hành kinh", 30, 3, "60 phút"),
    ("đang nuôi con dưới 12 tháng tuổi", 60, 4, "30 phút"),
])
def test_womens_daily_paid_break_is_not_a_wage_deduction_dispute(service, topic, minutes, clause, other):
    q = f"Lao động nữ {topic} được nghỉ ngơi hằng ngày thế nào và có bị trừ tiền lương không?"
    r = service.ask(q, bypass_cache=True)
    assert f"nghỉ {minutes} phút" in r["answer"] and "hưởng đủ tiền lương" in r["answer"]
    assert other not in r["answer"] and "khấu trừ" not in r["answer"]
    assert {c["chunk_id"] for c in r["citations"]} == {"VBHN_18_2026#d137-k4", f"ND_145_2020#d80-k{clause}-a"}


@pytest.mark.local_data
def test_one_uncertain_interval_does_not_hide_other_conclusion(service):
    question = ("Tôi làm ca từ 22 giờ đến 6 giờ. Tôi được nghỉ giữa ca 20 phút, "
                "nhưng không nhớ thời gian nghỉ chuyển ca. Hai khoảng nghỉ có đủ không?")
    p = service.ask(question)
    assert "thiếu 25 phút" in p["findings"][0]["text"]
    assert "12 giờ" in p["findings"][1]["text"] and "thiếu" not in p["findings"][1]["text"]


@pytest.mark.local_data
def test_short_correction_has_one_identifiable_interval(service):
    service.ask("Tôi được nghỉ giữa hai ca 9 giờ. Như vậy có đủ không?")
    result = service.ask("Còn nếu là 11 giờ thì sao?")
    assert "thiếu 1 giờ" in result["answer"] and {c["article"] for c in result["citations"]} == {"110"}
    assert not shift_rest_topics("Còn nếu 10 giờ thì sao?", ["Nghỉ giữa ca và nghỉ chuyển ca được bao lâu?"])


@pytest.mark.local_data
def test_location_of_break_must_be_within_shift(service):
    p = service.ask("Công ty cho nghỉ giữa ca ngay đầu ca có đúng không?")
    assert "trước khi ca kết thúc" in p["answer"]
    assert any(c["chunk_id"].endswith("#d64-k3") for c in p["citations"])


@pytest.mark.local_data
@pytest.mark.parametrize(("query", "remaining"), [
    ("Công ty ghi nhận cho tôi 15 ngày phép, tôi đã nghỉ 4,5 ngày. Tôi còn mấy ngày phép năm?", "10,5"),
    ("Quỹ phép năm của tôi là 12 ngày. Tôi chưa nghỉ ngày nào. Tôi còn mấy ngày phép năm?", "12"),
    ("Toi co 12 ngay phep nam. Toi da su dung 0.5 ngay. Toi con lai bao nhieu ngay phep?", "11,5"),
    ("Công ty cấp cho em 14 ngày phép năm. Em đã dùng 14 ngày. Em còn bao nhiêu ngày phép?", "0"),
])
def test_supplied_leave_facts_survive_natural_wording(service, query, remaining):
    p = service.ask(query)
    assert not p["needs_clarification"] and f"**{remaining} ngày phép**" in p["answer"]
    assert {c["article"] for c in p["citations"]} == {"113"}


@pytest.mark.local_data
@pytest.mark.parametrize("question,days", [
    ("Người lao động bị mất việc làm, thôi việc mà chưa nghỉ hằng năm hoặc chưa nghỉ hết số ngày nghỉ hằng năm thì được giải quyết như thế nào?", None),
    ("Tôi thôi việc khi còn 4 ngày phép năm thì sao?", "4"),
    ("Em vẫn đang làm việc. Nếu em nghỉ việc khi còn 2,5 ngày phép thì sao?", "2,5"),
])
def test_outstanding_leave_upon_exit_is_paid_without_contract_details(service, question, days):
    result = service.ask(question, bypass_cache=True)
    assert not result["needs_clarification"] and "phải trả tiền lương cho những ngày phép" in result["answer"]
    assert {c["chunk_id"] for c in result["citations"]} == {"VBHN_18_2026#d113-k3"}
    if days:
        assert f"tương ứng với {days} ngày" in result["answer"]


@pytest.mark.local_data
def test_unused_leave_while_employed_does_not_imply_job_loss(service):
    question = "Tôi không bị mất việc, vẫn làm việc ở đây và còn 4 ngày phép. Công ty có phải trả tiền không?"
    result = service.ask(question, bypass_cache=True)
    assert "không bắt buộc phải đổi" in result["answer"]


@pytest.mark.local_data
def test_ledger_changes_one_field_and_ignores_assistant_supplied_numbers(service):
    initial = "Tôi được cấp 15 ngày phép năm, tôi đã nghỉ 4,5 ngày. Tôi còn mấy ngày phép năm?"
    service.restore_conversation([{"role": "user", "content": initial},
                                  {"role": "assistant", "content": "Quỹ phép của bạn là 50 ngày."}])
    for used in (6, 7, 8, 9):
        p = service.ask(f"Tôi đính chính, tôi đã nghỉ {used} ngày trong kỳ đó. Tôi còn bao nhiêu?")
        assert f"**{15 - used} ngày phép**" in p["answer"] and not p["needs_clarification"]
    p = service.ask("Trong kỳ mới, tôi đã nghỉ 2 ngày. Tôi còn bao nhiêu ngày phép năm?")
    assert p["needs_clarification"] and "tổng số ngày" in p["answer"] and "đã dùng" not in p["answer"]
    p = service.ask("12 ngày")
    assert "**10 ngày phép**" in p["answer"]
    service.reset_conversation()
    assert service.chain.memory.leave_ledger is None


@pytest.mark.local_data
def test_same_year_correction_and_different_year_have_separate_ledgers(service):
    service.ask("Năm 2025 tôi được cấp 14 ngày phép và đã dùng 2 ngày. Tôi còn bao nhiêu ngày phép?")
    p = service.ask("Tôi đính chính, năm 2025 tôi đã dùng 7 ngày.")
    assert "**7 ngày phép**" in p["answer"]
    p = service.ask("Năm 2026 tôi đã nghỉ 3 ngày. Tôi còn bao nhiêu ngày phép?")
    assert p["needs_clarification"] and "tổng số ngày" in p["answer"] and "đã dùng" not in p["answer"]


@pytest.mark.parametrize("query", [
    "Quỹ phép của tôi là khoảng 12 ngày. Tôi đã dùng 2 ngày. Tôi còn bao nhiêu ngày phép năm?",
    "Quỹ phép của tôi là 12 hoặc 15 ngày. Tôi đã dùng 2 ngày. Tôi còn mấy ngày phép năm?",
    "Tôi không được cấp 15 ngày phép. Tôi đã dùng 2 ngày. Tôi còn mấy ngày phép năm?",
])
def test_ambiguous_or_negated_amount_does_not_erase_known_field(query):
    topic, clarification = leave_balance(query)
    assert topic is None and "tổng số ngày" in clarification and "đã dùng" not in clarification


@pytest.mark.local_data
def test_separate_paid_sick_days_are_not_deducted_from_the_annual_leave_balance(service):
    query = ("Bảng phép năm nay của tôi ghi tổng cộng 13 ngày phép. Tôi đã dùng 4 ngày phép năm. "
             "Tháng trước tôi nghỉ ốm 3 ngày riêng, đã hưởng chế độ ốm đau của BHXH. Tôi còn bao nhiêu ngày phép?")
    reply = service.ask(query)
    assert "**9 ngày phép**" in reply["answer"] and "được tính riêng" in reply["answer"]
    assert {c["article"] for c in reply["citations"]} == {"113", "42"}
    assert not reply["needs_clarification"]
    disputed = query.replace("riêng, đã hưởng", "trùng với ngày phép, đã hưởng")
    assert leave_balance(disputed) is None
    from rag.social_insurance_boundaries import boundary_kind
    assert boundary_kind(disputed) is None


def test_separate_sick_days_before_insurance_reform_do_not_cite_the_new_law(service, monkeypatch):
    from datetime import date

    monkeypatch.setattr("rag.legal_time.vietnam_today", lambda: date(2025, 7, 1))
    query = ("Bảng phép năm nay của tôi ghi tổng cộng 13 ngày phép. Tôi đã dùng 4 ngày phép năm. "
             "Tháng trước tôi nghỉ ốm 3 ngày riêng, đã hưởng chế độ ốm đau của BHXH. Tôi còn bao nhiêu ngày phép?")
    reply = service.ask(query, bypass_cache=True)
    assert reply["needs_clarification"]
    assert not any(c["article"] == "42" for c in reply["citations"])


@pytest.mark.local_data
@pytest.mark.parametrize(("question", "required", "forbidden"), [
    ("Tôi làm cùng công ty được 9 năm 10 tháng. Nay tôi có ngày phép thâm niên chưa, khi đủ 10 năm thì được thêm bao nhiêu?",
     ("1 ngày phép tăng thêm", "2 ngày"), ("chưa có ngày phép",)),
    ("Sổ phép năm nay của tôi ghi 15 ngày. Tôi đã dùng mười hai ngày rưỡi. Tôi còn lại mấy ngày phép?",
     ("2,5",), ("bạn cho biết",)),
    ("Tôi làm từ 17h đến 23h. Tôi có đương nhiên được nghỉ giữa ca 45 phút vì có làm ban đêm không?",
     ("30 phút", "1 giờ", "ít nhất 3 giờ"), ("đã được nghỉ đủ",)),
    ("Hôm qua tôi tan ca lúc 23 giờ, sáng nay 8 giờ phải vào làm ca mới. Tôi đổi từ ca tối sang ca sáng thì nghỉ đủ chưa?",
     ("9 giờ", "thiếu 3 giờ"), ("ngoài phạm vi",)),
])
def test_real_and_hypothetical_durations_keep_their_own_roles(service, question, required, forbidden):
    result = service.ask(question, bypass_cache=True)
    assert all(term in result["answer"] for term in required)
    assert not any(term in result["answer"] for term in forbidden)
    assert result["citations"] and not result["needs_clarification"]
