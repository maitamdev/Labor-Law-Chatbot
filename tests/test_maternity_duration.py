import json
from copy import deepcopy
from types import SimpleNamespace

import pytest

from rag.context_builder import ContextBuilder
from rag.maternity_duration import birth_leave_duration
from rag.statutory_lookup import complete_topic_context


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


@pytest.mark.local_data
@pytest.mark.parametrize("count", ["đôi trở lên", "từ hai con", "ít nhất ba con", "ba con hoặc nhiều hơn"])
def test_open_birth_count_keeps_the_increment_instead_of_assuming_a_total(builder, count):
    result = birth_leave_duration(f"Lao động nữ sinh {count} thì thời gian nghỉ thai sản tính thế nào?", builder)
    assert result.topic and "cho mỗi con từ con thứ hai" in result.topic.guide
    assert "Nếu sinh ba" in result.topic.guide and "cộng thêm 2 tháng" in result.topic.guide
    assert "Thời gian nghỉ thông thường:" not in result.topic.guide


@pytest.mark.parametrize(("query", "timing", "role"), [
    ("Điều kiện để lao động nữ trở lại làm việc trước khi hết thời gian nghỉ thai sản là gì?",
     "early", "EARLY_MATERNITY_RETURN"),
    ("Sau khi hết thời gian nghỉ thai sản, tôi được nhận lại công việc cũ và mức lương cũ không?",
     "after", "JOB_AFTER_MATERNITY"),
])
def test_return_to_work_is_not_a_question_about_benefit_eligibility_or_leave_length(query, timing, role):
    from rag.birth_leave_intent import is_birth_leave_question, maternity_return_timing
    from rag.issue_decomposer import IssueDecomposer
    assert maternity_return_timing(query) == timing and not is_birth_leave_question(query)
    issues = IssueDecomposer().decompose(query)
    roles = {r for issue in issues for r in issue.required_evidence_roles}
    assert role in roles and "MATERNITY_ELIGIBILITY" not in roles


@pytest.mark.local_data
@pytest.mark.parametrize("day, months, doc", [
    ("01/10/2025", 6, "L_45_2019"),
    ("30/06/2026", 6, "L_45_2019"),
    ("01/07/2026", 7, "VBHN_18_2026"),
    ("01/08/2026", 7, "VBHN_18_2026"),
])
def test_mother_uses_birth_date_and_full_statutory_identity(builder, day, months, doc):
    query = f"Tôi sinh con thứ hai ngày {day}, con đầu còn sống. Tôi nghỉ thai sản bao nhiêu tháng?"
    result = birth_leave_duration(query, builder)
    assert result and result.topic and not result.clarification
    assert f"người mẹ: {months} tháng" in result.topic.guide
    context = complete_topic_context(builder, result.topic, query)
    required = {f"{doc}#d139-k1"}
    if months == 7:
        required |= {"ND_168_2026#d2-k1", "ND_168_2026#d2-k2"}
        assert "nếu tại thời điểm sinh có một con đẻ còn sống" in result.topic.guide
        assert "đủ điều kiện hưởng thai sản" in result.topic.guide
    assert context and context.available_chunk_ids == required
    assert "ngày làm việc" not in result.topic.guide


@pytest.mark.local_data
@pytest.mark.parametrize("birth,surgery,days,point", [
    ("sinh đôi", "không phẫu thuật", 10, "c"),
    ("sinh đôi", "phải phẫu thuật", 14, "d"),
    ("sinh đôi", "sinh thường", 10, "c"),
])
def test_father_does_not_confuse_twins_with_second_birth_or_surgery(builder, birth, surgery, days, point):
    q = f"Tôi là lao động nam đang đóng BHXH. Vợ {birth} {surgery} ngày 01/10/2025. Tôi nghỉ mấy ngày làm việc?"
    result = birth_leave_duration(q, builder)
    assert result and result.topic
    assert f"**{days} ngày làm việc**, theo điểm {point} khoản 2 Điều 53" in result.topic.guide
    assert "vợ sinh con thứ hai" not in result.topic.guide
    context = complete_topic_context(builder, result.topic, q)
    assert context and "L_41_2024#d53-k2" in context.available_chunk_ids
    assert f"L_41_2024#d53-k2-{point}" in context.available_chunk_ids
    assert not any("#d34" in cid for cid in context.available_chunk_ids)


@pytest.mark.parametrize("time", ["năm 2026", "năm 2025", "ngày 01/05/2015"])
def test_father_missing_historical_version_or_interval_crossing_is_not_guessed(builder, time):
    result = birth_leave_duration(f"Vợ sinh đôi {time}. Lao động nam được nghỉ bao nhiêu ngày?", builder)
    assert result and result.clarification and not result.topic


@pytest.mark.parametrize("q", [
    "Tôi nghỉ thai sản 4 tháng rồi, muốn đi làm sớm có được không?",
    "Tôi nhận nuôi con, được nghỉ thai sản bao nhiêu tháng?",
    "Tôi sinh con và bị sa thải, nghỉ bao nhiêu tháng và bồi thường ra sao?",
    "Tôi sinh con tháng 10/2025, tiền thai sản bao nhiêu?",
    "Tôi đi khám thai, được nghỉ bao nhiêu ngày?",
])
def test_distinct_regimes_are_not_overridden(builder, q):
    assert birth_leave_duration(q, builder) is None


def test_unknown_parent_and_negated_birth_details_are_not_invented(builder):
    for q in (
        "Sinh con được nghỉ thai sản bao nhiêu tháng?",
        "Tôi sinh con nhưng không rõ thứ tự con, được nghỉ bao nhiêu tháng?",
        "Vợ không sinh đôi, tôi được nghỉ bao nhiêu ngày?",
    ):
        result = birth_leave_duration(q, builder)
        assert result and result.clarification and not result.topic


@pytest.mark.local_data
def test_changed_or_incomplete_source_fails_closed(builder, tmp_path):
    rows = [deepcopy(builder._get_chunk_by_id(cid)) for cid in
            ("VBHN_18_2026#d139-k1", "L_45_2019#d139-k1")]
    rows[1]["content"] = "Nội dung nguồn bị thiếu."
    corpus = tmp_path / "corrupt.jsonl"
    corpus.write_text("\n".join(json.dumps(row, ensure_ascii=False) for row in rows), encoding="utf-8")
    custom = ContextBuilder(corpus_path=str(corpus))
    result = birth_leave_duration("Tôi sinh con ngày 01/10/2025, được nghỉ bao nhiêu tháng?", custom)
    assert result and result.clarification and not result.topic


@pytest.mark.local_data
@pytest.mark.parametrize("birth,months", [("ba", 8), ("bốn", 9), ("4 con", 9)])
def test_multiple_birth_count_is_calculated_from_statutory_increment(builder, birth, months):
    result = birth_leave_duration(f"Tôi sinh {birth} ngày 01/10/2025, được nghỉ thai sản bao nhiêu tháng?", builder)
    assert result and result.topic and f"người mẹ: {months} tháng" in result.topic.guide


@pytest.mark.local_data
@pytest.mark.parametrize("detail,months", [
    ("sinh con thứ hai, con đầu đã mất", 6),
    ("sinh con thứ hai, con đầu không còn sống", 6),
    ("sinh con đầu tiên, hiện có một con đẻ còn sống", 6),
    ("sinh con thứ hai đồng thời sinh đôi, con đầu tiên còn sống", 8),
    ("sinh con thứ ba, trước sinh có hai con đẻ còn sống", 6),
])
def test_second_child_condition_and_multiple_birth_are_not_confused(builder, detail, months):
    result = birth_leave_duration(f"Tôi {detail} ngày 01/08/2026. Tôi nghỉ thai sản bao nhiêu tháng?", builder)
    assert result and result.topic and f"người mẹ: {months} tháng" in result.topic.guide
    assert ("ND_168_2026", 2, (1, 2)) in result.topic.provisions


@pytest.mark.local_data
@pytest.mark.parametrize("actor", ["Tôi", "Vợ tôi"])
def test_second_child_requires_living_child_fact(builder, actor):
    q = f"{actor} sinh con thứ hai ngày 01/08/2026. Tôi được nghỉ thai sản bao nhiêu ngày hay tháng?"
    result = birth_leave_duration(q, builder)
    assert result and result.clarification and "một con đẻ còn sống" in result.clarification


@pytest.mark.local_data
@pytest.mark.parametrize("case,period", [
    ("lao động nữ sinh thường một con là con thứ hai thì được nghỉ mấy tháng", "7 tháng"),
    ("vợ sinh thường một con là con thứ hai thì người chồng đang đóng BHXH được nghỉ mấy ngày", "10 ngày làm việc"),
])
def test_general_second_birth_rule_explains_both_outcomes_without_an_unnecessary_question(builder, case, period):
    result = birth_leave_duration(f"Ngày 01/07/2026, {case}?", builder)
    assert result and result.topic and not result.clarification
    assert period in result.topic.guide and "một con đẻ còn sống" in result.topic.guide


def test_missing_second_child_condition_source_cannot_be_replaced_by_labor_clause(builder, tmp_path):
    row = builder._get_chunk_by_id("VBHN_18_2026#d139-k1")
    path = tmp_path / "missing-conditions.jsonl"
    path.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    custom = ContextBuilder(corpus_path=str(path))
    result = birth_leave_duration("Tôi sinh con thứ hai ngày 01/08/2026, con đầu còn sống. Nghỉ thai sản bao nhiêu tháng?", custom)
    assert result and result.clarification and not result.topic


@pytest.mark.local_data
def test_real_chat_service_routes_birth_duration_before_similarity_retrieval(builder):
    from app.chat_service import ChatService
    from rag.chain import VietLaborRAGChain

    class ForbiddenRetriever:
        bm25_retriever = SimpleNamespace(corpus_path=builder.corpus_path)

        def retrieve(self, *args, **kwargs):
            raise AssertionError("Birth duration must use the verified date-specific statute")

    chain = VietLaborRAGChain(hybrid_retriever=ForbiddenRetriever())
    payload = ChatService(chain).ask("Tôi sinh con thứ hai ngày 01/10/2025. Tôi nghỉ thai sản bao nhiêu tháng?",
                                     update_memory=False, bypass_cache=True)
    assert payload["is_fully_grounded"]
    assert "người mẹ: 6 tháng" in payload["answer"]
    assert [c["chunk_id"] for c in payload["citations"]] == ["L_45_2019#d139-k1"]
