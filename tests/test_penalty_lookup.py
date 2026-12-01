"""Fine range regressions using the actual canonical decree texts."""
from datetime import date
from types import SimpleNamespace

import pytest

from rag.chain import VietLaborRAGChain
from rag.context_builder import ContextBuilder
from rag.legal_time import assess_source, query_event_time
from rag.penalty_common import fixed_money_range, organization_exceptions
from rag.penalty_lookup import assess_penalty, contract_penalty, explicit_penalty
from rag.statutory_lookup import complete_topic_context


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder()


@pytest.mark.local_data
@pytest.mark.parametrize("year,doc,article", [(2025, "ND_12_2022", 30), (2026, "ND_283_2026", 28)])
def test_household_worker_identity_paper_selects_special_rule_and_its_own_remedy(builder, year, doc, article):
    query = (f"Hộ gia đình giữ căn cước của người giúp việc gia đình ngày 20/10/{year}, "
             "hành vi đã kết thúc. Bị phạt bao nhiêu?")
    result = assess_penalty(query, builder)
    assert result.topic and result.minimum == 10_000_000 and result.maximum == 15_000_000
    assert result.remedial_measures == (f"{doc}#d{article}-k5-c",)
    assert f"{doc}#d{article}-k3-a" in result.topic.exact_chunk_ids
    assert complete_topic_context(builder, result.topic, query)

@pytest.mark.local_data
@pytest.mark.parametrize("year,doc,article", [(2025, "ND_12_2022", 9), (2026, "ND_283_2026", 15)])
@pytest.mark.parametrize("actor,multiplier", [("Công ty", 2), ("Hộ kinh doanh", 1), ("Cá nhân sử dụng lao động", 1)])
@pytest.mark.parametrize("act,point,remedy", [
    ("giữ bản chính bằng đại học của người lao động để bảo đảm làm việc", "a", "d"),
    ("buộc người lao động đặt cọc tiền để bảo đảm thực hiện hợp đồng lao động", "b", "đ"),
])
def test_contract_range_actor_time_and_exact_remedy(builder, year, doc, article, actor, multiplier, act, point, remedy):
    query = f"{actor} {act} ngày 20/10/{year}, hành vi đã kết thúc trong năm đó. Tính khung tiền phạt."
    result = assess_penalty(query, builder)
    assert result and result.topic and not result.clarification
    assert (result.minimum, result.maximum) == (20_000_000 * multiplier, 25_000_000 * multiplier)
    assert f"{doc}#d{article}-k2-{point}" in result.topic.exact_chunk_ids
    assert f"{doc}#d{article}-k3-{remedy}" in result.topic.exact_chunk_ids
    context = complete_topic_context(builder, result.topic, result.topic.applicability_query)
    assert context
    ids = {b.chunk_id for b in context.evidence_blocks}
    assert set(result.topic.exact_chunk_ids) <= ids
    assert not any(cid.startswith("ND_283_2026") for cid in ids) if year == 2025 else True
    guide = result.topic.guide
    if point == "a":
        assert "tiền lãi" not in guide and f"điểm d khoản 3 Điều {article}" in guide
    else:
        assert "tiền lãi" in guide and "Chưa tính số tiền lãi" in guide
        assert "trả lại bản chính" not in guide
        assert f"điểm đ khoản 3 Điều {article}" in guide


@pytest.mark.parametrize("query", [
    "Công ty giữ bản chính bằng đại học của người lao động bị phạt bao nhiêu?",
    "Công ty giữ bản chính bằng đại học của người lao động năm 2025, bị phạt bao nhiêu?",
    "Công ty giữ bản chính bằng đại học của người lao động tháng 9/2026, đã kết thúc, bị phạt bao nhiêu?",
    "Công ty giữ bản chính bằng đại học của người lao động năm 2021, đã kết thúc, bị phạt bao nhiêu?",
    "Người sử dụng lao động hiện đang giữ bản chính bằng đại học của nhân viên, bị phạt bao nhiêu?",
    "Công ty hiện đang giữ bản chính bằng đại học của nhân viên, đã kết thúc, bị phạt bao nhiêu?",
    "Công ty và hộ kinh doanh hiện đang giữ bản chính bằng đại học của nhân viên, bị phạt bao nhiêu?",
    "Công ty không giữ bản chính bằng đại học của người lao động, bị phạt bao nhiêu?",
    "Công ty chưa hề giữ bằng gốc của người lao động, bị phạt bao nhiêu?",
    "Công ty hiện nay không buộc người lao động đặt cọc tiền cho hợp đồng lao động, bị phạt bao nhiêu?",
    "Công ty hiện nay chưa yêu cầu người lao động đặt cọc tiền, bị phạt bao nhiêu?",
    "Công ty yêu cầu người lao động nộp bản chính bằng đại học để đối chiếu rồi trả lại ngay, bị phạt bao nhiêu?",
    "Công ty hiện đang giữ bản sao bằng đại học của người lao động, bị phạt bao nhiêu?",
    "Công ty hiện đang giữ bản chính sổ đỏ của người lao động, bị phạt bao nhiêu?",
    "Công ty hiện đang giữ bằng gốc và buộc người lao động đặt cọc, tổng tiền phạt bao nhiêu?",
    "Công ty hiện đang chậm trả lương 12 người lao động và giữ bằng gốc của họ, tổng tiền phạt bao nhiêu?",
    "Công ty hiện đang không chậm trả lương cho 12 người lao động, bị phạt bao nhiêu?",
])
def test_missing_ambiguous_negated_or_multiple_acts_do_not_get_a_guessed_total(builder, query):
    result = assess_penalty(query, builder, today=date(2026, 11, 13))
    assert result and result.clarification and result.topic is None
    assert result.minimum is result.maximum is None


@pytest.mark.local_data
def test_ongoing_old_contract_uses_current_decree(builder):
    result = contract_penalty("Công ty giữ bằng gốc của người lao động từ năm 2025 đến nay, phạt bao nhiêu?",
                              builder, today=date(2026, 11, 13))
    assert result and result.topic
    assert "ND_283_2026#d15-k2-a" in result.topic.exact_chunk_ids


@pytest.mark.local_data
@pytest.mark.parametrize("context", [
    "Công ty đang giữ bản chính bằng tốt nghiệp của tôi để buộc tôi ở lại",
    "Bên tuyển dụng đang giữ bằng gốc của em",
    "Theo Bộ luật Lao động, tổ chức đang giữ bản chính văn bằng của tôi",
])
def test_employees_own_words_still_get_organization_range(builder, context):
    query = context + ". Tháng 11/2026 tổ chức bị phạt bao nhiêu tiền?"
    result = assess_penalty(query, builder, today=date(2026, 11, 22))
    assert result and (result.minimum, result.maximum) == (40_000_000, 50_000_000)
    assert "ND_283_2026#d15-k2-a" in result.topic.exact_chunk_ids
    assert "tháng 11/2026" in result.topic.guide and "30/11/2026" not in result.topic.guide


@pytest.mark.parametrize("query", [
    "Chủ nhà buộc người thuê đặt cọc tiền thuê nhà, bị phạt bao nhiêu?",
    "Công ty cho thuê nhà giữ bản chính căn cước của khách thuê, bị phạt bao nhiêu?",
    "Công ty có được giữ bằng gốc của người lao động không?",
])
def test_non_calculation_or_unrelated_contract_does_not_trigger(builder, query):
    assert assess_penalty(query, builder) is None


@pytest.mark.local_data
@pytest.mark.parametrize("doc,year,article,base", [
    ("12/2022", 2025, 7, (500_000, 1_000_000)),
    ("283/2026", 2026, 8, (1_000_000, 3_000_000)),
])
def test_organization_base_exception_is_not_doubled(builder, doc, year, article, base):
    query = (f"Tra khung phạt đối với tổ chức tại điểm a khoản 1 Điều {article} Nghị định {doc}/NĐ-CP, "
             f"hành vi ngày 20/10/{year} đã kết thúc trong năm đó.")
    result = explicit_penalty(query, builder)
    assert result and result.topic and (result.minimum, result.maximum) == base
    assert "không nhân đôi thêm" in result.topic.guide
    assert "đúng hành vi và loại chủ thể" in result.topic.guide
    assert complete_topic_context(builder, result.topic, result.topic.applicability_query)


@pytest.mark.local_data
@pytest.mark.parametrize("subject", ["cá nhân", "hộ kinh doanh"])
def test_organization_only_range_is_not_divided_for_other_subjects(builder, subject):
    result = explicit_penalty(f"Tra khung phạt {subject} hiện nay theo điểm a khoản 1 Điều 8 Nghị định 283/2026/NĐ-CP", builder)
    assert result and result.clarification and "không tự chia đôi" in result.clarification


@pytest.mark.parametrize("suffix", [
    "khoản 2 Điều 23 Nghị định 283/2026/NĐ-CP",  # tiered range requires a point
    "điểm z khoản 2 Điều 15 Nghị định 283/2026/NĐ-CP",  # nonexistent point
    "khoản 2 Điều 63 Nghị định 283/2026/NĐ-CP",  # enforcement powers, not a fine
    "khoản 1, 2 Điều 8 Nghị định 283/2026/NĐ-CP",  # two provisions, not one
    "điểm a và b khoản 1 Điều 8 Nghị định 283/2026/NĐ-CP",
    "khoản 1 Điều 7 Nghị định 12/2022/NĐ-CP",  # obsolete at current date
])
def test_explicit_incomplete_multiple_or_wrong_version_never_guesses(builder, suffix):
    result = explicit_penalty(f"Tra khung phạt tổ chức hiện nay theo {suffix}", builder, today=date(2026, 11, 13))
    assert result and result.clarification and result.minimum is None


@pytest.mark.parametrize("text", [
    "Phạt tiền từ 10% đến 15% tổng số tiền, tối đa 75.000.000 đồng.",
    "Phạt tiền từ 1.000.000 đồng đến 3.000.000 đồng đối với mỗi người.",
    "Phạt từ 1.000.000 đồng đến 3.000.000 đồng, không vượt quá 75.000.000 đồng.",
    "Phạt tiền từ 1.000.000 đồng đến 3.000.000 đồng với mỗi người, tối đa 75.000.000 đồng.",
    "Từ 1.000.000 đồng đến 3.000.000 đồng; từ 5.000.000 đồng đến 10.000.000 đồng.",
    "Từ 10.00 đồng đến 20.00 đồng.",
])
def test_non_fixed_or_malformed_ranges_are_not_scalar_money(text):
    assert fixed_money_range(text) is None


@pytest.mark.local_data
def test_exception_parser_covers_article_and_clause_but_not_neighbor(builder):
    exceptions = organization_exceptions(builder._get_chunk_by_id("ND_283_2026#d7-k1")["content"])
    assert exceptions and (8, None) in exceptions and (19, 3) in exceptions and (19, 2) not in exceptions
    assert organization_exceptions("Mức phạt theo quy định khác, tổ chức tự nhân đôi.") is None


@pytest.mark.parametrize("missing", ["ND_283_2026#d7-k1", "ND_283_2026#d15-k3-d"])
def test_missing_source_blocks_even_when_money_was_found(builder, missing):
    damaged = SimpleNamespace(_get_chunk_by_id=lambda cid: None if cid == missing else builder._get_chunk_by_id(cid))
    result = contract_penalty("Công ty hiện đang giữ bằng gốc của người lao động, phạt bao nhiêu?", damaged)
    assert result and result.clarification and result.minimum is None


@pytest.mark.local_data
def test_historical_household_rate_cites_the_general_rule_not_organization_list(builder):
    result = contract_penalty("Hộ kinh doanh giữ bằng gốc của người lao động ngày 20/10/2025, đã kết thúc, phạt bao nhiêu?", builder)
    assert result and result.topic and "ND_118_2021#d3-k5" in result.topic.exact_chunk_ids
    assert "khoản 5 Điều 3 Nghị định 118/2021/NĐ-CP" in result.topic.guide
    assert "ND_12_2022#d6-k3" not in result.topic.exact_chunk_ids
    original = builder._get_chunk_by_id("ND_118_2021#d3-k5")
    assert original and assess_source(original, query_event_time("ngày 20/10/2025"))[0]
    assert not assess_source(original, query_event_time("ngày 31/12/2021"))[0]
    unknown = {**original, "chunk_id": "ND_118_2021#d3-k4", "clause_number": "4", "temporal_verified": False}
    assert not assess_source(unknown, query_event_time("ngày 20/10/2025"))[0]


def test_missing_historical_household_rule_does_not_infer_from_absence_in_org_list(builder):
    damaged = SimpleNamespace(_get_chunk_by_id=lambda cid: None if cid == "ND_118_2021#d3-k5" else builder._get_chunk_by_id(cid))
    result = contract_penalty("Hộ kinh doanh giữ bằng gốc của người lao động ngày 20/10/2025, đã kết thúc, phạt bao nhiêu?", damaged)
    assert result and result.clarification and result.minimum is None


@pytest.mark.local_data
def test_imported_household_clause_is_stable_under_corpus_repair(builder):
    from scripts.repair_corpus_v3 import repair_corpus_records
    row = builder._get_chunk_by_id("ND_118_2021#d3-k5")
    assert row is not None
    repaired, stats = repair_corpus_records([row], timestamp_iso="2026-11-13T03:00:00+07:00")
    assert stats.metadata_backfilled == 0 and repaired == [row]


@pytest.mark.local_data
def test_real_chain_computes_contract_range_without_llm_or_retrieval():
    def unexpected(*args, **kwargs):
        pytest.fail("Verified contract arithmetic must not delegate to a model")
    chain = VietLaborRAGChain(hybrid_retriever=SimpleNamespace(retrieve=unexpected, bm25_retriever=SimpleNamespace()),
                             llm_manager=SimpleNamespace(get_llm=unexpected))
    result = chain.run("Công ty giữ bản chính bằng đại học của người lao động ngày 20/10/2025, "
                       "hành vi đã kết thúc trong năm đó. Tính khung tiền phạt.", update_memory=False)
    assert result.validated_response
    assert "40.000.000–50.000.000" in result.validated_response.final_answer
    assert "ND_12_2022#d9-k2-a" in result.validated_response.cited_chunk_ids
