from datetime import date
from types import SimpleNamespace

import pytest

from rag.context_builder import ContextBuilder
from rag.evidence_mapper import canonical_doc_family
from rag.legal_time import assess_source, query_event_time, resolve_source_version
from rag.statutory_lookup import LookupTopic, complete_topic_context


@pytest.fixture(scope="module")
def builder():
    return ContextBuilder(max_context_chars=20000, max_chunks=12)


@pytest.mark.local_data
@pytest.mark.parametrize("cid,day,expected", [
    ("VBHN_18_2026#d139-k1", "2025-10-01", "L_45_2019#d139-k1"),
    ("VBHN_18_2026#d139-k1", "2026-06-30", "L_45_2019#d139-k1"),
    ("VBHN_18_2026#d139-k1", "2026-07-01", "VBHN_18_2026#d139-k1"),
    ("VBHN_18_2026#d59-k2-a", "2025-12-31", "L_45_2019#d59-k2-a"),
    ("VBHN_18_2026#d59-k2-a", "2026-01-01", "VBHN_18_2026#d59-k2-a"),
    ("VBHN_18_2026#d61-k3", "2025-07-01", "L_45_2019#d61-k3"),
    ("VBHN_58_2025#d37-k1-a", "2026-02-28", "L_41_2024#d37-k1-a"),
    ("VBHN_58_2025#d37-k1-a", "2026-03-01", "VBHN_58_2025#d37-k1-a"),
    ("VBHN_58_2025#d53-k2-c", "2025-07-01", "L_41_2024#d53-k2-c"),
    ("VBHN_58_2025#d53-k2-c", "2025-06-30", "L_58_2014#d34-k2-c"),
    ("VBHN_58_2025#d53-k2-d", "2016-01-01", "L_58_2014#d34-k2-d"),
    ("VBHN_58_2025#d53-k3", "2025-06-30", "L_58_2014#d34-k2"),
    ("VBHN_58_2025#d53-k2-c", "2026-06-30", "L_41_2024#d53-k2-c"),
    ("VBHN_58_2025#d53-k2-c", "2026-07-01", "VBHN_58_2025#d53-k2-c"),
])
def test_exact_source_version_at_amendment_boundary(builder, cid, day, expected):
    row = builder._get_chunk_by_id(cid)
    assert row is not None
    chosen = resolve_source_version(row, query_event_time(f"ngày {day}"), builder._get_chunk_by_id)
    assert chosen is not None
    assert chosen["chunk_id"] == expected
    assert chosen["content"] == builder._get_chunk_by_id(expected)["content"]


def test_prior_service_period_does_not_replace_claim_date():
    history = "Tôi công tác từ năm 1990 đến năm 1994. Thời gian công tác đó được tính để hưởng BHXH thế nào?"
    assert not query_event_time(history).explicit
    claim = query_event_time(history + " Tôi nộp hồ sơ ngày 12/11/2026.")
    assert claim.start == claim.end and claim.start.isoformat() == "2026-11-12" and not claim.error
    assert query_event_time("Năm 1990 có quy định nào về BHXH?").start.year == 1990


@pytest.mark.parametrize("query,start,end", [
    ("ngày 24/11 năm ngoái", "2025-11-24", "2025-11-24"),
    ("27 thang 7 nam sau", "2027-07-27", "2027-07-27"),
    ("tháng 6 năm ngoái", "2025-06-01", "2025-06-30"),
    ("mức lương vào 06/2025", "2025-06-01", "2025-06-30"),
    ("năm tới", "2027-01-01", "2027-12-31"),
    ("nam nay", "2026-01-01", "2026-12-31"),
])
def test_event_calendar_granularity(query, start, end):
    event = query_event_time(query, date(2026, 12, 1))
    assert event.explicit and not event.error
    assert (event.start.isoformat(), event.end.isoformat()) == (start, end)


def test_calendar_year_does_not_replace_tenure_or_citation():
    for query in ("Tôi làm ở đây 5 năm nay.", "Hai năm sau khi nghỉ việc", "theo Nghị định 145/2020/NĐ-CP",
                  "toi la nam toi duoc nghi may ngay khi vo sinh", "lao dong nam toi tuoi nghi huu"):
        assert not query_event_time(query).explicit
    assert query_event_time("ngày 31/2 năm sau").error
    assert query_event_time("năm ngoái và năm sau").error


@pytest.mark.parametrize("query,as_of,first,last", [
    ("hom qua", "2025-07-01", "2025-06-30", "2025-06-30"),
    ("ngày mai", "2026-12-31", "2027-01-01", "2027-01-01"),
    ("tôi nghỉ tháng trước", "2024-03-01", "2024-02-01", "2024-02-29"),
    ("đến ngày 2 tháng tới", "2026-12-30", "2027-01-02", "2027-01-02"),
    ("sinh con ngày 30.06.2025.", "2026-01-01", "2025-06-30", "2025-06-30"),
])
def test_relative_day_month_and_dotted_dates(query, as_of, first, last):
    event = query_event_time(query, date.fromisoformat(as_of))
    assert event.explicit and not event.error
    assert (event.start.isoformat(), event.end.isoformat()) == (first, last)


def test_calendar_date_does_not_turn_a_duration_into_the_event():
    for question in ("sáu tháng trước khi sinh", "2 tháng sau", "tháng sau khi chấm dứt hợp đồng",
                     "theo Nghị quyết 66.18/2026/NQ-CP"):
        assert not query_event_time(question).explicit
    assert query_event_time("ngày 31 tháng trước", date(2025, 3, 1)).error
    assert query_event_time("31.02.2025").error


@pytest.mark.local_data
def test_relative_date_selects_the_correct_statutory_version(builder):
    row = builder._get_chunk_by_id("VBHN_58_2025#d53-k2-c")
    for query, doc in [("sinh con hôm qua", "L_58_2014"), ("sinh con hôm nay", "L_41_2024")]:
        chosen = resolve_source_version(row, query_event_time(query, date(2025, 7, 1)), builder._get_chunk_by_id)
        assert chosen is not None and chosen["doc_id"] == doc


@pytest.mark.local_data
@pytest.mark.parametrize("query", ["ngày 2015-12-31", "năm 2025", "năm 2026", "ngày 31/02/2025"])
def test_missing_or_crossing_historical_version_still_fails_closed(builder, query):
    row = builder._get_chunk_by_id("VBHN_58_2025#d53-k2-c")
    assert resolve_source_version(row, query_event_time(query), builder._get_chunk_by_id) is None


@pytest.mark.local_data
def test_historical_parent_keeps_all_conditions_and_correct_metadata(builder):
    row = builder._get_chunk_by_id("VBHN_58_2025#d53-k2")
    context = builder.build_context([row], query="ngày 2025-10-01", expand_siblings=False,
                                    enforce_statutory_bridge=False)
    assert context.available_chunk_ids == {"L_41_2024#d53-k2"}
    block = context.evidence_blocks[0]
    for term in ("05 ngày", "07 ngày", "10 ngày", "14 ngày", "sinh đôi", "sinh ba"):
        assert term in block.content
    assert "sinh con thứ hai" not in block.content
    assert context.chunk_metadata_registry[block.chunk_id]["doc_id"] == "L_41_2024"


@pytest.mark.local_data
def test_complete_lookup_resolves_old_clause_without_claiming_current_id(builder):
    topic = LookupTopic("historical_maternity", "", (("VBHN_18_2026", 139, (1,)),), "")
    context = complete_topic_context(builder, topic, "ngày 2025-10-01")
    assert context is not None
    assert context.available_chunk_ids == {"L_45_2019#d139-k1"}
    assert "06 tháng" in context.evidence_blocks[0].content
    assert "07 tháng" not in context.evidence_blocks[0].content


@pytest.mark.local_data
def test_historical_chunk_is_not_current_law_and_stale_index_metadata_cannot_win(builder):
    old = builder._get_chunk_by_id("L_41_2024#d53-k2-c")
    assert not assess_source(old, query_event_time("", date(2026, 11, 13)))[0]
    current_id = "VBHN_58_2025#d53-k2-c"
    stale = {"chunk_id": current_id, "content": "poisoned stale text", "score": .8,
             "metadata": {"doc_id": "VBHN_58_2025", "effective_from": "2020-01-01"}}
    chosen = resolve_source_version(stale, query_event_time("ngày 2025-10-01"), builder._get_chunk_by_id)
    assert chosen["chunk_id"] == old["chunk_id"]
    assert chosen["content"] == old["content"] and chosen["score"] == .8
    assert "metadata" not in chosen


def test_old_and_consolidated_ids_keep_same_statute_family():
    assert canonical_doc_family("L_45_2019#d139-k1") == canonical_doc_family("VBHN_18_2026") == "BLLD"
    assert canonical_doc_family("L_41_2024#d53-k2-c") == canonical_doc_family("VBHN_58_2025") == "BHXH"
    assert canonical_doc_family("L_58_2014#d34-k2-c") == "BHXH"


@pytest.mark.local_data
def test_renumbered_old_father_leave_keeps_shared_30_day_window(builder):
    from rag.maternity_duration import birth_leave_duration
    query = "Tôi là lao động nam đang đóng BHXH. Vợ sinh đôi không phẫu thuật ngày 01/02/2025, tôi được nghỉ mấy ngày?"
    result = birth_leave_duration(query, builder)
    assert result and result.topic and not result.clarification
    assert "10 ngày làm việc" in result.topic.guide and "Điều 34" in result.topic.guide
    assert "30 ngày đầu" in result.topic.guide
    assert "Điều 53" not in result.topic.guide and "60 ngày" not in result.topic.guide
    context = complete_topic_context(builder, result.topic, query)
    assert context and {b.chunk_id for b in context.evidence_blocks} == {"L_58_2014#d34-k2", "L_58_2014#d34-k2-c"}
    assert "30 ngày đầu" in " ".join(context.evidence_blocks[0].content.split())


@pytest.mark.local_data
def test_2014_shared_tail_is_not_mislabeled_as_point_d(builder):
    parent = builder._get_chunk_by_id("L_58_2014#d34-k2")
    point = builder._get_chunk_by_id("L_58_2014#d34-k2-d")
    assert "30 ngày đầu" in " ".join(parent["content"].split())
    assert "30 ngày" not in point["content"]
    assert "14 ngày" in " ".join(point["content"].split())


def test_historical_mapping_cycle_cannot_loop(monkeypatch):
    import rag.legal_time as legal_time
    monkeypatch.setattr(legal_time, "HISTORICAL_PROVISION_VERSIONS", {"A#d1": ("B#d1", "2020-01-01"), "B#d1": ("A#d1", "2020-01-01")})
    rows = {cid: {"chunk_id": cid, "effective_from": "2030-01-01", "status": "EFFECTIVE"} for cid in ("A#d1", "B#d1")}
    assert resolve_source_version(rows["A#d1"], query_event_time("ngày 01/01/2025"), rows.get) is None


def test_admin_delta_refreshes_old_schema_before_stamping_new_metadata(tmp_path):
    from app.admin_jobs import _apply_chroma_delta
    baseline = tmp_path / "baseline"
    baseline.mkdir()
    (baseline / "chroma.sqlite3").write_bytes(b"test fixture")
    calls = []
    store = SimpleNamespace(
        persist_dir=tmp_path / "staging", embedding_model=SimpleNamespace(model_name="test"),
        load_index_meta=lambda: {"model_name": "test", "metadata_schema_version": 1},
        build_index=lambda **kwargs: calls.append(kwargs),
    )
    _apply_chroma_delta(store, tmp_path / "corpus.jsonl", [], baseline, None, 0)
    assert calls == [{"force": False, "batch_size": 32}]


@pytest.mark.local_data
def test_chat_service_keeps_event_date_when_expanding_source_quotes(builder):
    from app.chat_service import ChatService
    from rag.output_validator import ValidatedResponse
    row = builder._get_chunk_by_id("L_41_2024#d53-k2-c")
    question = "Quy định nghỉ khi vợ sinh đôi ngày 01/10/2025?"
    context = builder.build_context([row], query=question, expand_siblings=False, enforce_statutory_bridge=False)
    response = ValidatedResponse(raw_answer="10 ngày làm việc", final_answer="10 ngày làm việc",
                                 cited_chunk_ids=[row["chunk_id"]], rejected_chunk_ids=[], formatted_citations="",
                                 is_fully_grounded=True)
    result = SimpleNamespace(
        is_smalltalk=False, validated_response=response, formatted_context=context,
        retrieved_chunks=[row], resolved_query=question, route_decision=SimpleNamespace(strategy="hybrid"),
        total_latency_ms=1, locked_chunk_ids=[], retrieval_method="test", graph_expanded_chunk_ids=[],
    )
    chain = SimpleNamespace(memory=SimpleNamespace(history=[]), context_builder=builder, run=lambda *a, **kw: result)
    payload = ChatService(chain=chain).ask(question, update_memory=False, bypass_cache=True)
    assert payload["answer"] == "10 ngày làm việc"
    assert "sinh đôi" in payload["citations"][0]["excerpt"]
    assert "14 ngày" in response.verbatim_legal_text
    assert "vợ sinh con thứ hai" not in response.verbatim_legal_text
