"""Exact source hierarchy, table columns, appendices and partial repeal, not legal certification."""
from ingestion.retirement_source import (
    repair_nd158_and_partial_validity_records,
    repair_retirement_records,
    reviewed_retirement_records,
)
from rag.legal_time import assess_source, query_event_time, resolve_source_version


def test_only_real_clauses_points_and_appendices_survive():
    rows = {r["chunk_id"]: r for r in reviewed_retirement_records()}
    assert "ND_135_2020#d5-k1-c" in rows
    assert "từ 61% trở lên" in rows["ND_135_2020#d5-k1-c"]["content"]
    for cid in ["d5-k3", "d5-k4", "d5-k5", "d5-k6", "d4-k3", "d6-k3"]:
        assert f"ND_135_2020#{cid}" not in rows
    for cid in ["d7-k1", "d7-k2", "d7-k3", "d7-k3-a", "d7-k3-b", "d8-k2-a", "pl-i-1", "pl-i-2", "pl-ii-1", "pl-ii-2", "pl-iii"]:
        assert f"ND_135_2020#{cid}" in rows
    assert "56 tuổi 6 tháng | 2026 | 52 tuổi" in rows["ND_135_2020#d5-k2"]["content"]
    assert "61 tuổi 6 tháng | 2026 | 57 tuổi" in rows["ND_135_2020#d4-k2"]["content"]
    assert "| 10/1964 | 61 tuổi 6 tháng | 5/2026 |" in rows["ND_135_2020#pl-i-1"]["content"]
    assert "| 5/1969 | 57 tuổi | 6/2026 |" in rows["ND_135_2020#pl-i-2"]["content"]
    assert "| 10/1969 | 56 tuổi 6 tháng | 5/2026 |" in rows["ND_135_2020#pl-ii-1"]["content"]
    assert "| 5/1974 | 52 tuổi | 6/2026 |" in rows["ND_135_2020#pl-ii-2"]["content"]
    assert "24. Nhân viên, công nhân giám sát an toàn trong hầm lò." in rows["ND_135_2020#pl-iii"]["content"]
    assert all("201650" in r["official_source"] for r in rows.values())


def test_repealed_clauses_and_appendix_iii_are_historical_only():
    rows = {r["chunk_id"]: r for r in reviewed_retirement_records()}
    for cid in ("ND_135_2020#d3-k2", "ND_135_2020#d7-k1", "ND_135_2020#d7-k3-a", "ND_135_2020#d8-k2-a", "ND_135_2020#pl-iii"):
        old = rows[cid]
        assert assess_source(old, query_event_time("Ngày 30/06/2025"))[0], cid
        assert not assess_source(old, query_event_time("Ngày 01/07/2025"))[0], cid
        assert not assess_source(old, query_event_time("Năm 2026"))[0], cid
    for cid in ("ND_135_2020#d3-k1", "ND_135_2020#d7-k2", "ND_135_2020#d8-k1", "ND_135_2020#pl-i-1", "ND_135_2020#pl-ii-2"):
        assert assess_source(rows[cid], query_event_time("Năm 2026"))[0], cid


def test_nd158_appendix_i_falls_back_to_nd135_appendix_iii_before_july_2025():
    nd135 = reviewed_retirement_records()
    combined, _ = repair_nd158_and_partial_validity_records(nd135)
    by_id = {r["chunk_id"]: r for r in combined}
    nd158_pl1 = by_id["ND_158_2025#pl-i"]
    assert assess_source(nd158_pl1, query_event_time("Năm 2026"))[0]
    hist = resolve_source_version(nd158_pl1, query_event_time("Ngày 15/06/2025"), by_id.get)
    assert hist is not None and hist["chunk_id"] == "ND_135_2020#pl-iii"


def test_repair_is_idempotent_and_preserves_other_documents():
    other = {"chunk_id": "OTHER#d1", "doc_id": "OTHER", "content": "untouched"}
    old = {"chunk_id": "ND_135_2020#d5-k6", "doc_id": "ND_135_2020", "content": "invented"}
    repaired, changes = repair_retirement_records([other, old])
    assert repaired[0] == other and changes
    repeated, second = repair_retirement_records(repaired)
    assert repeated == repaired and not second


def test_birth_month_and_year_do_not_become_historical_event_time():
    rows = {r["chunk_id"]: r for r in reviewed_retirement_records()}
    ev = query_event_time("Lao động nam sinh tháng 3 năm 1965 làm việc bình thường thì nghỉ hưu năm nào?")
    assert not ev.explicit and not ev.error
    assert assess_source(rows["ND_135_2020#pl-i-1"], ev)[0]
    # Childbirth in 2025/2026 remains an explicit legal event date
    birth_event = query_event_time("Lao động nữ sinh con tháng 10 năm 2025 được nghỉ mấy tháng?")
    assert birth_event.explicit and birth_event.start.year == 2025

