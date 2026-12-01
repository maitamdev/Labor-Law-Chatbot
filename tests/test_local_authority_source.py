"""Authority delegation must be conditional, dated and tied to the actual source."""
from datetime import date

import pytest

from ingestion.local_authority_source import repair_authority_records
from rag.legal_time import EventTime, assess_source


def seed():
    return [{"doc_id": "ND_129_2025", "chunk_id": "ND_129_2025#d42-k2", "article_number": "42",
             "clause_number": "2", "content": "2. Theo quy định tại điểm d khoản 1 Điều 34.",
             "source_page_start": 20, "source_page_end": 20}]


def test_missing_authority_source_preserves_existing_text_and_adds_exact_identities():
    original = seed()
    rows, changes = repair_authority_records(original)
    by_id = {r["chunk_id"]: r for r in rows}
    assert original[0]["source_page_start"] == 20
    assert rows[0]["content"] == original[0]["content"]
    assert rows[0]["source_page_start"] == 16
    assert len(by_id) == 8 and len(changes) == 8
    delegation = by_id["ND_129_2025#d67"]
    assert "trong trường hợp được ủy quyền" in delegation["content"]
    assert delegation["source_page_start"] == 25
    for point in ("a", "b"):
        child = by_id[f"ND_129_2025#d80-k2-{point}"]
        assert child["content"] in by_id["ND_129_2025#d80-k2"]["content"]
        assert child["content"] in by_id["ND_129_2025#d80"]["content"]
    assert repair_authority_records(rows) == (rows, [])


@pytest.mark.parametrize("day,allowed", [
    ("2025-06-30", False), ("2025-07-01", True), ("2026-11-15", True),
    ("2027-02-28", True), ("2027-03-01", False),
])
def test_actual_delegation_interval(day, allowed):
    rows, _ = repair_authority_records(seed())
    article = next(r for r in rows if r["chunk_id"] == "ND_129_2025#d67")
    d = date.fromisoformat(day)
    assert assess_source(article, EventTime(d, d, True))[0] is allowed


def test_partial_repeal_cannot_promote_unreviewed_article():
    d = date(2026, 11, 15)
    assert not assess_source({"doc_id": "ND_129_2025", "chunk_id": "ND_129_2025#d52",
                              "article_number": "52"}, EventTime(d, d))[0]


def test_repair_refuses_conflicting_new_excerpts():
    rows, _ = repair_authority_records(seed())
    next(r for r in rows if r["chunk_id"] == "ND_129_2025#d67")["content"] = "Automatic commune jurisdiction"
    with pytest.raises(ValueError, match="Conflicting"):
        repair_authority_records(rows)
