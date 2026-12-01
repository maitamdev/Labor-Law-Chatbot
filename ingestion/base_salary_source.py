"""Official Article 3(2) excerpts used for the BHXH reference salary."""
from __future__ import annotations

from config.metadata_registry import get_verified_metadata


def salary_clauses() -> tuple[dict, dict]:
    def clause(doc_id, content, **source):
        return dict(get_verified_metadata(doc_id), chunk_id=f"{doc_id}#d3-k2", article_number="3",
                    article_title="Mức lương cơ sở", clause_number="2", extraction_method="official_text",
                    temporal_verified=True, content=content, **source)

    return (
        clause("ND_73_2024", "2. Từ ngày 01 tháng 7 năm 2024, mức lương cơ sở là 2.340.000 đồng/tháng.",
               text_source_url="https://xaydungchinhsach.chinhphu.vn/toan-van-nghi-dinh-73-2024-nd-cp-quy-dinh-muc-luong-co-so-va-che-do-tien-thuong-119240701121328994.htm"),
        clause("ND_161_2026", "2. Từ ngày 01 tháng 7 năm 2026, mức lương cơ sở là 2.530.000 đồng/tháng.",
               source_page_start=3, source_page_end=3),
    )


def add_salary_clauses(records: list[dict]) -> list[dict]:
    from ingestion.schemas import LegalChunk
    from rag.embeddings import format_retrieval_text

    indexed = {row["chunk_id"]: row for row in records}
    if "VBHN_58_2025#d141-k13" not in indexed:
        return records
    additions = []
    for row in salary_clauses():
        previous = indexed.get(row["chunk_id"])
        if previous:
            if previous["content"] != row["content"]:
                raise ValueError(f"Conflicting base salary provision: {row['chunk_id']}")
            continue
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        LegalChunk.model_validate(row)
        additions.append(row)
    return records + additions if additions else records
