"""Restore the amended six training groups from the gazetted consolidation, PDF page 12."""
from __future__ import annotations

import re
from pathlib import Path

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import provision_metadata
from ingestion.schemas import LegalChunk
from rag.embeddings import format_retrieval_text

TRAINING_DOC = "VBHN_2279_2023"
SOURCE = (Path(__file__).resolve().parents[1] / "data/raw/extended_wave2/occupational_safety"
          / "12_2279_2023_Article17.txt")
PDF = "https://congbaocdn.chinhphu.vn/CongBaoCP/VanBan/2023/6/39619/45466-1-2023793-7942279-vbhn-bldtbxh.pdf"


def training_group_records() -> list[dict]:
    clauses = SOURCE.read_text(encoding="utf-8").splitlines()
    if len(clauses) != 6:
        raise ValueError("Expected all six occupational safety training groups")
    records = []
    for number, clause in enumerate(clauses, 1):
        if not re.match(rf"^{number}\. Nhóm {number}: ", clause):
            raise ValueError(f"Missing original heading for training group {number}")
        row = dict(VERIFIED_METADATA[TRAINING_DOC], chunk_id=f"{TRAINING_DOC}#d17-k{number}", article_number="17",
                   article_title="Đối tượng tham dự khóa huấn luyện an toàn, vệ sinh lao động",
                   clause_number=str(number), point=None, content=clause, source_file=SOURCE.name,
                   source_page_start=12, source_page_end=12, extraction_method="official_text",
                   text_source_url=PDF, needs_review=False)
        row.update(provision_metadata(row))
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        LegalChunk.model_validate(row)
        records.append(row)
    return records


def add_training_groups(rows: list[dict]) -> list[dict]:
    if not any(row["doc_id"] == "ND_44_2016" for row in rows):
        return rows
    existing = {row["chunk_id"]: row for row in rows}
    additions = []
    for row in training_group_records():
        previous = existing.get(row["chunk_id"])
        if previous is None:
            additions.append(row)
        elif previous["content"] != row["content"]:
            raise ValueError(f"Conflicting training group in corpus: {row['chunk_id']}")
    return rows + additions if additions else rows
