"""Restore workplace safety provisions and the authority that administers them, with their Gazette pages."""
from pathlib import Path

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import provision_metadata
from ingestion.parser import LegalParser
from ingestion.schemas import LegalChunk, PageText
from rag.embeddings import format_retrieval_text

DOC_ID = "ND_39_2016"
SOURCE = (Path(__file__).resolve().parents[1] / "data/raw/extended_wave2/occupational_safety"
          / "07_39_2016_ND_CP_Thi_Hanh_Luat_ATVSLD.txt")
GAZETTE = "https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-39-2016-nd-cp-19831/14231.htm"


def restore_safety_decree(rows: list[dict]) -> list[dict]:
    if not any(row.get("doc_id") == DOC_ID for row in rows):
        return rows
    metadata = {**VERIFIED_METADATA[DOC_ID], "extraction_method": "official_text", "text_source_url": GAZETTE}
    pages = [PageText(doc_id=DOC_ID, filename=SOURCE.name, page_number=n, text=page)
             for n, page in enumerate(SOURCE.read_text(encoding="utf-8").split("\f"), 1)]
    parsed = LegalParser(metadata).parse_pages(pages)
    if {c.article_number for c in parsed} != {str(i) for i in range(1, 49)}:
        raise ValueError("The Gazette text of Decree 39 must contain articles 1 to 48")
    corrected = []
    for chunk in parsed:
        record = chunk.model_dump()
        record.update(provision_metadata(record))
        record["retrieval_text"] = format_retrieval_text(record, enrich_parent=False)
        corrected.append(record)
    authority = "ND_276_2026"
    excerpt = SOURCE.with_name("13_ND276_2026_Article2_14_d.txt")
    article = dict(VERIFIED_METADATA[authority], chunk_id=f"{authority}#d2-k14-d", article_number="2",
                   article_title="Nhiệm vụ và quyền hạn", clause_number="14", point="d",
                   source_file=excerpt.name, content=excerpt.read_text(encoding="utf-8").strip(),
                   source_page_start=7, source_page_end=7, extraction_method="official_text",
                   text_source_url="https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-276-2026-nd-cp-470044/67020.htm")
    article["retrieval_text"] = format_retrieval_text(article, enrich_parent=False)
    LegalChunk.model_validate(article)
    # An old excerpt labelled the accident classification as Art 2 and the
    # investigation file as Art 35. Remove those old identities from search.
    return [r for r in rows if r.get("doc_id") != DOC_ID and r.get("chunk_id") != article["chunk_id"]] + corrected + [article]
