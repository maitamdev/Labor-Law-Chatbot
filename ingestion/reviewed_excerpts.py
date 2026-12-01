"""Rebuild audited excerpts while retaining the page numbers of the official PDFs."""
import json
from pathlib import Path

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import provision_metadata
from ingestion.parser import LegalParser
from ingestion.schemas import LegalChunk, PageText
from rag.embeddings import format_retrieval_text

RAW = Path(__file__).resolve().parents[1] / "data/raw"
FILES = {
    "ND_176_2025": "extended_wave2/social_insurance/05_176_2025_ND_CP_Tro_Cap_Huu_Tri_Xa_Hoi.txt",
    "VBHN_04_BNV_2026": "extended_wave2/occupational_safety/08_04_VBHN_BNV_2026_Bao_Hiem_TNLD_BNN.txt",
    "VBHN_05_BNV_2026": "extended_wave2/occupational_safety/09_05_VBHN_BNV_2026_Muc_Dong_Quy_TNLD_BNN.txt",
    "VBHN_06_BNV_2026": "extended_wave2/occupational_safety/10_06_VBHN_BNV_2026_Che_Do_TNLD_BNN.txt",
    "ND_335_2026": "extended_wave2/social_insurance/335_2026_articles_31_33.json",
    "NQ_28_2026": "core/28_2026_QH16_articles_2_13.json",
}

ARTICLE_TITLES = {
    "ND_335_2026": {"31": "Sửa đổi, bổ sung một số điều của Nghị định số 176/2025/NĐ-CP quy định chi tiết "
                         "và hướng dẫn thi hành một số điều của Luật Bảo hiểm xã hội về trợ cấp hưu trí xã hội",
                    "32": "Hiệu lực thi hành", "33": "Quy định chuyển tiếp"},
    "NQ_28_2026": {"2": "Ngày Văn hóa Việt Nam", "13": "Điều khoản thi hành"},
}


def reviewed_rows(doc: str) -> list[dict]:
    path = RAW / FILES[doc]
    meta = dict(VERIFIED_METADATA[doc], source_file=path.name, extraction_method="official_text",
                text_source_url=VERIFIED_METADATA[doc]["official_source"])
    text = path.read_text(encoding="utf-8")
    if path.suffix == ".txt":
        pages = [PageText(doc_id=doc, filename=path.name, page_number=i, text=part)
                 for i, part in enumerate(text.split("\f"), 1)]
        chunks = LegalParser(meta).parse_pages(pages)
    else:
        # Keep nested quotations in an amending clause under the amending instrument.
        chunks = []
        for item in json.loads(text):
            art, clause = item["article_number"], item["clause_number"]
            chunks.append(LegalChunk(**meta, **item, article_title=ARTICLE_TITLES[doc][art],
                                     chunk_id=f"{doc}#d{art}-k{clause}"))
    records = []
    for chunk in chunks:
        row = chunk.model_dump()
        row.update(provision_metadata(row))
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        records.append(row)
    return records


def restore_reviewed_excerpts(rows: list[dict]) -> list[dict]:
    docs = {row.get("doc_id") for row in rows}
    selected = [doc for doc in FILES if doc in docs or
                (doc == "ND_335_2026" and "ND_176_2025" in docs) or
                (doc == "NQ_28_2026" and "VBHN_18_2026" in docs)]
    retained = [row for row in rows if row.get("doc_id") not in selected]
    return retained + [row for doc in selected for row in reviewed_rows(doc)]
