"""Reviewed excerpts from the signed ND 129/2025 PDF, pages 16, 17, 25, 30.

Do not silently rewrite statutory cross-references: Article 42(2) really says
point d, and Article 69 really says 'Ít nhất 03', in the signed source.
"""
from __future__ import annotations

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import provision_metadata
from ingestion.schemas import LegalChunk
from rag.embeddings import format_retrieval_text

DOC_ID = "ND_129_2025"
PAGE_BY_ARTICLE = {"42": 16, "43": 16, "45": 17, "67": 25, "68": 25, "69": 25, "80": 30}
SOURCE_URL = "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/6/129nd.signed.pdf"
ARTICLE_67 = (
    "Điều 67. Đăng ký nội quy lao động\n"
    "Cơ quan chuyên môn thực hiện nhiệm vụ về lĩnh vực nội vụ thuộc Ủy ban nhân dân cấp xã "
    "thực hiện việc đăng ký nội quy lao động trong trường hợp được ủy quyền của cơ quan "
    "chuyên môn thực hiện nhiệm vụ về lĩnh vực nội vụ thuộc Ủy ban nhân dân cấp tỉnh "
    "theo quy định tại khoản 5 Điều 119 Bộ luật Lao động."
)
CLAUSES_80 = {
    "1": "1. Nghị định này có hiệu lực thi hành từ ngày 01 tháng 7 năm 2025.",
    "2": "2. Nghị định này hết hiệu lực kể từ ngày 01 tháng 3 năm 2027 trừ các trường hợp sau:",
    "3": (
        "3. Trong thời gian các quy định của Nghị định này có hiệu lực, nếu quy định về thẩm quyền, "
        "trách nhiệm quản lý nhà nước, trình tự, thủ tục trong Nghị định này khác với các văn bản "
        "quy phạm pháp luật có liên quan thì thực hiện theo quy định tại Nghị định này."
    ),
}
POINTS_80_2 = {
    "a": (
        "a) Bộ, cơ quan ngang bộ báo cáo Chính phủ đề xuất và được Quốc hội quyết định kéo dài "
        "thời gian áp dụng toàn bộ hoặc một phần Nghị định này;"
    ),
    "b": (
        "b) Luật, nghị quyết của Quốc hội, pháp lệnh, nghị quyết của Ủy ban Thường vụ Quốc hội, "
        "nghị định, nghị quyết của Chính phủ, quyết định của Thủ tướng Chính phủ có quy định về "
        "thẩm quyền, trách nhiệm quản lý nhà nước, trình tự, thủ tục quy định tại Nghị định này "
        "được thông qua hoặc ban hành kể từ ngày 01 tháng 7 năm 2025, có hiệu lực trước ngày "
        "01 tháng 3 năm 2027 và các quy định tương ứng trong Nghị định này hết hiệu lực tại thời "
        "điểm các văn bản quy phạm pháp luật đó có hiệu lực."
    ),
}


def new_excerpts() -> list[dict]:
    """Parents retain their exceptions; points also have separate exact identities."""
    clause2 = "\n".join([CLAUSES_80["2"], *POINTS_80_2.values()])
    article80 = "\n".join(["Điều 80. Hiệu lực thi hành", CLAUSES_80["1"], clause2, CLAUSES_80["3"]])
    specs: list[tuple[str, str, str | None, str | None, str]] = [
        ("67", "Đăng ký nội quy lao động", None, None, ARTICLE_67),
        ("80", "Hiệu lực thi hành", None, None, article80),
    ]
    specs.extend(("80", "Hiệu lực thi hành", k, None, clause2 if k == "2" else v) for k, v in CLAUSES_80.items())
    specs.extend(("80", "Hiệu lực thi hành", "2", k, v) for k, v in POINTS_80_2.items())
    rows = []
    for article, title, clause, point, text in specs:
        cid = f"{DOC_ID}#d{article}" + (f"-k{clause}" if clause else "") + (f"-{point}" if point else "")
        rows.append({"chunk_id": cid, "doc_id": DOC_ID, "article_number": article,
                     "article_title": title, "clause_number": clause, "point": point, "content": text})
    return rows


def repair_authority_records(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    """Add reviewed excerpts only when this scoped document is present; idempotent."""
    if not any(r.get("doc_id") == DOC_ID for r in rows):
        return rows, []
    by_id = {r["chunk_id"]: r for r in rows}
    if len(by_id) != len(rows):
        raise ValueError("Duplicate source identities")
    pending = list(rows)
    for new in new_excerpts():
        old = by_id.get(new["chunk_id"])
        if old is not None:
            if any(old.get(k) != v for k, v in new.items()):
                raise ValueError(f"Conflicting reviewed excerpt: {new['chunk_id']}")
        else:
            pending.append(new)
    result, changes = [], []
    for original in pending:
        row = dict(original)
        if row.get("doc_id") == DOC_ID and row.get("article_number") in PAGE_BY_ARTICLE:
            row.update(VERIFIED_METADATA[DOC_ID])
            page = PAGE_BY_ARTICLE[row["article_number"]]
            row.update(source_file="129_2025_ND_CP.pdf", source_page_start=page, source_page_end=page,
                       extraction_method="manual_pdf_verified", text_source_url=SOURCE_URL,
                       needs_review=False)
            row.update(provision_metadata(row))
            row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
            LegalChunk.model_validate(row)
            old = by_id.get(row["chunk_id"])
            if old != row:
                changes.append({"chunk_id": row["chunk_id"], "added": old is None,
                                "fields": sorted(k for k in row if old is None or old.get(k) != row[k])})
        result.append(row)
    return result, changes
