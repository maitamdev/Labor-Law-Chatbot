"""Eight missing equations, visually transcribed from signed NĐ159/2025.

Only exact reviewed source bodies may be repaired. This is a transcription,
not permission to compute benefits without eligibility, rates and adjustments.
"""
from __future__ import annotations

import hashlib

from ingestion.schemas import LegalChunk
from scripts.repair_corpus_v3 import format_retrieval_text

SOURCE_URL = "https://datafiles.chinhphu.vn/cpp/files/vbpq/2025/6/159-cp.signed.pdf"
SOURCE_FILE = "data/raw/official_digital/159_2025_ND_CP_signed.pdf"
SOURCE_SHA256 = "8ffa3bdce6cdf2856eb0ffd21161dc194d38f8c7ff88114b91e24ea3d7b07b36"

# chunk -> original content SHA256, signed PDF pages (one-based), equation.
FORMULAS = {
    "ND_159_2025#d6-k2": (
        "6937532b7e05863b4eed9bddc1c8c709fd5101cb54b2b19e306d496abe15e7d2", (4, 5),
        "MĐ1 = Σ[i = 1..(n × 12)] ((TNi × 22%) / (1 + r)^(i - 1)).",
    ),
    "ND_159_2025#d7-k2": (
        "6cc766db172e85b02943b001bf7b3d6147a71b00d0eb51e79149e26735589a9c", (5, 5),
        "MĐ2 = Σ[i = 1..t] ((TNi × 22%) × (1 + r)^i).",
    ),
    "ND_159_2025#d8-k3": (
        "ef3cd763013ad8ccbbfb2f7487db6ff31f40f8e41cee2830cf2e383c73209d45", (6, 6),
        "HT = Σ[i = (n × 12 - m + 1)..(n × 12)] ((TNi × 22%) / (1 + r)^(i - 1)) - M.",
    ),
    "ND_159_2025#d10-k2": (
        "520bf06c829c58d311a8c06c714d4df97dc4d1788fa40afd2766596727e676b2", (7, 8),
        "Hệ số điều chỉnh thu nhập tháng đã đóng bảo hiểm xã hội của năm t = "
        "(Chỉ số giá tiêu dùng bình quân năm liền kề trước năm người tham gia bảo hiểm xã hội tự nguyện "
        "hưởng bảo hiểm xã hội tính theo gốc so sánh bình quân năm 2008) / "
        "(Chỉ số giá tiêu dùng bình quân năm t tính theo gốc so sánh bình quân năm 2008).",
    ),
    "ND_159_2025#d11-k4": (
        "63ebb177a7a1b6081811cb3c8af188e5ad0589ddf8b3b8dd850db8bff612fa93", (9, 9),
        "Mức bình quân tiền lương và thu nhập làm căn cứ đóng bảo hiểm xã hội = "
        "(Mức bình quân tiền lương làm căn cứ đóng bảo hiểm xã hội bắt buộc × "
        "Tổng số tháng đóng bảo hiểm xã hội bắt buộc + Tổng các mức thu nhập làm căn cứ đóng "
        "bảo hiểm xã hội tự nguyện) / (Tổng số tháng đóng bảo hiểm xã hội bắt buộc + "
        "Tổng số tháng đóng bảo hiểm xã hội tự nguyện).",
    ),
    "ND_159_2025#d14-k3": (
        "ac77004638b6a1c09b0bbccf8a2d97c7ef3f03fabab52a3bfe84e14e57a8a49f", (12, 12),
        "Ttt = (Mbq × 2 × N) / TChtxh.",
    ),
    "ND_159_2025#d14-k5": (
        "604ac97d84c8a33ff1e0f243d010cc56800e88da9f48cf09386d75b3fa746d4a", (13, 13),
        "STmlct = (Tdt - Ttt) × TChtxh.",
    ),
    "ND_159_2025#d14-k8": (
        "ed3746c3f1226e8d61274c15b31eeed2d94aae5c9a8081e83f892c2f1b442bff", (14, 14),
        "TCtt = TChtxh + ((Ttt - Tdt) × TChtxh) / Tdt.",
    ),
}


def restore_equation(text: str, chunk_id: str) -> str:
    spec = FORMULAS.get(chunk_id)
    if spec is None:
        return text
    expected, _, equation = spec
    # Remove only our exact insertion to authenticate the rest of the clause.
    original = text.replace(equation + "\n", "", 1)
    if hashlib.sha256(original.encode("utf-8")).hexdigest() != expected:
        raise ValueError(f"Unreviewed voluntary-insurance formula/source: {chunk_id}")
    if equation in text:
        return text
    if text.count("Trong đó:") != 1:
        raise ValueError(f"Equation insertion point is ambiguous: {chunk_id}")
    return text.replace("Trong đó:", equation + "\nTrong đó:", 1)


def repair_voluntary_formula_records(rows: list[dict]) -> tuple[list[dict], list[dict]]:
    result, changes = [], []
    for original in rows:
        row = dict(original)
        spec = FORMULAS.get(row["chunk_id"])
        if spec is not None:
            if row.get("doc_id") != "ND_159_2025":
                raise ValueError("Formula source identity mismatch")
            row["content"] = restore_equation(row["content"], row["chunk_id"])
            start, end = spec[1]
            row.update(source_file="159_2025_ND_CP_signed.pdf", source_page_start=start,
                       source_page_end=end, extraction_method="manual_pdf_verified",
                       text_source_url=SOURCE_URL, needs_review=False)
            row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
            LegalChunk.model_validate(row)
            if row != original:
                changes.append({"chunk_id": row["chunk_id"], "before": original, "after": row})
        result.append(row)
    if len({r["chunk_id"] for r in result}) != len(result):
        raise ValueError("Duplicate source identities")
    return result, changes
