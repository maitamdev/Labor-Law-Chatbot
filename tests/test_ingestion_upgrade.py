# -*- coding: utf-8 -*-
"""Unit and corpus quality tests for upgraded legal ingestion, schema, OCR, and v3 repair."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pymupdf
import pytest
from pydantic import ValidationError

from config.metadata_registry import VERIFIED_METADATA, get_verified_metadata
from ingestion.cleaner import TextCleaner
from ingestion.diacritic_restorer import LegalDiacriticRestorer
from ingestion.ocr import OCRProcessor
from ingestion.parser import (
    APPENDIX_PATTERN,
    ARTICLE_PATTERN,
    CLAUSE_PATTERN,
    POINT_PATTERN,
    LegalParser,
    slugify_legal_id,
)
from ingestion.schemas import LegalChunk, PageText
from scripts.repair_corpus_v3 import ND_293_RATE_SUMMARY, repair_corpus_records

CORPUS_V3_PATH = Path("data/processed/legal_documents_v3.jsonl")


# ==============================================================================
# 1. METADATA REGISTRY COMPLETENESS
# ==============================================================================


def test_metadata_registry_completeness_and_core_five():
    core_five = ["VBHN_18_2026", "ND_145_2020", "TT_10_2020", "ND_293_2025", "ND_12_2022"]
    for doc_id in core_five:
        meta = get_verified_metadata(doc_id)
        assert meta["domain"] == "CORE_LABOR", f"{doc_id} must have CORE_LABOR domain"
        assert meta["scope_tier"] == "core", f"{doc_id} must have core scope_tier"

    valid_tiers = {"core", "extended", "extended_wave2", "excluded"}
    for doc_id, entry in VERIFIED_METADATA.items():
        assert entry.get("domain") and entry["domain"] != "UNKNOWN", f"{doc_id} missing domain"
        assert entry.get("scope_tier") in valid_tiers, f"{doc_id} has invalid scope_tier: {entry.get('scope_tier')}"


# ==============================================================================
# 2. LEGALCHUNK SCHEMA VALIDATION (LEGACY + V3 + STRICT TYPES)
# ==============================================================================


def test_legal_chunk_validates_legacy_and_v3_records():
    legacy_payload: dict[str, Any] = {
        "chunk_id": "TT_10_2020#d1-k1",
        "doc_id": "TT_10_2020",
        "doc_title": "Thông tư 10/2020/TT-BLĐTBXH",
        "article_number": "1",
        "clause_number": "1",
        "content": "1. Phạm vi điều chỉnh.",
        "source_file": "03_10_2020_TT_BLDTBXH.pdf",
        "source_page_start": 1,
        "source_page_end": 1,
        "legal_status": "REPEALED",
    }
    legacy_chunk = LegalChunk.model_validate(legacy_payload)
    assert legacy_chunk.status == "REPEALED"
    assert legacy_chunk.legal_status == "REPEALED"

    v3_payload: dict[str, Any] = {
        "chunk_id": "VBHN_18_2026#d154-k8a",
        "doc_id": "VBHN_18_2026",
        "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
        "document_no": "18/VBHN-VPQH",
        "document_type": "Văn bản hợp nhất",
        "source_role": "FRAMEWORK_LAW",
        "article_number": "154",
        "clause_number": "8a",
        "vbhn_footnote": "55",
        "content": "8a. Nhân lực công nghiệp công nghệ số chất lượng cao.",
        "retrieval_text": "Văn bản: BLLĐ | Điều 154 | Khoản 8a\nNội dung: 8a. Nhân lực...",
        "source_file": None,
        "source_page_start": 0,
        "source_page_end": 0,
        "status": "CURRENT",
        "domain": "CORE_LABOR",
        "scope_tier": "core",
        "metadata_backfill_at": "2026-11-11T00:00:00+00:00",
        "low_confidence_pages": [2],
        "needs_review": True,
    }
    v3_chunk = LegalChunk.model_validate(v3_payload)
    assert v3_chunk.clause_number == "8a"
    assert v3_chunk.vbhn_footnote == "55"
    assert v3_chunk.source_role == "FRAMEWORK_LAW"
    assert v3_chunk.needs_review is True


def test_legal_chunk_rejects_unknown_fields_and_invalid_types():
    base: dict[str, Any] = {
        "chunk_id": "TEST#d1",
        "doc_id": "TEST",
        "doc_title": "Test",
        "content": "Điều 1. Nội dung.",
        "source_page_start": 1,
        "source_page_end": 1,
    }

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "unexpected_extra_field": "boom"})

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "source_page_start": "abc"})

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "source_page_start": True})

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "source_page_start": -1})

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "doc_id": 12345})

    with pytest.raises(ValidationError):
        LegalChunk.model_validate({**base, "needs_review": "not_bool"})


# ==============================================================================
# 3. ALPHANUMERIC ARTICLES, AMENDED CLAUSES & VBHN FOOTNOTES
# ==============================================================================


def test_vbhn_clause_and_point_splitting_with_footnotes():
    cleaner = TextCleaner()
    raw_text = (
        "Điều 154. Người lao động nước ngoài làm việc tại Việt Nam không thuộc diện cấp giấy phép lao động\n"
        "8. Người nước ngoài kết hôn với người Việt Nam và sinh sống trên lãnh thổ Việt Nam;\n"
        "8a.55 Nhân lực công nghiệp công nghệ số chất lượng cao theo quy định của pháp luật về công nghiệp công nghệ số.\n"
        "55 Khoản này được bổ sung theo quy định tại khoản 4 Điều 49 của Luật Công nghiệp công nghệ số số 71/2025/QH15, có hiệu lực kể từ ngày 01 tháng 01 năm 2026.\n\n"
        "Điều 61. Học nghề, tập nghề để làm việc cho người sử dụng lao động\n"
        "2. Tập nghề để làm việc cho người sử dụng lao động. Thời hạn tập nghề không quá 03 tháng.\n"
        "3.33 Người sử dụng lao động tuyển người vào học nghề, tập nghề để làm việc cho mình thì không được thu học phí.\n\n"
        "Điều 21a.15 Quyền gia nhập Công đoàn\n"
        "1.76 Ngay sau khi nhận đơn yêu cầu, Chánh án Tòa án quyết định thành lập Hội đồng:\n"
        "a)15 Việc thương lượng tập thể được thực hiện theo nguyên tắc tự nguyện;\n"
        "2.3 Công đoàn cơ sở là tổ chức cơ sở của Công đoàn Việt Nam.\n"
        "4.5 (được bãi bỏ)\n"
    )
    cleaned_page = cleaner.clean_page(
        PageText(doc_id="VBHN_18_2026", filename="vbhn.pdf", page_number=1, text=raw_text)
    )
    chunks = LegalParser({"doc_id": "VBHN_18_2026", "doc_title": "Bộ luật Lao động"}).parse_pages([cleaned_page])
    by_id = {c.chunk_id: c for c in chunks}

    assert "VBHN_18_2026#d154-k8" in by_id
    assert "VBHN_18_2026#d154-k8a" in by_id
    c_8a = by_id["VBHN_18_2026#d154-k8a"]
    assert c_8a.clause_number == "8a"
    assert c_8a.vbhn_footnote == "55"
    assert c_8a.content.startswith("8a. Nhân lực công nghiệp công nghệ số")
    assert "8a.55" not in c_8a.content
    assert "8a" not in by_id["VBHN_18_2026#d154-k8"].content
    assert c_8a.amendment_source is not None and "71/2025/QH15" in c_8a.amendment_source

    c_61_3 = by_id["VBHN_18_2026#d61-k3"]
    assert c_61_3.clause_number == "3"
    assert c_61_3.vbhn_footnote == "33"
    assert c_61_3.content == (
        "3. Người sử dụng lao động tuyển người vào học nghề, tập nghề để làm việc cho mình thì không được thu học phí."
    )

    c_21a_1 = by_id["VBHN_18_2026#d21a-k1"]
    assert c_21a_1.article_number == "21a"
    assert c_21a_1.article_title == "Quyền gia nhập Công đoàn"
    assert c_21a_1.vbhn_footnote == "76"
    assert c_21a_1.content.startswith("1. Ngay sau khi nhận đơn yêu cầu")

    c_21a_1a = by_id["VBHN_18_2026#d21a-k1-a"]
    assert c_21a_1a.point == "a"
    assert c_21a_1a.vbhn_footnote == "15"
    assert c_21a_1a.content.startswith("a) Việc thương lượng tập thể")

    c_21a_2 = by_id["VBHN_18_2026#d21a-k2"]
    assert c_21a_2.clause_number == "2"
    assert c_21a_2.vbhn_footnote == "3"

    c_21a_4 = by_id["VBHN_18_2026#d21a-k4"]
    assert c_21a_4.clause_number == "4"
    assert c_21a_4.vbhn_footnote == "5"
    assert c_21a_4.content == "4. (được bãi bỏ)"


def test_numeric_thousands_and_decimals_not_confused_with_vbhn_clauses():
    assert CLAUSE_PATTERN.match("10.000 BTU trở lên.") is None
    assert CLAUSE_PATTERN.match("10.500 BTU trở lên.") is None
    assert CLAUSE_PATTERN.match("1.5 lần mức lương tối thiểu vùng.") is None
    assert ARTICLE_PATTERN.match("Điều 5a. Quy định bổ sung") is not None
    assert POINT_PATTERN.match("a)15 Nội dung điểm a.") is not None


# ==============================================================================
# 4. UNICODE SLUG & HIERARCHICAL APPENDIX CHUNKING
# ==============================================================================


def test_unicode_slugify_preserves_transliterated_vietnamese_letters():
    slug = slugify_legal_id("Phụ lục: DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU")
    assert slug == "phu-luc-danh-muc-dia-ban-ap-dung-muc-luong-toi-thieu"
    assert "ph-l-c" not in slug
    assert "dia-ban" in slug


def test_appendix_pattern_and_hierarchical_region_province_preservation():
    m = APPENDIX_PATTERN.match("Phụ lục DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU")
    assert m is not None
    assert m.group(1) == "Phụ lục"
    assert m.group(2) == "DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU"

    # Build a multi-page > 4,000 char regional locality appendix to test continuation headers
    communes_block_1 = ", ".join(f"Xã Phú Thọ {i:03d}" for i in range(1, 210))
    communes_block_2 = ", ".join(f"Xã Phú Thọ {i:03d}" for i in range(210, 320))
    page1 = PageText(
        doc_id="ND_293_2025",
        filename="nd293.pdf",
        page_number=1,
        text=(
            "Điều 5. Hiệu lực thi hành\n"
            "Nghị định này có hiệu lực từ ngày 01/01/2026.\n"
            "Phụ lục DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU\n"
            "12. Tỉnh Phú Thọ\n"
            f"- Vùng II, gồm các phường Việt Trì, Nông Trang và các xã: {communes_block_1},"
        ),
    )
    page2 = PageText(
        doc_id="ND_293_2025",
        filename="nd293.pdf",
        page_number=2,
        text=(
            f"{communes_block_2}.\n"
            "- Vùng III, gồm các xã Lâm Thao, Phù Ninh.\n"
            "13. Thành phố Hải Phòng\n"
            "- Vùng I, gồm các phường Hồng Bàng, Ngô Quyền."
        ),
    )

    chunks = LegalParser({"doc_id": "ND_293_2025", "doc_title": "Nghị định 293/2025/NĐ-CP"}).parse_pages([page1, page2])
    app_chunks = [c for c in chunks if c.article_number is None]
    assert len(app_chunks) >= 2
    assert app_chunks[0].chunk_id.startswith("ND_293_2025#phu-luc-danh-muc-dia-ban")
    assert app_chunks[0].chapter == "Phụ lục: DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU"

    # Continuation sub-chunk must preserve active Province + Vùng II header at top
    continuation = app_chunks[1]
    first_line = continuation.content.split("\n", 1)[0]
    assert "12. Tỉnh Phú Thọ" in first_line
    assert "Vùng II" in first_line


# ==============================================================================
# 5. DIACRITIC RESTORER AMBIGUITY SAFETY
# ==============================================================================


@pytest.mark.local_data
def test_diacritic_restorer_does_not_corrupt_ambiguous_single_syllables():
    restorer = LegalDiacriticRestorer()

    # Valid unaccented Vietnamese words must NOT be overwritten to wrong accented forms
    assert "thu phí" in restorer.restore_text("thu phí dịch vụ việc làm")
    assert "thu hồi" in restorer.restore_text("thu hồi giấy phép")
    assert "doanh thu" in restorer.restore_text("doanh thu của doanh nghiệp")
    assert "thanh tra" in restorer.restore_text("thanh tra lao động")
    assert "tra cứu" in restorer.restore_text("tra cứu dữ liệu")
    assert "lao động nam" in restorer.restore_text("lao động nam nghỉ việc khi vợ sinh con")
    assert "mang thai" in restorer.restore_text("lao động nữ mang thai")
    assert "làm ca" in restorer.restore_text("người lao động làm ca đêm")
    assert "thang lương" in restorer.restore_text("xây dựng thang lương, bảng lương")
    assert "Đồng Nai" in restorer.restore_text("Tỉnh Đồng Nai")
    assert "ngay sau khi" in restorer.restore_text("ngay sau khi nhận đơn")
    assert "nghỉ tang" in restorer.restore_text("nghỉ tang có hưởng nguyên lương")

    # Unambiguous multi-word legal domain phrases are still restored accurately
    assert "thử việc" in restorer.restore_text("thoi gian thu viec")
    assert "trả lương" in restorer.restore_text("cham tra luong cho nguoi lao dong")
    assert "sa thải" in restorer.restore_text("hinh thuc ky luat sa thai")


# ==============================================================================
# 6. OCR LOW CONFIDENCE METADATA & PROPAGATION
# ==============================================================================


def test_ocr_records_low_confidence_pages_and_needs_review(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    pdf_path = tmp_path / "low_conf_scan.pdf"
    doc = pymupdf.open()
    doc.new_page()
    doc.new_page()
    doc.save(pdf_path)
    doc.close()

    call_idx = {"n": 0}

    def fake_engine(_png_bytes: bytes):
        call_idx["n"] += 1
        if call_idx["n"] == 1:
            return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Điều 1. Nội dung trang rõ nét.", 0.93)], None
        return [([[0, 0], [10, 0], [10, 10], [0, 10]], "Điều 2. Chữ mờ nhòe OCR thấp.", 0.34)], None

    ocr = OCRProcessor(cache_dir=tmp_path / "ocr_cache")
    monkeypatch.setattr(ocr, "_get_engine", lambda: fake_engine)

    pages = ocr.process_document(pdf_path=pdf_path, doc_id="SCAN_TEST", filename="low_conf_scan.pdf")
    assert len(pages) == 2
    assert pages[0].needs_review is False
    assert pages[1].needs_review is True
    assert pages[1].low_confidence_pages == (2,)
    assert ocr.last_run_metadata is not None
    assert ocr.last_run_metadata["low_confidence_pages"] == [2]
    assert ocr.last_run_metadata["needs_review"] is True

    # Reload from persistent cache must preserve needs_review and low_confidence_pages
    cached_pages = ocr.process_document(pdf_path=pdf_path, doc_id="SCAN_TEST", filename="low_conf_scan.pdf")
    assert cached_pages[1].needs_review is True
    assert cached_pages[1].low_confidence_pages == (2,)

    # LegalParser must propagate low_confidence_pages and needs_review onto chunks from page 2
    cleaner = TextCleaner()
    cleaned = [cleaner.clean_page(p) for p in cached_pages]
    chunks = LegalParser({"doc_id": "SCAN_TEST", "doc_title": "Scan Test"}).parse_pages(cleaned)
    by_id = {c.chunk_id: c for c in chunks}
    assert by_id["SCAN_TEST#d1"].needs_review is None
    assert by_id["SCAN_TEST#d2"].needs_review is True
    assert by_id["SCAN_TEST#d2"].low_confidence_pages == [2]


# ==============================================================================
# 7. SURGICAL CORPUS V3 REPAIR & PRODUCTION CORPUS INVARIANTS
# ==============================================================================


@pytest.mark.skipif(not CORPUS_V3_PATH.exists(), reason="Production v3 corpus file not present")
def test_repaired_production_corpus_v3_quality_and_idempotency():
    rows = [json.loads(ln) for ln in CORPUS_V3_PATH.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(rows) >= 9400

    by_id = {r["chunk_id"]: r for r in rows}

    # 1. Every single chunk validates against LegalChunk and has domain & scope_tier
    for r in rows:
        validated = LegalChunk.model_validate(r)
        assert validated.domain and validated.domain != "UNKNOWN", f"{r['chunk_id']} missing domain"
        assert validated.scope_tier in {"core", "extended", "extended_wave2"}, f"{r['chunk_id']} missing scope_tier"

    # 2. S069 & VBHN merged clauses are cleanly split
    assert "VBHN_18_2026#d154-k8" in by_id
    assert "VBHN_18_2026#d154-k8a" in by_id
    assert "8a" not in by_id["VBHN_18_2026#d154-k8"]["content"]
    assert by_id["VBHN_18_2026#d154-k8a"]["clause_number"] == "8a"
    assert by_id["VBHN_18_2026#d154-k8a"]["content"].startswith("8a. Nhân lực công nghiệp công nghệ số")

    assert "VBHN_18_2026#d61-k3" in by_id
    assert "3.33" not in by_id["VBHN_18_2026#d61-k2"]["content"]
    assert by_id["VBHN_18_2026#d61-k3"]["content"].startswith("3. Người sử dụng lao động")

    assert "VBHN_90_2025#d4-k2" in by_id
    assert "VBHN_90_2025#d14-k3" in by_id
    assert "VBHN_58_2025#d66-k3a" in by_id

    # 3. ND_293_2025 appendix chunks include active Region/Province headers & Điều 3 rate summary
    nd293_app = [
        r for r in rows if r["doc_id"] == "ND_293_2025" and not r.get("article_number") and r["chunk_id"] != "ND_293_2025#preamble"
    ]
    assert len(nd293_app) == 5
    for r in nd293_app:
        assert ND_293_RATE_SUMMARY in (r.get("retrieval_text") or "")
        assert "Điều 3 Nghị định 293/2025/NĐ-CP" in (r.get("retrieval_text") or "")
        assert r.get("section")

    assert nd293_app[1]["content"].startswith("12. Tỉnh Phú Thọ - Vùng II (tiếp theo):")
    assert nd293_app[4]["content"].startswith("31. Tỉnh Vĩnh Long (tiếp theo):")

    # 4. Repair pipeline is strictly idempotent on the repaired corpus
    repaired_again, stats = repair_corpus_records(rows, timestamp_iso="2026-11-11T12:00:00+00:00")
    assert stats.metadata_backfilled == 0
    assert stats.vbhn_footnotes_cleaned == 0
    assert stats.parent_chunks_split == 0
    assert stats.new_chunks_created == 0
    assert stats.nd293_appendix_enriched == 0
    assert len(repaired_again) == len(rows)
