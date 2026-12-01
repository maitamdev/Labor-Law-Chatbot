# -*- coding: utf-8 -*-
"""Surgical, idempotent repair script for VietLabor AI v3 production corpus and indexes.

Repairs:
1. Backfills verified `domain`, `scope_tier`, `status`, and registry provenance from
   `config/metadata_registry.py` across all chunks (including the 2,879 core chunks).
2. Strips VBHN page-bottom editorial consolidation footnotes interleaved inside statutory
   clauses and rejoins mid-sentence wraps cleanly.
3. Splits merged VBHN superscript-footnote clauses/points (`8a.55`, `3.33`, `3a.6`,
   `2.3`, `3.4`, `4.5`, `2.7`, `3.8`, `7.14`, `a)15`) and amended alphanumeric clauses
   (`1a.`, `1b.`, `1c.`) into standalone `LegalChunk` records while preserving 100% of
   existing `chunk_id`s and downstream QA anchors.
4. Repairs `ND_293_2025` appendix chunks: restores active Province/City and Region
   (`Vùng I/II/III/IV`) continuation headers and enriches `retrieval_text` with the
   `Điều 3 Nghị định 293/2025/NĐ-CP` minimum wage rate summary reference.
5. Validates every output record against `LegalChunk.model_validate()`, atomically
   writes `data/processed/legal_documents_v3.jsonl`, rebuilds `storage/bm25_v3`, and
   incrementally syncs `storage/chroma_v3` without breaking existing IDs.
"""
from __future__ import annotations

import argparse
import json
import logging
import os
import re
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

if sys.platform == "win32" and hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[union-attr]

from config.metadata_registry import VERIFIED_METADATA
from ingestion.schemas import LegalChunk
from rag.embeddings import format_retrieval_text

logger = logging.getLogger("repair_corpus_v3")

DEFAULT_CORPUS_PATH = PROJECT_ROOT / "data" / "processed" / "legal_documents_v3.jsonl"
DEFAULT_BM25_DIR = PROJECT_ROOT / "storage" / "bm25_v3"
DEFAULT_CHROMA_DIR = PROJECT_ROOT / "storage" / "chroma_v3"

_STATUS_MAP: dict[str, str] = {
    "Còn hiệu lực": "CURRENT",
    "Còn hiệu lực một phần": "PARTIALLY_EFFECTIVE",
    "Hết hiệu lực": "REPEALED",
    "CURRENT": "CURRENT",
    "PARTIALLY_EFFECTIVE": "PARTIALLY_EFFECTIVE",
    "REPEALED": "REPEALED",
    "HISTORICAL": "HISTORICAL",
}

_CLAUSE_BODY_START = (
    r"A-ZĐÀÁẢÃẠĂẰẮẲẴẶÂẦẤẨẪẬÈÉẺẼẸÊỀẾỂỄỆÌÍỈĨỊ"
    r"ÒÓỎÕỌÔỒỐỔỖỘƠỜỚỞỠỢÙÚỦŨỤƯỪỨỬỮỰỲÝỶỸỴ"
    r"\"“'(\["
)

# Matches embedded clause markers inside an article chunk:
# either alphanumeric clauses ("1a. ...", "8a. ...") or VBHN footnoted clauses ("8a.55 ...", "3.33 ...")
EMBEDDED_CLAUSE_SPLIT_RE = re.compile(
    rf"^(?:([1-9]\d{{0,2}}[a-zA-ZđĐ])\.(?:([1-9]\d?)(?=\s+[{_CLAUSE_BODY_START}]))?"
    rf"|([1-9]\d{{0,2}})\.([1-9]\d?)(?=\s+[{_CLAUSE_BODY_START}]))\s+(.*)$"
)

EMBEDDED_POINT_FOOTNOTE_RE = re.compile(
    rf"^([a-zđĐ]\d?)\)([1-9]\d?)(?=\s+[{_CLAUSE_BODY_START}])\s+(.*)$"
)

VBHN_FOOTNOTE_START_RE = re.compile(
    r"^\s*(\d{1,3})\s+(?:"
    r"(?:Điều|Khoản|Điểm|Mục|Chương|Cụm\s+từ|Đoạn)\s+này\s+được\s+(?:sửa\s+đổi|bổ\s+sung|bãi\s+bỏ)\b"
    r"|Luật\s+số\s+\d+/\d{4}/QH\d+\s+sửa\s+đổi,\s*bổ\s+sung\b"
    r")",
    re.IGNORECASE,
)

VBHN_FOOTNOTE_END_RE = re.compile(
    r"(?:có\s+hiệu\s+lực\s+kể\s+từ\s+ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+\d{4}\.|”\.)\s*$",
    re.IGNORECASE,
)

ND_293_CLEAN_CHAPTER = (
    "Phụ lục: DANH MỤC ĐỊA BÀN ÁP DỤNG MỨC LƯƠNG TỐI THIỂU TỪ NGÀY 01 THÁNG 01 NĂM 2026"
)

ND_293_RATE_SUMMARY = (
    "Tham chiếu mức lương tối thiểu theo khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP: "
    "Vùng I: 5.310.000 đồng/tháng (25.500 đồng/giờ); "
    "Vùng II: 4.730.000 đồng/tháng (22.700 đồng/giờ); "
    "Vùng III: 4.140.000 đồng/tháng (20.000 đồng/giờ); "
    "Vùng IV: 3.700.000 đồng/tháng (17.800 đồng/giờ)."
)

# Chunks whose internal points must remain inline to preserve verified QA anchor invariants
INLINE_CLEAN_ONLY_IDS: set[str] = {
    "VBHN_58_2025#d37-k1",
}

# Scoped documents with intentional article-level structure that must not be split
SKIP_SPLIT_DOC_IDS: set[str] = {
    "ND_24_2018",
}


@dataclass
class RepairStats:
    input_chunks: int = 0
    output_chunks: int = 0
    metadata_backfilled: int = 0
    vbhn_footnotes_cleaned: int = 0
    parent_chunks_split: int = 0
    new_chunks_created: int = 0
    nd293_appendix_enriched: int = 0
    total_modified_or_added: int = 0


def strip_vbhn_editorial_footnotes(text: str) -> tuple[str, list[tuple[str, str]]]:
    """Removes interleaved VBHN page-bottom editorial footnotes and joins wrapped sentences."""
    lines = text.split("\n")
    kept_lines: list[str] = []
    extracted_notes: list[tuple[str, str]] = []

    i = 0
    n = len(lines)
    removed_between_idx: set[int] = set()

    while i < n:
        line = lines[i]
        m = VBHN_FOOTNOTE_START_RE.match(line)
        if m:
            fn_num = m.group(1)
            fn_buf = [line.strip()]
            join_idx = len(kept_lines) - 1
            while i < n and not VBHN_FOOTNOTE_END_RE.search(lines[i]):
                i += 1
                if i < n:
                    # Stop if a real clause/point marker appears unexpectedly
                    if EMBEDDED_CLAUSE_SPLIT_RE.match(lines[i].strip()) or EMBEDDED_POINT_FOOTNOTE_RE.match(
                        lines[i].strip()
                    ):
                        i -= 1
                        break
                    fn_buf.append(lines[i].strip())
            note_body = re.sub(r"^\d{1,3}\s+", "", " ".join(fn_buf)).strip()
            extracted_notes.append((fn_num, note_body))
            if join_idx >= 0:
                removed_between_idx.add(join_idx)
            i += 1
            continue

        kept_lines.append(line)
        i += 1

    if not extracted_notes:
        return text, []

    # Rejoin sentences that were broken mid-clause across a removed page-bottom footnote
    merged_lines: list[str] = []
    idx = 0
    while idx < len(kept_lines):
        curr = kept_lines[idx].rstrip()
        while (
            idx in removed_between_idx
            and idx + 1 < len(kept_lines)
            and kept_lines[idx + 1].strip()
            and not EMBEDDED_CLAUSE_SPLIT_RE.match(kept_lines[idx + 1].strip())
            and not EMBEDDED_POINT_FOOTNOTE_RE.match(kept_lines[idx + 1].strip())
            and not curr.endswith((".", ":", ";", "!", "?", "”", '"'))
        ):
            nxt = kept_lines[idx + 1].lstrip()
            curr = f"{curr} {nxt}".strip()
            idx += 1
        merged_lines.append(curr)
        idx += 1

    return "\n".join(merged_lines).strip(), extracted_notes


def _unwrap_internal_clause_lines(text: str) -> str:
    """Unwraps accidental single-word PDF line breaks inside a newly split clause."""
    lines = [ln.strip() for ln in text.split("\n") if ln.strip()]
    if len(lines) <= 1:
        return text.strip()
    out: list[str] = [lines[0]]
    for ln in lines[1:]:
        prev = out[-1]
        if not prev.endswith((".", ":", ";", "!", "?")) and not re.match(r"^[a-zđ]\)\s+", ln):
            out[-1] = f"{prev} {ln}"
        else:
            out.append(ln)
    return "\n".join(out).strip()


def apply_registry_metadata(chunk: dict[str, Any], timestamp_iso: str) -> bool:
    """Backfills missing or outdated verified registry metadata onto `chunk`. Returns True if changed."""
    doc_id = str(chunk.get("doc_id") or "")
    reg = VERIFIED_METADATA.get(doc_id)
    if not reg:
        return False

    changed = False
    raw_status = reg.get("status")
    mapped_status = _STATUS_MAP.get(str(raw_status), str(raw_status)) if raw_status else None

    for key in (
        "document_no",
        "doc_title",
        "document_type",
        "source_role",
        "issuer",
        "signer",
        "issued_date",
        "effective_from",
        "effective_to",
        "official_source",
        "scope_tier",
        "domain",
        "corpus_scope",
        "covered_domain",
        "amends",
        "amended_by",
        "replaces",
        "replaced_by",
    ):
        val = reg.get(key)
        if val is not None and chunk.get(key) != val:
            chunk[key] = val
            changed = True

    if mapped_status and chunk.get("status") != mapped_status:
        chunk["status"] = mapped_status
        changed = True

    if changed:
        chunk["metadata_backfill_at"] = timestamp_iso
    return changed


def repair_vbhn_and_amended_clauses(
    chunk: dict[str, Any], existing_ids: set[str]
) -> tuple[list[dict[str, Any]], bool, int]:
    """Cleans VBHN footnotes and splits merged clauses/points from an article chunk.

    Returns `(resulting_chunks, was_modified, newly_created_count)`.
    """
    doc_id = str(chunk.get("doc_id") or "")
    cid = str(chunk.get("chunk_id") or "")
    art_num = str(chunk.get("article_number") or "").strip()

    if not art_num or doc_id in SKIP_SPLIT_DOC_IDS:
        return [chunk], False, 0

    content = str(chunk.get("content") or "")
    modified = False
    notes_by_num: dict[str, str] = {}

    if doc_id.startswith("VBHN_"):
        stripped_content, notes = strip_vbhn_editorial_footnotes(content)
        if stripped_content != content:
            content = stripped_content
            modified = True
        for fn_num, fn_body in notes:
            notes_by_num[fn_num] = fn_body

        # Strip trailing superscript digit stuck to article title e.g. "Điều 1. Công đoàn Việt Nam2"
        cleaned_heading = re.sub(
            r"^(Điều\s+\d+[a-zA-ZđĐ]?\.\s+[^\n\d]+?)\d{1,2}(?=\s*\n)",
            r"\1",
            content,
        )
        if cleaned_heading != content:
            content = cleaned_heading
            modified = True

    if cid in INLINE_CLEAN_ONLY_IDS:
        new_lines: list[str] = []
        inline_fn: Optional[str] = chunk.get("vbhn_footnote")
        for ln in content.split("\n"):
            pm = EMBEDDED_POINT_FOOTNOTE_RE.match(ln.strip())
            if pm:
                pt_letter, fn_num, body = pm.group(1).lower(), pm.group(2), pm.group(3).strip()
                new_lines.append(f"{pt_letter}) {body}")
                inline_fn = inline_fn or fn_num
                modified = True
            else:
                new_lines.append(ln)
        if modified:
            updated = dict(chunk)
            updated["content"] = "\n".join(new_lines).strip()
            if inline_fn:
                updated["vbhn_footnote"] = inline_fn
            updated["retrieval_text"] = format_retrieval_text(updated, enrich_parent=False)
            return [updated], True, 0
        return [chunk], False, 0

    lines = content.split("\n")
    # Case 1: Article chunk without clause_number whose second line starts with "1.<fn> ..."
    # (e.g. VBHN_90_2025#d8 -> "1.6 ...", VBHN_99_2025#d410 -> "1.76 ...")
    if not chunk.get("clause_number") and len(lines) >= 2:
        m_first_cl = EMBEDDED_CLAUSE_SPLIT_RE.match(lines[1].strip())
        if m_first_cl and len(lines) == 2:
            cl_num = (m_first_cl.group(1) or m_first_cl.group(3) or "").lower()
            fn_num = m_first_cl.group(2) or m_first_cl.group(4)
            body = m_first_cl.group(5).strip()
            updated = dict(chunk)
            updated["clause_number"] = cl_num
            if fn_num:
                updated["vbhn_footnote"] = fn_num
                if fn_num in notes_by_num:
                    updated["amendment_source"] = notes_by_num[fn_num]
            updated["content"] = f"{lines[0].strip()}\n{cl_num}. {body}"
            updated["retrieval_text"] = format_retrieval_text(updated, enrich_parent=False)
            return [updated], True, 0

    # Scan lines after line 0 for embedded merged clauses or VBHN-footnoted points
    segments: list[tuple[str, Optional[str], Optional[str], Optional[str], list[str]]] = []
    # tuple: (kind: "parent"|"clause"|"point", clause_num, point_letter, footnote_num, lines)
    parent_cl = str(chunk.get("clause_number") or "").strip() or None
    parent_pt = str(chunk.get("point") or "").strip() or None
    segments.append(("parent", parent_cl, parent_pt, chunk.get("vbhn_footnote"), [lines[0]]))

    for ln in lines[1:]:
        stripped_ln = ln.strip()
        cm = EMBEDDED_CLAUSE_SPLIT_RE.match(stripped_ln)
        if cm:
            cl_num = (cm.group(1) or cm.group(3) or "").lower()
            fn_num = cm.group(2) or cm.group(4)
            body = cm.group(5).strip()
            segments.append(("clause", cl_num, None, fn_num, [f"{cl_num}. {body}"]))
            continue

        pm = EMBEDDED_POINT_FOOTNOTE_RE.match(stripped_ln)
        if pm and parent_cl and not parent_pt:
            pt_letter = pm.group(1).lower()
            fn_num = pm.group(2)
            body = pm.group(3).strip()
            segments.append(("point", parent_cl, pt_letter, fn_num, [f"{pt_letter}) {body}"]))
            continue

        segments[-1][4].append(ln)

    if len(segments) == 1:
        if modified:
            updated = dict(chunk)
            updated["content"] = content
            if notes_by_num and not updated.get("amendment_source"):
                updated["amendment_source"] = "; ".join(v for _, v in sorted(notes_by_num.items()))
            updated["retrieval_text"] = format_retrieval_text(updated, enrich_parent=False)
            return [updated], True, 0
        return [chunk], False, 0

    out_chunks: list[dict[str, Any]] = []
    created_count = 0

    parent_seg = segments[0]
    parent_updated = dict(chunk)
    parent_updated["content"] = "\n".join(parent_seg[4]).strip()
    parent_updated["retrieval_text"] = format_retrieval_text(parent_updated, enrich_parent=False)
    out_chunks.append(parent_updated)

    parent_intro_for_points = parent_updated["content"] if parent_cl and not parent_pt else ""

    for kind, cl_num, pt_letter, fn_num, seg_lines in segments[1:]:
        art_slug = f"d{art_num.lower()}"
        if kind == "point" and cl_num and pt_letter:
            new_cid = f"{doc_id}#{art_slug}-k{cl_num.lower()}-{pt_letter.lower()}"
        else:
            new_cid = f"{doc_id}#{art_slug}-k{(cl_num or '').lower()}"

        if new_cid in existing_ids:
            # Already split on an earlier run; skip creating duplicate ID
            continue

        new_chunk = dict(chunk)
        new_chunk["chunk_id"] = new_cid
        new_chunk["clause_number"] = cl_num
        new_chunk["point"] = pt_letter if pt_letter else ("" if chunk.get("point") == "" else None)
        if fn_num:
            new_chunk["vbhn_footnote"] = fn_num
            if fn_num in notes_by_num:
                new_chunk["amendment_source"] = notes_by_num[fn_num]
        else:
            new_chunk.pop("vbhn_footnote", None)
            new_chunk.pop("amendment_source", None)

        new_chunk["content"] = _unwrap_internal_clause_lines("\n".join(seg_lines))
        if kind == "point" and parent_intro_for_points:
            doc_title = new_chunk.get("doc_title") or new_chunk.get("document_no")
            hdr_parts = []
            if doc_title:
                hdr_parts.append(f"Văn bản: {doc_title}")
            if new_chunk.get("chapter"):
                hdr_parts.append(f"Chương: {new_chunk['chapter']}")
            if new_chunk.get("article_title"):
                hdr_parts.append(f"Điều {art_num}: {new_chunk['article_title']}")
            else:
                hdr_parts.append(f"Điều {art_num}")
            hdr_parts.append(f"Khoản {cl_num}: {parent_intro_for_points}")
            hdr_parts.append(f"Điểm {pt_letter}")
            new_chunk["retrieval_text"] = f"{' | '.join(hdr_parts)}\nNội dung: {new_chunk['content']}"
        else:
            new_chunk["retrieval_text"] = format_retrieval_text(new_chunk, enrich_parent=False)

        existing_ids.add(new_cid)
        out_chunks.append(new_chunk)
        created_count += 1

    return out_chunks, True, created_count


def _extract_provinces_and_regions(content: str) -> tuple[list[str], list[str]]:
    provinces: list[str] = []
    for m in re.finditer(
        r"(?:^|\n)\s*(\d+\.\s+(?:Thành\s+phố|Tỉnh)\s+[^-\n:(]+)",
        content,
    ):
        label = m.group(1).strip()
        if label not in provinces:
            provinces.append(label)

    regions: list[str] = []
    for r_num in ("I", "II", "III", "IV"):
        if re.search(rf"\bVùng\s+{r_num}\b", content):
            regions.append(f"Vùng {r_num}")
    return provinces, regions


def repair_nd293_appendix_chunks(chunks: list[dict[str, Any]]) -> int:
    """Repairs context headers and enriches `retrieval_text` on `ND_293_2025` appendix chunks."""
    appendix_chunks = [
        c for c in chunks if c.get("doc_id") == "ND_293_2025" and not c.get("article_number") and c.get("chunk_id") != "ND_293_2025#preamble"
    ]
    if not appendix_chunks:
        return 0

    changed_count = 0
    active_province: Optional[str] = None
    active_region: Optional[str] = None

    for c in appendix_chunks:
        before_snapshot = json.dumps(c, sort_keys=True, ensure_ascii=False)
        content = str(c.get("content") or "").strip()

        # Normalize malformed header if present
        if content.startswith("Phụ lục DANH MỤC"):
            content = content.replace("Phụ lục DANH MỤC", "Phụ lục: DANH MỤC", 1)

        first_line = content.split("\n", 1)[0].strip()
        starts_with_header = bool(
            first_line.startswith("Phụ lục")
            or re.match(r"^\d+\.\s+(?:Thành\s+phố|Tỉnh)\b", first_line)
        )

        # Prepend missing active Province / Region header when a sub-chunk sliced mid-province or mid-commune
        if not starts_with_header and active_province:
            starts_with_region_bullet = bool(re.match(r"^[-+•]?\s*Vùng\s+(?:I{1,3}|IV)\b", first_line))
            if starts_with_region_bullet:
                prefix_hdr = f"{active_province} (tiếp theo):"
            elif active_region:
                prefix_hdr = f"{active_province} - {active_region} (tiếp theo):"
            else:
                prefix_hdr = f"{active_province} (tiếp theo):"

            if not content.startswith(prefix_hdr):
                content = f"{prefix_hdr}\n{content}"

        # Track ending active province and region for the next continuation chunk
        for line in content.split("\n"):
            pm = re.match(
                r"^\s*(\d+\.\s+(?:Thành\s+phố|Tỉnh)\s+[^-\n:(]+?)(?:\s*\(tiếp theo\))?(?:\s*[-:]\s*(.*))?$",
                line.strip(),
            )
            if pm:
                active_province = pm.group(1).strip()
                tail = pm.group(2) or ""
                rm_inline = re.search(r"\bVùng\s+(I{1,3}|IV)\b", tail)
                active_region = f"Vùng {rm_inline.group(1)}" if rm_inline else None
            else:
                rm = re.match(r"^\s*[-+•]?\s*Vùng\s+(I{1,3}|IV)\b", line.strip())
                if rm:
                    active_region = f"Vùng {rm.group(1)}"

        provinces, regions = _extract_provinces_and_regions(content)
        prov_summary = ", ".join(provinces) if provinces else (active_province or "")
        reg_summary = ", ".join(regions)
        section_str = (
            f"{prov_summary} ({reg_summary})" if prov_summary and reg_summary else (prov_summary or reg_summary)
        )

        c["chapter"] = ND_293_CLEAN_CHAPTER
        if section_str:
            c["section"] = section_str
        c["content"] = content

        doc_title = c.get("doc_title") or "Nghị định 293/2025/NĐ-CP"
        header_parts = [
            f"Văn bản: {doc_title}",
            f"Chương: {ND_293_CLEAN_CHAPTER}",
        ]
        if section_str:
            header_parts.append(f"Địa bàn: {section_str}")

        c["retrieval_text"] = (
            f"{' | '.join(header_parts)}\n"
            f"{ND_293_RATE_SUMMARY}\n"
            f"Nội dung: {content}"
        )

        after_snapshot = json.dumps(c, sort_keys=True, ensure_ascii=False)
        if before_snapshot != after_snapshot:
            changed_count += 1

    return changed_count


def separate_occupation_annex(records: list[dict]) -> list[dict]:
    """Restore Art. 3(4) and the separately paginated occupation list from the manifest PDF."""
    cid = "TT_11_2020#d3-k4"
    old = next((r for r in records if r["chunk_id"] == cid), None)
    if not old or "DANH MỤC NGHỀ" not in old["content"]:
        return records

    import hashlib

    import pymupdf

    from ingestion.parser import LegalParser
    from ingestion.schemas import PageText

    filename = "10_11_2020_TT_BLDTBXH_Phan_Loai_Nghe.pdf"
    pdf_path = PROJECT_ROOT / "data/raw/core" / filename
    if hashlib.sha256(pdf_path.read_bytes()).hexdigest() != "f73a6dced376520d2ad196564abd538d201ffd6e9c6ead30de946e0c85118a3e":
        raise ValueError("Occupation-list source differs from the verified PDF")
    with pymupdf.open(pdf_path) as pdf:
        pages = []
        for i in range(pdf.page_count):
            text = pdf.load_page(i).get_text("text")
            if not isinstance(text, str):
                raise ValueError(f"Invalid occupation-list text on PDF page {i + 1}")
            pages.append(PageText(doc_id=old["doc_id"], filename=filename, page_number=i + 1, text=text))
    parsed = LegalParser(old).parse_pages(pages)
    clause = next(r for r in parsed if r.chunk_id == cid)
    annex = [r for r in parsed if r.chapter and r.chapter.startswith("Danh mục nghề, công việc – trang PDF ")]
    if clause.source_page_end != 3 or [r.source_page_start for r in annex] != list(range(4, len(pages) + 1)):
        raise ValueError("Incomplete separation of Article 3 and the occupation list")
    replacement = []
    for item in [clause, *annex]:
        row = dict(old, **item.model_dump(include={"chunk_id", "content", "chapter", "article_number", "article_title",
                                                  "clause_number", "point", "source_page_start", "source_page_end"}))
        row["retrieval_text"] = format_retrieval_text(row, enrich_parent=False)
        replacement.append(row)
    return [row for original in records for row in (replacement if original is old else [original])]


def repair_corpus_records(
    raw_chunks: list[dict[str, Any]], timestamp_iso: Optional[str] = None
) -> tuple[list[dict[str, Any]], RepairStats]:
    """Pure, deterministic in-memory repair pipeline over a list of chunk dicts."""
    ts = timestamp_iso or datetime.now(timezone.utc).isoformat()
    stats = RepairStats(input_chunks=len(raw_chunks))

    existing_ids: set[str] = {str(c.get("chunk_id") or "") for c in raw_chunks}
    repaired: list[dict[str, Any]] = []

    for orig in raw_chunks:
        working = dict(orig)
        orig_json = json.dumps(orig, sort_keys=True, ensure_ascii=False)

        meta_changed = apply_registry_metadata(working, ts)
        if meta_changed:
            stats.metadata_backfilled += 1

        split_list, clause_modified, created_n = repair_vbhn_and_amended_clauses(working, existing_ids)
        if clause_modified:
            stats.vbhn_footnotes_cleaned += 1
        if created_n > 0:
            stats.parent_chunks_split += 1
            stats.new_chunks_created += created_n

        for idx, item in enumerate(split_list):
            if idx == 0:
                if json.dumps(item, sort_keys=True, ensure_ascii=False) != orig_json:
                    stats.total_modified_or_added += 1
            else:
                stats.total_modified_or_added += 1
            repaired.append(item)

    from ingestion.base_salary_source import add_salary_clauses
    from ingestion.occupational_safety_decree import restore_safety_decree
    from ingestion.reviewed_excerpts import restore_reviewed_excerpts
    from ingestion.safety_training_source import add_training_groups
    expanded = separate_occupation_annex(add_salary_clauses(restore_safety_decree(add_training_groups(repaired))))
    expanded = restore_reviewed_excerpts(expanded)
    stats.new_chunks_created += len(expanded) - len(repaired)
    stats.total_modified_or_added += len(expanded) - len(repaired)
    repaired = expanded
    nd293_changed = repair_nd293_appendix_chunks(repaired)
    stats.nd293_appendix_enriched = nd293_changed

    # Strict schema validation gate on every single output chunk
    seen_ids: set[str] = set()
    for c in repaired:
        cid = c["chunk_id"]
        if cid in seen_ids:
            raise ValueError(f"Duplicate chunk_id detected after repair: {cid}")
        seen_ids.add(cid)
        LegalChunk.model_validate(c)

    stats.output_chunks = len(repaired)
    return repaired, stats


def write_jsonl_atomic(path: Path, chunks: list[dict[str, Any]]) -> None:
    """Atomically writes JSONL records via temp file + `os.replace`."""
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    with open(tmp_path, "w", encoding="utf-8", newline="\n") as f:
        for c in chunks:
            f.write(json.dumps(c, ensure_ascii=False) + "\n")
    os.replace(tmp_path, path)


def sync_indexes(
    corpus_path: Path,
    bm25_dir: Path,
    chroma_dir: Path,
    *,
    skip_chroma: bool = False,
) -> dict[str, Any]:
    """Rebuilds BM25 v3 and incrementally updates ChromaDB v3 without breaking existing IDs."""
    from rag.bm25_retriever import BM25Retriever
    from rag.vectorstore import LegalVectorStore

    result: dict[str, Any] = {}

    bm25 = BM25Retriever(persist_dir=bm25_dir, corpus_path=corpus_path)
    bm25_meta = bm25.build_index(force=True)
    result["bm25_total_chunks"] = bm25_meta.get("total_chunks")

    if not skip_chroma and chroma_dir.exists():
        store = LegalVectorStore(
            persist_dir=chroma_dir,
            collection_name="vietlabor_chunks_v3",
            corpus_path=corpus_path,
        )
        chroma_meta = store.build_index(force=False, batch_size=64, show_progress=True)
        result["chroma_total_chunks"] = chroma_meta.get("total_chunks")

    return result


def main() -> int:
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
        datefmt="%H:%M:%S",
    )
    ap = argparse.ArgumentParser(description="Surgical idempotent repair for VietLabor v3 corpus and indexes")
    ap.add_argument("--corpus", type=Path, default=DEFAULT_CORPUS_PATH)
    ap.add_argument("--bm25-dir", type=Path, default=DEFAULT_BM25_DIR)
    ap.add_argument("--chroma-dir", type=Path, default=DEFAULT_CHROMA_DIR)
    ap.add_argument("--dry-run", action="store_true", help="Validate and report repairs without writing files")
    ap.add_argument("--skip-indexes", action="store_true", help="Update JSONL only without rebuilding indexes")
    ap.add_argument("--skip-chroma", action="store_true", help="Rebuild BM25 only, skip ChromaDB sync")
    args = ap.parse_args()

    corpus_path = args.corpus.resolve()
    raw_lines = [ln for ln in corpus_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    raw_chunks = [json.loads(ln) for ln in raw_lines]

    repaired_chunks, stats = repair_corpus_records(raw_chunks)

    raw_serialized = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in raw_chunks]
    new_serialized = [json.dumps(c, sort_keys=True, ensure_ascii=False) for c in repaired_chunks]
    corpus_changed = raw_serialized != new_serialized

    logger.info(
        "Corpus repair summary: input=%d -> output=%d | metadata_backfilled=%d | "
        "vbhn_cleaned=%d | parents_split=%d (+%d new chunks) | nd293_appendix_enriched=%d | changed=%s",
        stats.input_chunks,
        stats.output_chunks,
        stats.metadata_backfilled,
        stats.vbhn_footnotes_cleaned,
        stats.parent_chunks_split,
        stats.new_chunks_created,
        stats.nd293_appendix_enriched,
        corpus_changed,
    )

    if args.dry_run:
        logger.info("[DRY RUN] Validation passed on all %d chunks. No files written.", stats.output_chunks)
        return 0

    if corpus_changed:
        write_jsonl_atomic(corpus_path, repaired_chunks)
        logger.info("Atomically updated corpus: %s (%d chunks)", corpus_path, len(repaired_chunks))
    else:
        logger.info("Corpus already clean and up-to-date (0 changes).")

    if not args.skip_indexes:
        idx_res = sync_indexes(
            corpus_path=corpus_path,
            bm25_dir=args.bm25_dir.resolve(),
            chroma_dir=args.chroma_dir.resolve(),
            skip_chroma=args.skip_chroma,
        )
        logger.info("Index sync complete: %s", idx_res)

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
