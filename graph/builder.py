# -*- coding: utf-8 -*-
"""
VietLabor AI - Knowledge Graph Builder
Builds and populates the normalized Neo4j Legal Knowledge Graph directly from processed
corpus data (READ-ONLY), verified metadata lineage, and statutory bridges without altering source files.
"""
from __future__ import annotations

import json
import logging
import re
import unicodedata
from collections import defaultdict
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple, Union

from config.metadata_registry import VERIFIED_METADATA, get_verified_metadata
from config.settings import PRODUCTION_CORPUS_PATH
from graph.connector import Neo4jConnector, get_neo4j_connector
from graph.queries import GraphQueries
from graph.schema import (
    DEFAULT_DOCUMENT_GUIDES,
    DEFAULT_STATUTORY_BRIDGES,
    LegalRelationType,
    make_article_id,
    normalize_article_number,
)

logger = logging.getLogger(__name__)

_EXTERNAL_SENTINEL = "__EXTERNAL_NON_CORPUS__"


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFC", text or "")).strip()


def _ascii_d_variant(text: str) -> str:
    return text.replace("đ", "d").replace("Đ", "D")


def _build_statutory_doc_mapping() -> Dict[str, str]:
    """Builds a verified, comprehensive alias -> canonical doc_id map audited against VERIFIED_METADATA."""
    mapping: Dict[str, str] = {
        # Framework Laws & Codes (audited against config/metadata_registry.py)
        "bộ luật lao động": "VBHN_18_2026",
        "bộ luật lao động năm 2019": "VBHN_18_2026",
        "bộ luật lao động 2019": "VBHN_18_2026",
        "bllđ": "VBHN_18_2026",
        "45/2019/qh14": "VBHN_18_2026",
        "49/2019/qh14": "VBHN_18_2026",  # source typo in LUAT_113_2025 Điều 29 K1
        "18/vbhn-vpqh": "VBHN_18_2026",
        # Social Insurance Law -> VBHN_58_2025 (NOT LUAT_113_2025 which is Luật Dân số!)
        "luật bảo hiểm xã hội": "VBHN_58_2025",
        "luật bảo hiểm xã hội năm 2024": "VBHN_58_2025",
        "luật bảo hiểm xã hội 2024": "VBHN_58_2025",
        "luật bhxh": "VBHN_58_2025",
        "văn bản hợp nhất 58/vbhn-vpqh": "VBHN_58_2025",
        "58/vbhn-vpqh": "VBHN_58_2025",
        "19/vbhn-vpqh": "VBHN_58_2025",
        "41/2024/qh15": "VBHN_58_2025",
        "41/2024/qh14": "VBHN_58_2025",  # source typo in LUAT_113_2025 Điều 29 K2
        # Population Law -> LUAT_113_2025
        "luật dân số": "LUAT_113_2025",
        "luật dân số năm 2025": "LUAT_113_2025",
        "113/2025/qh15": "LUAT_113_2025",
        # Occupational Safety & Hygiene Law -> L_84_2015
        "luật an toàn, vệ sinh lao động": "L_84_2015",
        "luật an toàn vệ sinh lao động": "L_84_2015",
        "luật atvslđ": "L_84_2015",
        "84/2015/qh13": "L_84_2015",
        # Employment Law -> LVL_74_2025
        "luật việc làm": "LVL_74_2025",
        "luật việc làm năm 2025": "LVL_74_2025",
        "74/2025/qh15": "LVL_74_2025",
        # Trade Union Law -> VBHN_90_2025
        "luật công đoàn": "VBHN_90_2025",
        "luật công đoàn năm 2024": "VBHN_90_2025",
        "50/2024/qh15": "VBHN_90_2025",
        "90/vbhn-vpqh": "VBHN_90_2025",
        # Civil Procedure Code -> VBHN_99_2025
        "bộ luật tố tụng dân sự": "VBHN_99_2025",
        "bộ luật tố tụng dân sự năm 2015": "VBHN_99_2025",
        "92/2015/qh13": "VBHN_99_2025",
        "99/vbhn-vpqh": "VBHN_99_2025",
        # Overseas Contract Workers Law -> LUAT_69_2020
        "luật người lao động việt nam đi làm việc ở nước ngoài theo hợp đồng": "LUAT_69_2020",
        "luật người lao động việt nam đi làm việc ở nước ngoài": "LUAT_69_2020",
        "69/2020/qh14": "LUAT_69_2020",
    }

    # Auto-register all official document numbers and standard prefixes from VERIFIED_METADATA
    for doc_id, meta in VERIFIED_METADATA.items():
        doc_no = _norm_ws(str(meta.get("document_no") or "")).lower()
        doc_type = _norm_ws(str(meta.get("document_type") or "")).lower()
        if not doc_no:
            continue

        code_variants = {doc_no, _ascii_d_variant(doc_no)}
        # Unpadded leading zero variant (e.g., 09/2020/tt-blđtbxh -> 9/2020/tt-blđtbxh)
        unpadded = re.sub(r"^0+(\d+/)", r"\1", doc_no)
        if unpadded != doc_no:
            code_variants.add(unpadded)
            code_variants.add(_ascii_d_variant(unpadded))

        prefixes = [""]
        if "nghị định" in doc_type or "/nđ-cp" in doc_no:
            prefixes.extend(["nghị định ", "nghị định số "])
        elif "thông tư" in doc_type or "/tt-" in doc_no:
            prefixes.extend(["thông tư ", "thông tư số "])
        elif "nghị quyết" in doc_type or "/nq-" in doc_no:
            prefixes.extend(["nghị quyết ", "nghị quyết số "])
        elif "văn bản hợp nhất" in doc_type or "/vbhn-" in doc_no:
            prefixes.extend(["văn bản hợp nhất ", "văn bản hợp nhất số "])
        elif "luật" in doc_type or "/qh" in doc_no:
            prefixes.extend(["luật ", "luật số "])

        for cv in code_variants:
            for pfx in prefixes:
                mapping[f"{pfx}{cv}".strip()] = doc_id

    return mapping


STATUTORY_DOC_MAPPING: Dict[str, str] = _build_statutory_doc_mapping()

# Sorted named-law aliases (longest first) for safe prefix matching without substring collisions
_SORTED_LAW_ALIASES: List[Tuple[str, str]] = sorted(
    [(k, v) for k, v in STATUTORY_DOC_MAPPING.items() if not re.match(r"^\d", k)],
    key=lambda kv: len(kv[0]),
    reverse=True,
)

# Official Vietnamese document code pattern (supports Unicode Đ/đ, VBHN, NĐ-CP, TT-BLĐTBXH, TT-BNV, NQ-CP, QH13-15, etc.)
_DOC_CODE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?/\d{4}/[A-ZĐa-zđ0-9-]+|\d+/VBHN-[A-ZĐa-zđ0-9-]+|\d+/[A-ZĐa-zđ]{2,10}|\d+-[A-ZĐa-zđ]+/[A-ZĐa-zđ0-9-]+)\b",
    re.IGNORECASE,
)

# Historical repealed law years that must not map to current consolidated laws
_REPEALED_LAW_YEAR_RE = re.compile(r"\bnăm\s+(199\d|200\d|2012|2013|2014)\b", re.IGNORECASE)

# Designator following an article citation (captures self-refs, named laws, and coded decrees/circulars/laws)
_LAW_DESIGNATOR_PATTERN = (
    r"(?:"
    r"(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Văn\s+bản(?:\s+hợp\s+nhất)?|Pháp\s+lệnh)\s+này"
    r"|"
    r"(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Văn\s+bản\s+hợp\s+nhất|Pháp\s+lệnh|Quyết\s+định|Hiến\s+pháp)"
    r"(?:\s+[^,.;:()\n]{0,95}?)?"
    r"(?=\s*(?:[,.;:()]|$|\bngày\s+\d|\bcó\s+hiệu\s+lực|\bđược\s+(?:sửa\s+đổi|quy\s+định|hướng\s+dẫn|tính|xác\s+định|thực\s+hiện|áp\s+dụng|thỏa\s+thuận|hưởng)|\bquy\s+định|\bvà\s+(?:Điều|khoản|điểm|các\s+điều|bản\s+sao|có\s+đủ|đáp\s+ứng|chức\s+năng|ghi\s+trong)|\bthì\b|\bmà\b|\bnhưng\b|\bhoặc\b|\bđể\b|\bcho\b|\btrong\b|\bkhi\b|\bnếu\b|\btrừ\b|\bbao\s+gồm|\bgồm\b|\bnhư\s+sau))"
    r")"
)

# Point / Clause qualifier prefix before `Điều`
_QUALIFIER_PREFIX = (
    r"(?:"
    r"(?:các\s+)?điểm\s+[a-zđ0-9]+(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ0-9]+)*\s+"
    r")?"
    r"(?:"
    r"(?:các\s+)?khoản\s+\d+[a-zđ]?(?:\s*(?:,|và|hoặc)\s*(?:khoản\s+)?\d+[a-zđ]?)*\s+"
    r")?"
)

# List citation: e.g. `các Điều 42, 43, 44`, `các điều 42, 44, 93, 104, 118 và khoản 1 Điều 128 [của ...]`
_LIST_REF_RE = re.compile(
    r"\bcác\s+Điều\s+"
    r"(?P<art_list>\d+[a-zđ]?(?:\s*(?:,|và|hoặc)\s*(?:" + _QUALIFIER_PREFIX + r"Điều\s+)?\d+[a-zđ]?)*)"
    r"(?:\s+(?:của\s+)?(?P<law>" + _LAW_DESIGNATOR_PATTERN + r"))?",
    re.IGNORECASE,
)

# Single or compound `Điều X [, Điều Y] [và [khoản K] Điều Z] [của <Law>]`
_SINGLE_OR_CHAIN_REF_RE = re.compile(
    r"(?P<qual>" + _QUALIFIER_PREFIX + r")"
    r"Điều\s+(?P<art>\d+[a-zđ]?)\b"
    r"(?P<more>(?:\s*(?:,|và|hoặc)\s*(?:" + _QUALIFIER_PREFIX + r")?Điều\s+\d+[a-zđ]?\b)*)"
    r"(?:\s+(?:của\s+)?(?P<law>" + _LAW_DESIGNATOR_PATTERN + r"))?",
    re.IGNORECASE,
)

_POINT_EXTRACT_RE = re.compile(r"\bđiểm\s+([a-zđ0-9]+)\b", re.IGNORECASE)
_CLAUSE_EXTRACT_RE = re.compile(r"\bkhoản\s+(\d+[a-zđ]?)\b", re.IGNORECASE)
_ARTICLE_TOKEN_RE = re.compile(r"\b(\d+[a-zđ]?)\b", re.IGNORECASE)

# Backwards-compatible compiled pattern export
STATUTORY_REF_PATTERN = _SINGLE_OR_CHAIN_REF_RE

# Detects scope / omnibus-amending article lead-ins (`... theo các điều, khoản sau đây của Bộ luật Lao động:`)
_SCOPE_LEADIN_RE = re.compile(
    r"(?:quy\s+định\s+chi\s+tiết|hướng\s+dẫn(?:\s+thi\s+hành)?|sửa\s+đổi,\s*bổ\s+sung)"
    r"[^.:;]{0,140}?"
    r"(?:điều(?:,\s*khoản|\s+khoản)?(?:\s+sau\s+đây)?\s+của|theo\s+các\s+điều(?:,\s*khoản|\s+khoản)?\s+sau\s+đây\s+của)\s+"
    r"(?P<law>(?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|các\s+luật)[^.:;\n]{0,100})",
    re.IGNORECASE,
)

# Detects explicit article-level amendments (`Sửa đổi, bổ sung [khoản ...] Điều X [của] <Law>`)
_ARTICLE_AMEND_RE = re.compile(
    r"(?:Sửa\s+đổi,\s*bổ\s+sung|Bổ\s+sung\s+khoản\s+\d+[a-zđ]?\s+vào(?:\s+sau\s+khoản\s+\d+[a-zđ]?)?)\s+"
    r"(?:" + _QUALIFIER_PREFIX + r")?"
    r"Điều\s+(?P<art>\d+[a-zđ]?)\s+(?:của\s+)?(?P<law>" + _LAW_DESIGNATOR_PATTERN + r")",
    re.IGNORECASE,
)

# Detects passive VBHN amendment footnotes (`Khoản/Điều/Điểm này được sửa đổi, bổ sung theo quy định tại ... Điều X của <Law>`)
_PASSIVE_AMEND_RE = re.compile(
    r"(?:Điều|Khoản|Điểm|Mục|Chương)\s+này\s+được\s+"
    r"(?:sửa\s+đổi,\s*bổ\s+sung|bổ\s+sung|thay\s+thế)\s+"
    r"theo\s+quy\s+định\s+tại\s+"
    r"(?:" + _QUALIFIER_PREFIX + r")?"
    r"Điều\s+(?P<art>\d+[a-zđ]?)\s+(?:của\s+)?(?P<law>" + _LAW_DESIGNATOR_PATTERN + r")",
    re.IGNORECASE,
)


def _infer_doc_kind(doc_id: Optional[str], doc_type: str = "", doc_title: str = "") -> str:
    """Classifies a document into 'bo_luat', 'luat', 'nghi_dinh', 'thong_tu', 'nghi_quyet', or ''."""
    if not doc_id:
        return ""
    meta = VERIFIED_METADATA.get(doc_id, {})
    title_l = _norm_ws(doc_title or str(meta.get("doc_title") or "")).lower()
    type_l = _norm_ws(doc_type or str(meta.get("document_type") or "")).lower()
    doc_no_l = _norm_ws(str(meta.get("document_no") or "")).lower()

    if "bộ luật" in title_l or "bộ luật" in type_l:
        return "bo_luat"
    if "luật" in title_l or type_l == "luật" or doc_id.startswith(("LUAT_", "LVL_", "L_")):
        return "luat"
    if "nghị định" in title_l or type_l == "nghị định" or doc_id.startswith("ND_") or doc_id in ("VBHN_04_BNV_2026", "VBHN_05_BNV_2026"):
        return "nghi_dinh"
    if "thông tư" in title_l or type_l == "thông tư" or doc_id.startswith("TT_") or doc_id == "VBHN_06_BNV_2026":
        return "thong_tu"
    if "nghị quyết" in title_l or type_l == "nghị quyết" or doc_id.startswith("NQ_") or "/nq-" in doc_no_l:
        return "nghi_quyet"
    return ""


def resolve_target_doc_id(
    law_designator: Optional[str],
    source_doc_id: Optional[str] = None,
    source_doc_kind: str = "",
    default_target_doc_id: Optional[str] = None,
) -> Optional[str]:
    """Resolves a Vietnamese statutory designator to a canonical `doc_id` or `None` if external/unknown.

    Never defaults an unknown external law/decree/circular name to `source_doc_id`.
    """
    if law_designator is None or not law_designator.strip():
        fallback = default_target_doc_id if default_target_doc_id is not None else source_doc_id
        if fallback == _EXTERNAL_SENTINEL:
            return None
        return fallback

    clean = _norm_ws(law_designator).lower().strip(" ,.;:()\"'“”")
    if clean.startswith("của "):
        clean = clean[4:].strip()

    # 1. Explicit self-reference check (`Bộ luật này`, `Luật này`, `Nghị định này`, `Thông tư này`, ...)
    self_match = re.match(
        r"^(bộ luật|luật|nghị định|thông tư|nghị quyết|văn bản(?:\s+hợp\s+nhất)?)\s+này\b",
        clean,
    )
    if self_match:
        if not source_doc_id:
            return None
        kind = source_doc_kind or _infer_doc_kind(source_doc_id)
        ref_kind = self_match.group(1)
        if not kind or ref_kind.startswith("văn bản"):
            return source_doc_id
        if ref_kind == "bộ luật" and kind == "bo_luat":
            return source_doc_id
        if ref_kind == "luật" and kind == "luat":
            return source_doc_id
        if ref_kind == "nghị định" and kind == "nghi_dinh":
            return source_doc_id
        if ref_kind == "thông tư" and kind == "thong_tu":
            return source_doc_id
        if ref_kind == "nghị quyết" and kind == "nghi_quyet":
            return source_doc_id
        # Mismatched self-ref (e.g. quoted external "Luật này" inside Bộ luật Lao động Điều 218/219)
        return None

    # 2. Explicit official document code (e.g., 145/2020/NĐ-CP, 10/2020/TT-BLĐTBXH, 113/2025/QH15, 71/2025/QH15)
    # Note: Strip trailing amendment history ("đã được sửa đổi, bổ sung theo Luật số ...") before code lookup
    primary_segment = re.split(r"\bđã\s+được\s+sửa\s+đổi\b|\bsửa\s+đổi,\s*bổ\s+sung\s+một\s+số\s+điều\s+của\b", clean)[0].strip()
    code_match = _DOC_CODE_RE.search(primary_segment)
    if code_match:
        raw_code = code_match.group(1).lower()
        for candidate in (raw_code, _ascii_d_variant(raw_code), re.sub(r"^0+(\d+/)", r"\1", raw_code)):
            if candidate in STATUTORY_DOC_MAPPING:
                return STATUTORY_DOC_MAPPING[candidate]
        # Explicit document code is NOT in our verified corpus -> external/repealed non-corpus document!
        return None

    # 3. Historical repealed year guard (e.g., "Luật Bảo hiểm xã hội năm 2014", "Bộ luật Lao động năm 2012")
    if _REPEALED_LAW_YEAR_RE.search(primary_segment):
        return None

    # 4. Exact or boundary-safe prefix match against verified named laws
    if primary_segment in STATUTORY_DOC_MAPPING:
        return STATUTORY_DOC_MAPPING[primary_segment]
    ascii_seg = _ascii_d_variant(primary_segment)
    if ascii_seg in STATUTORY_DOC_MAPPING:
        return STATUTORY_DOC_MAPPING[ascii_seg]

    for alias, mapped_id in _SORTED_LAW_ALIASES:
        for seg in (primary_segment, ascii_seg):
            if seg.startswith(alias):
                rest = seg[len(alias):].strip()
                # Ensure we didn't prefix-match "luật dân số" on "luật dân sự" or another distinct title
                if not rest or re.match(r"^(số\b|năm\b|ngày\b|của\b|về\b|quy\s+định\b|đã\s+được\b|hiện\s+hành\b)", rest):
                    return mapped_id

    # 5. Any remaining external law/decree/circular designator is outside the corpus -> return None!
    return None


def _lookahead_shared_law_designator(text: str, end_pos: int) -> Optional[str]:
    """Checks if a bare citation is part of a comma/semicolon/`và` list sharing a trailing law designator."""
    window = text[end_pos : end_pos + 420]
    # Stop at sentence-ending period (avoiding decimal numbers)
    period_match = re.search(r"\.(?!\d)", window)
    if period_match:
        window = window[: period_match.start()]

    if not window or not re.match(r"^\s*(?:,|;|và\b|hoặc\b)", window, re.IGNORECASE):
        return None

    # Find the FIRST explicit law designator following an article in the remainder of this clause/sentence
    m = re.search(
        r"\bĐiều\s+\d+[a-zđ]?\s+(?:của\s+)?(?P<law>" + _LAW_DESIGNATOR_PATTERN + r")",
        window,
        re.IGNORECASE,
    )
    if m:
        return m.group("law")
    return None


def extract_citations_from_text(
    text: str,
    source_doc_id: Optional[str] = None,
    source_doc_kind: str = "",
    default_target_doc_id: Optional[str] = None,
    require_trigger_for_bare: bool = False,
) -> List[Dict[str, Any]]:
    """Extracts structured statutory citations (including point/clause, alphanumeric `21a`/`8a`, and lists).

    Returns a list of dicts with:
        `target_doc_id`, `target_article`, `target_clause`, `target_point`, `law_designator`, `citation`.
    """
    if not text:
        return []

    norm_text = _norm_ws(text)
    results: List[Dict[str, Any]] = []
    covered_spans: List[Tuple[int, int]] = []

    def _overlaps(start: int, end: int) -> bool:
        return any(not (end <= s or start >= e) for s, e in covered_spans)

    # Pass 1: `các Điều 42, 43, 44 [của <Law>]`
    for m in _LIST_REF_RE.finditer(norm_text):
        art_list_str = m.group("art_list")
        # Guard against "các điều kiện", "các điều khoản" (where no article number is present)
        raw_tokens = _ARTICLE_TOKEN_RE.findall(art_list_str)
        if not raw_tokens:
            continue
        covered_spans.append((m.start(), m.end()))
        law_raw = m.group("law") or _lookahead_shared_law_designator(norm_text, m.end())
        # Beware trailing words after bare `các điều 11, 28` if immediately followed by external `của <Law>`
        if not law_raw:
            tail = norm_text[m.end() : m.end() + 100]
            ext_m = re.match(r"^\s*(?:của\s+)?(" + _LAW_DESIGNATOR_PATTERN + r")", tail, re.IGNORECASE)
            if ext_m:
                law_raw = ext_m.group(1)

        tgt_doc_id = resolve_target_doc_id(
            law_raw,
            source_doc_id=source_doc_id,
            source_doc_kind=source_doc_kind,
            default_target_doc_id=default_target_doc_id,
        )
        # Extract individual segments separated by `,`, `và`, `hoặc` so `và khoản 1 Điều 128` keeps clause `1`
        segments = re.split(r"\s*(?:,|và|hoặc)\s*", art_list_str)
        for seg in segments:
            seg = seg.strip()
            if not seg:
                continue
            cl_m = _CLAUSE_EXTRACT_RE.search(seg)
            pt_m = _POINT_EXTRACT_RE.search(seg)
            # Last number token in segment is the article number (after optional `khoản K`)
            if "điều" in seg.lower():
                art_m = re.search(r"Điều\s+(\d+[a-zđ]?)\b", seg, re.IGNORECASE)
                art_tok = art_m.group(1) if art_m else None
            elif cl_m:
                art_tok = None
            else:
                toks = _ARTICLE_TOKEN_RE.findall(seg)
                art_tok = toks[-1] if toks else None
            norm_art = normalize_article_number(art_tok)
            if norm_art is None:
                continue
            results.append({
                "target_doc_id": tgt_doc_id,
                "target_article": norm_art,
                "target_clause": cl_m.group(1).lower() if cl_m else None,
                "target_point": pt_m.group(1).lower() if pt_m else None,
                "law_designator": law_raw,
                "citation": m.group(0).strip(),
            })

    # Pass 2: Single & chained references (`[điểm a] [khoản 1] Điều 35 [và khoản 2 Điều 36] [của <Law>]`)
    for m in _SINGLE_OR_CHAIN_REF_RE.finditer(norm_text):
        if _overlaps(m.start(), m.end()):
            continue

        # Skip standalone article headers like `Điều 35. Quyền đơn phương...` or quoted `“Điều 50. Hiệu lực`
        after_first_art_pos = m.start("art") + len(m.group("art"))
        immediate_after = norm_text[after_first_art_pos : after_first_art_pos + 4]
        prefix_before = norm_text[max(0, m.start() - 35) : m.start()]
        if immediate_after.startswith(".") and not m.group("qual"):
            if not re.search(r"(?:tại|theo|với|của|vào|sau|trừ)\s+$", prefix_before, re.IGNORECASE):
                continue

        law_raw = m.group("law")
        if not law_raw:
            # Check if an unmatched external designator immediately follows
            tail = norm_text[m.end() : m.end() + 110]
            ext_m = re.match(
                r"^\s*(?:của\s+)?((?:Bộ\s+luật|Luật|Nghị\s+định|Thông\s+tư|Nghị\s+quyết|Văn\s+bản\s+hợp\s+nhất|Pháp\s+lệnh|Quyết\s+định|Hiến\s+pháp|Công\s+ước)[^,.;:()\n]{0,90})",
                tail,
                re.IGNORECASE,
            )
            if ext_m:
                law_raw = ext_m.group(1)
            else:
                law_raw = _lookahead_shared_law_designator(norm_text, m.end())

        if require_trigger_for_bare and not law_raw and not m.group("qual"):
            if not re.search(
                r"(?:quy\s+định\s+tại|áp\s+dụng(?:\s+theo)?|hướng\s+dẫn\s+tại|theo|tại|căn\s+cứ|vi\s+phạm|trái\s+với|trừ\s+trường\s+hợp|bổ\s+sung|sửa\s+đổi|bãi\s+bỏ)\s+$",
                prefix_before,
                re.IGNORECASE,
            ):
                continue

        tgt_doc_id = resolve_target_doc_id(
            law_raw,
            source_doc_id=source_doc_id,
            source_doc_kind=source_doc_kind,
            default_target_doc_id=default_target_doc_id,
        )

        # Primary item
        qual_str = m.group("qual") or ""
        cl_m = _CLAUSE_EXTRACT_RE.search(qual_str)
        pt_m = _POINT_EXTRACT_RE.search(qual_str)
        first_art = normalize_article_number(m.group("art"))
        if first_art is not None:
            results.append({
                "target_doc_id": tgt_doc_id,
                "target_article": first_art,
                "target_clause": cl_m.group(1).lower() if cl_m else None,
                "target_point": pt_m.group(1).lower() if pt_m else None,
                "law_designator": law_raw,
                "citation": m.group(0).strip(),
            })

        # Chained items (`... và khoản 2 Điều 36`)
        more_str = m.group("more") or ""
        if more_str:
            for sub_m in re.finditer(
                r"(?P<q>" + _QUALIFIER_PREFIX + r")Điều\s+(?P<a>\d+[a-zđ]?)\b",
                more_str,
                re.IGNORECASE,
            ):
                sub_q = sub_m.group("q") or ""
                sub_cl = _CLAUSE_EXTRACT_RE.search(sub_q)
                sub_pt = _POINT_EXTRACT_RE.search(sub_q)
                sub_art = normalize_article_number(sub_m.group("a"))
                if sub_art is not None:
                    results.append({
                        "target_doc_id": tgt_doc_id,
                        "target_article": sub_art,
                        "target_clause": sub_cl.group(1).lower() if sub_cl else None,
                        "target_point": sub_pt.group(1).lower() if sub_pt else None,
                        "law_designator": law_raw,
                        "citation": m.group(0).strip(),
                    })

        covered_spans.append((m.start(), m.end()))

    return results


def _historical_stub_doc_id(doc_code: str) -> str:
    slug = re.sub(r"[^A-Z0-9]+", "_", _ascii_d_variant(doc_code).upper()).strip("_")
    return f"HIST_{slug}"


class KnowledgeGraphBuilder:
    """Constructs the normalized Vietnamese Legal Knowledge Graph in Neo4j."""

    def __init__(self, connector: Optional[Neo4jConnector] = None, corpus_path: Optional[Path] = None):
        self.connector = connector or get_neo4j_connector()
        self.corpus_path = corpus_path or PRODUCTION_CORPUS_PATH

    def initialize_schema(self) -> bool:
        """Creates unique constraints and indexes in Neo4j."""
        if not self.connector.is_available():
            logger.warning("Neo4j not connected. Cannot initialize schema.")
            return False

        logger.info("Initializing Neo4j schema constraints and indexes...")
        for constraint_cypher in GraphQueries.CREATE_CONSTRAINTS:
            try:
                self.connector.run_query(constraint_cypher)
            except Exception as e:
                logger.error("Error creating constraint: %s", e)
        return True

    def _collect_corpus_graph_entities(
        self,
    ) -> Tuple[
        Dict[str, Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
        List[Dict[str, Any]],
    ]:
        """Reads corpus (READ-ONLY) and aggregates canonical Document, Chapter, Article, and Chunk entities."""
        docs_map: Dict[str, Dict[str, Any]] = {}
        chapters_map: Dict[str, Dict[str, Any]] = {}
        articles_group: Dict[Tuple[str, Union[int, str]], Dict[str, Any]] = {}
        chunk_nodes: List[Dict[str, Any]] = []
        ordinals_per_article: Dict[str, int] = defaultdict(int)

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                chunk = json.loads(line)
                doc_id = chunk.get("doc_id")
                if not doc_id:
                    continue

                reg_meta = get_verified_metadata(doc_id)
                if doc_id not in docs_map:
                    status_val = reg_meta.get("status") if doc_id in VERIFIED_METADATA else chunk.get("status", "")
                    if str(chunk.get("status") or "").upper() == "REPEALED" or str(status_val) == "Hết hiệu lực":
                        norm_status = "REPEALED"
                    else:
                        norm_status = str(chunk.get("status") or status_val or "CURRENT")

                    docs_map[doc_id] = {
                        "doc_id": doc_id,
                        "doc_title": reg_meta.get("doc_title") or chunk.get("doc_title", doc_id),
                        "document_no": reg_meta.get("document_no") or chunk.get("document_no", ""),
                        "document_type": reg_meta.get("document_type") or chunk.get("document_type", ""),
                        "source_role": reg_meta.get("source_role") or chunk.get("source_role", ""),
                        "issuer": reg_meta.get("issuer") or chunk.get("issuer", ""),
                        "effective_from": reg_meta.get("effective_from") or chunk.get("effective_from", ""),
                        "effective_to": reg_meta.get("effective_to") or chunk.get("effective_to") or "",
                        "status": norm_status,
                        "domain": reg_meta.get("domain") or chunk.get("domain", ""),
                        "scope_tier": reg_meta.get("scope_tier") or chunk.get("scope_tier", ""),
                        "in_corpus": True,
                    }

                norm_art = normalize_article_number(chunk.get("article_number"))
                if norm_art is None:
                    continue

                article_id = make_article_id(doc_id, norm_art)
                chunk_id = chunk.get("chunk_id") or article_id
                chapter_title = _norm_ws(str(chunk.get("chapter") or ""))
                chapter_id = ""
                if chapter_title:
                    chapter_id = f"{doc_id}#ch_{abs(hash(chapter_title)) % 1000000}"
                    if chapter_id not in chapters_map:
                        chapters_map[chapter_id] = {
                            "chapter_id": chapter_id,
                            "doc_id": doc_id,
                            "title": chapter_title,
                        }

                art_key = (doc_id, norm_art)
                content_str = str(chunk.get("content") or "").strip()
                if art_key not in articles_group:
                    articles_group[art_key] = {
                        "article_id": article_id,
                        "doc_id": doc_id,
                        "number": norm_art,
                        "article_code": str(norm_art),
                        "title": chunk.get("article_title") or f"Điều {norm_art}",
                        "chapter": chapter_title,
                        "chapter_id": chapter_id,
                        "chunk_id": chunk_id,
                        "chunk_ids": [chunk_id],
                        "_content_parts": [content_str] if content_str else [],
                    }
                else:
                    entry = articles_group[art_key]
                    if chunk_id not in entry["chunk_ids"]:
                        entry["chunk_ids"].append(chunk_id)
                    # Prefer whole-article chunk_id if present (e.g. ND_145_2020#d7 before #d7-k1)
                    if chunk_id == article_id:
                        entry["chunk_id"] = chunk_id
                    if not entry["chapter"] and chapter_title:
                        entry["chapter"] = chapter_title
                        entry["chapter_id"] = chapter_id
                    if content_str and sum(len(x) for x in entry["_content_parts"]) < 4000:
                        entry["_content_parts"].append(content_str)

                ord_idx = ordinals_per_article[article_id]
                ordinals_per_article[article_id] = ord_idx + 1
                chunk_nodes.append({
                    "chunk_id": chunk_id,
                    "article_id": article_id,
                    "doc_id": doc_id,
                    "article_number": norm_art,
                    "clause_number": str(chunk.get("clause_number") or ""),
                    "point": str(chunk.get("point") or ""),
                    "status": str(chunk.get("status") or docs_map[doc_id]["status"]),
                    "ordinal": ord_idx,
                })

        canonical_articles: List[Dict[str, Any]] = []
        for entry in articles_group.values():
            parts = entry.pop("_content_parts", [])
            entry["content"] = "\n".join(parts)[:4500]
            canonical_articles.append(entry)

        return docs_map, list(chapters_map.values()), canonical_articles, chunk_nodes

    def extract_lineage_from_metadata(
        self, known_docs: Optional[Dict[str, Dict[str, Any]]] = None,
    ) -> Dict[str, Any]:
        """Extracts document-level REPLACES, AMENDS, and GUIDES lineage from `config.metadata_registry`."""
        replaces_edges: List[Dict[str, str]] = []
        amends_edges: List[Dict[str, str]] = []
        guides_edges: List[Dict[str, str]] = []
        stub_docs: Dict[str, Dict[str, Any]] = {}

        seen_replaces: Set[Tuple[str, str]] = set()
        seen_amends: Set[Tuple[str, str]] = set()
        seen_guides: Set[Tuple[str, str]] = set()

        def _resolve_or_stub(code_token: str) -> Optional[str]:
            clean_tok = _norm_ws(code_token)
            if not clean_tok:
                return None
            # Strip parenthetical notes like "140/2018/NĐ-CP (khoản 1 Điều 1 sửa đổi Điều 4)"
            base_code = re.sub(r"\(.*?\)", "", clean_tok).strip()
            code_m = _DOC_CODE_RE.search(base_code)
            lookup = code_m.group(1).lower() if code_m else base_code.lower()
            mapped = STATUTORY_DOC_MAPPING.get(lookup) or STATUTORY_DOC_MAPPING.get(_ascii_d_variant(lookup))
            if mapped:
                if known_docs is not None and mapped not in known_docs and mapped in VERIFIED_METADATA:
                    rm = VERIFIED_METADATA[mapped]
                    stub_docs[mapped] = {
                        "doc_id": mapped,
                        "doc_title": rm.get("doc_title") or mapped,
                        "document_no": rm.get("document_no") or base_code,
                        "document_type": rm.get("document_type") or "",
                        "source_role": rm.get("source_role") or "",
                        "issuer": rm.get("issuer") or "",
                        "effective_from": rm.get("effective_from") or "",
                        "effective_to": rm.get("effective_to") or "",
                        "status": rm.get("status") or "CURRENT",
                        "domain": rm.get("domain") or "",
                        "scope_tier": rm.get("scope_tier") or "",
                        "in_corpus": False,
                    }
                return mapped

            stub_id = _historical_stub_doc_id(code_m.group(1) if code_m else base_code)
            if (known_docs is None or stub_id not in known_docs) and stub_id not in stub_docs:
                stub_docs[stub_id] = {
                    "doc_id": stub_id,
                    "doc_title": f"Văn bản lịch sử {base_code}",
                    "document_no": code_m.group(1) if code_m else base_code,
                    "document_type": "",
                    "source_role": "HISTORICAL_PREDECESSOR",
                    "issuer": "",
                    "effective_from": "",
                    "effective_to": "",
                    "status": "REPEALED",
                    "domain": "",
                    "scope_tier": "historical",
                    "in_corpus": False,
                }
            return stub_id

        registry_ids = list(VERIFIED_METADATA.keys())
        for doc_id in registry_ids:
            if known_docs is not None and doc_id not in known_docs:
                # Only include registry docs present in corpus (or referenced by corpus docs)
                continue
            meta = VERIFIED_METADATA[doc_id]

            replaces_raw = meta.get("replaces")
            if replaces_raw:
                for tok in re.split(r"[,;]", str(replaces_raw)):
                    tgt_id = _resolve_or_stub(tok)
                    if tgt_id and tgt_id != doc_id and (doc_id, tgt_id) not in seen_replaces:
                        seen_replaces.add((doc_id, tgt_id))
                        replaces_edges.append({
                            "source_doc_id": doc_id,
                            "target_doc_id": tgt_id,
                            "rel_type": LegalRelationType.REPLACES.value,
                            "note": str(replaces_raw),
                        })

            replaced_by_raw = meta.get("replaced_by")
            if replaced_by_raw:
                for tok in re.split(r"[,;]", str(replaced_by_raw)):
                    src_id = _resolve_or_stub(tok)
                    if src_id and src_id != doc_id and (src_id, doc_id) not in seen_replaces:
                        seen_replaces.add((src_id, doc_id))
                        replaces_edges.append({
                            "source_doc_id": src_id,
                            "target_doc_id": doc_id,
                            "rel_type": LegalRelationType.REPLACES.value,
                            "note": str(replaced_by_raw),
                        })

            amends_raw = meta.get("amends")
            if amends_raw:
                for tok in re.split(r"[,;]", str(amends_raw)):
                    tgt_id = _resolve_or_stub(tok)
                    if tgt_id and tgt_id != doc_id and (doc_id, tgt_id) not in seen_amends:
                        seen_amends.add((doc_id, tgt_id))
                        amends_edges.append({
                            "source_doc_id": doc_id,
                            "target_doc_id": tgt_id,
                            "rel_type": LegalRelationType.AMENDS.value,
                            "note": str(amends_raw),
                        })

            amended_by_raw = meta.get("amended_by")
            if amended_by_raw:
                for tok in re.split(r"[,;]", str(amended_by_raw)):
                    src_id = _resolve_or_stub(tok)
                    if src_id and src_id != doc_id and (src_id, doc_id) not in seen_amends:
                        seen_amends.add((src_id, doc_id))
                        amends_edges.append({
                            "source_doc_id": src_id,
                            "target_doc_id": doc_id,
                            "rel_type": LegalRelationType.AMENDS.value,
                            "note": str(amended_by_raw),
                        })

        for g in DEFAULT_DOCUMENT_GUIDES:
            s_doc, t_doc = g["source_doc_id"], g["target_doc_id"]
            if known_docs is not None and (s_doc not in known_docs or t_doc not in known_docs):
                continue
            if (s_doc, t_doc) not in seen_guides:
                seen_guides.add((s_doc, t_doc))
                guides_edges.append({
                    "source_doc_id": s_doc,
                    "target_doc_id": t_doc,
                    "rel_type": LegalRelationType.GUIDES.value,
                    "note": f"{s_doc} hướng dẫn thi hành {t_doc}",
                })

        return {
            "stub_documents": list(stub_docs.values()),
            "replaces": replaces_edges,
            "amends": amends_edges,
            "guides": guides_edges,
        }

    def extract_amendments_from_corpus(self) -> List[Dict[str, Any]]:
        """Extracts article-level `:AMENDS` edges between corpus articles (e.g. Luật 113/2025 Điều 29 -> BLLĐ Điều 139)."""
        if not self.corpus_path.exists():
            return []

        valid_articles: Set[Tuple[str, Union[int, str]]] = set()
        chunks: List[Dict[str, Any]] = []
        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                c = json.loads(line)
                d = c.get("doc_id")
                a = normalize_article_number(c.get("article_number"))
                if d and a is not None:
                    valid_articles.add((d, a))
                chunks.append(c)

        amends_edges: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, Union[int, str], str, Union[int, str]]] = set()

        for c in chunks:
            src_doc = c.get("doc_id")
            src_art = normalize_article_number(c.get("article_number"))
            if not src_doc or src_art is None:
                continue
            norm_content = _norm_ws(str(c.get("content") or ""))
            norm_amend_src = _norm_ws(str(c.get("amendment_source") or ""))
            src_kind = _infer_doc_kind(src_doc, str(c.get("document_type") or ""), str(c.get("doc_title") or ""))

            # 1. Active amending clause (`Sửa đổi, bổ sung ... Điều Y của <Law>`): src AMENDS tgt
            for text_segment in (norm_content, norm_amend_src):
                if not text_segment:
                    continue
                for m in _ARTICLE_AMEND_RE.finditer(text_segment):
                    tgt_art = normalize_article_number(m.group("art"))
                    tgt_doc = resolve_target_doc_id(
                        m.group("law"),
                        source_doc_id=src_doc,
                        source_doc_kind=src_kind,
                        default_target_doc_id=_EXTERNAL_SENTINEL,
                    )
                    if (
                        tgt_doc
                        and tgt_art is not None
                        and tgt_doc != src_doc
                        and (tgt_doc, tgt_art) in valid_articles
                    ):
                        key = (src_doc, src_art, tgt_doc, tgt_art)
                        if key not in seen:
                            seen.add(key)
                            amends_edges.append({
                                "source_doc_id": src_doc,
                                "source_article": src_art,
                                "source_article_id": make_article_id(src_doc, src_art),
                                "target_doc_id": tgt_doc,
                                "target_article": tgt_art,
                                "target_article_id": make_article_id(tgt_doc, tgt_art),
                                "rel_type": LegalRelationType.AMENDS.value,
                                "citation": m.group(0).strip(),
                                "description": f"{src_doc} Điều {src_art} sửa đổi, bổ sung {tgt_doc} Điều {tgt_art}",
                            })

            # 2. Passive VBHN footnote (`Khoản/Điều/Điểm này được sửa đổi, bổ sung theo quy định tại ... Điều X của <Law>`):
            #    amending_law#dX AMENDS src_doc#src_art
            for text_segment in (norm_amend_src, norm_content):
                if not text_segment:
                    continue
                for m in _PASSIVE_AMEND_RE.finditer(text_segment):
                    amending_art = normalize_article_number(m.group("art"))
                    amending_doc = resolve_target_doc_id(
                        m.group("law"),
                        source_doc_id=src_doc,
                        source_doc_kind=src_kind,
                        default_target_doc_id=_EXTERNAL_SENTINEL,
                    )
                    if (
                        amending_doc
                        and amending_art is not None
                        and amending_doc != src_doc
                        and (amending_doc, amending_art) in valid_articles
                    ):
                        key = (amending_doc, amending_art, src_doc, src_art)
                        if key not in seen:
                            seen.add(key)
                            amends_edges.append({
                                "source_doc_id": amending_doc,
                                "source_article": amending_art,
                                "source_article_id": make_article_id(amending_doc, amending_art),
                                "target_doc_id": src_doc,
                                "target_article": src_art,
                                "target_article_id": make_article_id(src_doc, src_art),
                                "rel_type": LegalRelationType.AMENDS.value,
                                "citation": m.group(0).strip(),
                                "description": f"{amending_doc} Điều {amending_art} sửa đổi, bổ sung {src_doc} Điều {src_art}",
                            })
        return amends_edges

    def build_from_corpus(self, batch_size: int = 200) -> Dict[str, int]:
        """Ingests canonical legal documents, chapters, articles, chunks, lineage, and bridges into Neo4j.

        Reads the corpus file in strictly READ-ONLY mode and avoids m x n Cartesian edge explosion.
        """
        if not self.connector.is_available():
            logger.warning("Neo4j not connected. Aborting graph build.")
            return {"documents": 0, "articles": 0, "chunks": 0, "bridges": 0, "references": 0, "lineage": 0}

        self.initialize_schema()

        if not self.corpus_path.exists():
            logger.error("Corpus path does not exist: %s", self.corpus_path)
            return {"documents": 0, "articles": 0, "chunks": 0, "bridges": 0, "references": 0, "lineage": 0}

        logger.info("Reading corpus from: %s (read-only)", self.corpus_path)
        docs_map, chapters, canonical_articles, chunk_nodes = self._collect_corpus_graph_entities()
        lineage_data = self.extract_lineage_from_metadata(known_docs=docs_map)

        all_docs = list(docs_map.values()) + lineage_data["stub_documents"]

        # 1. Ingest LegalDocument nodes (canonical corpus docs + historical lineage stubs)
        doc_count = self.connector.run_write_batch(GraphQueries.UPSERT_DOCUMENTS, all_docs)
        logger.info("Ingested %d LegalDocument nodes.", doc_count)

        # 2. Ingest Chapter nodes
        if chapters:
            self.connector.run_write_batch(GraphQueries.UPSERT_CHAPTERS, chapters)

        # 3. Ingest canonical Article nodes (1 node per (doc_id, article_number))
        for i in range(0, len(canonical_articles), batch_size):
            self.connector.run_write_batch(
                GraphQueries.UPSERT_ARTICLES,
                canonical_articles[i : i + batch_size],
            )
        logger.info("Ingested %d canonical Article nodes.", len(canonical_articles))

        # 4. Ingest Chunk/Clause nodes linked to canonical Article nodes
        for i in range(0, len(chunk_nodes), batch_size):
            self.connector.run_write_batch(
                GraphQueries.UPSERT_CHUNKS,
                chunk_nodes[i : i + batch_size],
            )
        logger.info("Ingested %d Chunk/Clause nodes.", len(chunk_nodes))

        # 5. Ingest Statutory Bridges (1-to-1 canonical Article edges)
        bridge_count = self._ingest_statutory_bridges()

        # 6. Ingest Document & Article Lineage (REPLACES / AMENDS / GUIDES)
        lineage_count = self._ingest_lineage(lineage_data)

        # 7. Ingest Automated Cross-References (1-to-1 canonical Article REFERENCES edges)
        ref_count = self._ingest_references(batch_size=batch_size)

        return {
            "documents": len(docs_map),
            "articles": len(canonical_articles),
            "chunks": len(chunk_nodes),
            "bridges": bridge_count,
            "references": ref_count,
            "lineage": lineage_count,
        }

    def extract_references_from_corpus(self) -> List[Dict[str, Any]]:
        """Extracts validated intra- and inter-document statutory REFERENCES from the corpus.

        Reads the corpus in strictly READ-ONLY mode, avoids false self-referencing edges
        when external laws or scope lead-ins are cited, and validates both source and target
        articles exist in the corpus.
        """
        if not self.corpus_path.exists():
            return []

        valid_articles: Set[Tuple[str, Union[int, str]]] = set()
        doc_kinds: Dict[str, str] = {}
        article_scope_targets: Dict[Tuple[str, Union[int, str]], str] = {}
        chunks: List[Dict[str, Any]] = []

        with open(self.corpus_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                c = json.loads(line)
                d = c.get("doc_id")
                a = normalize_article_number(c.get("article_number"))
                if d:
                    if d not in doc_kinds:
                        doc_kinds[d] = _infer_doc_kind(
                            d,
                            str(c.get("document_type") or ""),
                            str(c.get("doc_title") or ""),
                        )
                    if a is not None:
                        valid_articles.add((d, a))
                        # Check root/lead-in chunk or omnibus amending title for default target law scope
                        art_title = _norm_ws(str(c.get("article_title") or ""))
                        if re.match(r"^Sửa đổi,\s*bổ sung một số điều của\b", art_title, re.IGNORECASE):
                            title_m = re.search(r"của\s+(.+)$", art_title, re.IGNORECASE)
                            resolved_title_law = resolve_target_doc_id(
                                title_m.group(1) if title_m else None,
                                source_doc_id=d,
                                source_doc_kind=doc_kinds[d],
                                default_target_doc_id=None,
                            )
                            article_scope_targets[(d, a)] = resolved_title_law or _EXTERNAL_SENTINEL
                        elif not c.get("clause_number"):
                            lead_m = _SCOPE_LEADIN_RE.search(_norm_ws(str(c.get("content") or "")))
                            if lead_m and (lead_m.group(0).endswith(":") or "sau đây của" in lead_m.group(0).lower() or "bao gồm" in _norm_ws(str(c.get("content") or "")).lower()):
                                resolved_lead = resolve_target_doc_id(
                                    lead_m.group("law"),
                                    source_doc_id=d,
                                    source_doc_kind=doc_kinds[d],
                                    default_target_doc_id=None,
                                )
                                article_scope_targets[(d, a)] = resolved_lead or _EXTERNAL_SENTINEL
                chunks.append(c)

        extracted: List[Dict[str, Any]] = []
        seen: Set[Tuple[str, Union[int, str], str, Union[int, str]]] = set()

        for c in chunks:
            doc_id = c.get("doc_id")
            src_art = normalize_article_number(c.get("article_number"))
            if not doc_id or src_art is None:
                continue

            default_tgt = article_scope_targets.get((doc_id, src_art), doc_id)
            citations = extract_citations_from_text(
                str(c.get("content") or ""),
                source_doc_id=doc_id,
                source_doc_kind=doc_kinds.get(doc_id, ""),
                default_target_doc_id=default_tgt,
                require_trigger_for_bare=True,
            )
            amend_src = c.get("amendment_source")
            if isinstance(amend_src, str) and amend_src.strip():
                # Amendment footnotes cite external amending statutes; pass _EXTERNAL_SENTINEL
                # so bare citations inside footnotes never create false self-referencing edges.
                citations.extend(
                    extract_citations_from_text(
                        amend_src,
                        source_doc_id=doc_id,
                        source_doc_kind=doc_kinds.get(doc_id, ""),
                        default_target_doc_id=_EXTERNAL_SENTINEL,
                        require_trigger_for_bare=True,
                    )
                )

            for item in citations:
                tgt_doc_id = item["target_doc_id"]
                tgt_art = item["target_article"]
                if not tgt_doc_id or tgt_art is None:
                    continue
                if tgt_doc_id == doc_id and tgt_art == src_art:
                    continue
                if (tgt_doc_id, tgt_art) not in valid_articles:
                    continue

                key = (doc_id, src_art, tgt_doc_id, tgt_art)
                if key not in seen:
                    seen.add(key)
                    extracted.append({
                        "source_doc_id": doc_id,
                        "source_article": src_art,
                        "source_article_id": make_article_id(doc_id, src_art),
                        "target_doc_id": tgt_doc_id,
                        "target_article": tgt_art,
                        "target_article_id": make_article_id(tgt_doc_id, tgt_art),
                        "target_clause": item.get("target_clause"),
                        "target_point": item.get("target_point"),
                        "rel_type": LegalRelationType.REFERENCES.value,
                        "citation": item["citation"],
                    })

        logger.info("Extracted %d validated statutory REFERENCES from corpus.", len(extracted))
        return extracted

    def _ingest_references(self, batch_size: int = 200, references: Optional[List[Dict[str, Any]]] = None) -> int:
        """Ingests 1-to-1 canonical statutory REFERENCES edges between articles into Neo4j."""
        if references is None:
            references = self.extract_references_from_corpus()
        if not references:
            return 0

        prepared = [
            {
                **r,
                "source_article_id": r.get("source_article_id") or make_article_id(r["source_doc_id"], r["source_article"]),
                "target_article_id": r.get("target_article_id") or make_article_id(r["target_doc_id"], r["target_article"]),
                "target_clause": r.get("target_clause") or "",
                "target_point": r.get("target_point") or "",
            }
            for r in references
        ]

        count = 0
        for i in range(0, len(prepared), batch_size):
            batch = prepared[i : i + batch_size]
            count += self.connector.run_write_batch(GraphQueries.UPSERT_ARTICLE_REFERENCES, batch)
        logger.info("Ingested %d REFERENCES relationships into Neo4j.", count)
        return count

    def _ingest_statutory_bridges(self) -> int:
        """Creates canonical 1-to-1 GUIDES and PENALIZES relationships between articles."""
        count = 0
        plain = [
            {
                **b,
                "rel_type": getattr(b.get("rel_type"), "value", b.get("rel_type")),
                "source_article_id": make_article_id(b["source_doc_id"], b["source_article"]),
                "target_article_id": make_article_id(b["target_doc_id"], b["target_article"]),
            }
            for b in DEFAULT_STATUTORY_BRIDGES
        ]
        guides = [b for b in plain if b.get("rel_type") == "GUIDES"]
        penalties = [b for b in plain if b.get("rel_type") == "PENALIZES"]

        if guides:
            count += self.connector.run_write_batch(GraphQueries.UPSERT_ARTICLE_GUIDES, guides)
        if penalties:
            count += self.connector.run_write_batch(GraphQueries.UPSERT_ARTICLE_PENALIZES, penalties)

        logger.info("Ingested %d Statutory Bridge relationships into Neo4j.", count)
        return count

    def _ingest_lineage(self, lineage_data: Dict[str, Any]) -> int:
        """Ingests document-level REPLACES/AMENDS/GUIDES and article-level AMENDS lineage edges."""
        count = 0
        if lineage_data.get("replaces"):
            count += self.connector.run_write_batch(GraphQueries.UPSERT_DOCUMENT_REPLACES, lineage_data["replaces"])
        if lineage_data.get("amends"):
            count += self.connector.run_write_batch(GraphQueries.UPSERT_DOCUMENT_AMENDS, lineage_data["amends"])
        if lineage_data.get("guides"):
            count += self.connector.run_write_batch(GraphQueries.UPSERT_DOCUMENT_GUIDES, lineage_data["guides"])

        art_amends = self.extract_amendments_from_corpus()
        if art_amends:
            count += self.connector.run_write_batch(GraphQueries.UPSERT_ARTICLE_AMENDS, art_amends)

        logger.info("Ingested %d normative lineage relationships (REPLACES/AMENDS/GUIDES) into Neo4j.", count)
        return count
