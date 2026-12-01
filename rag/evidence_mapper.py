# -*- coding: utf-8 -*-
"""
VietLabor AI - Evidence Mapper
Assigns temporary evidence IDs ([E1], [E2], ...) to context blocks and
deterministically maps model evidence selections back to canonical chunk IDs
and official citation metadata.
"""
import re
from dataclasses import dataclass, field
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple, Union

_STATUTORY_NUM_RE = re.compile(r"^(\d+)([a-zđ]*)$", re.IGNORECASE)


def enumerated_clause_points(content: str) -> list[str]:
    """Read every point of an assembled clause, preserving line wraps and statutory order."""
    intro, separator, body = content.partition(":")
    if not separator or not intro.strip():
        return []
    points = re.split(r"(?:^|\n)\s*([a-zđ]\d*)\)\s+", body.strip(), flags=re.I)
    if points[0].strip() or len(points) < 3:
        return []
    labels = points[1::2]
    if labels[0] != "a" or len(set(labels)) != len(labels):
        return []
    return [" ".join(item.split()).rstrip(";. ") for item in points[2::2]]


def parse_statutory_num(val: Any) -> Optional[Union[int, str]]:
    """Parse an article or clause number, preserving int for pure digits and str for alphanumeric ('8a', '21a')."""
    if val is None or isinstance(val, bool):
        return None
    if isinstance(val, int):
        return val
    raw = str(val).strip()
    if not raw or raw.lower() == "none":
        return None
    m = _STATUTORY_NUM_RE.match(raw)
    if not m:
        return None
    base = int(m.group(1))
    suffix = m.group(2).lower()
    return base if not suffix else f"{base}{suffix}"


def statutory_num_int(val: Any) -> Optional[int]:
    """Return the integer prefix of a statutory number ('21a' -> 21, 8 -> 8), or None."""
    parsed = parse_statutory_num(val)
    if parsed is None:
        return None
    if isinstance(parsed, int):
        return parsed
    m = _STATUTORY_NUM_RE.match(parsed)
    return int(m.group(1)) if m else None


def statutory_sort_key(val: Any) -> Tuple[int, str]:
    """Natural sort key for statutory numbers: None -> (0, ''), '8' -> (8, ''), '8a' -> (8, 'a')."""
    parsed = parse_statutory_num(val)
    if parsed is None:
        return (0, "")
    if isinstance(parsed, int):
        return (parsed, "")
    m = _STATUTORY_NUM_RE.match(parsed)
    if m:
        return (int(m.group(1)), m.group(2).lower())
    return (0, str(parsed))


def canonical_doc_family(hint: Optional[str]) -> Optional[str]:
    """Normalize a document ID, number, or title fragment into a canonical statute family code.

    Checks chunk_id prefix and subordinate document types (Decree, Circular, Resolution,
    ministerial VBHN) BEFORE parent Law names so titles like
    'Nghị định 145/2020/NĐ-CP - Hướng dẫn Bộ luật Lao động...' never misclassify as 'BLLD'.
    """
    if not hint:
        return None
    raw = str(hint).strip()
    if not raw:
        return None
    low = raw.lower()
    if re.search(r"\b(?:bộ luật|luật|nghị định|thông tư|nghị quyết)\s+này\b", low) or low == "này":
        return None

    # 1. Exact chunk_id / doc_id prefix before '#'
    prefix = low.split("#", 1)[0].strip()
    if re.match(r"^(?:nd|tt|nq|vbhn|luat|lvl|l)_[a-z0-9_]+$", prefix):
        if prefix.startswith("vbhn_18") or prefix == "l_45_2019":
            return "BLLD"
        if prefix.startswith("vbhn_58") or prefix in {"l_41_2024", "l_58_2014"}:
            return "BHXH"
        if prefix.startswith("l_84"):
            return "ATVSLD"
        if prefix.startswith("lvl_74"):
            return "LVL"
        return prefix.upper()

    # 2. Subordinate instruments (Decree / Circular / Resolution / Ministerial VBHN) MUST precede parent Laws
    m_nd_code = re.search(r"(\d+)/(\d{4})/nđ-cp|(?:nd_|nghị\s+định(?:\s+số)?\s+)(\d+)[/_](\d{4})", low)
    if m_nd_code:
        num = m_nd_code.group(1) or m_nd_code.group(3)
        yr = m_nd_code.group(2) or m_nd_code.group(4)
        return f"ND_{int(num)}_{yr}"
    if "nghị định 293" in low or "293/2025" in low:
        return "ND_293_2025"
    if "nghị định 145" in low or "145/2020" in low:
        return "ND_145_2020"
    if "nghị định 283" in low or "283/2026" in low:
        return "ND_283_2026"
    if "nghị định 12" in low or "12/2022" in low:
        return "ND_12_2022"
    if "nghị định 135" in low or "135/2020" in low:
        return "ND_135_2020"

    m_tt_code = re.search(r"(\d+)/(\d{4})/tt-[a-zđ-]+|(?:tt_|thông\s+tư(?:\s+số)?\s+)(\d+)[/_](\d{4})", low)
    if m_tt_code:
        num = m_tt_code.group(1) or m_tt_code.group(3)
        yr = m_tt_code.group(2) or m_tt_code.group(4)
        return f"TT_{int(num):02d}_{yr}"

    m_nq_code = re.search(r"([\d.]+)/(\d{4})/nq-cp|(?:nq_|nghị\s+quyết(?:\s+số)?\s+)([\d._]+)[/_](\d{4})", low)
    if m_nq_code:
        num = (m_nq_code.group(1) or m_nq_code.group(3)).replace(".", "_")
        yr = m_nq_code.group(2) or m_nq_code.group(4)
        return f"NQ_{num}_{yr}"

    m_vbhn_bnv = re.search(r"(\d+)/vbhn-bnv", low)
    if m_vbhn_bnv:
        return f"VBHN_{int(m_vbhn_bnv.group(1)):02d}_BNV_2026"

    # 3. Parent Codes & Laws
    if any(k in low for k in ("18/vbhn", "45/2019", "bộ luật lao động", "bllđ")):
        return "BLLD"
    if any(k in low for k in ("58/vbhn", "19/vbhn", "41/2024", "58/2014", "bảo hiểm xã hội", "luật bhxh")):
        return "BHXH"
    if any(k in low for k in ("84/2015", "an toàn, vệ sinh lao động", "an toàn vệ sinh lao động", "atvslđ")):
        return "ATVSLD"
    if any(k in low for k in ("74/2025", "luật việc làm")):
        return "LVL"
    if any(k in low for k in ("113/2025", "luật dân số")):
        return "LUAT_113_2025"
    if any(k in low for k in ("69/2020", "đi làm việc ở nước ngoài")):
        return "LUAT_69_2020"
    if any(k in low for k in ("90/vbhn", "luật công đoàn")):
        return "VBHN_90_2025"
    if "99/vbhn" in low:
        return "VBHN_99_2025"
    return None


def matches_document_reference(chunk: dict, document: str) -> bool:
    """Match a named legal instrument; isolated digits are not document identifiers."""
    if not document:
        return False
    meta = chunk.get("metadata") or chunk
    number = str(meta.get("document_no") or "").strip().casefold()
    identifier = str(meta.get("doc_id") or chunk.get("chunk_id") or "").split("#", 1)[0]
    if document.strip().casefold() in (number, identifier.casefold()):
        return True
    # The numbered 2014 and 2024 laws are distinct even though both are BHXH.
    law = re.fullmatch(r"(\d+)/(\d{4})/QH\d+", document, re.IGNORECASE)
    if law and identifier.upper().startswith("L_"):
        return identifier.upper() == f"L_{int(law[1])}_{law[2]}"
    family = canonical_doc_family(document)
    return bool(family and family in (canonical_doc_family(identifier), canonical_doc_family(number)))


_XREF_RANGE_RE = re.compile(
    r"từ\s+Điều\s+(\d+)\s+đến\s+Điều\s+(\d+)",
    re.IGNORECASE,
)
_XREF_LIST_RE = re.compile(
    r"(?:các\s+Điều|Điều)\s+(\d+[a-zđ]?(?:\s*(?:,|;|và|hoặc)\s*(?:khoản\s+\d+[a-zđ]?\s+Điều\s+|Điều\s+)?\d+[a-zđ]?)*)"
    r"(?:\s+(?:của\s+)?(Bộ luật\s+này|Luật\s+này|Nghị định\s+này|Bộ luật Lao động(?:\s+\d{4})?|Luật Bảo hiểm xã hội(?:\s+\d{4})?|Luật BHXH|Luật An toàn,\s*vệ sinh lao động(?:\s+\d{4})?|Luật Việc làm(?:\s+\d{4})?|Nghị định(?:\s+số)?\s+\d+/\d+/[A-ZĐ-]+))?",
    re.IGNORECASE,
)


_OWN_POINT_LIST = re.compile(
    r"\bđiểm\s+([a-zđ]\d*(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ]\d*)*)"
    r"\s+khoản\s+(\d+[a-zđ]?)(?:\s+và\s+khoản\s+\d+[a-zđ]?)*"
    r"\s+Điều\s+(\d+[a-zđ]?)\s+(?:của\s+)?(?:Bộ luật|Luật|Nghị định|Thông tư)\s+này\b", re.I,
)


def same_document_point_references(content: str, doc_id: str) -> tuple[str, ...]:
    """Resolve explicit point lists within the same instrument and preserve d versus đ."""
    targets = []
    for points, clause, article in _OWN_POINT_LIST.findall(content):
        for point in re.findall(r"\b[a-zđ]\d*\b", points, re.I):
            targets.append(f"{doc_id}#d{article.lower()}-k{clause.lower()}-{point.lower()}")
    return tuple(dict.fromkeys(targets))


def extract_cross_referenced_doc_articles(items: Iterable[Any]) -> Set[Tuple[str, str]]:
    """Extract (canonical_doc_family, article_str) pairs referenced verbatim inside statutory chunks/blocks."""
    pairs: Set[Tuple[str, str]] = set()
    for item in items or ():
        if item is None:
            continue
        if isinstance(item, EvidenceBlock):
            content = item.content or ""
            own_family = (
                canonical_doc_family(item.chunk_id)
                or canonical_doc_family(item.document_no)
                or canonical_doc_family(item.document_title)
            )
            own_art = item.article_number
        elif isinstance(item, dict):
            raw_meta = item.get("metadata")
            meta: Dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else item
            content = str(item.get("content") or meta.get("content") or "")
            own_family = (
                canonical_doc_family(str(item.get("chunk_id") or meta.get("chunk_id") or ""))
                or canonical_doc_family(str(meta.get("doc_id") or meta.get("document_no") or ""))
                or canonical_doc_family(str(meta.get("document_title") or ""))
            )
            own_art = meta.get("article_number")
        else:
            continue

        if own_family and own_art is not None and str(own_art).strip():
            pairs.add((own_family, str(own_art).strip().lower()))

        if not content:
            continue

        for m_range in _XREF_RANGE_RE.finditer(content):
            start_n, end_n = int(m_range.group(1)), int(m_range.group(2))
            if 0 <= end_n - start_n <= 20:
                for n in range(start_n, end_n + 1):
                    if own_family:
                        pairs.add((own_family, str(n)))

        for m_list in _XREF_LIST_RE.finditer(content):
            nums_blob = m_list.group(1) or ""
            doc_hint = m_list.group(2)
            target_family = canonical_doc_family(doc_hint) or own_family
            # Remove "khoản X" before extracting article numbers from mixed lists like "và khoản 1 Điều 128"
            cleaned_blob = re.sub(r"khoản\s+\d+[a-zđ]?\s+", " ", nums_blob, flags=re.IGNORECASE)
            for num_match in re.finditer(r"\b(\d+[a-zđ]?)\b", cleaned_blob, re.IGNORECASE):
                art_str = num_match.group(1).lower()
                if target_family:
                    pairs.add((target_family, art_str))
    return pairs


def extract_cross_referenced_articles(items: Sequence[Any]) -> Set[str]:
    """Extract all statutory article numbers referenced verbatim inside supplied chunks or EvidenceBlocks."""
    arts: Set[str] = set()
    for _, art in extract_cross_referenced_doc_articles(items):
        arts.add(art)
    # Also handle chunks without recognizable doc family metadata
    for item in items or ():
        if item is None:
            continue
        content = item.content if isinstance(item, EvidenceBlock) else str((item.get("content") if isinstance(item, dict) else "") or "")
        if not content:
            continue
        for m_range in _XREF_RANGE_RE.finditer(content):
            start_n, end_n = int(m_range.group(1)), int(m_range.group(2))
            if 0 <= end_n - start_n <= 20:
                for n in range(start_n, end_n + 1):
                    arts.add(str(n))
        for m_list in _XREF_LIST_RE.finditer(content):
            cleaned_blob = re.sub(r"khoản\s+\d+[a-zđ]?\s+", " ", m_list.group(1) or "", flags=re.IGNORECASE)
            for num_match in re.finditer(r"\b(\d+[a-zđ]?)\b", cleaned_blob, re.IGNORECASE):
                arts.add(num_match.group(1).lower())
    return arts


@dataclass
class EvidenceBlock:
    """A compact statutory evidence block presented to the LLM."""
    evidence_id: str  # E.g. "E1", "E2"
    chunk_id: str     # Canonical chunk ID, e.g. "VBHN_18_2026#d35-k1-b"
    document_no: str  # E.g. "18/VBHN-VPQH"
    document_title: str
    article_number: Optional[Union[int, str]] = None
    article_title: Optional[str] = None
    clause_number: Optional[Union[int, str]] = None
    point: Optional[str] = None
    content: str = ""
    source_url: Optional[str] = None
    page_number: Optional[int] = None
    issue_id: Optional[str] = None
    source_chunk_ids: tuple[str, ...] = ()

    def format_for_llm(self) -> str:
        """Formats the evidence block with statutory hierarchy and content."""
        parts = [f"[{self.evidence_id}]"]
        if self.issue_id and self.issue_id != "statutory_bridge":
            parts.append(f"Nhóm căn cứ độc quyền: {self.issue_id}")
        
        # Statutory header
        header_parts = [self.document_title or self.document_no]
        if self.article_number is not None:
            art_str = f"Điều {self.article_number}"
            if self.article_title:
                art_str += f" ({self.article_title})"
            header_parts.append(art_str)
        if self.clause_number is not None:
            header_parts.append(f"Khoản {self.clause_number}")
        if self.point:
            header_parts.append(f"Điểm {self.point}")

        parts.append(" - ".join(header_parts))
        parts.append(f"Nội dung: {self.content.strip()}")
        return "\n".join(parts)


@dataclass
class EvidenceMappingResult:
    """Result of mapping LLM-selected evidence tokens back to canonical chunks."""
    valid_evidence_ids: List[str] = field(default_factory=list)
    invalid_evidence_ids: List[str] = field(default_factory=list)
    canonical_chunk_ids: List[str] = field(default_factory=list)
    mapped_metadata: List[Dict[str, Any]] = field(default_factory=list)
    formatted_citations: str = ""
    raw_validity_rate: float = 1.0


class EvidenceMapper:
    """Manages the lifecycle of temporary evidence IDs and deterministic citation formatting."""

    EVIDENCE_ID_PATTERN = re.compile(r"\bE(\d+)\b", re.IGNORECASE)

    def __init__(self):
        self._registry: Dict[str, EvidenceBlock] = {}
        self._chunk_to_eid: Dict[str, str] = {}

    def register_blocks(self, blocks: List[EvidenceBlock]) -> None:
        """Registers active evidence blocks for a generation turn."""
        self._registry.clear()
        self._chunk_to_eid.clear()
        for b in blocks:
            norm_eid = b.evidence_id.upper()
            self._registry[norm_eid] = b
            self._chunk_to_eid[b.chunk_id] = norm_eid

    @property
    def available_evidence_ids(self) -> Set[str]:
        return set(self._registry.keys())

    def get_block_by_id(self, evidence_id: str) -> Optional[EvidenceBlock]:
        return self._registry.get(evidence_id.upper())

    def get_evidence_id_by_chunk(self, chunk_id: str) -> Optional[str]:
        return self._chunk_to_eid.get(chunk_id)

    def resolve_token(self, token: str) -> Optional[str]:
        """Resolves an evidence ID token (e.g. 'E1' or '[E1]') to canonical chunk ID."""
        if not token or not isinstance(token, str):
            return None
        clean_tok = token.strip().strip("[]").upper()
        block = self._registry.get(clean_tok)
        return block.chunk_id if block else None

    def is_valid_evidence_id(self, token: str) -> bool:
        """Returns True if the token corresponds to an active registered evidence block."""
        if not token or not isinstance(token, str):
            return False
        clean_tok = token.strip().strip("[]").upper()
        return clean_tok in self._registry

    def format_citation_label(self, evidence_id: str) -> str:
        """Formats a single citation label for an evidence block."""
        block = self.get_block_by_id(evidence_id)
        if not block:
            return ""
        meta = {
            "document_no": block.document_no,
            "document_title": block.document_title,
            "article_number": block.article_number,
            "clause_number": block.clause_number,
            "point": block.point,
        }
        res = self.format_citations_from_metadata([meta])
        # Strip preamble if present
        return res.replace("\n\nCĂN CỨ PHÁP LÝ:\n", "").lstrip("- ").strip()

    def map_evidence_tokens(self, tokens: List[str]) -> EvidenceMappingResult:
        """Maps a list of candidate evidence tokens (e.g. ['E1', 'E2', 'E99']) to canonical chunks.
        
        Extracts valid tokens, rejects hallucinations, maps to canonical chunk IDs,
        and generates official legal citations deterministically.
        """
        valid_eids: List[str] = []
        invalid_eids: List[str] = []
        canonical_cids: List[str] = []
        mapped_meta: List[Dict[str, Any]] = []

        seen_eids: Set[str] = set()

        for tok in tokens:
            if not tok or not isinstance(tok, str):
                continue
            # Normalize e.g. " [E1] " or "e1" -> "E1"
            clean_tok = tok.strip().strip("[]").upper()
            if clean_tok in seen_eids:
                continue
            seen_eids.add(clean_tok)

            if clean_tok in self._registry:
                block = self._registry[clean_tok]
                valid_eids.append(clean_tok)
                if block.chunk_id not in canonical_cids:
                    canonical_cids.append(block.chunk_id)
                    mapped_meta.append({
                        "chunk_id": block.chunk_id,
                        "document_no": block.document_no,
                        "document_title": block.document_title,
                        "article_number": block.article_number,
                        "article_title": block.article_title,
                        "clause_number": block.clause_number,
                        "point": block.point,
                        "source_url": block.source_url,
                        "page_number": block.page_number,
                    })
            else:
                invalid_eids.append(clean_tok)

        total_tokens = len(valid_eids) + len(invalid_eids)
        validity_rate = (len(valid_eids) / total_tokens) if total_tokens > 0 else 1.0

        # Build canonical formatted citations string
        formatted = self.format_citations_from_metadata(mapped_meta)

        return EvidenceMappingResult(
            valid_evidence_ids=valid_eids,
            invalid_evidence_ids=invalid_eids,
            canonical_chunk_ids=canonical_cids,
            mapped_metadata=mapped_meta,
            formatted_citations=formatted,
            raw_validity_rate=validity_rate,
        )

    def format_citations_from_metadata(self, metadata_list: List[Dict[str, Any]]) -> str:
        """Deterministically formats official citations based strictly on canonical metadata."""
        if not metadata_list:
            return ""

        # Group provisions by document and article
        lines = ["\n\nCĂN CỨ PHÁP LÝ:"]
        seen_citations: Set[str] = set()

        for m in metadata_list:
            doc_name = m.get("document_title") or m.get("document_no") or "Văn bản pháp luật"
            art = m.get("article_number")
            cl = m.get("clause_number")
            pt = m.get("point")
            url = m.get("source_url")
            page = m.get("page_number")

            prov_parts = []
            if art is not None:
                prov_parts.append(f"Điều {art}")
            if cl is not None:
                prov_parts.append(f"Khoản {cl}")
            if pt:
                prov_parts.append(f"Điểm {pt}")

            if prov_parts:
                prov_str = ", ".join(prov_parts)
                cite_components = [doc_name, prov_str]
            else:
                cite_components = [doc_name]

            cite_label = " – ".join(cite_components)

            # Add source link and page if available
            link_parts = []
            if url:
                link_parts.append(url)
            if page:
                link_parts.append(f"Trang {page}")

            if link_parts:
                full_citation = f"- {cite_label} [{', '.join(link_parts)}]"
            else:
                full_citation = f"- {cite_label}"

            if full_citation not in seen_citations:
                seen_citations.add(full_citation)
                lines.append(full_citation)

        return "\n".join(lines)

    def replace_evidence_tokens_in_text(self, text: str, allowed_chunk_ids: set[str] | None = None) -> str:
        """Replaces technical evidence tokens like [E1], (E1) with user-friendly statutory citations."""
        if not text or not isinstance(text, str):
            return text

        def _label_for(eid_num: str) -> str:
            block = self.get_block_by_id(f"E{eid_num}".upper())
            if not block or (allowed_chunk_ids is not None and block.chunk_id not in allowed_chunk_ids):
                return ""

            doc_id_prefix = (block.chunk_id.split("#", 1)[0] if block.chunk_id else "").strip().upper()
            doc_no = (block.document_no or "").strip()
            doc_no_low = doc_no.lower()
            doc_title = (block.document_title or "").strip()
            dt_low = f"{doc_no} {doc_id_prefix} {doc_title}".lower()

            # 1. Resolve exact document_no / chunk_id prefix FIRST (Decrees/Circulars/Resolutions before parent Laws!)
            if re.match(r"^\d+/\d{4}/nđ-cp$", doc_no_low):
                doc_short = f"Nghị định {doc_no}"
            elif re.match(r"^\d+/\d{4}/tt-[a-zđ-]+$", doc_no_low):
                doc_short = f"Thông tư {doc_no}"
            elif re.match(r"^[\d.]+/\d{4}/nq-cp$", doc_no_low):
                doc_short = f"Nghị quyết {doc_no}"
            elif doc_id_prefix.startswith("ND_") and re.match(r"^ND_(\d+)_(\d{4})$", doc_id_prefix):
                m_p = re.match(r"^ND_(\d+)_(\d{4})$", doc_id_prefix)
                assert m_p is not None
                doc_short = f"Nghị định {int(m_p.group(1))}/{m_p.group(2)}/NĐ-CP"
            elif doc_id_prefix == "VBHN_18_2026" or "18/vbhn" in doc_no_low or "45/2019" in doc_no_low:
                doc_short = "Bộ luật Lao động 2019"
            elif doc_id_prefix == "VBHN_58_2025" or "19/vbhn" in doc_no_low or "58/vbhn" in doc_no_low or "41/2024" in doc_no_low:
                doc_short = "Luật Bảo hiểm xã hội"
            elif doc_id_prefix == "L_84_2015" or "84/2015" in doc_no_low:
                doc_short = "Luật An toàn, vệ sinh lao động 2015"
            elif doc_id_prefix == "LVL_74_2025" or "74/2025" in doc_no_low:
                doc_short = "Luật Việc làm 2025"
            elif doc_id_prefix == "LUAT_113_2025" or "113/2025" in doc_no_low:
                doc_short = "Luật Dân số 2025"
            elif doc_id_prefix == "LUAT_69_2020" or "69/2020" in doc_no_low:
                doc_short = "Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng 2020"
            elif doc_id_prefix == "VBHN_90_2025" or "90/vbhn" in doc_no_low:
                doc_short = "Luật Công đoàn"
            elif re.match(r"^\d+/vbhn-[a-zđ-]+$", doc_no_low):
                doc_short = f"Văn bản hợp nhất {doc_no}"
            # 2. Fallback title inspection (subordinate instruments before parent Laws)
            elif "nghị định 293" in dt_low:
                doc_short = "Nghị định 293/2025/NĐ-CP"
            elif "nghị định 145" in dt_low:
                doc_short = "Nghị định 145/2020/NĐ-CP"
            elif "nghị định 283" in dt_low:
                doc_short = "Nghị định 283/2026/NĐ-CP"
            elif "nghị định 12" in dt_low:
                doc_short = "Nghị định 12/2022/NĐ-CP"
            elif "an toàn, vệ sinh lao động" in dt_low or "atvslđ" in dt_low:
                doc_short = "Luật An toàn, vệ sinh lao động 2015"
            elif "bảo hiểm xã hội" in dt_low:
                doc_short = "Luật Bảo hiểm xã hội"
            elif "luật việc làm" in dt_low:
                doc_short = "Luật Việc làm 2025"
            elif "bộ luật lao động" in dt_low:
                doc_short = "Bộ luật Lao động 2019"
            else:
                doc_short = doc_title or doc_no

            parts = []
            if block.point:
                parts.append(f"Điểm {block.point}")
            if block.clause_number is not None:
                parts.append(f"Khoản {block.clause_number}")
            if block.article_number is not None:
                parts.append(f"Điều {block.article_number}")
            return " ".join(part for part in (*parts, doc_short) if part)

        def _repl(m: re.Match) -> str:
            label = _label_for(m.group(1) or m.group(2))
            if not label:
                return ""
            prefix_text = m.string[:m.start()].rstrip()
            following = m.string[m.end():].lstrip(" \t")
            if prefix_text.endswith("(") and following.startswith(")"):
                return label
            if re.search(r"(?:căn cứ|theo|quy định tại|áp dụng|chiếu theo)\s*$", prefix_text, re.IGNORECASE):
                return label
            if ((not prefix_text or prefix_text.endswith(('.', '!', '?', ':', '-')))
                    and following and not following.startswith(('.', '!', '?', '\n'))):
                return f"Theo {label}" if following.startswith(",") else f"Theo {label},"
            # Adding a citation may change punctuation, never the asserted remedy.
            return f"({label})"

        # Grouped lists such as "(căn cứ E1, E3, E5)" or "[E1, E2]".
        group_pat = re.compile(
            r"[\(\[]\s*(?:(?:căn cứ|theo|xem)\s*:?\s*)?(E\d+(?:\s*(?:,|;|và|&)\s*E\d+)+)\s*[\)\]]",
            re.IGNORECASE,
        )

        def _group_repl(m: re.Match) -> str:
            nums = re.findall(r"E(\d+)", m.group(1), re.IGNORECASE)
            labels = [lbl for lbl in dict.fromkeys(_label_for(n) for n in nums) if lbl]
            return f"(căn cứ: {'; '.join(labels)})" if labels else ""

        res = group_pat.sub(_group_repl, text)

        # Match [E1], [E2], (E1), (E2)
        pattern = re.compile(r"\[\s*E(\d+)\s*\]|\(\s*E(\d+)\s*\)", re.IGNORECASE)
        res = pattern.sub(_repl, res)

        # Bare tokens such as "theo E2" or "(căn cứ E3)" must not leak either.
        bare_pat = re.compile(r"(?<![\w/#-])E(\d+)(?![\w/-])")
        res = bare_pat.sub(lambda m: _label_for(m.group(1)) or (m.group(0) if allowed_chunk_ids is None else ""), res)

        # Deduplicate repeated statutory phrases caused by model already writing the provision before [En]
        res = re.sub(
            r"((?:Điểm\s+[a-zđA-ZĐ]\d*\s*,?\s*)?(?:Khoản\s+\d+[a-zđA-ZĐ]?\s*,?\s*)?(?:Điều\s+\d+[a-zđA-ZĐ]?))\s+\1\b",
            r"\1",
            res,
            flags=re.IGNORECASE,
        )
        return res


@dataclass
class PhantomCitation:
    raw_reference: str
    article_number: str
    document_hint: Optional[str] = None
    action_taken: str = "STRIPPED"  # "STRIPPED" | "REPLACED"


class CitationSanitizer:
    """Enforces Backend-Owned Citations and eliminates phantom statutory references."""

    _DOC_SUFFIX = (
        r"(?:\s+của\s+(?:Bộ luật|Luật|Nghị định|Thông tư|Nghị quyết)\s+này"
        r"|\s+(?:của\s+)?(?:Bộ luật Lao động(?:\s+\d{4})?|Luật Bảo hiểm xã hội(?:\s+\d{4})?"
        r"|Luật BHXH(?:\s+\d{4})?|Luật An toàn,\s*vệ sinh lao động(?:\s+\d{4})?"
        r"|Luật ATVSLĐ(?:\s+\d{4})?|Luật Việc làm(?:\s+\d{4})?|Luật Dân số(?:\s+\d{4})?|Luật Công đoàn(?:\s+\d{4})?"
        r"|Luật Người lao động Việt Nam đi làm việc ở nước ngoài theo hợp đồng(?:\s+\d{4})?"
        r"|Nghị định(?:\s+số)?\s+\d+/\d+/[A-ZĐ-]+|Thông tư(?:\s+số)?\s+\d+/\d+/[A-ZĐ-]+"
        r"|Nghị quyết(?:\s+số)?\s+[\d.]+/\d+/[A-ZĐ-]+|Văn bản hợp nhất(?:\s+số)?\s+\d+/[A-ZĐ-]+|BLLĐ(?:\s+\d{4})?))"
    )

    # Multi-article list expressions such as "các Điều 42, 43, 44" or "Điều 135, 136 và 137 Bộ luật Lao động"
    LIST_STATUTORY_PATTERN = re.compile(
        r"(?:(các)\s+)?Điều\s+(\d+[a-zđ]?(?:\s*(?:,|;|và|hoặc)\s*(?:Điều\s+)?\d+[a-zđ]?)+)"
        + f"({_DOC_SUFFIX})?",
        re.IGNORECASE,
    )

    STATUTORY_PATTERN = re.compile(
        r"(?:(?:Điểm\s+[a-zđ]\d*\s*,?\s*)?(?:Khoản\s+\d+[a-zđ]?\s*,?\s*)?Điều\s+(\d+[a-zđ]?))"
        + f"({_DOC_SUFFIX})?",
        re.IGNORECASE,
    )

    @classmethod
    def sanitize(
        cls,
        text: str,
        allowed_article_numbers: Set[str],
        evidence_mapper: Optional[EvidenceMapper] = None,
        allowed_doc_articles: Optional[Set[Tuple[str, str]]] = None,
    ) -> Tuple[str, List[PhantomCitation]]:
        """Scans text for raw statutory citations. Any Article not in allowed_article_numbers
        (or cross-referenced inside active evidence blocks) is flagged as a phantom citation
        and sanitized cleanly without mangling list references.
        """
        phantoms: List[PhantomCitation] = []
        if not text:
            return text, phantoms

        allowed_norm: Set[str] = {
            str(a).strip().lower() for a in allowed_article_numbers if a is not None and str(a).strip()
        }
        doc_art_norm: Set[Tuple[str, str]] = set()
        if allowed_doc_articles:
            for doc_hint, art_val in allowed_doc_articles:
                fam = canonical_doc_family(doc_hint) or str(doc_hint).strip().upper()
                if fam and art_val is not None and str(art_val).strip():
                    doc_art_norm.add((fam, str(art_val).strip().lower()))

        if evidence_mapper is not None:
            blocks = list(evidence_mapper._registry.values())
            allowed_norm |= extract_cross_referenced_articles(blocks)
            if allowed_doc_articles is not None:
                doc_art_norm |= extract_cross_referenced_doc_articles(blocks)

        def _is_art_allowed(art_num: str, doc_suffix: Optional[str]) -> Tuple[bool, Optional[str]]:
            norm_art = art_num.strip().lower()
            doc_fam = canonical_doc_family(doc_suffix)
            if norm_art not in allowed_norm:
                return False, doc_fam
            if doc_art_norm and doc_fam is not None:
                if (doc_fam, norm_art) not in doc_art_norm:
                    return False, doc_fam
            return True, doc_fam

        def _repl_list(match: re.Match) -> str:
            full_ref = match.group(0)
            has_cac = bool(match.group(1))
            nums_blob = match.group(2) or ""
            doc_suffix = match.group(3) or ""
            raw_nums = [m.group(1) for m in re.finditer(r"\b(\d+[a-zđ]?)\b", nums_blob, re.IGNORECASE)]
            kept: List[str] = []
            disallowed: List[Tuple[str, Optional[str]]] = []
            for num in raw_nums:
                ok, doc_fam = _is_art_allowed(num, doc_suffix)
                if ok:
                    kept.append(num)
                else:
                    disallowed.append((num, doc_fam))
            if not disallowed:
                return full_ref
            for num, doc_fam in disallowed:
                phantoms.append(
                    PhantomCitation(
                        raw_reference=full_ref,
                        article_number=num,
                        document_hint=doc_fam,
                        action_taken="STRIPPED",
                    )
                )
            if kept:
                if len(kept) == 1:
                    return f"Điều {kept[0]}{doc_suffix}"
                prefix = "các Điều " if has_cac else "Điều "
                return f"{prefix}{', '.join(kept)}{doc_suffix}"
            return "các quy định pháp luật liên quan" if (has_cac or len(raw_nums) > 1) else "quy định pháp luật"

        # 1. Sanitize multi-article list citations as whole grammatical units first
        working = cls.LIST_STATUTORY_PATTERN.sub(_repl_list, text)

        # 2. Sanitize remaining single-article citations
        def _repl_single(match: re.Match) -> str:
            full_ref = match.group(0)
            art_num = match.group(1)
            doc_suffix = match.group(2)
            ok, doc_fam = _is_art_allowed(art_num, doc_suffix)
            if not ok:
                phantoms.append(
                    PhantomCitation(
                        raw_reference=full_ref,
                        article_number=art_num,
                        document_hint=doc_fam,
                        action_taken="STRIPPED",
                    )
                )
                return "quy định pháp luật"
            return full_ref

        sanitized_text = cls.STATUTORY_PATTERN.sub(_repl_single, working)
        sanitized_text = re.sub(
            r"\bcác\s+các\s+quy định pháp luật\b",
            "các quy định pháp luật",
            sanitized_text,
            flags=re.IGNORECASE,
        )
        sanitized_text = re.sub(
            r"\bquy định tại\s+quy định pháp luật\b",
            "quy định pháp luật",
            sanitized_text,
            flags=re.IGNORECASE,
        )
        return sanitized_text, phantoms
