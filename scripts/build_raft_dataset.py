# -*- coding: utf-8 -*-
"""Deterministic RAFT (Retrieval-Augmented Fine-Tuning) dataset builder for VietLabor AI.

Eliminates the SFT-to-RAG distribution clash by converting verified labor-law Q&A
pairs and targeted reasoning templates into runtime-aligned ChatML examples:
1. System prompt matches ``rag.prompts.SYSTEM_PROMPT``.
2. User turn wraps shuffled ``[E1]..[Ek]`` statutory blocks inside ``[LEGAL_CONTEXT]``
   via ``rag.prompts.build_user_prompt`` (mixing oracle supporting chunks from
   ``data/processed/legal_documents_v3.jsonl`` with hard-negative distractor chunks
   from neighboring articles and related decrees).
3. Assistant turn emits strict JSON conforming to ``LEGAL_ANSWER_JSON_SCHEMA``
   (validated via ``jsonschema``), citing only supporting ``[E#]`` tokens and
   never raw ``Điều X`` numbers or distractor IDs.
4. Synthesizes training coverage for the 3 critical failure modes of 7B models:
   (a) refuting false user premises when ``[E#]`` says the opposite,
   (b) requesting clarification when material calculation inputs are missing,
   (c) refusing out-of-scope non-labor queries.
5. Splits ``train`` / ``val`` strictly by ``(doc_id, article_number)`` group with
   zero article leakage and a hard block against ``scenarios_100*`` evaluation files.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import random
import re
import sys
import unicodedata
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import jsonschema

PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from config.settings import PRODUCTION_CORPUS_PATH, RAG_MAX_CONTEXT_CHARS
from models.local_llm import LEGAL_ANSWER_JSON_SCHEMA
from rag.evidence_mapper import EvidenceBlock
from rag.prompts import SYSTEM_PROMPT, build_user_prompt
from scripts.reviewed_qa_binding import bind_target, validate_binding

DEFAULT_QA_PATH = PROJECT_ROOT / "data" / "evaluation" / "labor_qa_training_inputs_v15.jsonl"
DEFAULT_ANCHORS_PATH = PROJECT_ROOT / "data" / "processed" / "qa_question_anchors.jsonl"
DEFAULT_OUTPUT_DIR = PROJECT_ROOT / "data" / "training"

CONTEXT_PREAMBLE = (
    "DƯỚI ĐÂY LÀ CÁC CĂN CỨ PHÁP LÝ ĐƯỢC CẤP CHO BẠN (ĐƯỢC ĐÁNH MÃ TỪ [E1], [E2], ...):\n"
    "BẠN BẮT BUỘC CHỈ SỬ DỤNG MÃ BẰNG CHỨNG (VÍ DỤ: E1, E2) TRONG CÂU TRẢ LỜI. "
    "TUYỆT ĐỐI KHÔNG TỰ VIẾT LẠI MÃ CHUNK HAY TỰ CHẾ MÃ KHÁC.\n\n"
)
CONTEXT_SEPARATOR = "\n----------------------------------------\n"
EMPTY_CONTEXT_PLACEHOLDER = "[KHÔNG CÓ DỮ LIỆU PHÁP LUẬT NÀO ĐƯỢC TRUY XUẤT]"

STRICT_LEGAL_ANSWER_JSON_SCHEMA: dict[str, Any] = copy.deepcopy(LEGAL_ANSWER_JSON_SCHEMA)
STRICT_LEGAL_ANSWER_JSON_SCHEMA["additionalProperties"] = False
STRICT_LEGAL_ANSWER_JSON_SCHEMA["required"] = [
    "answer",
    "findings",
    "needs_clarification",
    "clarification_question",
    "out_of_scope",
]
STRICT_LEGAL_ANSWER_JSON_SCHEMA["properties"]["findings"]["items"]["additionalProperties"] = False

FORBIDDEN_BENCHMARK_SUBSTRINGS: tuple[str, ...] = (
    "scenarios_100",
    "cantho_legal_situations",
)

# Canonical document aliases used in Vietnamese statutory source lines.
_DOC_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    (re.compile(r"66\.18/2026/NQ-CP", re.IGNORECASE), "NQ_66_18_2026"),
    (re.compile(r"18/VBHN-VPQH|45/2019/QH14|Bộ luật Lao động|\bBLLĐ\b", re.IGNORECASE), "VBHN_18_2026"),
    (re.compile(r"19/VBHN-VPQH|41/2024/QH15|Luật Bảo hiểm xã hội", re.IGNORECASE), "VBHN_58_2025"),
    (re.compile(r"90/VBHN-VPQH|50/2024/QH15|Luật Công đoàn", re.IGNORECASE), "VBHN_90_2025"),
    (re.compile(r"99/VBHN-VPQH|92/2015/QH13|Bộ luật Tố tụng dân sự", re.IGNORECASE), "VBHN_99_2025"),
    (re.compile(r"74/2025/QH15|Luật Việc làm", re.IGNORECASE), "LVL_74_2025"),
    (re.compile(r"84/2015/QH13|Luật An toàn,\s*vệ sinh lao động|\bATVSLĐ\b", re.IGNORECASE), "L_84_2015"),
    (re.compile(r"69/2020/QH14|đi làm việc ở nước ngoài", re.IGNORECASE), "LUAT_69_2020"),
    (re.compile(r"113/2025/QH15|Luật Dân số", re.IGNORECASE), "LUAT_113_2025"),
    (re.compile(r"04/VBHN-BNV", re.IGNORECASE), "VBHN_04_BNV_2026"),
    (re.compile(r"05/VBHN-BNV", re.IGNORECASE), "VBHN_05_BNV_2026"),
    (re.compile(r"06/VBHN-BNV", re.IGNORECASE), "VBHN_06_BNV_2026"),
)

_RAW_CITATION_SPAN = re.compile(
    r"(?:(?:các\s+)?điểm\s+[a-zđ]\d*(?:\s*(?:,|và|hoặc|–|-)\s*(?:điểm\s+)?[a-zđ]\d*)*\s+)?"
    r"(?:(?:các\s+)?khoản\s+\d+[a-z]?(?:\s*(?:–|-|,|và|hoặc)\s*(?:khoản\s+)?\d+[a-z]?)*\s+)?"
    r"(?:các\s+)?Điều\s+(?P<articles>\d+[a-z]?(?:\s*(?:–|-|,|và|hoặc)\s*(?:Điều\s+)?\d+[a-z]?)*)"
    r"(?:\s+của)?"
    r"(?:\s+(?:"
    r"Bộ luật Lao động(?:\s+(?:năm\s+)?2019|\s+số\s+45/2019/QH14)?"
    r"|Bộ luật Tố tụng dân sự(?:\s+(?:năm\s+)?2015|\s+số\s+92/2015/QH13)?"
    r"|Luật Bảo hiểm xã hội(?:\s+(?:năm\s+)?2024|\s+số\s+41/2024/QH15)?"
    r"|Luật An toàn,\s*vệ sinh lao động(?:\s+(?:năm\s+)?2015|\s+số\s+84/2015/QH13)?"
    r"|Luật Việc làm(?:\s+(?:năm\s+)?2025|\s+số\s+74/2025/QH15)?"
    r"|Luật Công đoàn(?:\s+(?:năm\s+)?2024|\s+số\s+50/2024/QH15)?"
    r"|Luật Dân số(?:\s+(?:năm\s+)?2025|\s+số\s+113/2025/QH15)?"
    r"|Luật\s+số\s+\d+/\d+/QH\d+"
    r"|BLLĐ(?:\s+2019)?"
    r"|Nghị định(?:\s+số)?\s+\d+/\d+/NĐ-CP"
    r"|Thông tư(?:\s+số)?\s+\d+/\d+/TT-[A-ZĐ-]+"
    r"|Nghị quyết(?:\s+số)?\s+[\d.]+/\d+/NQ-CP"
    r"|Văn bản hợp nhất(?:\s+số)?\s+\d+/VBHN-[A-ZĐ-]+"
    r"))?",
    re.IGNORECASE,
)


class RAFTSourceError(ValueError):
    """A target cannot be built without dropping or inventing supporting evidence."""

def _guard_path_not_benchmark(path: Path) -> None:
    """Hard guardrail: never read or write evaluation benchmark files."""
    lowered = str(path).lower().replace("\\", "/")
    for forbidden in FORBIDDEN_BENCHMARK_SUBSTRINGS:
        if forbidden in lowered:
            raise ValueError(
                f"Benchmark contamination guard triggered: refusing to touch forbidden path '{path}'."
            )


def _normalize_text(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text or "").lower()).strip()


def _tokenize(text: str) -> set[str]:
    return {tok for tok in re.findall(r"\w+", _normalize_text(text)) if len(tok) > 1}


def sanitize_json_string_quotes(text: str) -> str:
    """Replaces straight double quotes inside prose with Vietnamese curly quotes per SYSTEM_PROMPT."""
    if not text or '"' not in text:
        return text or ""
    out: list[str] = []
    open_quote = True
    for ch in text:
        if ch == '"':
            out.append("“" if open_quote else "”")
            open_quote = not open_quote
        else:
            out.append(ch)
    return "".join(out)


def _clean_prose_forbidden_terms(text: str) -> str:
    """Ensures assistant prose obeys SYSTEM_PROMPT lexical restrictions."""
    cleaned = sanitize_json_string_quotes(text)
    cleaned = re.sub(r"https?://\S+", "", cleaned)
    # Only remove a heading marker, never the legal prose that follows it.
    # The old unanchored .* rule deleted inline conditions and the whole tail.
    cleaned = re.sub(
        r"(?im)^[ \t]*(?:#{1,6}[ \t]+)?(?:\*\*)?căn cứ pháp lý(?:\*\*)?"
        r"[ \t]*(?::[ \t]*(?:\*\*)?[ \t]*|(?=$))",
        "",
        cleaned,
    )
    cleaned = re.sub(r"(?i)\bLEGAL_CONTEXT\b", "cơ sở dữ liệu pháp luật hiện hành", cleaned)
    cleaned = re.sub(r"(?i)\bprompt\b", "yêu cầu", cleaned)
    cleaned = re.sub(r"(?i)\bcontext\b", "dữ liệu căn cứ", cleaned)
    cleaned = re.sub(r"(?i)\bissue_\d+\b", "", cleaned)
    cleaned = re.sub(r"(?i)\bFinding\s*:", "", cleaned)
    cleaned = re.sub(r"[ \t]{2,}", " ", cleaned)
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


@dataclass(frozen=True)
class StatutoryRef:
    """Parsed reference to a statutory article (and optional clauses/points)."""

    doc_id: str
    article_number: str
    clauses: tuple[str, ...] = ()
    points: tuple[str, ...] = ()


@dataclass
class RawRAFTItem:
    """Intermediate training specification prior to split-isolated distractor sampling."""

    record_id: str
    category: str  # qa_grounded | false_premise_refutation | missing_input_clarification | out_of_scope_refusal
    question: str
    primary_doc_id: str
    primary_article_number: str
    oracle_chunks: list[dict[str, Any]]
    oracle_articles: list[tuple[str, str]]
    raw_answer: str
    issue_title: str
    raw_conclusion: str
    needs_clarification: bool = False
    clarification_question: str | None = None
    clarification_hint: str = ""
    out_of_scope: bool = False
    include_distractors_when_oos: bool = True
    source_metadata: dict[str, Any] = field(default_factory=dict)
    reviewed_target: dict[str, Any] | None = None

    @property
    def primary_group(self) -> tuple[str, str]:
        return (self.primary_doc_id, self.primary_article_number)

    @property
    def primary_group_key(self) -> str:
        return f"{self.primary_doc_id}#{self.primary_article_number}"


@dataclass
class AssembledRAFTContext:
    """Result of shuffling oracle + hard-negative chunks into [E1]..[Ek] context."""

    context_str: str
    evidence_blocks: list[EvidenceBlock]
    oracle_eids: list[str]
    distractor_eids: list[str]
    oracle_chunk_ids: list[str]
    distractor_chunk_ids: list[str]
    chunk_to_eid: dict[str, str]
    article_to_eids: dict[str, list[str]]
    reference_to_eids: dict[str, list[str]] = field(default_factory=dict)


@dataclass
class RAFTDatasetBuildResult:
    """Container returned by ``build_raft_dataset``."""

    train_records: list[dict[str, Any]]
    val_records: list[dict[str, Any]]
    manifest: dict[str, Any]
    quarantine_records: list[dict[str, Any]] = field(default_factory=list)


class CorpusIndex:
    """In-memory index over ``legal_documents_v3.jsonl`` for deterministic RAFT assembly."""

    def __init__(self, chunks: Iterable[dict[str, Any]]) -> None:
        self.by_id: dict[str, dict[str, Any]] = {}
        self.by_article: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
        self.by_doc_int_article: dict[tuple[str, int], list[dict[str, Any]]] = defaultdict(list)
        self.by_clause: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
        self.clause_parent: dict[tuple[str, str, str], dict[str, Any]] = {}
        self.by_doc: dict[str, list[dict[str, Any]]] = defaultdict(list)
        self.doc_no_to_doc_id: dict[str, str] = {}
        self.active_chunks: list[dict[str, Any]] = []
        self.token_postings: dict[str, list[int]] = defaultdict(list)

        raw_postings: dict[str, list[int]] = defaultdict(list)

        for raw in chunks:
            cid = str(raw.get("chunk_id") or "").strip()
            if not cid:
                continue
            doc_id = str(raw.get("doc_id") or "").strip()
            doc_no = str(raw.get("document_no") or "").strip()
            art_num = str(raw.get("article_number") or "").strip()
            cl_num = str(raw.get("clause_number") or "").strip()
            pt = str(raw.get("point") or "").strip()
            status = str(raw.get("status") or raw.get("legal_status") or "CURRENT").upper()

            self.by_id[cid] = raw
            if doc_no and doc_id:
                self.doc_no_to_doc_id[doc_no.lower()] = doc_id

            is_repealed = status in {"REPEALED", "HẾT HIỆU LỰC"} or doc_id == "ND_12_2022"
            if is_repealed:
                continue

            if doc_id and art_num:
                self.by_article[(doc_id, art_num)].append(raw)
                if art_num.isdigit():
                    self.by_doc_int_article[(doc_id, int(art_num))].append(raw)
                self.by_doc[doc_id].append(raw)
                if cl_num:
                    self.by_clause[(doc_id, art_num, cl_num)].append(raw)
                    if not pt:
                        self.clause_parent[(doc_id, art_num, cl_num)] = raw
                content_str = str(raw.get("content") or "").strip()
                if len(content_str) >= 20:
                    active_idx = len(self.active_chunks)
                    self.active_chunks.append(raw)
                    header_and_head = f"{raw.get('article_title', '')} {content_str[:320]}"
                    for tok in _tokenize(header_and_head):
                        raw_postings[tok].append(active_idx)

        max_df = max(40, len(self.active_chunks) // 8)
        self.token_postings = {
            tok: idxs for tok, idxs in raw_postings.items() if len(idxs) <= max_df
        }

    @classmethod
    def from_jsonl(cls, corpus_path: Path = PRODUCTION_CORPUS_PATH) -> CorpusIndex:
        _guard_path_not_benchmark(corpus_path)
        rows: list[dict[str, Any]] = []
        with Path(corpus_path).open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    rows.append(json.loads(line))
        return cls(rows)

    def resolve_doc_id(self, text: str) -> str | None:
        """Deterministically maps a Vietnamese document citation fragment to canonical ``doc_id``."""
        if not text:
            return None
        clean = unicodedata.normalize("NFKC", text).strip()
        for doc_id in self.by_doc:
            if doc_id.lower() in clean.lower():
                return doc_id
        for doc_no_lc, doc_id in self.doc_no_to_doc_id.items():
            if doc_no_lc and doc_no_lc in clean.lower():
                return doc_id
        for pattern, mapped_doc_id in _DOC_PATTERNS:
            if pattern.search(clean) and (mapped_doc_id in self.by_doc or not self.by_doc):
                return mapped_doc_id

        nd_match = re.search(r"Nghị định(?:\s+số)?\s+(\d+)/(\d{4})/NĐ-CP", clean, re.IGNORECASE)
        if nd_match:
            candidate = f"ND_{int(nd_match.group(1))}_{nd_match.group(2)}"
            if candidate in self.by_doc:
                return candidate

        tt_match = re.search(r"Thông tư(?:\s+số)?\s+(\d+)/(\d{4})/TT-[A-ZĐ-]+", clean, re.IGNORECASE)
        if tt_match:
            num, year = int(tt_match.group(1)), tt_match.group(2)
            for candidate in (f"TT_{num:02d}_{year}", f"TT_{num}_{year}"):
                if candidate in self.by_doc:
                    return candidate
        return None

    def format_evidence_block(self, chunk: dict[str, Any], evidence_idx: int, issue_id: str | None = None) -> EvidenceBlock:
        """Builds an ``EvidenceBlock`` matching ``ContextBuilder._create_compact_evidence_block``."""
        cid = str(chunk.get("chunk_id") or "")
        doc_id = str(chunk.get("doc_id") or "")
        doc_no = str(chunk.get("document_no") or doc_id)
        doc_title = str(chunk.get("doc_title") or chunk.get("document_title") or doc_no)
        art_raw = str(chunk.get("article_number") or "").strip()
        art_title = str(chunk.get("article_title") or "").strip() or None
        cl_raw = str(chunk.get("clause_number") or "").strip()
        pt = str(chunk.get("point") or "").strip() or None
        official_src = chunk.get("official_source") or chunk.get("source_url")
        p_start = chunk.get("source_page_start")

        raw_content = str(chunk.get("content") or "").strip()
        unified_content = raw_content

        if not cl_raw and art_raw and doc_id and raw_content.endswith(":"):
            siblings = [
                row
                for row in self.by_article.get((doc_id, art_raw), [])
                if str(row.get("clause_number") or "").strip() and not str(row.get("point") or "").strip()
            ]
            siblings.sort(key=lambda r: _clause_sort_key(str(r.get("clause_number") or "")))
            child_texts = [str(r.get("content") or "").strip() for r in siblings if str(r.get("content") or "").strip()]
            if child_texts:
                unified_content = "\n".join([raw_content, *child_texts])
        elif pt and cl_raw and art_raw and doc_id:
            parent = self.clause_parent.get((doc_id, art_raw, cl_raw))
            if parent:
                parent_text = str(parent.get("content") or "").strip()
                if parent_text and not raw_content.startswith(parent_text[:30]):
                    unified_content = f"{parent_text}\n{raw_content}"
        elif cl_raw and art_raw and doc_id and raw_content.endswith(":"):
            points = [
                child
                for child in self.by_clause.get((doc_id, art_raw, cl_raw), [])
                if str(child.get("point") or "").strip()
            ]
            points.sort(key=lambda r: str(r.get("point") or "").replace("đ", "d~"))
            pt_texts = [str(r.get("content") or "").strip() for r in points if str(r.get("content") or "").strip()]
            if pt_texts:
                unified_content = "\n".join(dict.fromkeys([raw_content, *pt_texts]))

        art_int = int(art_raw) if art_raw.isdigit() else None
        if art_int is None and art_raw:
            # Preserve non-integer article labels like "Phụ lục I.4" or "21a" in title when needed
            art_title = f"{art_raw} - {art_title}" if art_title else art_raw

        return EvidenceBlock(
            evidence_id=f"E{evidence_idx}",
            chunk_id=cid,
            document_no=doc_no,
            document_title=doc_title,
            article_number=art_int,
            article_title=art_title,
            clause_number=int(cl_raw) if cl_raw.isdigit() else None,
            point=pt,
            content=unified_content,
            source_url=str(official_src) if official_src else None,
            page_number=int(p_start) if p_start is not None and str(p_start).isdigit() else None,
            issue_id=issue_id,
        )


def _clause_sort_key(raw_clause: str) -> tuple[int, str]:
    m = re.match(r"(\d+)([a-z]*)", raw_clause.strip(), re.IGNORECASE)
    if not m:
        return (9999, raw_clause)
    return (int(m.group(1)), m.group(2).lower())


def _expand_clause_numbers(segment: str) -> tuple[str, ...]:
    """Extracts clause numbers (including ranges like ``Khoản 1–4`` or ``khoản 1, khoản 2``)."""
    clauses: list[str] = []
    for m in re.finditer(r"khoản\s+(\d+[a-z]?)(?:\s*[–-]\s*(\d+))?", segment, re.IGNORECASE):
        first = m.group(1)
        second = m.group(2)
        if second and first.isdigit() and second.isdigit():
            start_i, end_i = int(first), int(second)
            if start_i <= end_i and (end_i - start_i) <= 12:
                clauses.extend(str(k) for k in range(start_i, end_i + 1))
                continue
        clauses.append(first.lower())
    for m_list in re.finditer(r"khoản\s+\d+[a-z]?((?:\s*(?:,|và|hoặc)\s*\d+[a-z]?)+)", segment, re.IGNORECASE):
        for extra in re.findall(r"\d+[a-z]?", m_list.group(1)):
            if extra.lower() not in clauses:
                clauses.append(extra.lower())
    return tuple(dict.fromkeys(clauses))


def _extract_points(segment: str) -> tuple[str, ...]:
    points: list[str] = []
    for m in re.finditer(r"điểm\s+([a-zđ]\d*(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ]\d*)*)", segment, re.IGNORECASE):
        for pt in re.split(r"\s*(?:,|và|hoặc)\s*(?:điểm\s+)?", m.group(1), flags=re.IGNORECASE):
            low = pt.lower()
            if low not in points:
                points.append(low)
    return tuple(points)


def parse_statutory_references(
    source_text: str,
    corpus_index: CorpusIndex,
    fallback_anchors: Sequence[dict[str, Any]] | None = None,
) -> list[StatutoryRef]:
    """Parses Vietnamese statutory citation strings into ``StatutoryRef`` items."""
    first_line = ""
    for line in (source_text or "").splitlines():
        stripped = line.strip()
        if stripped and not stripped.lower().startswith("http"):
            first_line = stripped
            break

    raw_segments = [seg.strip() for seg in first_line.split(";") if seg.strip()] if first_line else []
    seg_docs: list[str | None] = [corpus_index.resolve_doc_id(seg) for seg in raw_segments]

    # Backward propagation: "Khoản 1 Điều 177; khoản 7 Điều 178 — Bộ luật Lao động"
    trailing_doc: str | None = None
    for idx in range(len(seg_docs) - 1, -1, -1):
        if seg_docs[idx] is not None:
            trailing_doc = seg_docs[idx]
        elif trailing_doc is not None:
            seg_docs[idx] = trailing_doc

    # Forward propagation fallback
    leading_doc: str | None = None
    for idx in range(len(seg_docs)):
        if seg_docs[idx] is not None:
            leading_doc = seg_docs[idx]
        elif leading_doc is not None:
            seg_docs[idx] = leading_doc

    refs: list[StatutoryRef] = []
    seen_pairs: set[tuple[str, str]] = set()

    for seg, doc_id in zip(raw_segments, seg_docs, strict=True):
        resolved_doc = doc_id or ("VBHN_18_2026" if "VBHN_18_2026" in corpus_index.by_doc else None)
        if resolved_doc is None:
            continue

        # Handle Appendix-only citations such as "Phụ lục I.4 — Nghị quyết 66.18/2026/NQ-CP"
        if "điều" not in seg.lower() and "phụ lục" in seg.lower():
            pl_match = re.search(r"(Phụ lục\s+[IVX\d.]+)", seg, re.IGNORECASE)
            if pl_match:
                pl_label = re.sub(r"\s+", " ", pl_match.group(1)).strip()
                for cand_doc, cand_art in corpus_index.by_article:
                    if cand_doc == resolved_doc and cand_art.lower() == pl_label.lower():
                        if (cand_doc, cand_art) not in seen_pairs:
                            seen_pairs.add((cand_doc, cand_art))
                            refs.append(StatutoryRef(doc_id=cand_doc, article_number=cand_art))

        clauses = _expand_clause_numbers(seg)
        points = _extract_points(seg)

        for art_match in re.finditer(r"Điều\s+(\d+[a-z]?)(?:\s*[–-]\s*(\d+))?", seg, re.IGNORECASE):
            first_art = art_match.group(1)
            second_art = art_match.group(2)
            art_list: list[str] = []
            if second_art and first_art.isdigit() and second_art.isdigit():
                s_i, e_i = int(first_art), int(second_art)
                if s_i <= e_i and (e_i - s_i) <= 8:
                    art_list.extend(str(a) for a in range(s_i, e_i + 1))
                else:
                    art_list.append(first_art)
            else:
                art_list.append(first_art)

            for art_num in art_list:
                key = (resolved_doc, art_num)
                if key in corpus_index.by_article and key not in seen_pairs:
                    seen_pairs.add(key)
                    refs.append(
                        StatutoryRef(
                            doc_id=resolved_doc,
                            article_number=art_num,
                            clauses=clauses if len(art_list) == 1 else (),
                            points=points if len(art_list) == 1 else (),
                        )
                    )

    if fallback_anchors:
        for anc in fallback_anchors:
            doc_id = str(anc.get("doc_id") or "").strip()
            art_num = str(anc.get("article_number") or "").strip()
            key = (doc_id, art_num)
            if doc_id and art_num and key in corpus_index.by_article and key not in seen_pairs:
                seen_pairs.add(key)
                refs.append(StatutoryRef(doc_id=doc_id, article_number=art_num))

    return refs


def select_oracle_chunks(
    refs: Sequence[StatutoryRef],
    corpus_index: CorpusIndex,
    query_and_answer_text: str,
    reviewed_chunk_ids: Sequence[str] | None = None,
    max_oracle_chunks: int = 3,
) -> list[dict[str, Any]]:
    """Selects exact clause/point oracle chunks from ``corpus_index`` for a Q&A item."""
    q_tokens = _tokenize(query_and_answer_text)
    selected: list[dict[str, Any]] = []
    seen_cids: set[str] = set()

    for cid in reviewed_chunk_ids or ():
        chunk = corpus_index.by_id.get(cid)
        if chunk is None:
            raise RAFTSourceError(f"missing_reviewed_source: {cid}")
        if cid not in seen_cids:
            seen_cids.add(cid)
            selected.append(chunk)

    # Explicit source clauses/points are mandatory too. Collect them all before
    # applying any cap to article-only heuristic retrieval.
    heuristic_refs: list[StatutoryRef] = []
    for ref in refs:
        candidates = list(corpus_index.by_article.get((ref.doc_id, ref.article_number), []))
        if not ref.clauses:
            heuristic_refs.append(ref)
            continue
        matched_specific: list[dict[str, Any]] = []
        for clause in ref.clauses:
            clause_rows = [ch for ch in candidates
                           if str(ch.get("clause_number") or "").strip().lower() == clause.lower()]
            if ref.points:
                point_set = {p.lower() for p in ref.points}
                matched_specific.extend(ch for ch in clause_rows
                                        if str(ch.get("point") or "").strip().lower() in point_set)
            else:
                parents = [ch for ch in clause_rows if not str(ch.get("point") or "").strip()]
                matched_specific.extend(parents or clause_rows)
        for ch in matched_specific:
            cid = str(ch.get("chunk_id") or "")
            if cid and cid not in seen_cids:
                seen_cids.add(cid)
                selected.append(ch)

    if len(selected) >= max_oracle_chunks:
        return selected

    for ref in heuristic_refs:
        pool = list(corpus_index.by_article.get((ref.doc_id, ref.article_number), []))

        def _score_chunk(ch: dict[str, Any]) -> tuple[int, int, int]:
            content = str(ch.get("content") or "")
            title = str(ch.get("article_title") or "")
            overlap = len(q_tokens & _tokenize(f"{title} {content}"))
            has_clause = 1 if str(ch.get("clause_number") or "").strip() else 0
            non_trivial = 1 if len(content.strip()) >= 35 else 0
            return (non_trivial, overlap, has_clause)

        ranked = sorted(pool, key=_score_chunk, reverse=True)
        per_ref_limit = 2 if len(refs) == 1 else 1
        for ch in ranked[:per_ref_limit]:
            cid = str(ch.get("chunk_id") or "")
            if cid and cid not in seen_cids:
                seen_cids.add(cid)
                selected.append(ch)
                if len(selected) >= max_oracle_chunks:
                    return selected

    return selected


def select_hard_negative_distractors(
    corpus_index: CorpusIndex,
    oracle_articles: Sequence[tuple[str, str]],
    query_text: str,
    rng: random.Random,
    num_distractors: int = 4,
    forbidden_articles: set[tuple[str, str]] | None = None,
) -> list[dict[str, Any]]:
    """Selects neighboring-article and cross-decree hard-negative distractor chunks.

    Guarantees:
    - Never selects any chunk belonging to ``oracle_articles`` (zero false-negative noise).
    - Prefers chunks outside ``forbidden_articles`` (e.g., opposite split's oracle articles),
      falling back only on tiny synthetic unit-test corpora when needed.
    """
    if num_distractors <= 0 or not corpus_index.active_chunks:
        return []

    oracle_art_set = {(d, str(a)) for d, a in oracle_articles}
    strict_excluded = oracle_art_set | (forbidden_articles or set())
    q_tokens = _tokenize(query_text)

    def _collect_candidates(excluded: set[tuple[str, str]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[dict[str, Any]]]:
        neighbors: list[dict[str, Any]] = []
        seen_neighbor_cids: set[str] = set()
        oracle_docs = {d for d, _ in oracle_art_set}

        for d, a in sorted(oracle_art_set):
            if a.isdigit():
                onum = int(a)
                for delta in (-5, -4, -3, -2, -1, 1, 2, 3, 4, 5, -7, -6, 6, 7, -8, 8):
                    cand_num = onum + delta
                    if cand_num <= 0 or (d, str(cand_num)) in excluded:
                        continue
                    for ch in corpus_index.by_doc_int_article.get((d, cand_num), ()):
                        cid = str(ch.get("chunk_id") or "")
                        if cid and cid not in seen_neighbor_cids and len(str(ch.get("content") or "").strip()) >= 20:
                            seen_neighbor_cids.add(cid)
                            neighbors.append(ch)

        overlap_counts: dict[int, int] = defaultdict(int)
        for tok in q_tokens:
            for active_idx in corpus_index.token_postings.get(tok, ()):
                overlap_counts[active_idx] += 1

        cross_doc_scored: list[tuple[int, str, dict[str, Any]]] = []
        for active_idx, overlap in overlap_counts.items():
            ch = corpus_index.active_chunks[active_idx]
            d_id = str(ch.get("doc_id") or "")
            a_num = str(ch.get("article_number") or "").strip()
            if not d_id or not a_num or d_id in oracle_docs or (d_id, a_num) in excluded:
                continue
            cross_doc_scored.append((overlap, str(ch.get("chunk_id") or ""), ch))

        cross_doc_scored.sort(key=lambda item: (item[0], item[1]), reverse=True)
        cross_doc = [item[2] for item in cross_doc_scored[: max(12, num_distractors * 3)]]

        fallback_pool: list[dict[str, Any]] = []
        n_active = len(corpus_index.active_chunks)
        if n_active <= 64:
            for ch in corpus_index.active_chunks:
                d_id = str(ch.get("doc_id") or "")
                a_num = str(ch.get("article_number") or "").strip()
                if d_id and a_num and (d_id, a_num) not in excluded:
                    fallback_pool.append(ch)
        else:
            max_probes = min(n_active, max(40, num_distractors * 10))
            for _ in range(max_probes):
                ch = corpus_index.active_chunks[rng.randrange(n_active)]
                d_id = str(ch.get("doc_id") or "")
                a_num = str(ch.get("article_number") or "").strip()
                if d_id and a_num and (d_id, a_num) not in excluded:
                    fallback_pool.append(ch)
                if len(fallback_pool) >= num_distractors * 3:
                    break

        return neighbors, cross_doc, fallback_pool

    neighbors, cross_doc, fallback_pool = _collect_candidates(strict_excluded)
    if len(neighbors) + len(cross_doc) + len(fallback_pool) < num_distractors and forbidden_articles:
        # Tiny unit-test corpus fallback: still strictly exclude this item's own oracle articles
        neighbors, cross_doc, fallback_pool = _collect_candidates(oracle_art_set)

    rng.shuffle(neighbors)
    rng.shuffle(cross_doc)
    rng.shuffle(fallback_pool)

    chosen: list[dict[str, Any]] = []
    seen_cids: set[str] = set()
    seen_arts: set[tuple[str, str]] = set()

    # Mix neighboring articles (same law) + related implementing decrees (cross-doc)
    n_neighbor_target = (num_distractors + 1) // 2
    ordered_streams = (
        neighbors[:n_neighbor_target]
        + cross_doc[: num_distractors - n_neighbor_target + 2]
        + neighbors[n_neighbor_target:]
        + cross_doc[num_distractors - n_neighbor_target + 2 :]
        + fallback_pool
    )

    for ch in ordered_streams:
        cid = str(ch.get("chunk_id") or "")
        art_key = (str(ch.get("doc_id") or ""), str(ch.get("article_number") or "").strip())
        if not cid or cid in seen_cids or art_key in oracle_art_set:
            continue
        # Prefer distinct articles among distractors first
        if art_key in seen_arts and len(ordered_streams) > num_distractors * 2:
            continue
        seen_cids.add(cid)
        seen_arts.add(art_key)
        chosen.append(ch)
        if len(chosen) >= num_distractors:
            break

    if len(chosen) < num_distractors:
        for ch in ordered_streams:
            cid = str(ch.get("chunk_id") or "")
            art_key = (str(ch.get("doc_id") or ""), str(ch.get("article_number") or "").strip())
            if cid and cid not in seen_cids and art_key not in oracle_art_set:
                seen_cids.add(cid)
                chosen.append(ch)
                if len(chosen) >= num_distractors:
                    break

    return chosen


def assemble_raft_context(
    oracle_chunks: Sequence[dict[str, Any]],
    distractor_chunks: Sequence[dict[str, Any]],
    corpus_index: CorpusIndex,
    rng: random.Random,
    max_context_chars: int = RAG_MAX_CONTEXT_CHARS,
) -> AssembledRAFTContext:
    """Shuffles oracle + distractor chunks and assigns runtime ``[E1]..[Ek]`` IDs."""
    if not oracle_chunks and not distractor_chunks:
        return AssembledRAFTContext(
            context_str=EMPTY_CONTEXT_PLACEHOLDER,
            evidence_blocks=[],
            oracle_eids=[],
            distractor_eids=[],
            oracle_chunk_ids=[],
            distractor_chunk_ids=[],
            chunk_to_eid={},
            article_to_eids={},
        )

    oracle_cids = {str(ch.get("chunk_id") or "") for ch in oracle_chunks}

    # Trim distractors if needed so every oracle chunk always fits within max_context_chars
    kept_distractors = list(distractor_chunks)
    while kept_distractors:
        probe_items = list(oracle_chunks) + kept_distractors
        approx_len = len(CONTEXT_PREAMBLE) + sum(
            len(corpus_index.format_evidence_block(ch, idx + 1).format_for_llm()) + len(CONTEXT_SEPARATOR)
            for idx, ch in enumerate(probe_items)
        )
        if approx_len <= max_context_chars:
            break
        kept_distractors.pop()

    tagged_pool: list[tuple[dict[str, Any], bool]] = [(ch, True) for ch in oracle_chunks] + [
        (ch, False) for ch in kept_distractors if str(ch.get("chunk_id") or "") not in oracle_cids
    ]
    rng.shuffle(tagged_pool)

    blocks: list[EvidenceBlock] = []
    oracle_eids: list[str] = []
    distractor_eids: list[str] = []
    ordered_oracle_cids: list[str] = []
    ordered_distractor_cids: list[str] = []
    chunk_to_eid: dict[str, str] = {}
    article_to_eids: dict[str, list[str]] = defaultdict(list)
    reference_to_eids: dict[str, list[str]] = defaultdict(list)
    article_docs: dict[str, set[str]] = defaultdict(set)

    for idx, (ch, is_oracle) in enumerate(tagged_pool, 1):
        block = corpus_index.format_evidence_block(ch, idx)
        blocks.append(block)
        eid = block.evidence_id
        cid = str(ch.get("chunk_id") or "")
        art_num = str(ch.get("article_number") or "").strip()
        chunk_to_eid[cid] = eid
        if is_oracle:
            oracle_eids.append(eid)
            ordered_oracle_cids.append(cid)
            if art_num and eid not in article_to_eids[art_num]:
                article_to_eids[art_num].append(eid)
            doc = str(ch.get("doc_id") or "")
            clause = str(ch.get("clause_number") or "")
            point = str(ch.get("point") or "")
            article_docs[art_num].add(doc)
            supported_rows = [ch]
            # These are the only descendants actually expanded into this evidence block.
            if not point and str(ch.get("content") or "").strip().endswith(":"):
                if clause:
                    supported_rows += [row for row in corpus_index.by_clause.get((doc, art_num, clause), [])
                                       if row.get("point")]
                else:
                    supported_rows += [row for row in corpus_index.by_article.get((doc, art_num), [])
                                       if row.get("clause_number") and not row.get("point")]
            for supported in supported_rows:
                key = f"{doc}#{art_num}"
                keys = [key]
                if supported.get("clause_number"):
                    key += f"#{supported['clause_number']}"
                    keys.append(key)
                    if supported.get("point"):
                        keys.append(f"{key}#{supported['point']}")
                for ref_key in keys:
                    if eid not in reference_to_eids[ref_key]:
                        reference_to_eids[ref_key].append(eid)
        else:
            distractor_eids.append(eid)
            ordered_distractor_cids.append(cid)

    context_str = CONTEXT_PREAMBLE + CONTEXT_SEPARATOR.join(b.format_for_llm() for b in blocks)
    if len(context_str) > max_context_chars:
        raise RAFTSourceError(
            f"required_context_over_budget: {len(context_str)} > {max_context_chars}"
        )
    for key, eids in list(reference_to_eids.items()):
        _, article, *_ = key.split("#")
        if len(article_docs[article]) == 1:
            reference_to_eids["#" + key.split("#", 1)[1]] = eids
    return AssembledRAFTContext(
        context_str=context_str,
        evidence_blocks=blocks,
        oracle_eids=oracle_eids,
        distractor_eids=distractor_eids,
        oracle_chunk_ids=ordered_oracle_cids,
        distractor_chunk_ids=ordered_distractor_cids,
        chunk_to_eid=chunk_to_eid,
        article_to_eids=dict(article_to_eids),
        reference_to_eids=dict(reference_to_eids),
    )


def convert_prose_to_raft_citations(
    raw_text: str,
    oracle_eids: Sequence[str],
    article_to_eids: dict[str, list[str]],
    reference_to_eids: dict[str, list[str]] | None = None,
) -> str:
    """Rewrites closed-book ``Điều X / Khoản Y`` prose into ``[E#]``-grounded prose."""
    if not raw_text or not raw_text.strip():
        return ""

    if re.search(r"\bĐiều\s+\d+[a-z]?\s*\(\s*\d+[a-z]?\s*\)", raw_text, re.I):
        raise RAFTSourceError("unresolved_postfix_clause: use an explicit reviewed article/clause reference")

    text = _clean_prose_forbidden_terms(raw_text)

    def _replace_raw_citation(match: re.Match[str]) -> str:
        article_span = match.group("articles")
        article_numbers = re.findall(r"\d+[a-z]?", article_span, re.IGNORECASE)
        if re.search(r"[–-]", article_span):
            raise RAFTSourceError(f"unresolved_article_range: {article_span}")
        missing = [number for number in article_numbers if not article_to_eids.get(number)]
        if missing:
            raise RAFTSourceError(f"unmapped_target_article: {', '.join(missing)}")
        if reference_to_eids is not None:
            citation = match.group(0)
            doc = next((doc for pattern, doc in _DOC_PATTERNS if pattern.search(citation)), "")
            decree = re.search(r"Nghị định(?:\s+số)?\s+(\d+)/(\d{4})/NĐ-CP", citation, re.I)
            circular = re.search(r"Thông tư(?:\s+số)?\s+(\d+)/(\d{4})/TT-", citation, re.I)
            if decree:
                doc = f"ND_{int(decree[1])}_{decree[2]}"
            elif circular:
                candidates = [f"TT_{int(circular[1]):02d}_{circular[2]}", f"TT_{int(circular[1])}_{circular[2]}"]
                doc = next((candidate for candidate in candidates if any(
                    key.startswith(candidate + "#") for key in reference_to_eids
                )), candidates[0])
            prefix_ref = re.split(r"\bĐiều\b", citation, maxsplit=1, flags=re.I)[0]
            clauses = _expand_clause_numbers(prefix_ref)
            points = _extract_points(prefix_ref)
            if points and not clauses:
                raise RAFTSourceError(f"point_without_clause: {citation}")
            keys = [f"{doc}#{article}" + (f"#{clause}" if clause else "") + (f"#{point}" if point else "")
                    for article in article_numbers for clause in (clauses or ("",))
                    for point in (points or ("",))]
            if any(key not in reference_to_eids for key in keys):
                raise RAFTSourceError(f"unmapped_target_provision: {citation}")
            mapped_eids = list(dict.fromkeys(eid for key in keys for eid in reference_to_eids[key]))
        else:
            mapped_eids = list(dict.fromkeys(
                eid for number in article_numbers for eid in article_to_eids[number]
            ))
        eid_tag = " ".join(f"[{eid}]" for eid in mapped_eids)
        prefix = match.string[: match.start()].rstrip()
        suffix = match.string[match.end() :].lstrip()

        if re.search(r"(?:tại|theo|căn cứ|chiếu theo|áp dụng|nêu tại|quy định tại)\s*$", prefix, re.IGNORECASE):
            return eid_tag if mapped_eids else "quy định pháp luật hiện hành"
        if re.match(r"^(?:quy định|cho phép|cấm|nghiêm cấm|yêu cầu|buộc|xác định)\b", suffix, re.IGNORECASE):
            return f"Quy định pháp luật hiện hành ({eid_tag})" if eid_tag else "Quy định pháp luật hiện hành"
        return f"quy định pháp luật ({eid_tag})" if eid_tag else "quy định pháp luật hiện hành"

    text = _RAW_CITATION_SPAN.sub(_replace_raw_citation, text)
    # Standalone document names identify the subject of a claim, especially
    # when comparing old/new law. Keep them: replacing both names with the
    # same generic phrase destroys which document is repealed or effective.
    # Provision citations above still resolve to exact evidence IDs.
    # Catch any residual bare "khoản X" or "điểm a" left without "Điều"
    text = re.sub(
        r"\b(?:điểm\s+[a-zđ]\d*\s+)?khoản\s+\d+[a-z]?"
        r"(?:\s*(?:,|và|hoặc|–|-)\s*(?:khoản\s+)?\d+[a-z]?)*\b"
        r"(?![\d.,]|\s*(?:%|phần\s+trăm\b|đồng\b|triệu\b|tỷ\b|nghìn\b|ngàn\b))",
        "quy định nêu trên",
        text,
        flags=re.IGNORECASE,
    )
    text = re.sub(r"\(\s*(\[E\d+\](?:\s*\[E\d+\])*)\s*\)", r"\1", text)
    text = re.sub(r"(\[E\d+\])(?:\s*\1)+", r"\1", text)
    text = re.sub(r"[ \t]{2,}", " ", text).strip()

    # Ensure every oracle [E#] token appears explicitly in the grounded text
    missing_tags = [f"[{eid}]" for eid in oracle_eids if f"[{eid}]" not in text]
    if missing_tags:
        tag_str = " ".join(missing_tags)
        if text.endswith((".", "!", "?")):
            text = f"{text[:-1]} {tag_str}{text[-1]}"
        else:
            text = f"{text} {tag_str}."

    return _clean_prose_forbidden_terms(text)


def bind_reviewed_claims(text: str, chunk_to_eid: dict[str, str]) -> str:
    """Bind manually reviewed claim/source pairs only after context assignment."""
    def bind(match: re.Match[str]) -> str:
        chunk_id = match.group(1)
        if chunk_id not in chunk_to_eid:
            raise RAFTSourceError(f"missing_claim_source: {chunk_id}")
        return f"[{chunk_to_eid[chunk_id]}]"

    return re.sub(r"\[SOURCE:([^\]]+)\]", bind, text)


def _derive_issue_title(question: str, oracle_chunks: Sequence[dict[str, Any]]) -> str:
    for ch in oracle_chunks:
        art_title = str(ch.get("article_title") or "").strip()
        if art_title and len(art_title) >= 6:
            return sanitize_json_string_quotes(art_title[:110])
    compact_q = re.sub(r"\s+", " ", question).strip().rstrip("?.!")
    return sanitize_json_string_quotes(compact_q[:95] or "Quy định pháp luật lao động")


def _build_concise_conclusion(grounded_answer: str, oracle_eids: Sequence[str]) -> str:
    """Preserve all conditions when no separately reviewed summary exists.

    Arbitrary word/sentence truncation can remove an exception or leave half a
    legal conclusion. A single-issue finding may repeat the complete answer;
    cosmetic brevity is not a reason to alter its legal meaning.
    """
    summary = re.sub(r"(?m)^#+[ \t]+", "", grounded_answer).strip()
    summary = re.sub(r"\s+", " ", summary).strip()

    missing = [f"[{eid}]" for eid in oracle_eids if f"[{eid}]" not in summary]
    if missing:
        tag_str = " ".join(missing)
        if summary.endswith((".", "!", "?")):
            summary = f"{summary[:-1]} {tag_str}{summary[-1]}"
        else:
            summary = f"{summary} {tag_str}."
    return _clean_prose_forbidden_terms(summary)


def _enrich_answer_from_oracle(
    question: str,
    raw_answer: str,
    oracle_chunks: Sequence[dict[str, Any]],
    oracle_eids: Sequence[str],
    article_to_eids: dict[str, list[str]],
    reference_to_eids: dict[str, list[str]] | None = None,
) -> str:
    """Formats the complete grounded answer without padding or shortening it."""
    base = convert_prose_to_raft_citations(raw_answer, oracle_eids, article_to_eids, reference_to_eids)
    # Do not pad short answers with a blanket claim that every source is mandatory.
    if "\n\n" not in base:
        sentences = [s.strip() for s in re.split(r"(?<=[.!?])\s+", base) if s.strip()]
        if len(sentences) >= 3:
            base = f"{sentences[0]}\n\n{' '.join(sentences[1:])}"
    return _clean_prose_forbidden_terms(base)


# ---------------------------------------------------------------------------
# 3 Critical Reasoning Skill Generators (False Premise, Clarification, OOS)
# ---------------------------------------------------------------------------

_CURATED_FALSE_PREMISE_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "fp_keep_original_degree",
        "doc_id": "VBHN_18_2026",
        "article": "17",
        "clause": "1",
        "question": "Công ty giữ bản chính bằng đại học và căn cước của người lao động trong 6 tháng đầu để chống nghỉ ngang là đúng luật phải không?",
        "issue": "Hành vi giữ bản chính văn bằng, giấy tờ tùy thân của người lao động",
        "answer": (
            "SAI. Tiền đề cho rằng công ty được giữ bản chính văn bằng hoặc giấy tờ tùy thân để ràng buộc người lao động là hoàn toàn trái pháp luật [E_PRIMARY].\n\n"
            "Pháp luật lao động nghiêm cấm người sử dụng lao động giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động khi giao kết hoặc thực hiện hợp đồng lao động [E_PRIMARY]."
        ),
        "conclusion": "SAI. Người sử dụng lao động bị nghiêm cấm giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động [E_PRIMARY].",
    },
    {
        "id": "fp_deposit_money_contract",
        "doc_id": "VBHN_18_2026",
        "article": "17",
        "clause": "2",
        "question": "Công ty yêu cầu ứng viên đặt cọc 15 triệu đồng để bảo đảm thực hiện hợp đồng lao động và ứng viên đồng ý ký cam kết thì yêu cầu này hợp pháp đúng không?",
        "issue": "Yêu cầu đặt cọc tiền để bảo đảm thực hiện hợp đồng lao động",
        "answer": (
            "SAI. Giả định rằng việc đặt cọc tiền để bảo đảm thực hiện hợp đồng lao động trở nên hợp pháp khi có cam kết là không đúng quy định [E_PRIMARY].\n\n"
            "Người sử dụng lao động bị cấm yêu cầu người lao động thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác cho việc thực hiện hợp đồng lao động [E_PRIMARY]. "
            "Vì đây là điều cấm của luật, thỏa thuận thu tiền đặt cọc để ràng buộc làm việc không phù hợp quy định pháp luật lao động."
        ),
        "conclusion": "SAI. Pháp luật nghiêm cấm yêu cầu người lao động đặt cọc tiền hoặc tài sản khác để bảo đảm thực hiện hợp đồng lao động [E_PRIMARY].",
    },
    {
        "id": "fp_probation_wage_70_percent",
        "doc_id": "VBHN_18_2026",
        "article": "26",
        "clause": "",
        "question": "Trong thời gian thử việc, doanh nghiệp được quyền trả cho người lao động 70% mức lương của công việc đó phải không?",
        "issue": "Mức tiền lương tối thiểu trong thời gian thử việc",
        "answer": (
            "SAI. Tiền đề doanh nghiệp được trả 70% tiền lương trong thời gian thử việc là thấp hơn mức sàn luật định [E_PRIMARY].\n\n"
            "Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó [E_PRIMARY]. "
            "Do đó, mức chi trả 70% là vi phạm quy định về tiền lương thử việc và người sử dụng lao động phải bảo đảm mức tối thiểu từ 85% trở lên."
        ),
        "conclusion": "SAI. Tiền lương trong thời gian thử việc phải đạt ít nhất 85% mức lương của công việc đó, không được trả mức 70% [E_PRIMARY].",
    },
    {
        "id": "fp_probation_duration_university_90_days",
        "doc_id": "VBHN_18_2026",
        "article": "25",
        "clause": "2",
        "question": "Công việc văn phòng yêu cầu trình độ đại học, không phải công việc của người quản lý doanh nghiệp, thì công ty được áp dụng thời gian thử việc 90 ngày đúng không?",
        "issue": "Giới hạn thời gian thử việc đối với công việc cần trình độ đại học",
        "answer": (
            "SAI. Giả định công việc cần trình độ chuyên môn đại học thông thường được thử việc 90 ngày là vượt quá thời hạn tối đa do luật định [E_PRIMARY].\n\n"
            "Đối với công việc có chức danh nghề nghiệp cần trình độ chuyên môn, kỹ thuật từ cao đẳng trở lên như tình huống đã nêu, thời gian thử việc không quá 60 ngày [E_PRIMARY]. Điều kiện này gắn với yêu cầu của công việc, không chỉ với bằng cấp người lao động đang có."
        ),
        "conclusion": "SAI. Công việc cần trình độ từ cao đẳng, đại học trở lên thông thường chỉ được thử việc tối đa không quá 60 ngày [E_PRIMARY].",
    },
    {
        "id": "fp_elderly_worker_fixed_term_limit",
        "doc_id": "VBHN_18_2026",
        "article": "149",
        "clause": "1",
        "question": "Khi thuê người lao động cao tuổi, doanh nghiệp cũng chỉ được ký tối đa 02 lần hợp đồng lao động xác định thời hạn thôi phải không?",
        "issue": "Số lần giao kết hợp đồng xác định thời hạn với người lao động cao tuổi",
        "answer": (
            "SAI. Tiền đề cho rằng người lao động cao tuổi bị giới hạn tối đa 02 lần ký hợp đồng xác định thời hạn là không đúng ngoại lệ pháp lý dành cho nhóm đối tượng này [E_PRIMARY].\n\n"
            "Khi sử dụng người lao động cao tuổi, hai bên có thể thỏa thuận giao kết nhiều lần hợp đồng lao động xác định thời hạn [E_PRIMARY]."
        ),
        "conclusion": "SAI. Hai bên được phép thỏa thuận giao kết nhiều lần hợp đồng lao động xác định thời hạn đối với người lao động cao tuổi [E_PRIMARY].",
    },
    {
        "id": "fp_temporary_transfer_120_days",
        "doc_id": "VBHN_18_2026",
        "article": "29",
        "clause": "1",
        "question": "Khi gặp khó khăn sản xuất, công ty có quyền tự quyết định điều chuyển nhân viên sang làm công việc khác trong 90 ngày làm việc mỗi năm mà không cần nhân viên đồng ý đúng không?",
        "issue": "Thời hạn chuyển người lao động làm công việc khác so với hợp đồng",
        "answer": (
            "SAI. Tiền đề công ty được tự ý chuyển công việc tới 90 ngày làm việc trong năm mà không cần sự đồng ý của người lao động là trái quy định [E_PRIMARY].\n\n"
            "Người sử dụng lao động chỉ được tạm thời chuyển người lao động làm công việc khác so với hợp đồng lao động không quá 60 ngày làm việc cộng dồn trong 01 năm; nếu chuyển quá 60 ngày làm việc cộng dồn trong 01 năm thì bắt buộc phải có sự đồng ý bằng văn bản của người lao động [E_PRIMARY]."
        ),
        "conclusion": "SAI. Chuyển làm công việc khác vượt quá 60 ngày làm việc cộng dồn trong 01 năm bắt buộc phải có sự đồng ý bằng văn bản của người lao động [E_PRIMARY].",
    },
    {
        "id": "fp_pregnant_unilateral_termination",
        "doc_id": "VBHN_18_2026",
        "article": "37",
        "clause": "3",
        "question": "Chỉ cần báo trước đủ 30 ngày thì công ty được quyền đơn phương chấm dứt hợp đồng lao động với nhân viên nữ đang nuôi con 8 tháng tuổi đúng không?",
        "issue": "Trường hợp cấm người sử dụng lao động đơn phương chấm dứt hợp đồng",
        "answer": (
            "SAI. Giả định rằng chỉ cần báo trước đủ 30 ngày là được đơn phương chấm dứt hợp đồng với lao động nữ nuôi con dưới 12 tháng tuổi là trái điều cấm bảo vệ thai sản [E_PRIMARY].\n\n"
            "Pháp luật nghiêm cấm người sử dụng lao động thực hiện quyền đơn phương chấm dứt hợp đồng lao động đối với người lao động nữ mang thai, người lao động đang nghỉ thai sản hoặc đang nuôi con dưới 12 tháng tuổi [E_PRIMARY]. Việc báo trước không làm phát sinh quyền đơn phương chấm dứt trong trường hợp bị cấm này."
        ),
        "conclusion": "SAI. Người sử dụng lao động không được thực hiện quyền đơn phương chấm dứt hợp đồng khi người lao động đang nuôi con dưới 12 tháng tuổi [E_PRIMARY].",
    },
    {
        "id": "fp_overtime_weekday_rate_120",
        "doc_id": "VBHN_18_2026",
        "article": "98",
        "clause": "1",
        "question": "Làm thêm giờ ban ngày vào ngày làm việc bình thường thì tiền lương làm thêm chỉ cần tính bằng 120% đơn giá tiền lương ngày thường là đúng luật phải không?",
        "issue": "Mức tiền lương làm thêm giờ vào ngày thường",
        "answer": (
            "SAI. Tiền đề tính lương làm thêm giờ ngày thường ở mức 120% là thấp hơn mức tối thiểu bắt buộc [E_PRIMARY].\n\n"
            "Đối với làm thêm giờ ban ngày vào ngày làm việc bình thường, mức trả theo đơn giá tiền lương hoặc tiền lương thực trả theo công việc đang làm ít nhất bằng 150% [E_PRIMARY]."
        ),
        "conclusion": "SAI. Tiền lương làm thêm giờ vào ngày thường phải được trả ít nhất bằng 150%, không được trả mức 120% [E_PRIMARY].",
    },
    {
        "id": "fp_salary_fine_discipline",
        "doc_id": "VBHN_18_2026",
        "article": "127",
        "clause": "2",
        "question": "Nếu nội quy lao động đã ghi rõ mức phạt tiền 500.000 đồng khi đi muộn thì công ty trừ thẳng tiền phạt kỷ luật vào lương tháng là hợp pháp đúng không?",
        "issue": "Hành vi bị nghiêm cấm khi xử lý kỷ luật lao động",
        "answer": (
            "SAI. Tiền đề cho rằng ghi vào nội quy là được phạt tiền hoặc cắt lương thay việc xử lý kỷ luật lao động là trái điều cấm của pháp luật [E_PRIMARY].\n\n"
            "Pháp luật lao động nghiêm cấm người sử dụng lao động dùng hình thức phạt tiền, cắt lương thay việc xử lý kỷ luật lao động [E_PRIMARY]. Kể cả khi nội quy có điều khoản trái luật này, doanh nghiệp vẫn không được khấu trừ tiền phạt kỷ luật vào tiền lương của người lao động."
        ),
        "conclusion": "SAI. Pháp luật nghiêm cấm dùng hình thức phạt tiền, cắt lương thay việc xử lý kỷ luật lao động [E_PRIMARY].",
    },
    {
        "id": "fp_wage_deduction_50_percent",
        "doc_id": "VBHN_18_2026",
        "article": "102",
        "clause": "3",
        "question": "Khi nhân viên làm hỏng dụng cụ phải bồi thường, công ty được khấu trừ tối đa 50% tiền lương thực nhận hằng tháng của nhân viên đó phải không?",
        "issue": "Mức khấu trừ tiền lương hằng tháng tối đa để bồi thường thiệt hại",
        "answer": (
            "SAI. Giả định được khấu trừ tới 50% tiền lương hằng tháng để bồi thường thiệt hại là vượt trần khấu trừ luật định [E_PRIMARY].\n\n"
            "Mức khấu trừ tiền lương hằng tháng không được quá 30% tiền lương thực trả hằng tháng của người lao động sau khi trích nộp các khoản bảo hiểm xã hội bắt buộc, bảo hiểm y tế, bảo hiểm thất nghiệp và thuế thu nhập cá nhân [E_PRIMARY]."
        ),
        "conclusion": "SAI. Mức khấu trừ tiền lương hằng tháng tối đa không được vượt quá 30% tiền lương thực trả sau các khoản trích nộp bắt buộc [E_PRIMARY].",
    },
    {
        "id": "fp_female_pregnant_8th_month_overtime",
        "doc_id": "VBHN_18_2026",
        "article": "137",
        "clause": "1",
        "question": "Lao động nữ mang thai tháng thứ 8 nếu tự nguyện viết đơn xin tăng ca làm thêm giờ và làm ban đêm thì công ty được phép bố trí đúng không?",
        "issue": "Bảo vệ thai sản đối với lao động nữ mang thai từ tháng thứ 07",
        "answer": (
            "SAI. Tiền đề cho rằng có đơn tự nguyện là được sử dụng lao động nữ mang thai tháng thứ 8 làm thêm giờ hoặc làm việc ban đêm là trái quy định bảo vệ thai sản bắt buộc [E_PRIMARY].\n\n"
            "Người sử dụng lao động không được sử dụng người lao động mang thai từ tháng thứ 07 làm việc ban đêm, làm thêm giờ hoặc đi công tác xa; mốc này là tháng thứ 06 nếu làm việc ở vùng cao, vùng sâu, vùng xa, biên giới, hải đảo [E_PRIMARY]. Tình huống mang thai tháng thứ 8 thuộc trường hợp bị cấm này."
        ),
        "conclusion": "SAI. Không được sử dụng lao động nữ mang thai từ tháng thứ 07 làm việc ban đêm, làm thêm giờ hoặc đi công tác xa [E_PRIMARY].",
    },
    {
        "id": "fp_minor_under_15_overtime",
        "doc_id": "VBHN_18_2026",
        "article": "146",
        "clause": "1",
        "question": "Người lao động chưa đủ 15 tuổi làm việc nhẹ nhàng vào dịp hè thì có thể làm 6 giờ mỗi ngày và làm thêm 1 giờ buổi tối được phải không?",
        "issue": "Thời giờ làm việc của người chưa đủ 15 tuổi",
        "answer": (
            "SAI. Tiền đề cho phép người chưa đủ 15 tuổi làm 6 giờ/ngày và làm thêm buổi tối là vi phạm giới hạn thời giờ làm việc của lao động chưa thành niên [E_PRIMARY].\n\n"
            "Thời giờ làm việc của người chưa đủ 15 tuổi không được quá 04 giờ trong 01 ngày và không quá 20 giờ trong 01 tuần; đồng thời không được sử dụng làm thêm giờ, làm việc vào ban đêm [E_PRIMARY]."
        ),
        "conclusion": "SAI. Người chưa đủ 15 tuổi chỉ được làm tối đa 04 giờ/ngày, 20 giờ/tuần và tuyệt đối không được làm thêm giờ hay làm ban đêm [E_PRIMARY].",
    },
    {
        "id": "fp_foreign_work_permit_expired_contract_valid",
        "doc_id": "VBHN_18_2026",
        "article": "156",
        "clause": "",
        "question": "Chuyên gia nước ngoài hết hạn giấy phép lao động chưa gia hạn kịp thì hợp đồng lao động đã ký 2 năm vẫn tiếp tục có hiệu lực bình thường phải không?",
        "issue": "Hệ quả pháp lý khi giấy phép lao động hết hiệu lực",
        "answer": (
            "SAI. Tiền đề cho rằng giấy phép lao động hết hạn mà hợp đồng lao động vẫn tiếp tục có hiệu lực bình thường là không đúng quy định [E_PRIMARY].\n\n"
            "Giấy phép lao động hết thời hạn thuộc trường hợp hết hiệu lực. Giấy phép hết hiệu lực theo quy định này là căn cứ chấm dứt hợp đồng lao động đối với người lao động nước ngoài làm việc tại Việt Nam [E_PRIMARY]. Thời hạn ghi trong hợp đồng không tự kéo dài thời hạn của giấy phép."
        ),
        "conclusion": "SAI. Khi giấy phép lao động hết hiệu lực mà không được gia hạn hợp pháp thì thuộc căn cứ chấm dứt hiệu lực theo luật định [E_PRIMARY].",
    },
    {
        "id": "fp_work_permit_max_5_years",
        "doc_id": "ND_219_2025",
        "article": "21",
        "clause": "",
        "question": "Giấy phép lao động cấp cho chuyên gia nước ngoài tại Việt Nam có thời hạn tối đa lên tới 05 năm cho một lần cấp đúng không?",
        "issue": "Thời hạn tối đa của giấy phép lao động",
        "answer": (
            "SAI. Tiền đề giấy phép lao động được cấp tối đa 05 năm cho một lần cấp là vượt quá thời hạn luật định [E_PRIMARY].\n\n"
            "Thời hạn của giấy phép lao động được cấp theo thời hạn của một trong các căn cứ làm việc nhưng tối đa không quá 02 năm [E_PRIMARY]."
        ),
        "conclusion": "SAI. Thời hạn tối đa của giấy phép lao động là 02 năm, không phải 05 năm [E_PRIMARY].",
    },
    {
        "id": "fp_safety_refusal_is_breach",
        "doc_id": "L_84_2015",
        "article": "6",
        "clause": "1",
        "question": "Công nhân làm việc theo hợp đồng lao động thấy rõ giàn giáo có nguy cơ sập đe dọa nghiêm trọng tính mạng, rời khu vực nguy hiểm và báo ngay cho người quản lý trực tiếp thì bị coi là tự ý bỏ việc vi phạm kỷ luật đúng không?",
        "issue": "Quyền từ chối làm việc khi có nguy cơ rõ ràng đe dọa tính mạng, sức khỏe",
        "answer": (
            "SAI. Tiền đề coi việc rời nơi có nguy cơ tai nạn nghiêm trọng là vi phạm kỷ luật lao động là trái quyền bảo đảm an toàn của người lao động [E_PRIMARY].\n\n"
            "Người lao động có quyền từ chối làm công việc hoặc rời bỏ nơi làm việc mà vẫn được trả đủ tiền lương và không bị coi là vi phạm kỷ luật lao động khi thấy rõ có nguy cơ xảy ra tai nạn lao động đe dọa nghiêm trọng tính mạng hoặc sức khỏe của mình, với nghĩa vụ báo ngay cho người phụ trách trực tiếp [E_PRIMARY]."
        ),
        "conclusion": "SAI. Trong tình huống thấy rõ nguy cơ tai nạn đe dọa nghiêm trọng tính mạng và báo ngay cho người quản lý trực tiếp như đã nêu, công nhân có quyền rời nơi nguy hiểm, vẫn được trả đủ lương và không bị coi là vi phạm kỷ luật [E_PRIMARY].",
    },
    {
        "id": "fp_social_insurance_only_above_3_months",
        "doc_id": "VBHN_58_2025",
        "article": "2",
        "clause": "1",
        "question": "Theo quy định hiện hành, người lao động là công dân Việt Nam, làm việc toàn thời gian, không thuộc trường hợp loại trừ tham gia BHXH bắt buộc, ký hợp đồng lao động 02 tháng thì chưa phải tham gia vì chỉ hợp đồng từ đủ 03 tháng mới phải đóng đúng không?",
        "issue": "Đối tượng tham gia bảo hiểm xã hội bắt buộc theo thời hạn hợp đồng",
        "answer": (
            "SAI. Tiền đề chỉ hợp đồng từ đủ 03 tháng trở lên mới phải tham gia bảo hiểm xã hội bắt buộc là không còn phù hợp quy định hiện hành [E_PRIMARY].\n\n"
            "Đối với người lao động là công dân Việt Nam và không thuộc trường hợp loại trừ như giả thiết, hợp đồng lao động xác định thời hạn từ đủ 01 tháng trở lên thuộc diện tham gia bảo hiểm xã hội bắt buộc [E_PRIMARY]. Hợp đồng 02 tháng trong câu hỏi đáp ứng điều kiện thời hạn này."
        ),
        "conclusion": "SAI. Với đối tượng và điều kiện đã nêu, hợp đồng 02 tháng đáp ứng ngưỡng từ đủ 01 tháng để tham gia bảo hiểm xã hội bắt buộc [E_PRIMARY].",
    },
)


_CURATED_SOURCE_IDS: dict[str, tuple[str, ...]] = {
    "fp_keep_original_degree": ("VBHN_18_2026#d17-k1",),
    "fp_deposit_money_contract": ("VBHN_18_2026#d17-k2",),
    "fp_probation_wage_70_percent": ("VBHN_18_2026#d26",),
    "fp_probation_duration_university_90_days": ("VBHN_18_2026#d25-k2",),
    "fp_elderly_worker_fixed_term_limit": ("VBHN_18_2026#d149-k1",),
    "fp_temporary_transfer_120_days": ("VBHN_18_2026#d29-k1",),
    "fp_pregnant_unilateral_termination": ("VBHN_18_2026#d37-k3",),
    "fp_overtime_weekday_rate_120": ("VBHN_18_2026#d98-k1-a",),
    "fp_salary_fine_discipline": ("VBHN_18_2026#d127-k2",),
    "fp_wage_deduction_50_percent": ("VBHN_18_2026#d102-k3",),
    "fp_female_pregnant_8th_month_overtime": ("VBHN_18_2026#d137-k1-a",),
    "fp_minor_under_15_overtime": ("VBHN_18_2026#d146-k1",),
    "fp_foreign_work_permit_expired_contract_valid": ("VBHN_18_2026#d156-k1", "VBHN_18_2026#d34-k12"),
    "fp_work_permit_max_5_years": ("ND_219_2025#d21-k1",),
    "fp_safety_refusal_is_breach": ("L_84_2015#d6-k1-đ",),
    "fp_social_insurance_only_above_3_months": ("VBHN_58_2025#d2-k1-a",),
    "clarify_overtime_monthly_salary_missing_inputs": ("VBHN_18_2026#d98-k1",),
    "clarify_overtime_night_shift_unknown_daytime_ot": ("VBHN_18_2026#d98-k3", "ND_145_2020#d57-k1-b1"),
    "clarify_severance_allowance_missing_tenure_salary": tuple(f"VBHN_18_2026#d46-k{k}" for k in (1, 2, 3)),
    "clarify_job_loss_allowance_missing_inputs": tuple(f"VBHN_18_2026#d47-k{k}" for k in (1, 2, 3)),
    "clarify_unused_annual_leave_payout": ("VBHN_18_2026#d113-k3", "ND_145_2020#d67-k3"),
    "clarify_regional_minimum_wage_missing_locality": ("ND_293_2025#d3-k1", "ND_293_2025#d3-k2"),
    "clarify_unemployment_benefit_amount": ("LVL_74_2025#d39-k1",),
    "clarify_night_work_extra_pay": ("VBHN_18_2026#d98-k2", "VBHN_18_2026#d98-k3"),
}


def _curated_oracles(template_id: str, corpus_index: CorpusIndex) -> list[dict[str, Any]]:
    """Do not guess source clauses for fixed legal targets by lexical overlap.

    A small/custom corpus may omit a template. It must never replace a required
    clause with a different clause from the same article.
    """
    ids = _CURATED_SOURCE_IDS[template_id]
    if any(cid not in corpus_index.by_id for cid in ids):
        return []
    return [corpus_index.by_id[cid] for cid in ids]


def _oracle_article_keys(oracles: Sequence[dict[str, Any]]) -> list[tuple[str, str]]:
    return list(dict.fromkeys((str(ch["doc_id"]), str(ch["article_number"])) for ch in oracles))


def generate_false_premise_specs(corpus_index: CorpusIndex) -> list[RawRAFTItem]:
    """Generates Skill (a) false-premise refutation specs grounded in real corpus chunks."""
    items: list[RawRAFTItem] = []

    for tpl in _CURATED_FALSE_PREMISE_TEMPLATES:
        doc_id = tpl["doc_id"]
        art_num = tpl["article"]
        if (doc_id, art_num) not in corpus_index.by_article:
            continue
        oracles = _curated_oracles(tpl["id"], corpus_index)
        if not oracles:
            continue
        items.append(
            RawRAFTItem(
                record_id=f"raft_skill_false_premise_{tpl['id']}",
                category="false_premise_refutation",
                question=tpl["question"],
                primary_doc_id=doc_id,
                primary_article_number=art_num,
                oracle_chunks=oracles,
                oracle_articles=_oracle_article_keys(oracles),
                raw_answer=tpl["answer"],
                issue_title=tpl["issue"],
                raw_conclusion=tpl["conclusion"],
                source_metadata={"generator": "false_premise_curated", "template_id": tpl["id"],
                                 "reviewed_claim_sources": [list(_CURATED_SOURCE_IDS[tpl["id"]])]},
            )
        )

    # Do not infer a prohibition from a substring such as "không được".
    # It also describes a denied entitlement (Article35: not assigned agreed
    # work), not an act the employee is forbidden to perform. Only explicit
    # templates may create false-premise targets; legacy auto rows are rejected
    # by prepare_reviewed_training rather than silently admitted again.

    return items


_CURATED_CLARIFICATION_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "clarify_overtime_monthly_salary_missing_inputs",
        "doc_id": "VBHN_18_2026",
        "article": "98",
        "clause": "1",
        "question": "Lương tháng của tôi là 10 triệu đồng, tối qua tôi làm thêm 4 tiếng thì công ty phải trả chính xác bao nhiêu tiền làm thêm giờ?",
        "issue": "Xác định dữ kiện tính tiền lương làm thêm giờ",
        "clarification_question": "Bạn cho biết ngày và khung giờ bắt đầu/kết thúc làm thêm, đó là ngày thường/nghỉ hằng tuần/ngày lễ, cùng tiền lương giờ thực trả làm căn cứ tính? Nếu chưa có lương giờ, cần thành phần khoản lương tháng và thời giờ làm việc bình thường để quy đổi; nếu làm thêm ban đêm vào ngày thường, cần biết trước đó có làm thêm ban ngày không.",
        "hint": "Thiếu ngày, khung giờ, loại ngày và tiền lương giờ làm căn cứ tính; không mặc định toàn bộ lương tháng là căn cứ chia giờ.",
        "answer": (
            "Hiện chưa đủ dữ kiện quyết định để tính ra con số tiền lương làm thêm giờ cụ thể cho 4 giờ làm việc của bạn [E_PRIMARY].\n\n"
            "Quy định phân biệt mức trả làm thêm giờ theo tiền lương làm căn cứ và loại ngày làm thêm [E_PRIMARY]. Mức lương tháng và tổng giờ làm thêm chưa đủ để xác định số tiền cụ thể. Cần bổ sung ngày, khung giờ, loại ngày và tiền lương giờ làm căn cứ tính; nếu phải quy đổi từ lương tháng thì cần biết thành phần lương và thời giờ làm việc bình thường."
        ),
        "conclusion": "Chưa thể chốt số tiền làm thêm giờ cụ thể do thiếu số công chuẩn quy đổi lương giờ, loại ngày làm thêm và khung giờ ngày hay đêm theo quy định [E_PRIMARY].",
    },
    {
        "id": "clarify_overtime_night_shift_unknown_daytime_ot",
        "doc_id": "VBHN_18_2026",
        "article": "98",
        "clause": "3",
        "question": "Đơn giá lương giờ của em là 50.000 đồng/giờ, đêm qua em tăng ca 3 tiếng từ 23h đến 2h sáng thì được nhận bao nhiêu tiền?",
        "issue": "Làm rõ dữ kiện tính lương làm thêm giờ vào ban đêm",
        "clarification_question": "Ca làm thêm diễn ra vào ngày nào, mỗi phần trước/sau nửa đêm thuộc ngày thường, ngày nghỉ hằng tuần hay ngày lễ? Với phần thuộc ngày thường, trước khi làm thêm ban đêm bạn đã làm thêm ban ngày của ngày đó chưa?",
        "hint": "Thiếu thông tin ngày làm thêm thuộc loại ngày nào và người lao động có làm thêm giờ vào ban ngày trước đó hay không (quyết định hệ số cộng thêm 20% trên lương ngày thường hay trên lương làm thêm ban ngày).",
        "answer": (
            "Chưa đủ dữ kiện để chốt số tiền làm thêm giờ ban đêm chính xác cho 3 giờ từ 23h đến 02h sáng của bạn [E_PRIMARY].\n\n"
            "Ngoài tiền lương làm thêm giờ và tiền lương làm việc vào ban đêm, người lao động làm thêm giờ vào ban đêm còn được trả thêm 20% tiền lương tính theo đơn giá tiền lương của công việc làm vào ban ngày của ngày làm việc bình thường hoặc của ngày nghỉ hằng tuần hoặc của ngày nghỉ lễ, tết tùy từng trường hợp có hay không làm thêm giờ ban ngày trước đó [E_PRIMARY].\n\n"
            "Cần xác định loại ngày của từng phần ca qua nửa đêm. Đối với phần thuộc ngày làm việc bình thường, tiền lương giờ ban ngày dùng cho khoản cộng thêm còn phụ thuộc việc đã làm thêm ban ngày của ngày đó hay chưa [E_PRIMARY]. Vì thiếu dữ kiện này, chưa thể chốt một hệ số và số tiền duy nhất."
        ),
        "conclusion": "Cần làm rõ loại ngày của từng phần ca và, với phần thuộc ngày thường, việc có làm thêm ban ngày của ngày đó trước khi làm thêm ban đêm hay không [E_PRIMARY].",
    },
    {
        "id": "clarify_severance_allowance_missing_tenure_salary",
        "doc_id": "VBHN_18_2026",
        "article": "46",
        "clause": "1",
        "question": "Tháng sau tôi chấm dứt hợp đồng lao động đúng luật với công ty thì tôi được nhận bao nhiêu tiền trợ cấp thôi việc?",
        "issue": "Dữ kiện bắt buộc để tính trợ cấp thôi việc",
        "clarification_question": "Bạn nghỉ vào ngày nào, theo căn cứ chấm dứt nào và có đủ điều kiện hưởng lương hưu không? Cần thêm tổng thời gian làm việc thực tế, thời gian tham gia BHTN, thời gian đã được chi trả trợ cấp thôi việc/mất việc và lương hợp đồng bình quân 06 tháng liền kề trước khi thôi việc.",
        "hint": "Thiếu căn cứ chấm dứt, điều kiện loại trừ, thời gian tính hưởng sau các khoản trừ và lương bình quân 06 tháng liền kề.",
        "answer": (
            "Hiện chưa đủ dữ kiện để tính số tiền trợ cấp thôi việc cụ thể trong trường hợp của bạn [E_PRIMARY].\n\n"
            "Thông tin chấm dứt hợp đồng đúng luật chưa đủ để xác định điều kiện hưởng: cần đối chiếu căn cứ chấm dứt, thời gian làm việc và các trường hợp loại trừ. Thời gian tính hưởng còn phải trừ thời gian tham gia bảo hiểm thất nghiệp và thời gian đã được chi trả trợ cấp thôi việc hoặc mất việc; tiền lương tính hưởng là bình quân theo hợp đồng của 06 tháng liền kề trước khi thôi việc [E_PRIMARY].\n\n"
            "Cần bổ sung các dữ kiện này trước khi tính số tiền, không tự coi toàn bộ thâm niên là thời gian tính hưởng."
        ),
        "conclusion": "Cần bổ sung tổng thời gian làm việc, thời gian đóng bảo hiểm thất nghiệp và lương hợp đồng bình quân 06 tháng liền kề để tính trợ cấp thôi việc [E_PRIMARY].",
    },
    {
        "id": "clarify_job_loss_allowance_missing_inputs",
        "doc_id": "VBHN_18_2026",
        "article": "47",
        "clause": "1",
        "question": "Công ty cắt giảm nhân sự do thay đổi cơ cấu công nghệ và cho tôi nghỉ việc, vậy số tiền trợ cấp mất việc làm của tôi là bao nhiêu?",
        "issue": "Dữ kiện tính trợ cấp mất việc làm",
        "clarification_question": "Bạn mất việc vào ngày nào, đã làm việc thường xuyên bao lâu, tham gia BHTN trong những khoảng nào và đã được trả trợ cấp thôi việc/mất việc cho thời gian nào? Cần thêm tiền lương bình quân theo hợp đồng của 06 tháng liền kề trước khi mất việc.",
        "hint": "Thiếu thâm niên làm việc thực tế, thời gian đóng BHTN và tiền lương bình quân 06 tháng liền kề theo hợp đồng.",
        "answer": (
            "Chưa đủ thông tin đầu vào để tính thành tiền khoản trợ cấp mất việc làm của bạn [E_PRIMARY].\n\n"
            "Đối với người lao động đã làm việc thường xuyên từ đủ 12 tháng trở lên mà bị mất việc làm do thay đổi cơ cấu, công nghệ hoặc lý do kinh tế, người sử dụng lao động trả trợ cấp mất việc làm mỗi năm làm việc tính hưởng bằng 01 tháng tiền lương nhưng ít nhất phải bằng 02 tháng tiền lương [E_PRIMARY].\n\n"
            "Thời gian tính hưởng phải trừ thời gian tham gia bảo hiểm thất nghiệp và thời gian đã được chi trả trợ cấp thôi việc hoặc mất việc. Tiền lương tính hưởng là bình quân theo hợp đồng của 06 tháng liền kề trước khi mất việc [E_PRIMARY]. Cần bổ sung các dữ kiện này để xác định số tiền."
        ),
        "conclusion": "Chưa thể tính số tiền trợ cấp mất việc làm cụ thể khi chưa có tổng thời gian làm việc, thời gian đóng BHTN và lương bình quân 06 tháng liền kề [E_PRIMARY].",
    },
    {
        "id": "clarify_unused_annual_leave_payout",
        "doc_id": "VBHN_18_2026",
        "article": "113",
        "clause": "3",
        "question": "Tôi nghỉ việc khi lương hợp đồng là 14 triệu đồng/tháng và vẫn còn phép năm chưa nghỉ hết, tính giúp tôi số tiền phép năm được thanh toán.",
        "issue": "Dữ kiện tính tiền lương cho những ngày chưa nghỉ phép hằng năm",
        "clarification_question": "Bạn thôi việc vào ngày nào, còn bao nhiêu ngày phép chưa nghỉ, tiền lương theo hợp đồng của tháng trước liền kề tháng thôi việc có phải là 14 triệu đồng không, và thời giờ làm việc bình thường dùng để quy đổi tiền lương ngày là bao nhiêu?",
        "hint": "Thiếu số ngày phép tồn, thời giờ quy đổi và xác nhận tiền lương hợp đồng của tháng trước liền kề tháng thôi việc.",
        "answer": (
            "Hiện chưa đủ dữ kiện để tính ra số tiền thanh toán ngày nghỉ hằng năm chưa nghỉ của bạn [E_PRIMARY].\n\n"
            "Trường hợp do thôi việc, bị mất việc làm mà chưa nghỉ hằng năm hoặc chưa nghỉ hết số ngày nghỉ hằng năm thì được người sử dụng lao động thanh toán tiền lương cho những ngày chưa nghỉ [E_PRIMARY].\n\n"
            "Căn cứ tiền lương là tiền lương theo hợp đồng của tháng trước liền kề tháng thôi việc [E_PRIMARY]. Không tự coi mức lương hiện tại 14 triệu đồng là mức của tháng này. Cần xác nhận đúng tháng lương, số ngày phép tồn và thời giờ làm việc bình thường để quy đổi."
        ),
        "conclusion": "Cần số ngày phép chưa nghỉ, căn cứ quy đổi tiền lương ngày và tiền lương hợp đồng của tháng trước liền kề tháng thôi việc để tính khoản thanh toán [E_PRIMARY].",
    },
    {
        "id": "clarify_regional_minimum_wage_missing_locality",
        "doc_id": "ND_293_2025",
        "article": "3",
        "clause": "1",
        "question": "Doanh nghiệp tôi vừa tuyển công nhân làm việc toàn thời gian theo tháng thì mức lương tối thiểu vùng bắt buộc phải trả là bao nhiêu đồng?",
        "issue": "Xác định địa bàn áp dụng mức lương tối thiểu vùng",
        "clarification_question": "Mức lương tối thiểu tháng và giờ được phân theo 04 vùng (Vùng I, Vùng II, Vùng III, Vùng IV) tùy theo địa bàn hoạt động. Bạn vui lòng cho biết doanh nghiệp hoặc chi nhánh nơi người lao động làm việc đặt tại xã/phường, tỉnh/thành phố nào (hoặc thuộc Vùng mấy)?",
        "hint": "Thiếu địa bàn cụ thể (xã/phường, tỉnh/thành phố hoặc Vùng I/II/III/IV) nơi người sử dụng lao động hoạt động.",
        "answer": (
            "Chưa thể chốt một mức tiền lương tối thiểu duy nhất cho doanh nghiệp của bạn khi chưa biết địa bàn làm việc thuộc vùng nào [E_PRIMARY].\n\n"
            "Pháp luật hiện hành quy định mức lương tối thiểu tháng và mức lương tối thiểu giờ theo 04 vùng khác nhau (Vùng I, Vùng II, Vùng III và Vùng IV) gắn với địa bàn hoạt động của người sử dụng lao động [E_PRIMARY].\n\n"
            "Bạn vui lòng cho biết địa chỉ cấp xã/phường và tỉnh/thành phố nơi người lao động làm việc để đối chiếu chính xác vùng lương tối thiểu áp dụng."
        ),
        "conclusion": "Cần làm rõ địa bàn hoạt động cụ thể (hoặc phân vùng I, II, III, IV) để xác định đúng mức lương tối thiểu bắt buộc [E_PRIMARY].",
    },
    {
        "id": "clarify_unemployment_benefit_amount",
        "doc_id": "LVL_74_2025",
        "article": "39",
        "clause": "1",
        "question": "Em đã đóng bảo hiểm thất nghiệp liên tục 36 tháng rồi nghỉ việc, vậy mỗi tháng em nhận được chính xác bao nhiêu tiền trợ cấp thất nghiệp?",
        "issue": "Dữ kiện tiền lương đóng bảo hiểm thất nghiệp để tính mức hưởng hằng tháng",
        "clarification_question": "Bạn chấm dứt hợp đồng ngày nào và đã được xác định đủ điều kiện hưởng chưa? Cần mức lương bình quân của 06 tháng đã đóng BHTN gần nhất trước khi chấm dứt, cùng vùng lương tối thiểu tại tháng cuối cùng đóng BHTN để kiểm tra trần hưởng.",
        "hint": "Thiếu căn cứ thời điểm, điều kiện hưởng, lương bình quân của 06 tháng đã đóng BHTN gần nhất và vùng áp dụng trần hưởng.",
        "answer": (
            "Hiện chưa đủ số liệu tiền lương đóng bảo hiểm để tính ra số tiền trợ cấp thất nghiệp hằng tháng bằng đồng cụ thể cho bạn [E_PRIMARY].\n\n"
            "Nếu thuộc trường hợp được hưởng theo quy định được cung cấp, mức hưởng dựa trên bình quân tiền lương của 06 tháng đã đóng bảo hiểm thất nghiệp gần nhất trước khi chấm dứt và có trần theo mức lương tối thiểu vùng tại tháng cuối cùng đóng bảo hiểm thất nghiệp [E_PRIMARY].\n\n"
            "Thời gian đóng 36 tháng chưa xác định được mức tiền lương này. Cần bổ sung số liệu lương, vùng áp dụng trần hưởng và xác nhận thời điểm, điều kiện hưởng trước khi tính số tiền."
        ),
        "conclusion": "Cần lương bình quân của 06 tháng đã đóng BHTN gần nhất, vùng tại tháng cuối cùng đóng BHTN và xác định điều kiện hưởng trước khi tính số tiền hằng tháng [E_PRIMARY].",
    },
    {
        "id": "clarify_night_work_extra_pay",
        "doc_id": "VBHN_18_2026",
        "article": "98",
        "clause": "2",
        "question": "Tuần này tôi xoay ca làm đêm từ 22h đến 6h sáng được 5 ca, tính giúp tôi tổng số tiền lương làm đêm nhận thêm là bao nhiêu?",
        "issue": "Dữ kiện đơn giá tiền lương để tính tiền lương làm việc vào ban đêm",
        "clarification_question": "Bạn cho biết đơn giá tiền lương giờ của công việc vào ngày bình thường, lịch từng ca và đây là ca thường hay làm thêm giờ? Nếu có nghỉ giữa giờ, cần biết ca có làm việc liên tục và thời gian nghỉ có được tính vào giờ làm việc không; không tự trừ mọi giờ nghỉ. Với giờ làm thêm cần thêm loại ngày, và nếu là ngày thường thì trước đó có làm thêm ban ngày không.",
        "hint": "Thiếu mức tiền lương/đơn giá giờ ca ngày, số giờ làm thực tế mỗi ca và việc có phát sinh làm thêm giờ hay không.",
        "answer": (
            "Chưa đủ dữ kiện tiền lương cơ sở để tính thành tiền tổng khoản trả thêm cho 5 ca làm đêm của bạn [E_PRIMARY].\n\n"
            "Người lao động làm việc vào ban đêm được trả thêm ít nhất bằng 30% tiền lương tính theo đơn giá tiền lương hoặc tiền lương thực trả theo công việc của ngày làm việc bình thường (và nếu đồng thời là làm thêm giờ vào ban đêm thì còn áp dụng thêm chế độ làm thêm giờ tương ứng) [E_PRIMARY].\n\n"
            "Vì bạn chưa cung cấp mức lương hoặc đơn giá giờ làm việc ngày bình thường cũng như tính chất ca thường hay tăng ca, bạn vui lòng bổ sung các thông tin này để tính chính xác."
        ),
        "conclusion": "Chưa thể tính số tiền lương làm đêm khi thiếu đơn giá lương ngày bình thường, số giờ thực làm mỗi ca và tính chất tăng ca hay ca thường [E_PRIMARY].",
    },
)


def generate_missing_input_clarification_specs(corpus_index: CorpusIndex) -> list[RawRAFTItem]:
    """Generates Skill (b) missing material calculation input clarification specs."""
    items: list[RawRAFTItem] = []

    for idx, tpl in enumerate(_CURATED_CLARIFICATION_TEMPLATES):
        doc_id = tpl["doc_id"]
        art_num = tpl["article"]
        if (doc_id, art_num) not in corpus_index.by_article:
            continue
        oracles = _curated_oracles(tpl["id"], corpus_index)
        if not oracles:
            continue
        # Alternate with/without backend hint so model learns both assisted and standalone clarification
        hint = tpl["hint"] if idx % 2 == 0 else ""
        items.append(
            RawRAFTItem(
                record_id=f"raft_skill_clarify_{tpl['id']}",
                category="missing_input_clarification",
                question=tpl["question"],
                primary_doc_id=doc_id,
                primary_article_number=art_num,
                oracle_chunks=oracles,
                oracle_articles=_oracle_article_keys(oracles),
                raw_answer=tpl["answer"],
                issue_title=tpl["issue"],
                raw_conclusion=tpl["conclusion"],
                needs_clarification=True,
                clarification_question=tpl["clarification_question"],
                clarification_hint=hint,
                out_of_scope=False,
                source_metadata={"generator": "clarification_curated", "template_id": tpl["id"],
                                 "reviewed_claim_sources": [list(_CURATED_SOURCE_IDS[tpl["id"]])]},
            )
        )

    # Corpus-driven fallback for numeric/rate provisions (covers custom mini test corpora too)
    used_articles = {it.primary_group for it in items}
    rate_pat = re.compile(r"\b(\d+(?:[.,]\d+)?\s*%|\d+\s*tháng\s*lương|\d+\s*ngày)\b", re.IGNORECASE)
    for ch in corpus_index.active_chunks:
        if len(items) >= 20:
            break
        doc_id = str(ch.get("doc_id") or "")
        art_num = str(ch.get("article_number") or "").strip()
        if not doc_id or not art_num or (doc_id, art_num) in used_articles:
            continue
        content = str(ch.get("content") or "").strip()
        if not rate_pat.search(content):
            continue
        art_title = sanitize_json_string_quotes(str(ch.get("article_title") or "Chế độ pháp luật lao động").strip())
        question = (
            f"Hãy tính giúp tôi số tiền cụ thể bằng đồng Việt Nam được hưởng hoặc phải thanh toán "
            f"liên quan đến {art_title.lower()} trong trường hợp của tôi?"
        )
        clar_q = (
            "Bạn cần tính khoản tiền nào, sự việc xảy ra khi nào và tình tiết thực tế cụ thể ra sao?"
        )
        answer = (
            f"Chưa thể tính thành tiền cho yêu cầu về {art_title.lower()} vì bạn chưa nêu khoản tiền cần tính "
            "và tình huống cụ thể.\n\n"
            "Bạn vui lòng cho biết khoản tiền muốn tính, thời điểm xảy ra sự việc và các dữ kiện thực tế liên quan. "
            "Sau đó mới có thể xác định căn cứ và những đầu vào cần thiết cho phép tính."
        )
        conclusion = ""
        used_articles.add((doc_id, art_num))
        items.append(
            RawRAFTItem(
                record_id=f"raft_skill_clarify_auto_{doc_id}_{art_num}",
                category="missing_input_clarification",
                question=question,
                primary_doc_id=doc_id,
                primary_article_number=art_num,
                oracle_chunks=[ch],
                oracle_articles=[(doc_id, art_num)],
                raw_answer=answer,
                issue_title=art_title[:100],
                raw_conclusion=conclusion,
                needs_clarification=True,
                clarification_question=clar_q,
                clarification_hint="",
                out_of_scope=False,
                source_metadata={"generator": "clarification_corpus_auto", "clarification_basis": "missing_user_inputs"},
            )
        )

    return items


_OUT_OF_SCOPE_TEMPLATES: tuple[dict[str, str], ...] = (
    {
        "id": "oos_land_red_book",
        "domain_group": "land_real_estate",
        "question": "Thủ tục sang tên sổ đỏ khi mua bán đất nông nghiệp giữa hai cá nhân và mức lệ phí trước bạ nhà đất hiện nay tính như thế nào?",
        "topic_desc": "thủ tục sang tên quyền sử dụng đất và lệ phí trước bạ nhà đất (pháp luật đất đai, thuế bất động sản)",
    },
    {
        "id": "oos_land_boundary_dispute",
        "domain_group": "land_real_estate_boundary",
        "question": "Hàng xóm xây tường lấn sang phần đất thổ cư của gia đình tôi 30cm thì tôi khởi kiện tranh chấp ranh giới đất thẳng ra Tòa án được không?",
        "topic_desc": "tranh chấp ranh giới quyền sử dụng đất giữa các hộ gia đình (pháp luật đất đai, dân sự)",
    },
    {
        "id": "oos_marriage_divorce_ custody",
        "domain_group": "marriage_family",
        "question": "Vợ chồng ly hôn đơn phương khi con mới 24 tháng tuổi thì quyền nuôi con và việc chia căn hộ mua trả góp trước khi cưới giải quyết ra sao?",
        "topic_desc": "ly hôn, quyền trực tiếp nuôi con và phân chia tài sản vợ chồng (pháp luật hôn nhân và gia đình)",
    },
    {
        "id": "oos_inheritance_will",
        "domain_group": "civil_inheritance",
        "question": "Bố mất không để lại di chúc thì mảnh đất đứng tên bố mẹ được chia thừa kế theo pháp luật cho mẹ và 3 người con theo tỷ lệ nào?",
        "topic_desc": "phân chia di sản thừa kế theo pháp luật (pháp luật dân sự)",
    },
    {
        "id": "oos_criminal_fraud",
        "domain_group": "criminal_law",
        "question": "Cho bạn vay 300 triệu đồng rồi người đó bỏ trốn cắt liên lạc thì cấu thành tội lừa đảo chiếm đoạt tài sản với khung hình phạt mấy năm tù?",
        "topic_desc": "định tội danh và khung hình phạt tù (pháp luật hình sự)",
    },
    {
        "id": "oos_traffic_alcohol_fine",
        "domain_group": "traffic_law",
        "question": "Điều khiển xe máy vượt đèn đỏ và có nồng độ cồn 0,3 mg/lít khí thở thì bị phạt bao nhiêu tiền và trừ mấy điểm giấy phép lái xe?",
        "topic_desc": "xử phạt vi phạm hành chính về trật tự, an toàn giao thông đường bộ",
    },
    {
        "id": "oos_corporate_vat_cit",
        "domain_group": "corporate_tax",
        "question": "Công ty thương mại điện tử xuất hóa đơn giá trị gia tăng sai thời điểm và kê khai khấu trừ chi phí quảng cáo tính thuế thu nhập doanh nghiệp thế nào?",
        "topic_desc": "kê khai hóa đơn giá trị gia tăng và thuế thu nhập doanh nghiệp (pháp luật thuế, kế toán)",
    },
    {
        "id": "oos_trademark_copyright",
        "domain_group": "intellectual_property",
        "question": "Đăng ký bảo hộ nhãn hiệu độc quyền cho thương hiệu trà sữa tại Cục Sở hữu trí tuệ mất bao lâu và gồm những tờ khai nào?",
        "topic_desc": "đăng ký bảo hộ nhãn hiệu (pháp luật sở hữu trí tuệ)",
    },
    {
        "id": "oos_crypto_stock_investment",
        "domain_group": "finance_investment",
        "question": "Nên phân bổ vốn đầu tư cổ phiếu ngân hàng hay mua vàng miếng trong quý tới để đạt lợi nhuận tốt nhất?",
        "topic_desc": "tư vấn đầu tư tài chính, chứng khoán và kim loại quý",
    },
    {
        "id": "oos_medical_prescription",
        "domain_group": "medical_health",
        "question": "Bị đau dạ dày trào ngược kéo dài thì nên uống đơn thuốc kháng sinh và ức chế axit liều lượng bao nhiêu mỗi ngày?",
        "topic_desc": "chẩn đoán y khoa và kê đơn thuốc điều trị bệnh",
    },
    {
        "id": "oos_python_sql_coding",
        "domain_group": "software_engineering",
        "question": "Viết giúp mình đoạn truy vấn PostgreSQL tối ưu chỉ mục B-tree để tổng hợp doanh thu đơn hàng theo từng tháng.",
        "topic_desc": "lập trình cơ sở dữ liệu và kỹ thuật phần mềm",
    },
    {
        "id": "oos_immigration_tourist_visa",
        "domain_group": "tourist_immigration",
        "question": "Xin visa du lịch tự túc Hàn Quốc 5 năm cần chứng minh sổ tiết kiệm tối thiểu bao nhiêu tiền?",
        "topic_desc": "thủ tục xin thị thực du lịch nước ngoài",
    },
    {
        "id": "oos_consumer_ecommerce_refund",
        "domain_group": "consumer_protection",
        "question": "Mua điện thoại trên sàn thương mại điện tử bị lỗi màn hình nhưng gian hàng từ chối đổi trả thì khiếu nại bảo vệ quyền lợi người tiêu dùng ở đâu?",
        "topic_desc": "tranh chấp mua bán hàng hóa và bảo vệ quyền lợi người tiêu dùng",
    },
    {
        "id": "oos_customs_import_tariff",
        "domain_group": "customs_import_export",
        "question": "Nhập khẩu lô linh kiện điện tử từ Nhật Bản về cảng Hải Phòng áp mã HS code nào để hưởng thuế suất ưu đãi đặc biệt?",
        "topic_desc": "phân loại mã HS hải quan và thuế xuất nhập khẩu",
    },
    {
        "id": "oos_apartment_management_fee",
        "domain_group": "housing_condominium",
        "question": "Ban quản trị chung cư tự ý tăng phí quản lý vận hành và sử dụng quỹ bảo trì 2% không họp hội nghị nhà chung cư thì xử lý thế nào?",
        "topic_desc": "quản lý vận hành nhà chung cư và quỹ bảo trì (pháp luật nhà ở)",
    },
    {
        "id": "oos_company_charter_capital",
        "domain_group": "corporate_governance",
        "question": "Công ty cổ phần mới thành lập nhưng cổ đông sáng lập không góp đủ vốn điều lệ trong 90 ngày thì thủ tục giảm vốn đăng ký kinh doanh làm sao?",
        "topic_desc": "góp vốn điều lệ và đăng ký thay đổi nội dung đăng ký doanh nghiệp",
    },
    {
        "id": "oos_environmental_wastewater",
        "domain_group": "environmental_law",
        "question": "Cơ sở chăn nuôi xả nước thải vượt quy chuẩn kỹ thuật ra kênh thủy lợi bị xử phạt vi phạm hành chính về bảo vệ môi trường bao nhiêu tiền?",
        "topic_desc": "xử phạt vi phạm hành chính trong lĩnh vực bảo vệ môi trường",
    },
    {
        "id": "oos_notary_vehicle_sale",
        "domain_group": "civil_notary_vehicle",
        "question": "Mua bán xe ô tô cũ khác tỉnh cần công chứng hợp đồng mua bán và làm thủ tục thu hồi biển số định danh trong mấy ngày?",
        "topic_desc": "công chứng mua bán tài sản và đăng ký sang tên phương tiện giao thông",
    },
    {
        "id": "oos_university_admission_score",
        "domain_group": "education_admission",
        "question": "Điểm chuẩn xét tuyển đại học ngành công nghệ thông tin theo kết quả thi tốt nghiệp trung học phổ thông năm nay dự kiến bao nhiêu điểm?",
        "topic_desc": "tuyển sinh giáo dục đại học",
    },
    {
        "id": "oos_weather_agriculture",
        "domain_group": "agriculture_farming",
        "question": "Kỹ thuật bón phân hữu cơ và phòng trừ sâu đục thân cho vườn sầu riêng giai đoạn ra hoa đậu trái như thế nào?",
        "topic_desc": "kỹ thuật canh tác nông nghiệp và trồng trọt",
    },
)


def generate_out_of_scope_specs(corpus_index: CorpusIndex) -> list[RawRAFTItem]:
    """Generates Skill (c) out-of-scope non-labor refusal specs (rejecting any distractor [E#])."""
    items: list[RawRAFTItem] = []
    for idx, tpl in enumerate(_OUT_OF_SCOPE_TEMPLATES):
        answer = (
            "VietLabor AI là hệ thống chuyên biệt hỗ trợ tra cứu và giải thích quy định pháp luật lao động Việt Nam "
            "(bao gồm hợp đồng lao động, tiền lương, thời giờ làm việc, kỷ luật lao động, an toàn vệ sinh lao động, bảo hiểm xã hội và việc làm). "
            f"Câu hỏi của bạn về {tpl['topic_desc']} nằm ngoài phạm vi tra cứu của hệ thống nên VietLabor AI không thể đưa ra kết luận hay tư vấn cho nội dung này."
        )
        items.append(
            RawRAFTItem(
                record_id=f"raft_skill_oos_{tpl['id']}",
                category="out_of_scope_refusal",
                question=tpl["question"],
                primary_doc_id="OUT_OF_SCOPE",
                primary_article_number=tpl["domain_group"],
                oracle_chunks=[],
                oracle_articles=[],
                raw_answer=answer,
                issue_title="",
                raw_conclusion="",
                needs_clarification=False,
                clarification_question=None,
                out_of_scope=True,
                # 80%+ include retrieved labor distractors so model learns to ignore all [E#] on OOS queries
                include_distractors_when_oos=(idx % 5 != 4) and bool(corpus_index.active_chunks),
                source_metadata={"generator": "out_of_scope_curated", "domain_group": tpl["domain_group"]},
            )
        )
    return items


# ---------------------------------------------------------------------------
# Strict Group-by-Article Train / Val Split (Zero Article Leakage)
# ---------------------------------------------------------------------------


def split_by_article_group(
    items: Sequence[RawRAFTItem],
    val_ratio: float = 0.12,
    seed: int = 42,
) -> tuple[list[RawRAFTItem], list[RawRAFTItem]]:
    """Splits items into ``(train, val)`` strictly by ``(doc_id, article_number)`` group.

    Guarantees:
    1. Zero primary ``(doc_id, article_number)`` overlap between ``train`` and ``val``.
    2. Unions co-cited secondary oracle ``(doc_id, article_number)`` groups whenever at
       least 2 connected components exist, preventing secondary oracle article leakage too.
    3. Stratifies across ``category`` where group boundaries permit so ``val`` evaluates
       grounded Q&A as well as the 3 reasoning skills on unseen article groups.
    """
    if not items:
        return [], []
    if len(items) == 1:
        return list(items), []

    # Step 1: Group strictly by primary (doc_id, article_number)
    primary_buckets: dict[tuple[str, str], list[RawRAFTItem]] = defaultdict(list)
    for item in items:
        primary_buckets[item.primary_group].append(item)

    if len(primary_buckets) < 2:
        raise ValueError(
            "Cannot perform zero-leakage group split: all records belong to a single (doc_id, article_number) group."
        )

    # Step 2: Union primary groups that co-cite any shared oracle (doc_id, article_number)
    parent: dict[tuple[str, str], tuple[str, str]] = {}

    def _find(node: tuple[str, str]) -> tuple[str, str]:
        parent.setdefault(node, node)
        while parent[node] != node:
            parent[node] = parent[parent[node]]
            node = parent[node]
        return node

    def _union(a: tuple[str, str], b: tuple[str, str]) -> None:
        ra, rb = _find(a), _find(b)
        if ra != rb:
            # Deterministic canonical root ordering
            if ra < rb:
                parent[rb] = ra
            else:
                parent[ra] = rb

    for p_group, bucket_items in primary_buckets.items():
        _find(p_group)
        for it in bucket_items:
            for o_art in it.oracle_articles:
                _find(o_art)
                _union(p_group, o_art)

    merged_clusters: dict[tuple[str, str], list[RawRAFTItem]] = defaultdict(list)
    for p_group, bucket_items in primary_buckets.items():
        merged_clusters[_find(p_group)].extend(bucket_items)

    # If tiny synthetic input collapsed everything into 1 connected component, fall back to primary buckets
    clusters: list[tuple[str, list[RawRAFTItem]]]
    if len(merged_clusters) >= 2:
        clusters = sorted((f"{k[0]}#{k[1]}", v) for k, v in merged_clusters.items())
    else:
        clusters = sorted((f"{k[0]}#{k[1]}", v) for k, v in primary_buckets.items())

    rng = random.Random(seed)
    rng.shuffle(clusters)

    total = len(items)
    target_val = max(1, round(total * val_ratio))
    max_single_cluster_for_val = max(2, int(total * max(val_ratio * 1.8, 0.25)))

    # Desired category representation in val (at least 1 cluster per present category when >=2 clusters exist)
    cat_cluster_counts: dict[str, int] = defaultdict(int)
    for _, cl_items in clusters:
        for cat in {x.category for x in cl_items}:
            cat_cluster_counts[cat] += 1

    val_clusters: list[tuple[str, list[RawRAFTItem]]] = []
    train_clusters: list[tuple[str, list[RawRAFTItem]]] = []
    val_count = 0
    covered_val_cats: set[str] = set()
    kept_train_cats: dict[str, int] = defaultdict(int)

    # Pass 1: Seed val with small clusters covering distinct reasoning categories first
    remaining: list[tuple[str, list[RawRAFTItem]]] = []
    for cl_key, cl_items in clusters:
        cl_cats = {x.category for x in cl_items}
        rare_cat_needs_val = any(
            cat != "qa_grounded" and cat not in covered_val_cats and cat_cluster_counts[cat] >= 2
            for cat in cl_cats
        )
        if rare_cat_needs_val and len(cl_items) <= max_single_cluster_for_val and val_count < target_val:
            val_clusters.append((cl_key, cl_items))
            val_count += len(cl_items)
            covered_val_cats.update(cl_cats)
        else:
            remaining.append((cl_key, cl_items))

    # Pass 2: Fill val up to target_val without starving train or putting giant connected hubs into val
    for idx, (cl_key, cl_items) in enumerate(remaining):
        cl_cats = {x.category for x in cl_items}
        remaining_after = len(remaining) - idx - 1
        must_keep_for_train = len(train_clusters) == 0 and remaining_after == 0
        would_starve_cat = any(
            cat_cluster_counts[cat] >= 2 and kept_train_cats[cat] == 0 and sum(
                1 for _, rem_it in remaining[idx + 1 :] if any(x.category == cat for x in rem_it)
            ) == 0
            for cat in cl_cats
        )
        if (
            not must_keep_for_train
            and not would_starve_cat
            and val_count < target_val
            and (len(cl_items) <= max_single_cluster_for_val or (not val_clusters and remaining_after >= 1))
        ):
            val_clusters.append((cl_key, cl_items))
            val_count += len(cl_items)
            covered_val_cats.update(cl_cats)
        else:
            train_clusters.append((cl_key, cl_items))
            for cat in cl_cats:
                kept_train_cats[cat] += 1

    if not val_clusters and len(train_clusters) >= 2:
        smallest_idx = min(range(len(train_clusters)), key=lambda i: len(train_clusters[i][1]))
        val_clusters.append(train_clusters.pop(smallest_idx))

    train_items = [it for _, cl in train_clusters for it in cl]
    val_items = [it for _, cl in val_clusters for it in cl]
    rng.shuffle(train_items)
    rng.shuffle(val_items)
    return train_items, val_items


# ---------------------------------------------------------------------------
# Strict JSON Schema Validation & Final ChatML Record Formatting
# ---------------------------------------------------------------------------


def validate_assistant_json(
    raw_json: str,
    available_eids: set[str] | None = None,
    oracle_eids: set[str] | None = None,
    distractor_eids: set[str] | None = None,
) -> dict[str, Any]:
    """Validates an assistant response against ``LEGAL_ANSWER_JSON_SCHEMA`` and RAFT invariants."""
    parsed = json.loads(raw_json)
    if not isinstance(parsed, dict):
        raise ValueError("Assistant target must be a JSON object.")

    jsonschema.validate(instance=parsed, schema=LEGAL_ANSWER_JSON_SCHEMA)
    jsonschema.validate(instance=parsed, schema=STRICT_LEGAL_ANSWER_JSON_SCHEMA)

    answer = parsed["answer"]
    if '"' in answer:
        raise ValueError("Straight double quote found inside 'answer' string value.")
    if re.search(r"\bĐiều\s+\d+", answer, re.IGNORECASE):
        raise ValueError(f"Raw 'Điều X' citation leaked into RAFT answer: {answer[:140]!r}")

    clar_q = parsed["clarification_question"]
    if parsed["needs_clarification"]:
        if not isinstance(clar_q, str) or not clar_q.strip():
            raise ValueError("needs_clarification=True requires a non-empty clarification_question.")
        if '"' in clar_q:
            raise ValueError("Straight double quote found inside 'clarification_question'.")
    elif clar_q is not None:
        raise ValueError("needs_clarification=False requires clarification_question=None.")

    all_cited: set[str] = set()
    for m in re.finditer(r"\[\s*(E\d+)\s*\]", answer):
        all_cited.add(m.group(1))

    findings = parsed["findings"]
    if parsed["out_of_scope"] and findings:
        raise ValueError("out_of_scope=True must have empty findings list [].")

    for finding in findings:
        for field_name in ("issue", "conclusion"):
            val = finding[field_name]
            if '"' in val:
                raise ValueError(f"Straight double quote found inside findings[].{field_name}.")
            if re.search(r"\bĐiều\s+\d+", val, re.IGNORECASE):
                raise ValueError(f"Raw 'Điều X' leaked into findings[].{field_name}: {val!r}")
        for m in re.finditer(r"\[\s*(E\d+)\s*\]", finding["conclusion"]):
            all_cited.add(m.group(1))
        for eid in finding["evidence_ids"]:
            if not re.fullmatch(r"E\d+", eid):
                raise ValueError(f"Invalid evidence_id format: {eid!r}")
            all_cited.add(eid)

    if available_eids is not None and not all_cited.issubset(available_eids):
        diff = sorted(all_cited - available_eids)
        raise ValueError(f"Cited evidence IDs not present in [LEGAL_CONTEXT]: {diff}")
    if distractor_eids is not None and not all_cited.isdisjoint(distractor_eids):
        leaked = sorted(all_cited & distractor_eids)
        raise ValueError(f"Distractor evidence IDs leaked into assistant target: {leaked}")
    if oracle_eids is not None and not parsed["out_of_scope"]:
        if oracle_eids and not all_cited and (not parsed["needs_clarification"] or findings):
            raise ValueError("Non-OOS example with oracle chunks must cite at least one oracle [E#].")
        if not all_cited.issubset(oracle_eids):
            extra = sorted(all_cited - oracle_eids)
            raise ValueError(f"Assistant cited non-oracle evidence IDs: {extra}")

    return parsed


def format_raft_chatml_record(
    item: RawRAFTItem,
    split: str,
    corpus_index: CorpusIndex,
    seed: int = 42,
    num_distractors: int = 4,
    forbidden_distractor_articles: set[tuple[str, str]] | None = None,
    max_context_chars: int = RAG_MAX_CONTEXT_CHARS,
) -> dict[str, Any]:
    """Materializes a single ``RawRAFTItem`` into a validated RAFT ChatML JSONL record."""
    item_rng = random.Random(f"{seed}:{split}:{item.record_id}")

    actual_distractor_target = (
        num_distractors
        if (not item.out_of_scope or item.include_distractors_when_oos)
        else 0
    )
    distractors = select_hard_negative_distractors(
        corpus_index=corpus_index,
        oracle_articles=item.oracle_articles,
        query_text=item.question,
        rng=item_rng,
        num_distractors=actual_distractor_target,
        forbidden_articles=forbidden_distractor_articles,
    )

    assembled = assemble_raft_context(
        oracle_chunks=item.oracle_chunks,
        distractor_chunks=distractors,
        corpus_index=corpus_index,
        rng=item_rng,
        max_context_chars=max_context_chars,
    )
    missing_declared = [key for key in item.source_metadata.get("required_source_references", [])
                        if key not in assembled.reference_to_eids]
    if missing_declared:
        raise RAFTSourceError(f"missing_declared_source_provision: {', '.join(missing_declared)}")

    user_content = build_user_prompt(
        query=item.question,
        context_str=assembled.context_str,
        needs_clarification_hint=bool(item.clarification_hint),
        clarification_reason_hint=item.clarification_hint,
    )

    if item.reviewed_target is not None:
        assistant_payload = bind_target(item.reviewed_target, {
            cid: assembled.chunk_to_eid[cid] for cid in assembled.oracle_chunk_ids
        })
    elif item.out_of_scope:
        assistant_payload: dict[str, Any] = {
            "answer": _clean_prose_forbidden_terms(item.raw_answer),
            "findings": [],
            "needs_clarification": False,
            "clarification_question": None,
            "out_of_scope": True,
        }
    elif item.needs_clarification and item.source_metadata.get("clarification_basis") == "missing_user_inputs":
        # Asking for missing user facts is not a statutory finding. An arbitrary
        # retrieved deadline or manager-only rule must not become its citation.
        assistant_payload = {
            "answer": _clean_prose_forbidden_terms(item.raw_answer),
            "findings": [],
            "needs_clarification": True,
            "clarification_question": item.clarification_question,
            "out_of_scope": False,
        }
    else:
        all_eids_tag = " ".join(f"[{eid}]" for eid in assembled.oracle_eids)
        reviewed_answer = bind_reviewed_claims(item.raw_answer, {
            cid: assembled.chunk_to_eid[cid] for cid in assembled.oracle_chunk_ids
        })

        if "[E_PRIMARY]" in reviewed_answer:
            ans_seed = reviewed_answer.replace("[E_PRIMARY]", all_eids_tag)
            answer_text = convert_prose_to_raft_citations(
                ans_seed, assembled.oracle_eids, assembled.article_to_eids, assembled.reference_to_eids
            )
        else:
            answer_text = _enrich_answer_from_oracle(
                question=item.question,
                raw_answer=reviewed_answer,
                oracle_chunks=item.oracle_chunks,
                oracle_eids=assembled.oracle_eids,
                article_to_eids=assembled.article_to_eids,
                reference_to_eids=assembled.reference_to_eids,
            )

        if item.raw_conclusion and "[E_PRIMARY]" in item.raw_conclusion:
            conc_seed = item.raw_conclusion.replace("[E_PRIMARY]", all_eids_tag)
            conclusion_text = convert_prose_to_raft_citations(
                conc_seed, assembled.oracle_eids, assembled.article_to_eids, assembled.reference_to_eids
            )
        elif item.raw_conclusion:
            conclusion_text = convert_prose_to_raft_citations(
                item.raw_conclusion, assembled.oracle_eids, assembled.article_to_eids, assembled.reference_to_eids
            )
        else:
            conclusion_text = _build_concise_conclusion(answer_text, assembled.oracle_eids)

        clar_q = (
            sanitize_json_string_quotes(item.clarification_question.strip())
            if item.needs_clarification and item.clarification_question
            else None
        )

        assistant_payload = {
            "answer": answer_text,
            "findings": [
                {
                    "issue_id": "issue_1",
                    "issue": _clean_prose_forbidden_terms(item.issue_title),
                    "conclusion": conclusion_text,
                    "evidence_ids": list(assembled.oracle_eids),
                }
            ],
            "needs_clarification": bool(item.needs_clarification),
            "clarification_question": clar_q,
            "out_of_scope": False,
        }

    assistant_json = json.dumps(assistant_payload, ensure_ascii=False)
    available_eids = {b.evidence_id for b in assembled.evidence_blocks}
    validate_assistant_json(
        assistant_json,
        available_eids=available_eids,
        oracle_eids=set(assembled.oracle_eids),
        distractor_eids=set(assembled.distractor_eids),
    )

    return {
        "id": item.record_id,
        "category": item.category,
        "messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": user_content},
            {"role": "assistant", "content": assistant_json},
        ],
        "metadata": {
            "split": split,
            "category": item.category,
            "primary_group": item.primary_group_key,
            "primary_doc_id": item.primary_doc_id,
            "primary_article_number": item.primary_article_number,
            "oracle_articles": [f"{d}#{a}" for d, a in item.oracle_articles],
            "oracle_chunk_ids": assembled.oracle_chunk_ids,
            "distractor_chunk_ids": assembled.distractor_chunk_ids,
            "oracle_evidence_ids": assembled.oracle_eids,
            "distractor_evidence_ids": assembled.distractor_eids,
            "total_evidence_blocks": len(assembled.evidence_blocks),
            **item.source_metadata,
        },
    }


def load_qa_items(
    qa_rows: Sequence[dict[str, Any]],
    corpus_index: CorpusIndex,
    anchors_by_sheet_row: dict[int, dict[str, Any]] | None = None,
) -> list[RawRAFTItem]:
    """Converts verified Q&A rows into ``RawRAFTItem`` specifications."""
    items: list[RawRAFTItem] = []
    anchors_map = anchors_by_sheet_row or {}

    for idx, row in enumerate(qa_rows, 1):
        question = str(row.get("question") or "").strip()
        answer = str(row.get("answer") or "").strip()
        source = str(row.get("source") or "").strip()
        if not question or not answer:
            continue

        sheet_row = row.get("sheet_row")
        anchor_entry = anchors_map.get(int(sheet_row)) if sheet_row is not None and str(sheet_row).isdigit() else None
        fallback_anchors: list[dict[str, Any]] = []
        if isinstance(row.get("law_anchors"), list):
            fallback_anchors.extend(row["law_anchors"])
        if anchor_entry and isinstance(anchor_entry.get("law_anchors"), list):
            fallback_anchors.extend(anchor_entry["law_anchors"])

        reviewed_cids: list[str] = []
        if isinstance(row.get("reviewed_chunk_ids"), list):
            reviewed_cids.extend(str(x) for x in row["reviewed_chunk_ids"])
        if anchor_entry and isinstance(anchor_entry.get("reviewed_chunk_ids"), list):
            reviewed_cids.extend(str(x) for x in anchor_entry["reviewed_chunk_ids"])

        reviewed_claims = row.get("reviewed_answer_segments")
        reviewed_target = row.get("reviewed_target_template")
        if reviewed_target is not None:
            validate_binding(row, corpus_index.by_id)
            reviewed_cids = list(row["reviewed_chunk_ids"])
            answer = reviewed_target["answer"]
        elif reviewed_claims:
            plain_answer = " ".join(str(segment["text"]).strip() for segment in reviewed_claims)
            if _normalize_text(plain_answer) != _normalize_text(answer):
                raise RAFTSourceError(f"reviewed_claim_text_mismatch: {sheet_row}")
            reviewed_cids = list(dict.fromkeys(
                str(cid) for segment in reviewed_claims for cid in segment["chunk_ids"]
            ))
            if not reviewed_cids or any(not segment["chunk_ids"] for segment in reviewed_claims):
                raise RAFTSourceError(f"reviewed_claim_without_source: {sheet_row}")
            answer = "\n\n".join(
                str(segment["text"]).strip() + " " + " ".join(
                    f"[SOURCE:{cid}]" for cid in segment["chunk_ids"]
                ) for segment in reviewed_claims
            )

        # Old broad anchors must not reintroduce rejected sources or article leakage.
        has_reviewed_binding = reviewed_target is not None or bool(reviewed_claims)
        refs = [] if has_reviewed_binding else parse_statutory_references(
            source, corpus_index, fallback_anchors=fallback_anchors)
        oracles = select_oracle_chunks(
            refs=refs,
            corpus_index=corpus_index,
            query_and_answer_text=f"{question} {answer}",
            reviewed_chunk_ids=reviewed_cids,
            max_oracle_chunks=len(reviewed_cids) if has_reviewed_binding else 3,
        )
        if not oracles:
            continue

        oracle_articles: list[tuple[str, str]] = []
        for ch in oracles:
            pair = (str(ch.get("doc_id") or ""), str(ch.get("article_number") or "").strip())
            if pair[0] and pair[1] and pair not in oracle_articles:
                oracle_articles.append(pair)
        for ref in refs:
            pair = (ref.doc_id, ref.article_number)
            if pair not in oracle_articles:
                oracle_articles.append(pair)

        primary_doc_id, primary_art = oracle_articles[0]
        rec_id = f"raft_national_qa_{sheet_row if sheet_row is not None else idx}"
        items.append(
            RawRAFTItem(
                record_id=rec_id,
                category="qa_grounded",
                question=question,
                primary_doc_id=primary_doc_id,
                primary_article_number=primary_art,
                oracle_chunks=oracles,
                oracle_articles=oracle_articles,
                raw_answer=answer,
                issue_title=_derive_issue_title(question, oracles),
                raw_conclusion="",
                reviewed_target=reviewed_target,
                source_metadata={
                    "sheet_row": sheet_row, "source": "labor_qa_corrected",
                    **({"required_source_references": [
                        f"{ref.doc_id}#{ref.article_number}#{clause}" + (f"#{point}" if point else "")
                        for ref in refs for clause in ref.clauses for point in (ref.points or ("",))
                    ]} if not has_reviewed_binding else {}),
                    **({"reviewed_claim_sources": [segment["chunk_ids"] for segment in reviewed_claims]}
                       if reviewed_claims else {}),
                    **({"semantic_review_origin": row["semantic_review_origin"],
                        "reviewed_input_sha256": row["reviewed_input_sha256"]}
                       if reviewed_target is not None else {}),
                },
            )
        )

    return items


def build_raft_dataset(
    corpus_path: Path | None = PRODUCTION_CORPUS_PATH,
    qa_path: Path | None = DEFAULT_QA_PATH,
    anchors_path: Path | None = DEFAULT_ANCHORS_PATH,
    output_dir: Path | None = None,
    corpus_chunks: Sequence[dict[str, Any]] | None = None,
    qa_rows: Sequence[dict[str, Any]] | None = None,
    val_ratio: float = 0.12,
    num_distractors: int = 4,
    seed: int = 42,
    include_synthetic_skills: bool = True,
    max_context_chars: int = RAG_MAX_CONTEXT_CHARS,
    preserve_splits_from: Path | None = None,
) -> RAFTDatasetBuildResult:
    """Builds and validates deterministic RAFT ``train`` and ``val`` datasets."""
    if corpus_chunks is not None:
        corpus_index = CorpusIndex(corpus_chunks)
    else:
        if corpus_path is None:
            raise ValueError("Either corpus_path or corpus_chunks must be provided.")
        corpus_index = CorpusIndex.from_jsonl(Path(corpus_path))

    if qa_rows is not None:
        loaded_qa_rows = list(qa_rows)
        anchors_by_row: dict[int, dict[str, Any]] = {}
    else:
        if qa_path is None:
            raise ValueError("Either qa_path or qa_rows must be provided.")
        qa_file = Path(qa_path)
        _guard_path_not_benchmark(qa_file)
        with qa_file.open("r", encoding="utf-8") as handle:
            loaded_qa_rows = [json.loads(line) for line in handle if line.strip()]

        anchors_by_row = {}
        if anchors_path is not None:
            anc_file = Path(anchors_path)
            _guard_path_not_benchmark(anc_file)
            if anc_file.is_file():
                with anc_file.open("r", encoding="utf-8") as handle:
                    for line in handle:
                        if line.strip():
                            obj = json.loads(line)
                            if "sheet_row" in obj and str(obj["sheet_row"]).isdigit():
                                anchors_by_row[int(obj["sheet_row"])] = obj

    # Quarantined annotations are retained for audit, never used as training truth.
    eligible_qa_rows = [row for row in loaded_qa_rows if row.get("training_eligible", True)
                       and row.get("review_status") != "requires_cross_domain_evidence"]
    all_items: list[RawRAFTItem] = load_qa_items(
        qa_rows=eligible_qa_rows,
        corpus_index=corpus_index,
        anchors_by_sheet_row=anchors_by_row,
    )

    if include_synthetic_skills:
        all_items.extend(generate_false_premise_specs(corpus_index))
        all_items.extend(generate_missing_input_clarification_specs(corpus_index))
        all_items.extend(generate_out_of_scope_specs(corpus_index))

    preserved_split_hashes: dict[str, str] = {}
    if preserve_splits_from is None:
        train_items, val_items = split_by_article_group(all_items, val_ratio=val_ratio, seed=seed)
    else:
        _guard_path_not_benchmark(preserve_splits_from)
        assignments: dict[str, str] = {}
        for split in ("train", "val"):
            split_file = preserve_splits_from / f"vietlabor_raft_{split}.jsonl"
            data = split_file.read_bytes()
            preserved_split_hashes[split] = hashlib.sha256(data).hexdigest()
            for line in data.decode("utf-8").splitlines():
                record = json.loads(line)
                if record["id"] in assignments:
                    raise ValueError(f"Duplicate frozen record: {record['id']}")
                assignments[record["id"]] = split
        missing = [item.record_id for item in all_items if item.record_id not in assignments]
        if missing:
            raise ValueError(f"No frozen split assignment: {missing}")
        train_items = [item for item in all_items if assignments[item.record_id] == "train"]
        val_items = [item for item in all_items if assignments[item.record_id] == "val"]

    # Enforce zero primary-group leakage invariant immediately
    train_groups = {it.primary_group for it in train_items}
    val_groups = {it.primary_group for it in val_items}
    overlap = train_groups & val_groups
    if overlap:
        raise RuntimeError(f"Group split bug: article leakage detected across train/val: {sorted(overlap)}")

    train_oracle_arts = {art for it in train_items for art in it.oracle_articles}
    val_oracle_arts = {art for it in val_items for art in it.oracle_articles}
    if train_oracle_arts & val_oracle_arts:
        raise ValueError(f"Oracle article leakage: {sorted(train_oracle_arts & val_oracle_arts)}")

    quarantined: list[dict[str, Any]] = []

    def format_split(items: Sequence[RawRAFTItem], split: str,
                     forbidden: set[tuple[str, str]]) -> list[dict[str, Any]]:
        records = []
        for item in items:
            try:
                records.append(format_raft_chatml_record(
                    item=item, split=split, corpus_index=corpus_index,
                    seed=seed, num_distractors=num_distractors,
                    forbidden_distractor_articles=forbidden,
                    max_context_chars=max_context_chars,
                ))
            except RAFTSourceError as exc:
                quarantined.append({
                    "id": item.record_id, "split": split, "reason": str(exc),
                    "question": item.question, "raw_answer": item.raw_answer,
                    "oracle_chunk_ids": [row["chunk_id"] for row in item.oracle_chunks],
                    "oracle_articles": [f"{doc}#{art}" for doc, art in item.oracle_articles],
                })
        return records

    train_records = format_split(train_items, "train", val_oracle_arts)
    val_records = format_split(val_items, "val", train_oracle_arts)

    def _category_breakdown(records: Sequence[dict[str, Any]]) -> dict[str, int]:
        counts: dict[str, int] = defaultdict(int)
        for rec in records:
            counts[str(rec.get("category") or "unknown")] += 1
        return dict(sorted(counts.items()))

    manifest: dict[str, Any] = {
        "format": "vietlabor_raft_chatml_v1",
        "seed": seed,
        "val_ratio_requested": val_ratio,
        "num_distractors": num_distractors,
        "max_context_chars": max_context_chars,
        "total_records": len(train_records) + len(val_records),
        "candidate_records": len(all_items),
        "quarantined_count": len(quarantined),
        "semantic_review_complete": False,
        "preserved_split_sha256": preserved_split_hashes,
        "train_count": len(train_records),
        "val_count": len(val_records),
        "train_primary_groups": len(train_groups),
        "val_primary_groups": len(val_groups),
        "primary_group_overlap": len(overlap),
        "oracle_article_overlap": len(train_oracle_arts & val_oracle_arts),
        "train_categories": _category_breakdown(train_records),
        "val_categories": _category_breakdown(val_records),
        "benchmark_contamination_guard": list(FORBIDDEN_BENCHMARK_SUBSTRINGS),
    }

    if output_dir is not None:
        out_path = Path(output_dir)
        _guard_path_not_benchmark(out_path)
        out_path.mkdir(parents=True, exist_ok=True)
        train_file = out_path / "vietlabor_raft_train.jsonl"
        val_file = out_path / "vietlabor_raft_val.jsonl"
        manifest_file = out_path / "vietlabor_raft_manifest.json"
        if any(path.exists() for path in (train_file, val_file, manifest_file)):
            raise FileExistsError("Use a new output directory; never overwrite a frozen dataset.")

        with train_file.open("w", encoding="utf-8") as handle:
            for rec in train_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        with val_file.open("w", encoding="utf-8") as handle:
            for rec in val_records:
                handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
        manifest["files"] = {
            "train": str(train_file),
            "val": str(val_file),
        }
        manifest_file.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (out_path / "raft_source_quarantine.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in quarantined), encoding="utf-8"
        )

    return RAFTDatasetBuildResult(
        train_records=train_records,
        val_records=val_records,
        manifest=manifest,
        quarantine_records=quarantined,
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--corpus", type=Path, default=PRODUCTION_CORPUS_PATH, help="Path to legal_documents_v3.jsonl")
    parser.add_argument("--qa-file", type=Path, default=DEFAULT_QA_PATH, help="QA inputs with fingerprinted reviewed target bindings")
    parser.add_argument("--anchors-file", type=Path, default=DEFAULT_ANCHORS_PATH, help="Optional qa_question_anchors.jsonl")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT_DIR, help="Output directory for RAFT train/val JSONL")
    parser.add_argument("--val-ratio", type=float, default=0.12, help="Target validation split ratio (by article group)")
    parser.add_argument("--num-distractors", type=int, default=4, help="Hard-negative distractor chunks per example")
    parser.add_argument("--max-context-chars", type=int, default=RAG_MAX_CONTEXT_CHARS, help="Max [LEGAL_CONTEXT] char budget")
    parser.add_argument("--seed", type=int, default=42, help="Deterministic RNG seed")
    parser.add_argument("--no-synthetic-skills", action="store_true", help="Disable synthetic skill generators")
    parser.add_argument("--dry-run", action="store_true", help="Validate and build in memory without writing files")
    parser.add_argument("--preserve-splits-from", type=Path, help="Keep existing record assignments; reject article leakage")
    args = parser.parse_args(argv)

    result = build_raft_dataset(
        corpus_path=args.corpus,
        qa_path=args.qa_file,
        anchors_path=args.anchors_file,
        output_dir=None if args.dry_run else args.output_dir,
        val_ratio=args.val_ratio,
        num_distractors=args.num_distractors,
        seed=args.seed,
        include_synthetic_skills=not args.no_synthetic_skills,
        max_context_chars=args.max_context_chars,
        preserve_splits_from=args.preserve_splits_from,
    )

    m = result.manifest
    print(
        f"RAFT dataset built successfully: total={m['total_records']} "
        f"train={m['train_count']} val={m['val_count']} "
        f"primary_overlap={m['primary_group_overlap']} oracle_overlap={m['oracle_article_overlap']}"
    )
    print(f"  Train categories: {m['train_categories']}")
    print(f"  Val categories:   {m['val_categories']}")
    if "files" in m:
        print(f"  Train file: {m['files']['train']}")
        print(f"  Val file:   {m['files']['val']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
