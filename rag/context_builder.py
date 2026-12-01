# -*- coding: utf-8 -*-
"""
VietLabor AI - Statutory Context Builder (Phase 5D)
Assembles compact, hierarchically enriched legal evidence blocks labeled with
temporary evidence IDs ([E1], [E2], ...) for the LLM.
Eliminates context omission, dilutive redundant text, and raw chunk-ID hallucination.
"""
from __future__ import annotations

import json
import logging
import re
from dataclasses import dataclass, field
from functools import lru_cache
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple

from config.settings import PRODUCTION_CORPUS_PATH, PROJECT_ROOT
from ingestion.cleaner import strip_gazette_signature_details
from rag.benefit_evidence import index_benefit_headings
from rag.birth_leave_intent import maternity_return_timing
from rag.evidence_mapper import (
    EvidenceBlock,
    EvidenceMapper,
    parse_statutory_num,
    statutory_sort_key,
)
from rag.legal_time import EventTime, assess_source, query_event_time, resolve_source_version
from rag.statutory_reference import definition_head, index_article_titles

logger = logging.getLogger(__name__)


@dataclass
class FormattedContext:
    """Encapsulates the assembled prompt context and metadata registry."""
    prompt_context: str
    available_chunk_ids: Set[str]
    chunk_metadata_registry: Dict[str, Dict[str, Any]]
    total_chunks_in_context: int
    grouped_articles_count: int
    evidence_blocks: List[EvidenceBlock] = field(default_factory=list)
    evidence_mapper: EvidenceMapper = field(default_factory=EvidenceMapper)


class ContextBuilder:
    """Builds compact statutory evidence blocks with temporary Evidence IDs."""

    _corpus_cache: Optional[Dict[str, Any]] = None

    def __init__(
        self,
        max_context_chars: int = 12000,
        max_chunks: int = 10,
        max_per_issue_blocks: int = 4,
        corpus_path: Optional[str] = None,
    ):
        self.max_context_chars = max_context_chars
        self.max_chunks = max_chunks
        self.max_per_issue_blocks = max_per_issue_blocks
        path = Path(corpus_path) if corpus_path is not None else PRODUCTION_CORPUS_PATH
        self.corpus_path = str((path if path.is_absolute() else PROJECT_ROOT / path).resolve())
        self._ensure_corpus_loaded()

    def _ensure_corpus_loaded(self) -> None:
        """Loads canonical legal documents corpus for hierarchy completion and statutory bridges."""
        path = Path(self.corpus_path)
        if not path.is_file():
            self.corpus_revision = (str(path), 0, 0)
            self._corpus_cache = {"by_id": {}, "by_article": {}, "by_clause": {}, "clause_parent": {}}
            return
        stat = path.stat()
        self.corpus_revision = (str(path), stat.st_mtime_ns, stat.st_size)
        self._corpus_cache = self._load_corpus(str(path), stat.st_mtime_ns, stat.st_size)

    def refresh_corpus_revision(self) -> Tuple[Any, ...]:
        """Re-stat corpus file so live updates reload cache and invalidate AnswerCache."""
        self._ensure_corpus_loaded()
        return self.corpus_revision

    @staticmethod
    @lru_cache(maxsize=8)
    def _load_corpus(corpus_path: str, mtime_ns: int, size: int) -> Dict[str, Any]:
        corpus_file = Path(corpus_path)
        by_id: Dict[str, Dict[str, Any]] = {}
        by_article: Dict[Tuple[str, str], List[Dict[str, Any]]] = {}
        by_clause: Dict[Tuple[str, str, str], List[Dict[str, Any]]] = {}
        clause_parent: Dict[Tuple[str, str, str], Dict[str, Any]] = {}
        definitions: dict[str, list[str]] = {}
        choice_clauses: list[dict] = []

        try:
            with open(corpus_file, "r", encoding="utf-8") as f:
                for line in f:
                    if not line.strip():
                        continue
                    item = json.loads(line)
                    cid = item.get("chunk_id", "")
                    doc_id = item.get("doc_id", "")
                    art_num = str(item.get("article_number") or "").strip()
                    cl_num = str(item.get("clause_number") or "").strip()
                    pt = str(item.get("point") or "").strip()

                    by_id[cid] = item
                    if art_num and not item.get("scope_excluded"):
                        defined = definition_head(item.get("content") or "")
                        if defined:
                            definitions.setdefault(defined[0], []).append(cid)
                        body = item.get("content") or ""
                        if "được lựa chọn" in body and " hoặc " in body and len(body) <= 700:
                            choice_clauses.append(item)

                    if doc_id and art_num:
                        art_key = (doc_id, art_num)
                        if art_key not in by_article:
                            by_article[art_key] = []
                        by_article[art_key].append(item)

                        if cl_num:
                            cl_key = (doc_id, art_num, cl_num)
                            if cl_key not in by_clause:
                                by_clause[cl_key] = []
                            by_clause[cl_key].append(item)

                            if not pt:
                                clause_parent[cl_key] = item

            return {
                "by_id": by_id,
                "by_article": by_article,
                "by_clause": by_clause,
                "clause_parent": clause_parent,
                "benefit_headings": index_benefit_headings(by_id.values()),
                "definitions": definitions,
                "article_titles": index_article_titles(by_id.values()),
                "choice_clauses": choice_clauses,
            }
        except Exception as e:
            logger.error(f"Error loading corpus in ContextBuilder: {e}")
            return {"by_id": {}, "by_article": {}, "by_clause": {}, "clause_parent": {}}

    def _get_chunk_by_id(self, chunk_id: str) -> Optional[Dict[str, Any]]:
        cache = self._corpus_cache or {}
        return cache.get("by_id", {}).get(chunk_id)

    def _get_clause_parent(self, doc_id: str, art_num: str, cl_num: str) -> Optional[Dict[str, Any]]:
        cache = self._corpus_cache or {}
        return cache.get("clause_parent", {}).get((doc_id, str(art_num), str(cl_num)))

    def _create_compact_evidence_block(
        self,
        chunk: Dict[str, Any],
        evidence_idx: int,
        issue_id: Optional[str] = None,
        event_time: Optional[EventTime] = None,
    ) -> EvidenceBlock:
        """Converts a raw chunk into a self-contained, compact statutory evidence block."""
        cid = chunk.get("chunk_id", "")
        meta = chunk.get("metadata") or chunk

        doc_id = meta.get("doc_id", "")
        doc_no = meta.get("document_no") or meta.get("doc_id", "")
        doc_title = meta.get("doc_title") or meta.get("document_title") or doc_no
        art_num = meta.get("article_number")
        art_title = meta.get("article_title", "")
        cl_num = meta.get("clause_number")
        pt = meta.get("point")
        official_src = meta.get("official_source") or meta.get("source_url")
        p_start = meta.get("source_page_start")

        # Compact content assembly:
        # If chunk is a Point (e.g. Điều 35 Khoản 1 Điểm b), attach parent Clause lead-in text directly
        raw_content = chunk.get("content", "").strip()
        unified_content = raw_content
        source_ids = [cid]
        def applicable(row):
            return resolve_source_version(row, event_time, self._get_chunk_by_id) if row and event_time else row

        def applicable_group(rows) -> list[dict]:
            versions = []
            for row in rows:
                selected = applicable(row)
                if not selected:
                    return []
                versions.append(selected)
            return versions

        if not cl_num and art_num and doc_id and raw_content.endswith(":"):
            # Article-level lead-ins (e.g. probation, dismissal) are not a
            # complete rule until all their numbered clauses are included.
            rows = (self._corpus_cache or {}).get('by_article', {}).get((doc_id, str(art_num)), [])
            clauses = sorted((row for row in rows if row.get('clause_number') and not row.get('point')),
                             key=lambda row: statutory_sort_key(row.get('clause_number')))
            versions = applicable_group(clauses)
            if versions:
                children_blocks = [self._create_compact_evidence_block(row, evidence_idx, issue_id, event_time)
                                   for row in versions]
                if all(b.content and not b.content.endswith(":") for b in children_blocks):
                    unified_content = '\n'.join([raw_content, *(b.content for b in children_blocks)])
                    source_ids.extend(key for b in children_blocks for key in b.source_chunk_ids)
        elif pt and cl_num and art_num and doc_id:
            # Some decrees nest d1), d2) inside d), all stored as separate points.
            # A heading alone omits its exceptions; a nested point alone loses its condition.
            group = re.fullmatch(r"([a-zđ])(\d*)", str(pt))
            if group and (group[2] or raw_content.endswith(":")):
                clause_rows = (self._corpus_cache or {}).get("by_clause", {}).get((doc_id, str(art_num), str(cl_num)), [])
                if group[2]:
                    heading = next((r for r in clause_rows if r.get("point") == group[1]), None)
                    if heading and heading["content"].strip().endswith(":"):
                        version = applicable(heading)
                        if version:
                            unified_content = version["content"].strip() + "\n" + raw_content
                            source_ids.insert(0, version["chunk_id"])
                else:
                    children = sorted((r for r in clause_rows if re.fullmatch(
                        re.escape(group[1]) + r"\d+", str(r.get("point") or ""))),
                        key=lambda r: int(r["point"][1:]))
                    versions = applicable_group(children)
                    if versions:
                        unified_content = "\n".join([raw_content, *(r["content"].strip() for r in versions)])
                        source_ids.extend(r["chunk_id"] for r in versions)
            parent_chunk = self._get_clause_parent(doc_id, str(art_num), str(cl_num))
            if parent_chunk:
                version = applicable(parent_chunk)
                parent_text = (version or {}).get("content", "").strip()
                # A reviewed point can remain applicable when a sibling changes
                # and the complete parent no longer applies. Keep the verified
                # point on its own in that case.
                if version and parent_text and unified_content and not unified_content.startswith(parent_text[:30]):
                    unified_content = f"{parent_text}\n{unified_content}"
                    source_ids.insert(0, version["chunk_id"])
        elif cl_num and art_num and doc_id and raw_content.endswith(":"):
            # A clause lead-in is incomplete without its enumerated points.
            # Keep them under the cited clause, within the normal character
            # budget, instead of making the model invent the missing list.
            cache = self._corpus_cache or {}
            children = cache.get("by_clause", {}).get((doc_id, str(art_num), str(cl_num)), [])
            points = [
                child for child in children
                if (child.get("metadata") or child).get("point")
            ]
            points.sort(key=lambda child: str((child.get("metadata") or child).get("point")).replace("đ", "d~"))
            versions = applicable_group(points)
            if versions:
                texts = [str(child.get("content") or "").strip() for child in versions]
                unified_content = "\n".join(dict.fromkeys([raw_content] + [text for text in texts if text]))
                source_ids.extend(child["chunk_id"] for child in versions if child.get("content", "").strip())

        return EvidenceBlock(
            evidence_id=f"E{evidence_idx}",
            chunk_id=cid,
            document_no=doc_no,
            document_title=doc_title,
            article_number=parse_statutory_num(art_num),
            article_title=art_title,
            clause_number=parse_statutory_num(cl_num),
            point=pt,
            content=strip_gazette_signature_details(unified_content),
            source_url=official_src,
            page_number=int(p_start) if p_start is not None and str(p_start).isdigit() else None,
            issue_id=issue_id,
            source_chunk_ids=tuple(dict.fromkeys(source_ids)),
        )

    def build_context(
        self,
        retrieved_chunks: List[Dict[str, Any]],
        multi_issue_candidates: Optional[Dict[str, List[Dict[str, Any]]]] = None,
        enforce_statutory_bridge: bool = True,
        expand_siblings: bool = False,
        allow_repealed: bool = False,
        query: str = "",
        priority_chunk_ids: Optional[List[Tuple[str, Optional[str]]]] = None,
        issue_queries: Optional[Dict[str, str]] = None,
        require_corpus_match: bool = False,
    ) -> FormattedContext:
        """Builds organized, compact legal evidence blocks labeled [E1], [E2], ...
        
        Args:
            retrieved_chunks: Global candidate chunks.
            multi_issue_candidates: Optional mapping from issue_id -> candidate chunks for compound queries.
            enforce_statutory_bridge: When True, ensures delegating bridges (e.g. Điều 35k1d BLLĐ for Điều 7 NĐ 145) are attached.
            expand_siblings: When True, expands sibling points under the same statutory clause.
            query: Original question text (used only to guard topic-specific bridges).
            priority_chunk_ids: (chunk_id, owner_issue_id) pairs from the statutory
                constraint engine. They are placed first so protective provisions
                always survive the context budget.
        """
        self._ensure_corpus_loaded()
        priority_set: Set[str] = {cid for cid, _ in (priority_chunk_ids or [])}
        query_lc = (query or "").lower()

        @lru_cache(maxsize=None)
        def allows_contract_bridge(owner):
            from rag.service_contract_vs_labor_contract import asks_about_contract_formation
            wording = (issue_queries or {}).get(owner, query)
            return not wording or asks_about_contract_formation(wording)

        if not retrieved_chunks and not multi_issue_candidates and not priority_chunk_ids:
            return FormattedContext(
                prompt_context="[KHÔNG CÓ DỮ LIỆU PHÁP LUẬT NÀO ĐƯỢC TRUY XUẤT]",
                available_chunk_ids=set(),
                chunk_metadata_registry={},
                total_chunks_in_context=0,
                grouped_articles_count=0,
                evidence_blocks=[],
                evidence_mapper=EvidenceMapper(),
            )

        selected_chunks: List[Tuple[Dict[str, Any], Optional[str]]] = []
        seen_cids: Set[str] = set()

        # 1. Per-issue evidence selection if multi-issue compound query
        # Primary locked/retrieved chunks are ALWAYS inserted BEFORE sibling clauses
        # so sibling completion never evicts primary evidence winners.
        corpus_by_id = (self._corpus_cache or {}).get("by_id", {})
        if multi_issue_candidates:
            primary_ids = {row.get("chunk_id") for rows in multi_issue_candidates.values() for row in rows}
            for issue_id, candidates in multi_issue_candidates.items():
                issue_count = 0
                primary_pool: List[Dict[str, Any]] = []
                sibling_pool: List[Dict[str, Any]] = []
                expanded_art_keys: Set[Tuple[str, str]] = set()
                for c in candidates:
                    primary_pool.append(c)
                    seed_cid = str(c.get("chunk_id") or "")
                    if expand_siblings and seed_cid in corpus_by_id:
                        meta = c.get("metadata") or c
                        doc_id = meta.get("doc_id")
                        art_num = meta.get("article_number")
                        if doc_id and art_num and (doc_id, str(art_num)) not in expanded_art_keys:
                            expanded_art_keys.add((doc_id, str(art_num)))
                            rows = (self._corpus_cache or {}).get("by_article", {}).get((doc_id, str(art_num)), [])
                            clause_sibs = [
                                r for r in rows
                                if r.get("clause_number") and not r.get("point")
                            ]
                            if 1 < len(clause_sibs) <= 8:
                                clause_sibs.sort(key=lambda r: statutory_sort_key(r.get("clause_number")))
                                # A later issue may own this clause as its primary source.
                                sibling_pool.extend(row for row in clause_sibs if row["chunk_id"] not in primary_ids)

                for c in primary_pool + sibling_pool:
                    cid = c.get("chunk_id", "")
                    if cid and cid not in seen_cids:
                        seen_cids.add(cid)
                        selected_chunks.append((c, issue_id))
                        issue_count += 1
                        if issue_count >= self.max_per_issue_blocks:
                            break
        else:
            # Single-issue: lock all primary retrieved chunks first, then fill
            # remaining budget with sibling clauses of selected articles so
            # qualifying/exception clauses on the same article are not omitted.
            # When retrieved_chunks are numbered clauses of a single article (<= 12 clauses,
            # e.g. Điều 154 BLLĐ with 10 clauses k1..k8, k8a, k9), allow completing all clauses
            # of that article without truncating at 8 (still bounded by max_context_chars).
            unique_input_articles = {
                (
                    str((c.get("metadata") or c).get("doc_id") or ""),
                    str((c.get("metadata") or c).get("article_number") or ""),
                )
                for c in retrieved_chunks
                if (c.get("metadata") or c).get("doc_id") and (c.get("metadata") or c).get("article_number")
            }
            single_article_mode = len(unique_input_articles) == 1
            effective_max_chunks = (
                max(self.max_chunks, min(12, len(retrieved_chunks)))
                if single_article_mode
                else self.max_chunks
            )
            for c in retrieved_chunks:
                cid = c.get("chunk_id", "")
                if cid and cid not in seen_cids:
                    seen_cids.add(cid)
                    selected_chunks.append((c, None))
                    if len(selected_chunks) >= effective_max_chunks:
                        break

            if expand_siblings:
                expanded_art_keys_single: Set[Tuple[str, str]] = set()
                for c in list(retrieved_chunks):
                    seed_cid = str(c.get("chunk_id") or "")
                    if seed_cid not in corpus_by_id:
                        continue
                    meta = c.get("metadata") or c
                    doc_id = meta.get("doc_id")
                    art_num = meta.get("article_number")
                    if not (doc_id and art_num):
                        continue
                    art_key = (str(doc_id), str(art_num))
                    if art_key in expanded_art_keys_single:
                        continue
                    expanded_art_keys_single.add(art_key)
                    rows = (self._corpus_cache or {}).get("by_article", {}).get(art_key, [])
                    clause_sibs = [
                        r for r in rows
                        if r.get("clause_number") and not r.get("point")
                    ]
                    sib_cap = 12 if single_article_mode else 8
                    sib_budget = max(effective_max_chunks, min(12, len(clause_sibs))) if single_article_mode else effective_max_chunks
                    if len(selected_chunks) >= sib_budget:
                        break
                    if 1 < len(clause_sibs) <= sib_cap:
                        clause_sibs.sort(key=lambda r: statutory_sort_key(r.get("clause_number")))
                        for sib in clause_sibs:
                            scid = sib.get("chunk_id", "")
                            if scid and scid not in seen_cids:
                                seen_cids.add(scid)
                                selected_chunks.append((sib, None))
                                if len(selected_chunks) >= sib_budget:
                                    break

        # 2. Statutory Bridge & Canonical Provision Pairing:
        # 2a. If Điều 7 NĐ 145 (flight crew) is present, ensure BLLĐ Điều 35k1d is also present!
        if enforce_statutory_bridge:
            has_nd145_d7 = any(
                str((c.get("metadata") or c).get("doc_id", "")) == "ND_145_2020" and
                str((c.get("metadata") or c).get("article_number", "")) == "7"
                for c, _ in selected_chunks
            )
            has_blld_35_1d = any(
                str((c.get("metadata") or c).get("doc_id", "")) == "VBHN_18_2026" and
                str((c.get("metadata") or c).get("article_number", "")) == "35" and
                str((c.get("metadata") or c).get("point", "")).lower() == "d"
                for c, _ in selected_chunks
            )
            if has_nd145_d7 and not has_blld_35_1d:
                bridge_chunk = self._get_chunk_by_id("VBHN_18_2026#d35-k1-d")
                if bridge_chunk:
                    selected_chunks.insert(0, (bridge_chunk, "statutory_bridge"))
                    seen_cids.add("VBHN_18_2026#d35-k1-d")

            # 2b. Vocational training obligations (Điều 6k2c + Điều 60)
            training_resp_issue_id = None
            has_training_resp = False
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                pt_val = str(meta.get("point", "")).lower()
                c_text = str(c.get("content", "")).lower()
                if d_id == "VBHN_18_2026":
                    if (a_num == "6" and pt_val == "c") or a_num == "60" or ("đào tạo" in c_text and a_num in ["6", "60"]):
                        has_training_resp = True
                        if i_id:
                            training_resp_issue_id = i_id
                            break

            if has_training_resp:
                target_iid = training_resp_issue_id or "statutory_bridge"
                training_cids = ["VBHN_18_2026#d6-k2-c", "VBHN_18_2026#d60-k1", "VBHN_18_2026#d60-k2"]
                selected_chunks = [(c, i_id) for c, i_id in selected_chunks if not (i_id == target_iid and c.get("chunk_id") in training_cids)]
                for cid in training_cids:
                    seen_cids.discard(cid)
                canonical_resp_chunks = []
                for cid in training_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_resp_chunks.append((b_chk, target_iid))
                        seen_cids.add(cid)
                selected_chunks.extend(canonical_resp_chunks)

            # 2c. Vocational training contract, commitment & cost refund (Điều 62 + Điều 40k3)
            training_contract_issue_id = None
            has_training_contract = False
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                c_text = str(c.get("content", "")).lower()
                if d_id == "VBHN_18_2026":
                    if a_num == "62" or (a_num == "40" and "đào tạo" in c_text):
                        has_training_contract = True
                        if i_id:
                            training_contract_issue_id = i_id
                            break

            if has_training_contract:
                target_iid = training_contract_issue_id or "statutory_bridge"
                contract_cids = ["VBHN_18_2026#d62-k1", "VBHN_18_2026#d62-k2-c", "VBHN_18_2026#d62-k2-d", "VBHN_18_2026#d62-k3", "VBHN_18_2026#d40-k3"]
                selected_chunks = [(c, i_id) for c, i_id in selected_chunks if not (i_id == target_iid and c.get("chunk_id") in contract_cids)]
                for cid in contract_cids:
                    seen_cids.discard(cid)
                canonical_contract_chunks = []
                for cid in contract_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_contract_chunks.append((b_chk, target_iid))
                        seen_cids.add(cid)
                selected_chunks.extend(canonical_contract_chunks)

            # 2d. Statutory Employee Rights Bridge (VBHN_18_2026#d5-k1 toàn văn 7 điểm)
            rights_issue_id = None
            has_employee_rights = False
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                c_text = str(c.get("content", "")).lower()
                if d_id == "VBHN_18_2026" and a_num == "5":
                    if any(k in c_text for k in ["quyền của người lao động", "có các quyền sau đây", "quyền, nghĩa vụ của người lao động"]):
                        has_employee_rights = True
                        if i_id:
                            rights_issue_id = i_id
                            break

            if has_employee_rights:
                target_iid = rights_issue_id or "statutory_bridge"
                d5_k1_chk = self._get_chunk_by_id("VBHN_18_2026#d5-k1")
                if d5_k1_chk:
                    # Remove partial point chunks of Điều 5 for this issue
                    selected_chunks = [(c, i_id) for c, i_id in selected_chunks if not (i_id == target_iid and (c.get("metadata") or c).get("article_number") in [5, "5"])]
                    selected_chunks.insert(0, (d5_k1_chk, target_iid))
                    seen_cids.add("VBHN_18_2026#d5-k1")

            # 2e. Safety Refusal & Discipline / Monetary Fine Bridge
            safety_issue_id = next((
                i_id for c, i_id in selected_chunks
                if str((c.get("metadata") or c).get("doc_id", "")) == "L_84_2015"
                and str((c.get("metadata") or c).get("article_number", "")) == "6"
                and i_id
            ), None)
            has_safety_refusal = safety_issue_id is not None
            if safety_issue_id:
                # Attach the BLLĐ rights bridge to the issue that actually owns
                # the safety-refusal provision, regardless of question order.
                d5_d_chk = self._get_chunk_by_id("VBHN_18_2026#d5-k1-d")
                if d5_d_chk and not any(c.get("chunk_id") == "VBHN_18_2026#d5-k1-d" and i_id == safety_issue_id for c, i_id in selected_chunks):
                    selected_chunks.insert(0, (d5_d_chk, safety_issue_id))
                    seen_cids.add("VBHN_18_2026#d5-k1-d")

            discipline_issue_id = next((
                i_id for c, i_id in selected_chunks
                if i_id and (
                    str((c.get("metadata") or c).get("article_number", "")) in {"124", "127"}
                    or any(k in str(c.get("content", "")).lower() for k in ["kỷ luật", "khiển trách", "cắt lương", "phạt tiền"])
                )
            ), None)
            if has_safety_refusal and discipline_issue_id:
                target_iid = discipline_issue_id
                discipline_cids = ["VBHN_18_2026#d127-k2", "VBHN_18_2026#d124-k1", "L_84_2015#d6-k1-đ", "L_84_2015#d12-k4"]
                for cid in discipline_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        if not any(c.get("chunk_id") == cid and i_id == target_iid for c, i_id in selected_chunks):
                            selected_chunks.append((b_chk, target_iid))
                            seen_cids.add(cid)

            # 2f. Mandatory Social Insurance Bridge (HĐLĐ >= 1 month)
            mand_ins_issue_id = None
            has_mand_ins = False
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                c_text = str(c.get("content", "")).lower()
                if (d_id == "VBHN_18_2026" and a_num == "168") or (d_id == "VBHN_58_2025" and a_num in ["2", "13"]) or ("đóng bảo hiểm" in c_text and "01 tháng" in c_text):
                    has_mand_ins = True
                    if i_id:
                        mand_ins_issue_id = i_id
                        break

            if has_mand_ins:
                target_iid = mand_ins_issue_id or "statutory_bridge"
                # Hard purge d168-k3 from the entire selected_chunks
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if not (c.get("chunk_id") == "VBHN_18_2026#d168-k3" or ((c.get("metadata") or c).get("doc_id") == "VBHN_18_2026" and str((c.get("metadata") or c).get("article_number")) == "168" and str((c.get("metadata") or c).get("clause_number")) == "3"))
                ]
                seen_cids.discard("VBHN_18_2026#d168-k3")

                mand_cids = ["VBHN_18_2026#d168-k1", "VBHN_58_2025#d2-k1-a", "VBHN_58_2025#d13-k1", "VBHN_58_2025#d13-k4", "ND_283_2026#d44-k3"]
                canonical_mand_chunks = []
                for cid in mand_cids:
                    existing = next((sc[0] for sc in selected_chunks if sc[0].get("chunk_id") == cid), None)
                    b_chk = existing or self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_mand_chunks.append((b_chk, target_iid))
                        seen_cids.add(cid)
                other_chunks = [sc for sc in selected_chunks if sc[1] != target_iid and sc[0].get("chunk_id") not in mand_cids]
                remaining_target = [sc for sc in selected_chunks if sc[1] == target_iid and sc[0].get("chunk_id") not in mand_cids]
                selected_chunks = canonical_mand_chunks + remaining_target + other_chunks

            # 2g. Uninsured Occupational Accident Bridge
            uninsured_issue_id = None
            has_uninsured_acc = False
            for c, i_id in selected_chunks:
                # Must not collide with mand_ins_issue_id if multi-issue exists
                if mand_ins_issue_id and i_id == mand_ins_issue_id and len(set(x[1] for x in selected_chunks if x[1])) > 1:
                    continue
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                c_text = str(c.get("content", "")).lower()
                if (d_id == "L_84_2015" and a_num in ["38", "39"]) or ("không đóng bảo hiểm" in c_text and "tai nạn" in c_text):
                    has_uninsured_acc = True
                    if i_id:
                        uninsured_issue_id = i_id
                        break

            if has_uninsured_acc:
                target_iid = uninsured_issue_id or "statutory_bridge"
                # Hard purge d168-k3 and d45
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if not (c.get("chunk_id") == "VBHN_18_2026#d168-k3" or ((c.get("metadata") or c).get("doc_id") == "L_84_2015" and str((c.get("metadata") or c).get("article_number")) == "45"))
                ]
                seen_cids.discard("VBHN_18_2026#d168-k3")
                seen_cids.discard("L_84_2015#d45")

                uninsured_cids = ["L_84_2015#d39-k4", "L_84_2015#d38-k2", "L_84_2015#d38-k3", "L_84_2015#d38-k4", "ND_283_2026#d44-k3"]
                canonical_uninsured_chunks = []
                for cid in uninsured_cids:
                    existing = next((sc[0] for sc in selected_chunks if sc[0].get("chunk_id") == cid), None)
                    b_chk = existing or self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_uninsured_chunks.append((b_chk, target_iid))
                        seen_cids.add(cid)
                non_target = [sc for sc in selected_chunks if sc[1] != target_iid and sc[0].get("chunk_id") not in uninsured_cids]
                selected_chunks = non_target + canonical_uninsured_chunks

            # 2h. Delayed Wage Payment & Labour Complaint Bridge
            wage_schedule_iid = None
            delayed_wage_iid = None
            complaint_iid = None
            query_mentions_wage_timing = (not query_lc) or any(
                k in query_lc
                for k in [
                    "kỳ hạn trả lương",
                    "trả gộp",
                    "chậm trả lương",
                    "chậm lương",
                    "trả lương chậm",
                    "trả lương trễ",
                    "nợ lương",
                    "quỵt lương",
                    "tạm ứng lương",
                    "khiếu nại",
                    "tạm ngừng làm việc",
                ]
            )

            for c, i_id in selected_chunks:
                if not query_mentions_wage_timing:
                    break
                c_text = str(c.get("content", "")).lower()
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                cid = c.get("chunk_id", "")

                if ("kỳ hạn trả lương" in c_text or "d97" in cid) and not wage_schedule_iid:
                    wage_schedule_iid = i_id
                if ("chậm trả lương" in c_text or "d97-k4" in cid) and not delayed_wage_iid:
                    delayed_wage_iid = i_id
                if ("khiếu nại" in c_text or "tạm ngừng làm việc" in c_text or "nd_24_2018" in cid.lower()) and not complaint_iid:
                    complaint_iid = i_id

            if wage_schedule_iid or delayed_wage_iid or complaint_iid:
                # Purge irrelevant chunks like Điều 99 ngừng việc for delayed wage issues
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if not (c.get("chunk_id", "").startswith("VBHN_18_2026#d99"))
                ]

                # 1. Issue 1: Canonical Article 97 BLLD 2019 (Clauses 1, 2, 3, 4)
                if wage_schedule_iid:
                    target_w_iid = wage_schedule_iid
                    d97_cids = ["VBHN_18_2026#d97-k1", "VBHN_18_2026#d97-k2", "VBHN_18_2026#d97-k3", "VBHN_18_2026#d97-k4"]
                    for cid in d97_cids:
                        if not any(c.get("chunk_id") == cid and i_id == target_w_iid for c, i_id in selected_chunks):
                            b_chk = self._get_chunk_by_id(cid)
                            if b_chk:
                                selected_chunks.append((b_chk, target_w_iid))
                                seen_cids.add(cid)

                # 2. Delayed-wage remedies. Điều 35k2b belongs to a separate
                # termination issue when the employee also asks about quitting.
                if delayed_wage_iid:
                    target_d_iid = delayed_wage_iid
                    d_remedy_cids = ["VBHN_18_2026#d97-k4", "ND_283_2026#d23-k2", "ND_283_2026#d23-k5-a"]
                    for cid in d_remedy_cids:
                        if not any(c.get("chunk_id") == cid and i_id == target_d_iid for c, i_id in selected_chunks):
                            b_chk = self._get_chunk_by_id(cid)
                            if b_chk:
                                selected_chunks.append((b_chk, target_d_iid))
                                seen_cids.add(cid)

                # 3. Issue 3: Labour Complaint (Article 94 Clause 1, ND 24/2018 Articles 5, 7, 27, 10, Article 125 Clause 4)
                if complaint_iid:
                    target_c_iid = complaint_iid
                    complaint_cids = ["VBHN_18_2026#d94-k1", "ND_24_2018#d7", "ND_24_2018#d27", "ND_24_2018#d10", "VBHN_18_2026#d125-k4"]
                    for cid in complaint_cids:
                        if not any(c.get("chunk_id") == cid and i_id == target_c_iid for c, i_id in selected_chunks):
                            b_chk = self._get_chunk_by_id(cid)
                            if b_chk:
                                selected_chunks.append((b_chk, target_c_iid))
                                seen_cids.add(cid)

            # 2i. Contract-formation principles: Article 15 only.  Article 16
            # is a separate information-duty issue and is removed here.
            principles_owner: Optional[str] = None
            principles_raw_owner: Optional[str] = None
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                if (
                    str(meta.get("doc_id", "")) == "VBHN_18_2026"
                    and str(meta.get("article_number", "")) == "15"
                ):
                    principles_raw_owner = i_id
                    principles_owner = i_id or "statutory_bridge"
                    break

            if principles_owner:
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if i_id != principles_raw_owner
                ]
                for cid in ["VBHN_18_2026#d15-k1", "VBHN_18_2026#d15-k2"]:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        selected_chunks.append((b_chk, principles_owner))
                        seen_cids.add(cid)

            # 2j. Starting work before signing: lock the timing rule, legal
            # relationship definition, written form and oral exception.
            contract_timing_owner: Optional[str] = None
            contract_timing_raw_owner: Optional[str] = None
            for c, i_id in selected_chunks:
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                cl_num = str(meta.get("clause_number", ""))
                c_text = str(c.get("content", "")).lower()
                if d_id == "VBHN_18_2026" and a_num == "13" and cl_num == "2" and allows_contract_bridge(i_id):
                    contract_timing_raw_owner = i_id
                    contract_timing_owner = i_id or "statutory_bridge"
                    break

            if contract_timing_owner:
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if i_id != contract_timing_raw_owner
                ]
                contract_timing_cids = [
                    "VBHN_18_2026#d13-k2",
                    "VBHN_18_2026#d13-k1",
                    "VBHN_18_2026#d14-k1",
                    "VBHN_18_2026#d14-k2",
                ]
                canonical_contract_timing = []
                for cid in contract_timing_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_contract_timing.append((b_chk, contract_timing_owner))
                        seen_cids.add(cid)
                selected_chunks = canonical_contract_timing + selected_chunks

            # 2k. Workplace violence: replace disciplinary noise with the exact
            # prohibition, immediate-exit right and administrative sanction.
            violence_owner: Optional[str] = None
            violence_raw_owner: Optional[str] = None
            raw_input_cids: Set[str] = {
                str(c.get("chunk_id") or "")
                for c in (retrieved_chunks or [])
            } | {
                str(c.get("chunk_id") or "")
                for cands in (multi_issue_candidates or {}).values()
                for c in cands
            }
            query_has_violence = (not query_lc) or any(
                k in query_lc
                for k in ["đánh", "đấm", "tát", "đá", "hành hung", "ngược đãi", "đánh đập", "nhục mạ", "xúc phạm", "cưỡng bức", "bạo lực"]
            )
            for c, i_id in selected_chunks:
                if not query_has_violence:
                    break
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                cid_str = str(c.get("chunk_id") or "")
                if cid_str not in raw_input_cids:
                    continue
                pt_str = str(meta.get("point") or "").lower()
                c_text = str(c.get("content", "")).lower()
                is_violence_rule = (
                    (d_id == "VBHN_18_2026" and a_num == "8" and any(k in c_text for k in ["ngược đãi", "đánh đập"]))
                    or (d_id == "VBHN_18_2026" and a_num == "35" and (pt_str == "c" or cid_str.endswith("#d35-k2-c") or "điểm c" in cid_str))
                    or (d_id == "ND_283_2026" and a_num == "17" and any(k in c_text for k in ["ngược đãi", "đánh đập"]))
                )
                if is_violence_rule:
                    violence_raw_owner = i_id
                    violence_owner = i_id or "statutory_bridge"
                    break

            if violence_owner:
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if i_id != violence_raw_owner
                ]
                violence_cids = [
                    "VBHN_18_2026#d8-k2",
                    "VBHN_18_2026#d35-k2-c",
                    "ND_283_2026#d17-k4",
                    "ND_283_2026#d17-k4-a",
                    "ND_283_2026#d7-k1",
                ]
                canonical_violence_chunks = []
                for cid in violence_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_violence_chunks.append((b_chk, violence_owner))
                        seen_cids.add(cid)
                selected_chunks = canonical_violence_chunks + selected_chunks

            # 2l. De Facto Labor Contract & Prohibited ID Retention Bridge (Điều 13 & Điều 17 BLLĐ 2019)
            de_facto_contract_iid = None
            prohibited_id_iid = None
            dispute_procedure_iids: Set[str] = set()

            for c, i_id in selected_chunks:
                c_text = str(c.get("content", "")).lower()
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))

                if (
                    not contract_timing_owner
                    and ("thỏa thuận bằng tên gọi khác" in c_text or "được coi là hợp đồng lao động" in c_text or (d_id == "VBHN_18_2026" and a_num == "13"))
                    and not de_facto_contract_iid
                    and allows_contract_bridge(i_id)
                ):
                    de_facto_contract_iid = i_id or "statutory_bridge"
                if ("giữ bản chính giấy tờ tùy thân" in c_text or "giấy tờ tùy thân" in c_text or (d_id == "VBHN_18_2026" and a_num == "17") or (d_id == "ND_283_2026" and a_num == "15")) and not prohibited_id_iid:
                    prohibited_id_iid = i_id or "statutory_bridge"
                if d_id == "VBHN_18_2026" and a_num in {"188", "190"} and i_id:
                    dispute_procedure_iids.add(str(i_id))

            if de_facto_contract_iid:
                target_df_iid = de_facto_contract_iid
                # Replace the issue's noisy retrieval tail with the exact legal
                # test and, when litigation is asked, the required procedure.
                selected_chunks = [(c, i_id) for c, i_id in selected_chunks if i_id != target_df_iid]
                d13_cids = ["VBHN_18_2026#d13-k1"]
                if str(target_df_iid) in dispute_procedure_iids:
                    d13_cids.extend([
                        "VBHN_18_2026#d188-k1",
                        "VBHN_18_2026#d188-k1-a",
                        "VBHN_18_2026#d188-k7-b",
                        "VBHN_18_2026#d190-k3",
                    ])
                canonical_df_chunks = []
                for cid in d13_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_df_chunks.append((b_chk, target_df_iid))
                        seen_cids.add(cid)
                selected_chunks = canonical_df_chunks + selected_chunks

            if prohibited_id_iid:
                target_pid_iid = prohibited_id_iid
                has_deposit_chunk = any(
                    i_id == target_pid_iid and (
                        str(c.get("chunk_id") or "") in {"VBHN_18_2026#d17-k2", "ND_283_2026#d15-k2-b", "ND_283_2026#d15-k3-đ"}
                        or "biện pháp bảo đảm bằng tiền" in str(c.get("content", "")).lower()
                    )
                    for c, i_id in selected_chunks
                ) or any(k in query_lc for k in ["đặt cọc", "tiền cọc", "ký quỹ", "thế chấp", "biện pháp bảo đảm"])
                selected_chunks = [(c, i_id) for c, i_id in selected_chunks if i_id != target_pid_iid]
                d17_cids = [
                    "VBHN_18_2026#d17-k1",
                    "ND_283_2026#d15-k2",
                    "ND_283_2026#d15-k2-a",
                    "ND_283_2026#d15-k3-d",
                ]
                if has_deposit_chunk:
                    d17_cids.extend([
                        "VBHN_18_2026#d17-k2",
                        "ND_283_2026#d15-k2-b",
                        "ND_283_2026#d15-k3-đ",
                    ])
                for cid in d17_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        selected_chunks.append((b_chk, target_pid_iid))
                        seen_cids.add(cid)

            # 2l-bis. Discipline Statute of Limitations Bridge (Điều 123, 122, 125 BLLĐ 2019)
            discipline_sol_iid = None
            for c, i_id in selected_chunks:
                c_text = str(c.get("content", "")).lower()
                meta = c.get("metadata") or c
                d_id = str(meta.get("doc_id", ""))
                a_num = str(meta.get("article_number", ""))
                if (
                    i_id != prohibited_id_iid
                    and (
                        (d_id == "VBHN_18_2026" and a_num == "123")
                        or "thời hiệu xử lý kỷ luật lao động" in c_text
                    )
                    and not discipline_sol_iid
                ):
                    discipline_sol_iid = i_id or "statutory_bridge"
                    break

            if discipline_sol_iid:
                target_sol_iid = discipline_sol_iid
                selected_chunks = [(c, i_id) for c, i_id in selected_chunks if i_id != target_sol_iid]
                d123_cids = [
                    "VBHN_18_2026#d123-k1",
                    "VBHN_18_2026#d123-k2",
                    "VBHN_18_2026#d123-k3",
                    "VBHN_18_2026#d122-k1-a",
                    "VBHN_18_2026#d122-k4",
                    "VBHN_18_2026#d125-k1",
                    "VBHN_18_2026#d125-k2",
                ]
                for cid in d123_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        selected_chunks.append((b_chk, target_sol_iid))
                        seen_cids.add(cid)

            # 2m. Misassigned Work & Unlawful Termination Bridge (Điều 35k2a, Điều 29, Điều 40 BLLĐ 2019)
            has_maternity_protection = any(
                str((c.get("metadata") or c).get("doc_id", "")) == "VBHN_18_2026" and
                str((c.get("metadata") or c).get("article_number", "")) in ["37", "137"]
                for c, _ in selected_chunks
            ) or any(cid.startswith(("VBHN_18_2026#d37", "VBHN_18_2026#d137")) for cid in priority_set)
            # Employee-quit consequences (Điều 35k2a, Điều 40) are only relevant
            # when the employee is the one leaving; otherwise they mislead the model.
            employee_leaving = (not query_lc) or bool(re.search(
                r"(muốn|xin|tự|định|sẽ|em|tôi|mình)\s*(?:đã\s*|tự ý\s*)?(nghỉ việc|thôi việc|nghỉ làm|bỏ việc|chấm dứt)|"
                r"nghỉ\s*(?:việc\s*)?(luôn|ngay)|nghỉ ngang|đơn phương nghỉ|"
                r"có được nghỉ|được quyền nghỉ|không\s*(?:cần\s*)?báo trước|bồi thường hợp đồng",
                query_lc,
            ))
            misassigned_work_iid = None
            if not has_maternity_protection and employee_leaving:
                for c, i_id in selected_chunks:
                    c_text = str(c.get("content", "")).lower()
                    meta = c.get("metadata") or c
                    d_id = str(meta.get("doc_id", ""))
                    a_num = str(meta.get("article_number", ""))
                    cid_str = str(c.get("chunk_id") or "")
                    if (
                        (d_id == "VBHN_18_2026" and a_num == "29")
                        or any(k in c_text for k in ["chuyển người lao động làm công việc khác so với hợp đồng", "không được bố trí theo đúng công việc"])
                    ) and not misassigned_work_iid:
                        misassigned_work_iid = i_id or "statutory_bridge"
                        break

            if misassigned_work_iid:
                target_mw_iid = misassigned_work_iid
                mw_cids = [
                    "VBHN_18_2026#d35-k2-a",
                    "VBHN_18_2026#d29-k1",
                    "VBHN_18_2026#d40-k2",
                    "VBHN_18_2026#d40-k1",
                ]
                # Filter out noisy chunks for this issue (especially false 30-day notice d35-k1-b or employer exit d36/d41) and deduplicate mw_cids
                selected_chunks = [
                    (c, i_id) for c, i_id in selected_chunks
                    if (c.get("chunk_id") or "") not in mw_cids
                    and not (
                        (i_id == target_mw_iid or (target_mw_iid == "statutory_bridge" and i_id is None))
                        and (c.get("chunk_id") or "") in ["VBHN_18_2026#d35-k1-a", "VBHN_18_2026#d35-k1-b", "VBHN_18_2026#d35-k1-c", "VBHN_18_2026#d36-k1-b", "VBHN_18_2026#d41-k1"]
                    )
                ]
                canonical_mw_chunks = []
                for cid in mw_cids:
                    b_chk = self._get_chunk_by_id(cid)
                    if b_chk:
                        canonical_mw_chunks.append((b_chk, target_mw_iid))
                        seen_cids.add(cid)
                selected_chunks = canonical_mw_chunks + selected_chunks

            # 2n. Minimum Wage Statutory Table Bridge (ND_293_2025#d3-k1)
            # Whenever an ND_293_2025 chunk (including locality appendix chunks with Điều None)
            # is selected or the query asks about regional minimum wage, always attach
            # ND_293_2025#d3-k1 so the model never sees only locality names and invents rates.
            has_nd293_chunk = any(
                str((c.get("metadata") or c).get("doc_id", "")) == "ND_293_2025"
                or str(c.get("chunk_id") or "").startswith("ND_293_2025")
                for c, _ in selected_chunks
            )
            asks_min_wage = bool(query_lc) and any(
                k in query_lc
                for k in [
                    "lương tối thiểu",
                    "mức lương tối thiểu",
                    "tối thiểu vùng",
                    "vùng i",
                    "vùng ii",
                    "vùng iii",
                    "vùng iv",
                    "vùng 1",
                    "vùng 2",
                    "vùng 3",
                    "vùng 4",
                ]
            )
            if has_nd293_chunk or asks_min_wage:
                mw_table_owner = next(
                    (
                        i_id
                        for c, i_id in selected_chunks
                        if str((c.get("metadata") or c).get("doc_id", "")) == "ND_293_2025" and i_id
                    ),
                    None,
                )
                if asks_min_wage and "thuê lại lao động" not in query_lc:
                    selected_chunks = [
                        (c, i_id)
                        for c, i_id in selected_chunks
                        if not str(c.get("chunk_id") or "").startswith("VBHN_18_2026#d56")
                    ]
                if not any(c.get("chunk_id") == "ND_293_2025#d3-k1" for c, _ in selected_chunks):
                    d3_k1 = self._get_chunk_by_id("ND_293_2025#d3-k1")
                    if d3_k1:
                        selected_chunks.insert(0, (d3_k1, mw_table_owner))
                        seen_cids.add("ND_293_2025#d3-k1")

            # 2o. Early Return from Maternity Leave Bridge (BLLĐ Điều 139k4 + Luật BHXH Điều 53k1)
            return_timing = maternity_return_timing(query_lc)
            has_d139_k4 = any(c.get("chunk_id") == "VBHN_18_2026#d139-k4" for c, _ in selected_chunks)
            if return_timing == "early" or (has_d139_k4 and return_timing != "after"):
                em_owner = next(
                    (i_id for c, i_id in selected_chunks if c.get("chunk_id") == "VBHN_18_2026#d139-k4" and i_id),
                    None,
                )
                early_mat_cids = ["VBHN_18_2026#d139-k4", "VBHN_58_2025#d53-k1"]
                if "dưỡng sức" in query_lc:
                    early_mat_cids.append("VBHN_58_2025#d63-k1")
                front_em = []
                for cid in early_mat_cids:
                    if not any(c.get("chunk_id") == cid for c, _ in selected_chunks):
                        b_chk = self._get_chunk_by_id(cid)
                        if b_chk:
                            front_em.append((b_chk, em_owner))
                            seen_cids.add(cid)
                if front_em:
                    selected_chunks = front_em + selected_chunks

            # 2p. Domestic Workers Bridge (BLLĐ Điều 162–164 + NĐ 145 Điều 89)
            asks_domestic = bool(query_lc) and any(
                k in query_lc for k in ["giúp việc gia đình", "lao động giúp việc", "người giúp việc"]
            )
            if asks_domestic:
                dom_cids = ["VBHN_18_2026#d162-k1", "VBHN_18_2026#d162-k2", "VBHN_18_2026#d162-k3"]
                if any(k in query_lc for k in ["nghỉ việc", "chấm dứt", "báo trước", "thôi việc", "đuổi", "sa thải"]):
                    dom_cids.extend(["ND_145_2020#d89-k2", "ND_145_2020#d89-k4"])
                if any(k in query_lc for k in ["bảo hiểm", "bhxh", "bhyt", "tiền lương", "ăn ở"]):
                    dom_cids.extend(["VBHN_18_2026#d163-k1", "VBHN_18_2026#d163-k2", "VBHN_18_2026#d164-k1"])
                front_dom = []
                for cid in dom_cids:
                    if not any(c.get("chunk_id") == cid for c, _ in selected_chunks):
                        b_chk = self._get_chunk_by_id(cid)
                        if b_chk:
                            front_dom.append((b_chk, None))
                            seen_cids.add(cid)
                if front_dom:
                    selected_chunks = front_dom + selected_chunks

            # 2q. Elderly Workers Contract Renewal Bridge (BLLĐ Điều 148–149 + Điều 20k2c)
            asks_elderly = bool(query_lc) and (
                "người lao động cao tuổi" in query_lc
                or "lao động cao tuổi" in query_lc
                or (
                    any(k in query_lc for k in ["đủ tuổi nghỉ hưu", "hưởng lương hưu", "nghỉ hưu", "62 tuổi", "60 tuổi", "63 tuổi", "65 tuổi"])
                    and any(k in query_lc for k in ["ký hợp đồng", "giao kết hợp đồng", "ký tiếp", "mấy lần", "nhiều lần"])
                )
            )
            if asks_elderly:
                eld_cids = ["VBHN_18_2026#d149-k1", "VBHN_18_2026#d148-k1", "VBHN_18_2026#d148-k3", "VBHN_18_2026#d20-k2-c"]
                front_eld = []
                for cid in eld_cids:
                    if not any(c.get("chunk_id") == cid for c, _ in selected_chunks):
                        b_chk = self._get_chunk_by_id(cid)
                        if b_chk:
                            front_eld.append((b_chk, None))
                            seen_cids.add(cid)
                if front_eld:
                    selected_chunks = front_eld + selected_chunks

            # 2r. Emergency Overtime & Safety Refusal Bridge (BLLĐ Điều 108 + Điều 5k1d + Điều 137k1)
            asks_emergency_ot = bool(query_lc) and (
                any(k in query_lc for k in ["làm thêm", "tăng ca"])
                and any(
                    k in query_lc
                    for k in [
                        "trường hợp đặc biệt",
                        "khẩn cấp",
                        "thiên tai",
                        "hỏa hoạn",
                        "địch họa",
                        "dịch bệnh",
                        "sự cố",
                        "an ninh quốc phòng",
                        "quốc phòng",
                        "vào bất kỳ ngày nào",
                        "không được từ chối",
                        "điều 108",
                    ]
                )
            )
            if asks_emergency_ot:
                em_ot_cids = ["VBHN_18_2026#d108", "VBHN_18_2026#d108-k1", "VBHN_18_2026#d108-k2", "VBHN_18_2026#d5-k1-d"]
                if any(k in query_lc for k in ["mang thai", "có thai", "nuôi con", "lao động nữ"]):
                    em_ot_cids.extend(["VBHN_18_2026#d137-k1", "VBHN_18_2026#d137-k1-a", "VBHN_18_2026#d137-k1-b"])
                    if any(k in query_lc for k in ["kỷ luật", "sa thải"]):
                        em_ot_cids.extend(["VBHN_18_2026#d122-k4", "VBHN_18_2026#d122-k4-d"])
                if any(
                    k in query_lc
                    for k in ["nguy cơ", "đe dọa", "tính mạng", "sức khỏe", "nguy hiểm", "an toàn", "tai nạn", "sập"]
                ):
                    em_ot_cids.append("L_84_2015#d6-k1-đ")
                front_em_ot = []
                for cid in em_ot_cids:
                    if not any(c.get("chunk_id") == cid for c, _ in selected_chunks):
                        b_chk = self._get_chunk_by_id(cid)
                        if b_chk:
                            front_em_ot.append((b_chk, None))
                            seen_cids.add(cid)
                if front_em_ot:
                    selected_chunks = front_em_ot + selected_chunks

            # 2t. Wage-Fining / Docking Pay for Discipline Bridge (BLLĐ Điều 127k2 + Điều 102k1 + Điều 124)
            asks_wage_fine = bool(query_lc) and (
                (
                    any(k in query_lc for k in ["trừ", "cắt", "khấu trừ", "phạt"])
                    and any(k in query_lc for k in ["lương", "bảng lương", "tiền phạt"])
                    and any(k in query_lc for k in ["đi trễ", "đi muộn", "về sớm", "vi phạm", "nội quy", "kỷ luật", "tiền phạt", "phạt tiền", "cắt lương"])
                )
                or any(k in query_lc for k in ["phạt tiền thay", "cắt lương thay", "trừ lương phạt"])
            )
            if asks_wage_fine:
                wf_disc_owner = next(
                    (
                        i_id for c, i_id in selected_chunks
                        if i_id and str((c.get("metadata") or c).get("article_number", "")) in {"124", "127"}
                    ),
                    None,
                )
                wf_dmg_owner = next(
                    (
                        i_id for c, i_id in selected_chunks
                        if i_id and str((c.get("metadata") or c).get("article_number", "")) in {"102", "129"}
                    ),
                    wf_disc_owner,
                )
                has_damage_mention = any(
                    k in query_lc for k in ["hư hỏng", "rơi hỏng", "làm hỏng", "làm mất", "dụng cụ", "thiết bị", "tài sản", "thiệt hại"]
                )
                # If query is about lateness/disciplinary fining and does NOT mention equipment/property damage, demote noisy Điều 129
                if not has_damage_mention:
                    selected_chunks = [
                        (c, i_id) for c, i_id in selected_chunks
                        if not str(c.get("chunk_id") or "").startswith("VBHN_18_2026#d129")
                    ]
                wf_pairs: List[Tuple[str, Optional[str]]] = [
                    ("VBHN_18_2026#d127-k2", wf_disc_owner),
                    ("VBHN_18_2026#d102-k1", wf_dmg_owner),
                    ("VBHN_18_2026#d102-k3", wf_dmg_owner),
                ]
                if has_damage_mention:
                    from rag.statutory_lookup import material_liability_clause
                    liability = material_liability_clause(query)
                    wf_pairs.extend([
                        (liability or "VBHN_18_2026#d129-k1", wf_dmg_owner),
                        ("VBHN_18_2026#d129-k3", wf_dmg_owner),
                    ])
                front_wf = []
                for cid, owner_id in wf_pairs:
                    if not any(c.get("chunk_id") == cid for c, _ in selected_chunks):
                        b_chk = self._get_chunk_by_id(cid)
                        if b_chk:
                            front_wf.append((b_chk, owner_id))
                            seen_cids.add(cid)
                if front_wf:
                    selected_chunks = front_wf + selected_chunks

            # 2u. Post-Termination Settlement & SI Confirmation Bridge (BLLĐ Điều 48k1 + Điều 48k3)
            # Only run here for single-issue queries or when an issue already retrieved Điều 48;
            # on multi-issue queries without Điều 48 yet, StatutoryConstraintEngine.plan assigns
            # TERMINATION_SETTLEMENT to the exact post-termination issue_id via issue_texts.
            asks_post_term = bool(query_lc) and any(
                k in query_lc
                for k in [
                    "xác nhận thời gian đóng",
                    "chốt sổ",
                    "trả sổ",
                    "trả lại giấy tờ",
                    "trả lại bản chính giấy tờ",
                    "trả lại bằng",
                ]
            )
            if asks_post_term:
                pt_owner = next(
                    (
                        i_id for c, i_id in selected_chunks
                        if i_id and str((c.get("metadata") or c).get("article_number", "")) == "48"
                    ),
                    None,
                )
                if pt_owner is not None or not multi_issue_candidates or len(multi_issue_candidates) <= 1:
                    for cid_pt in ["VBHN_18_2026#d48-k1", "VBHN_18_2026#d48-k3"]:
                        if not any(c.get("chunk_id") == cid_pt for c, _ in selected_chunks):
                            b_chk = self._get_chunk_by_id(cid_pt)
                            if b_chk:
                                selected_chunks.append((b_chk, pt_owner))
                                seen_cids.add(cid_pt)

            # 2x. Employer Unilateral Termination During Sickness / Accident Treatment Bridge (BLLĐ Điều 36k1b + Điều 37k1)
            asks_sick_emp_term = bool(query_lc) and (
                any(k in query_lc for k in ["ốm đau", "tai nạn", "điều trị"])
                and any(k in query_lc for k in ["đơn phương chấm dứt", "cho nghỉ việc", "sa thải"])
                and any(k in query_lc for k in ["người sử dụng lao động", "doanh nghiệp", "công ty"])
            )
            if asks_sick_emp_term:
                sick_owner = next(
                    (
                        i_id for c, i_id in selected_chunks
                        if i_id and str((c.get("metadata") or c).get("article_number", "")) in {"36", "37"}
                    ),
                    None,
                )
                # Demote employee-side Điều 35 when the question strictly asks employer unilateral right
                if not any(k in query_lc for k in ["người lao động có quyền đơn phương", "tôi xin nghỉ", "người lao động nghỉ việc"]):
                    selected_chunks = [
                        (c, i_id) for c, i_id in selected_chunks
                        if not str(c.get("chunk_id") or "").startswith("VBHN_18_2026#d35")
                    ]
                front_sick = []
                for cid_sk in ["VBHN_18_2026#d36-k1-b", "VBHN_18_2026#d36-k1", "VBHN_18_2026#d37-k1"]:
                    if not any(c.get("chunk_id") == cid_sk for c, _ in selected_chunks):
                        sk_chk = self._get_chunk_by_id(cid_sk)
                        if sk_chk:
                            front_sick.append((sk_chk, sick_owner))
                            seen_cids.add(cid_sk)
                if front_sick:
                    selected_chunks = front_sick + selected_chunks

            # 2v. General Intra-Document Verbatim Cross-Reference Expansion
            # When query is present and a primary substantive clause explicitly delegates to
            # specific points of the same article ("điểm d và điểm e khoản 1 Điều này") or specific
            # clauses of the same statute ("khoản 1 Điều 149, khoản 2 Điều 151 và khoản 4 Điều 177 của Bộ luật này"),
            # attach those referenced chunks so the model reads verbatim rules instead of guessing.
            if bool(query_lc):
                _xref_skip_docs = {"ND_283_2026", "ND_12_2022"}
                _same_art_re = re.compile(
                    r"(?:các\s+)?điểm\s+([a-zđ]\d*(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ]\d*)*)\s+"
                    r"khoản\s+(\d+[a-zđ]?)\s+điều\s+này",
                    re.IGNORECASE,
                )
                _same_doc_span_re = re.compile(
                    r"((?:(?:điểm\s+[a-zđ]\d*\s+)?khoản\s+\d+[a-zđ]?\s+điều\s+\d+[a-zđ]?(?:\s*(?:,|và|hoặc)\s*)?)+)\s*"
                    r"của\s+(?:bộ\s+luật|luật|nghị\s+định)\s+này",
                    re.IGNORECASE,
                )
                _item_re = re.compile(
                    r"(?:điểm\s+([a-zđ]\d*)\s+)?khoản\s+(\d+[a-zđ]?)\s+điều\s+(\d+[a-zđ]?)",
                    re.IGNORECASE,
                )
                _bare_art_re = re.compile(
                    r"điều\s+(\d+[a-zđ]?)\s+của\s+(?:bộ\s+luật|luật|nghị\s+định)\s+này",
                    re.IGNORECASE,
                )
                xref_added: List[Tuple[Dict[str, Any], Optional[str]]] = []
                for base_chk, base_iid in list(selected_chunks[:6]):
                    if len(xref_added) >= 5:
                        break
                    b_meta = base_chk.get("metadata") or base_chk
                    b_doc = str(b_meta.get("doc_id") or "")
                    b_art = str(b_meta.get("article_number") or "")
                    b_txt = str(base_chk.get("content") or "")
                    if not b_doc or not b_art or b_doc in _xref_skip_docs or not b_txt:
                        continue
                    for sam in _same_art_re.finditer(b_txt):
                        cleaned = re.sub(r"\b(?:điểm|và|hoặc|các)\b", " ", sam.group(1), flags=re.I)
                        pts = [p.lower() for p in re.findall(r"[a-zđ]\d*", cleaned, flags=re.I)]
                        ref_cl = sam.group(2).lower()
                        if 1 <= len(pts) <= 3:
                            for pt_tok in pts:
                                target_cid = f"{b_doc}#d{b_art}-k{ref_cl}-{pt_tok}"
                                if target_cid not in seen_cids and not any(c.get("chunk_id") == target_cid for c, _ in selected_chunks):
                                    t_chk = self._get_chunk_by_id(target_cid)
                                    if t_chk and len(xref_added) < 5:
                                        xref_added.append((t_chk, base_iid))
                                        seen_cids.add(target_cid)
                                        for bam in _bare_art_re.finditer(str(t_chk.get("content") or "")):
                                            sub_cid = f"{b_doc}#d{bam.group(1).lower()}"
                                            sub_chk = self._get_chunk_by_id(sub_cid) or self._get_chunk_by_id(f"{sub_cid}-k1")
                                            if sub_chk and sub_chk["chunk_id"] not in seen_cids and len(xref_added) < 5:
                                                xref_added.append((sub_chk, base_iid))
                                                seen_cids.add(sub_chk["chunk_id"])
                    for sdm in _same_doc_span_re.finditer(b_txt):
                        items = list(_item_re.finditer(sdm.group(1)))
                        if 1 <= len(items) <= 4:
                            for it in items:
                                r_pt = (it.group(1) or "").lower()
                                r_cl = it.group(2).lower()
                                r_art = it.group(3).lower()
                                target_cid = f"{b_doc}#d{r_art}-k{r_cl}" + (f"-{r_pt}" if r_pt else "")
                                if target_cid not in seen_cids and not any(c.get("chunk_id") == target_cid for c, _ in selected_chunks):
                                    t_chk = self._get_chunk_by_id(target_cid)
                                    if t_chk and len(xref_added) < 5:
                                        xref_added.append((t_chk, base_iid))
                                        seen_cids.add(target_cid)
                if xref_added:
                    selected_chunks = selected_chunks[:4] + xref_added + selected_chunks[4:]

            # 2w. Short-Term Contract (< 01 Month) Probation Prohibition Bridge (BLLĐ Điều 24k3 + Điều 24k1)
            if bool(query_lc) and "thử việc" in query_lc:
                from rag.probation_facts import is_contract_under_one_month

                if is_contract_under_one_month(query or ""):
                    front_short_prob = []
                    for cid_sp in ["VBHN_18_2026#d24-k3", "VBHN_18_2026#d24-k1"]:
                        if not any(c.get("chunk_id") == cid_sp for c, _ in selected_chunks):
                            sp_chk = self._get_chunk_by_id(cid_sp)
                            if sp_chk:
                                front_short_prob.append((sp_chk, None))
                                seen_cids.add(cid_sp)
                    if front_short_prob:
                        selected_chunks = front_short_prob + selected_chunks

            # 2s. Part-Time Union Officer Automatic Contract Extension Bridge (BLLĐ Điều 177k4 + Điều 34k1)
            asks_union_ext = bool(query_lc) and (
                any(
                    k in query_lc
                    for k in [
                        "cán bộ công đoàn",
                        "ban chấp hành công đoàn",
                        "công đoàn không chuyên trách",
                        "chủ tịch công đoàn",
                        "phó chủ tịch công đoàn",
                        "ban lãnh đạo của tổ chức đại diện",
                        "tổ chức đại diện người lao động",
                    ]
                )
                and any(k in query_lc for k in ["hết hạn hợp đồng", "gia hạn", "chấm dứt", "nhiệm kỳ"])
            )
            if asks_union_ext:
                front_union = []
                for cid_u in ["VBHN_18_2026#d177-k4", "VBHN_18_2026#d20-k2-c", "VBHN_18_2026#d34-k1"]:
                    if not any(c.get("chunk_id") == cid_u for c, _ in selected_chunks):
                        u_chk = self._get_chunk_by_id(cid_u)
                        if u_chk:
                            front_union.append((u_chk, None))
                            seen_cids.add(cid_u)
                if front_union:
                    selected_chunks = front_union + selected_chunks

        # 2z. Statutory constraint engine: protective / precondition provisions.
        # When selected_chunks is empty (e.g. constraint-only planning), all priority_chunk_ids
        # are placed directly. When selected_chunks already has primary EvidenceSelector
        # winners, preserve primary winners at the front so constraint injections NEVER
        # evict primary selected evidence under max_context_chars!
        if priority_chunk_ids:
            existing_owner: Dict[str, Optional[str]] = {}
            for c, i_id in selected_chunks:
                existing_owner.setdefault(str(c.get("chunk_id") or ""), i_id)
            injected: List[Tuple[Dict[str, Any], Optional[str]]] = []
            injected_ids: Set[str] = set()
            for cid, owner in priority_chunk_ids:
                if cid in injected_ids:
                    continue
                chk = next((c for c, _ in selected_chunks if c.get("chunk_id") == cid), None) or self._get_chunk_by_id(cid)
                if not chk:
                    continue
                if multi_issue_candidates and cid in existing_owner and existing_owner[cid] not in (None, "statutory_bridge"):
                    owner = existing_owner[cid]
                injected.append((chk, owner))
                injected_ids.add(cid)
                seen_cids.add(cid)

            if not selected_chunks or multi_issue_candidates:
                selected_chunks = injected + [
                    item for item in selected_chunks if str(item[0].get("chunk_id") or "") not in injected_ids
                ]
            else:
                # Single-issue with primary winners: keep primary winners first (up to 4),
                # then attach constraint safeguard chunks, then remaining tail chunks.
                primary_head = selected_chunks[:4]
                primary_head_ids = {str(item[0].get("chunk_id") or "") for item in primary_head}
                new_injected = [item for item in injected if str(item[0].get("chunk_id") or "") not in primary_head_ids]
                tail_rest = [
                    item for item in selected_chunks[4:]
                    if str(item[0].get("chunk_id") or "") not in injected_ids
                ]
                selected_chunks = primary_head + new_injected + tail_rest

        # Fair-share ordering: put the first block of every issue before any
        # issue receives its second block. This prevents the final issue in a
        # long scenario from being starved by the character budget.
        if multi_issue_candidates:
            issue_order = list(multi_issue_candidates.keys())
            grouped: Dict[str, List[Tuple[Dict[str, Any], Optional[str]]]] = {
                issue_id: [] for issue_id in issue_order
            }
            ungrouped: List[Tuple[Dict[str, Any], Optional[str]]] = []
            for item in selected_chunks:
                if item[1] in grouped:
                    grouped[str(item[1])].append(item)
                else:
                    ungrouped.append(item)
            fair_order: List[Tuple[Dict[str, Any], Optional[str]]] = []
            max_depth = max((len(items) for items in grouped.values()), default=0)
            for depth in range(max_depth):
                for issue_id in issue_order:
                    if depth < len(grouped[issue_id]):
                        fair_order.append(grouped[issue_id][depth])
            selected_chunks = fair_order + ungrouped

        # Never expose the repealed 12/2022 sanction schedule as present law.
        # Explicit historical lookups may opt in from the chain.
        event_time = query_event_time(query)
        if not allow_repealed and not event_time.explicit:
            selected_chunks = [
                item for item in selected_chunks
                if (item[0].get("metadata") or item[0]).get("doc_id") != "ND_12_2022"
            ]

        # 3. Create Compact Evidence Blocks labeled [E1], [E2], ...
        evidence_blocks: List[EvidenceBlock] = []
        available_ids: Set[str] = set()
        registry: Dict[str, Dict[str, Any]] = {}
        prompt_parts: List[str] = []

        preamble = (
            "DƯỚI ĐÂY LÀ CÁC CĂN CỨ PHÁP LÝ ĐƯỢC CẤP CHO BẠN (ĐƯỢC ĐÁNH MÃ TỪ [E1], [E2], ...):\n"
            "BẠN BẮT BUỘC CHỈ SỬ DỤNG MÃ BẰNG CHỨNG (VÍ DỤ: E1, E2) TRONG CÂU TRẢ LỜI. "
            "TUYỆT ĐỐI KHÔNG TỰ VIẾT LẠI MÃ CHUNK HAY TỰ CHẾ MÃ KHÁC.\n\n"
        )
        current_chars = len(preamble)
        emitted_ids: Set[str] = set()

        for chk, issue_id in selected_chunks:
            # Validate the canonical record, not stale index metadata, after
            # every anchor/sibling/graph bridge has been added.
            if require_corpus_match and chk.get("chunk_id") not in corpus_by_id:
                continue
            canonical = resolve_source_version(chk, event_time, self._get_chunk_by_id)
            if canonical is None or canonical["chunk_id"] in emitted_ids:
                continue
            block = self._create_compact_evidence_block(canonical, len(evidence_blocks) + 1, issue_id, event_time)
            if not block.content or block.content.rstrip().endswith(":"):
                continue
            block_text = block.format_for_llm()

            # Check character budget (allow at least 2 blocks even if long, ensure strict max_context_chars limit)
            if current_chars + len(block_text) + 42 > self.max_context_chars and len(evidence_blocks) >= 2:
                break

            evidence_blocks.append(block)
            emitted_ids.add(block.chunk_id)
            available_ids.add(block.chunk_id)
            registry[block.chunk_id] = {
                **{key: value for key, value in (canonical.get("metadata") or canonical).items()
                   if key in {"effective_from", "effective_to", "provision_effective_from", "provision_effective_to",
                              "provision_status", "temporal_verified", "issued_date", "domain", "scope_tier", "needs_review"}},
                "chunk_id": block.chunk_id,
                "evidence_id": block.evidence_id,
                "doc_id": (canonical.get("metadata") or canonical).get("doc_id", block.document_no),
                "document_no": block.document_no,
                "document_title": block.document_title,
                "article_number": block.article_number,
                "article_title": block.article_title,
                "clause_number": block.clause_number,
                "point": block.point,
                "source_url": block.source_url,
                "page_number": block.page_number,
                "issue_id": issue_id,
                "status": (canonical.get("metadata") or canonical).get("status", "UNKNOWN"),
                "rule_type": (chk.get("metadata") or chk).get("rule_type", "GENERAL_RULE"),
                "evidence_roles": (chk.get("metadata") or chk).get("evidence_roles", []),
                "official_source": (canonical.get("metadata") or canonical).get("official_source", ""),
                "content": block.content,
            }

            # If block has a parent clause chunk, also register parent in available_ids and registry
            meta = canonical.get("metadata") or canonical
            doc_id = meta.get("doc_id")
            art_num = meta.get("article_number")
            cl_num = meta.get("clause_number")
            pt = meta.get("point")
            if pt and cl_num and art_num and doc_id:
                parent_chunk = self._get_clause_parent(doc_id, str(art_num), str(cl_num))
                if parent_chunk and assess_source(parent_chunk, event_time)[0]:
                    pid = parent_chunk.get("chunk_id", "")
                    if pid and pid not in available_ids and len(available_ids) < self.max_chunks:
                        available_ids.add(pid)
                        if pid not in registry:
                            pmeta = parent_chunk.get("metadata") or parent_chunk
                            registry[pid] = {
                                "chunk_id": pid,
                                "evidence_id": block.evidence_id,
                                "doc_id": pmeta.get("doc_id", block.document_no),
                                "document_no": block.document_no,
                                "document_title": block.document_title,
                                "article_number": block.article_number,
                                "article_title": block.article_title,
                                "clause_number": block.clause_number,
                                "point": None,
                                "source_url": block.source_url,
                                "page_number": block.page_number,
                            }
            prompt_parts.append(block_text)
            current_chars += len(block_text) + 42

        # 4. Initialize EvidenceMapper
        mapper = EvidenceMapper()
        mapper.register_blocks(evidence_blocks)

        formatted_prompt = (
            "DƯỚI ĐÂY LÀ CÁC CĂN CỨ PHÁP LÝ ĐƯỢC CẤP CHO BẠN (ĐƯỢC ĐÁNH MÃ TỪ [E1], [E2], ...):\n"
            "BẠN BẮT BUỘC CHỈ SỬ DỤNG MÃ BẰNG CHỨNG (VÍ DỤ: E1, E2) TRONG CÂU TRẢ LỜI. "
            "TUYỆT ĐỐI KHÔNG TỰ VIẾT LẠI MÃ CHUNK HAY TỰ CHẾ MÃ KHÁC.\n\n"
            + "\n----------------------------------------\n".join(prompt_parts)
        )

        unique_articles = {
            (b.document_no or "", b.article_number)
            for b in evidence_blocks
            if b.article_number is not None
        }
        grouped_count = len(unique_articles) if unique_articles else len(evidence_blocks)

        return FormattedContext(
            prompt_context=formatted_prompt,
            available_chunk_ids=available_ids,
            chunk_metadata_registry=registry,
            total_chunks_in_context=len(available_ids),
            grouped_articles_count=grouped_count,
            evidence_blocks=evidence_blocks,
            evidence_mapper=mapper,
        )
