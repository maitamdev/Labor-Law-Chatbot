# -*- coding: utf-8 -*-
"""
VietLabor AI - Chat Service Adapter (Phase 6)
Thin integration adapter between VietLaborRAGChain and the Streamlit UI.
Does NOT modify any backend reasoning logic.
"""
from __future__ import annotations

import hashlib
import inspect
import logging
import re
import unicodedata
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Set

from app import answer_cache
from app.smalltalk import answer_smalltalk
from app.version import __build__
from config.citation_sources import citation_links
from config.settings import BM25_INDEX_DIR
from rag.answer_presentation import issue_heading, number_finding_sections, present_answer, requests_verbatim
from rag.calculation_inputs import vietnam_today
from rag.chain import ChainExecutionResult, StageCallback, TokenCallback, VietLaborRAGChain
from rag.evidence_mapper import CitationSanitizer, EvidenceMapper
from rag.output_validator import format_answer_markdown

logger = logging.getLogger(__name__)

# Standard Friendly Titles
FRIENDLY_DOC_TITLES = {
    "VBHN_18_2026": "Bộ luật Lao động 2019",
    "18/VBHN-VPQH": "Bộ luật Lao động 2019",
    "45/2019/QH14": "Bộ luật Lao động 2019",
    "L_45_2019": "Bộ luật Lao động 2019",
    "ND_145_2020": "Nghị định 145/2020/NĐ-CP",
    "145/2020/NĐ-CP": "Nghị định 145/2020/NĐ-CP",
    "ND_135_2020": "Nghị định 135/2020/NĐ-CP",
    "135/2020/NĐ-CP": "Nghị định 135/2020/NĐ-CP",
    "ND_12_2022": "Nghị định 12/2022/NĐ-CP",
    "12/2022/NĐ-CP": "Nghị định 12/2022/NĐ-CP",
    "ND_283_2026": "Nghị định 283/2026/NĐ-CP",
    "283/2026/NĐ-CP": "Nghị định 283/2026/NĐ-CP",
    "ND_74_2024": "Nghị định 74/2024/NĐ-CP",
    "74/2024/NĐ-CP": "Nghị định 74/2024/NĐ-CP",
    "ND_293_2025": "Nghị định 293/2025/NĐ-CP",
    "293/2025/NĐ-CP": "Nghị định 293/2025/NĐ-CP",
    "ND_158_2025": "Nghị định 158/2025/NĐ-CP",
    "158/2025/NĐ-CP": "Nghị định 158/2025/NĐ-CP",
    "ND_159_2025": "Nghị định 159/2025/NĐ-CP",
    "159/2025/NĐ-CP": "Nghị định 159/2025/NĐ-CP",
    "ND_219_2025": "Nghị định 219/2025/NĐ-CP",
    "219/2025/NĐ-CP": "Nghị định 219/2025/NĐ-CP",
    "L_84_2015": "Luật An toàn, vệ sinh lao động 2015",
    "84/2015/QH13": "Luật An toàn, vệ sinh lao động 2015",
    "VBHN_58_2025": "Luật Bảo hiểm xã hội",
    "58/VBHN-VPQH": "Luật Bảo hiểm xã hội",
    "19/VBHN-VPQH": "Luật Bảo hiểm xã hội",
    "L_41_2024": "Luật Bảo hiểm xã hội 2024",
    "41/2024/QH15": "Luật Bảo hiểm xã hội 2024",
}

_SINGLE_ARTICLE_REF_RE = re.compile(r"\bĐiều\s+(\d+[a-zđ]?)\b", re.IGNORECASE)
_LIST_ARTICLE_REF_RE = re.compile(
    r"\b(?:các\s+)?Điều\s+(\d+[a-zđ]?(?:\s*(?:,|;|và|hoặc)\s*(?:Điều\s+)?\d+[a-zđ]?)+)",
    re.IGNORECASE,
)
_RANGE_ARTICLE_REF_RE = re.compile(
    r"\b(?:từ\s+)?Điều\s+(\d+)\s*(?:đến|[-–—])\s*(?:Điều\s+)?(\d+)\b",
    re.IGNORECASE,
)
_PARTIAL_LIST_LAW_SUFFIX_RE = re.compile(
    r"(?:các\s+)?quy định pháp luật(?:\s*(?:,|và|hoặc)\s*\d+[a-zđ]?)+"
    r"(?:\s+của)?\s+(?:Bộ luật Lao động(?:\s+\d{4})?|BLLĐ(?:\s+\d{4})?|Bộ luật này|"
    r"Luật\s+(?:Bảo hiểm xã hội|An toàn,\s*vệ sinh lao động|ATVSLĐ|Việc làm)|"
    r"Nghị định(?:\s+số)?\s+\d+/\d+/[A-ZĐ-]+)",
    re.IGNORECASE,
)
_PARTIAL_PLURAL_LIST_RE = re.compile(
    r"các\s+quy định pháp luật(?:\s*(?:,|và|hoặc)\s*\d+[a-zđ]?)+"
    r"(?!\s*(?:ngày|tháng|năm|giờ|phút|tuần|lần|người|đồng|triệu|nghìn|tỷ|%))",
    re.IGNORECASE,
)
_PARTIAL_PAREN_LIST_RE = re.compile(
    r"\(\s*quy định pháp luật(?:\s*(?:,|và|hoặc)\s*\d+[a-zđ]?)+(?:\s+[A-ZĐ0-9/-]+)?\s*\)",
    re.IGNORECASE,
)


def _extract_cross_referenced_articles(texts: Iterable[str]) -> Set[str]:
    """Extracts statutory article numbers cross-referenced verbatim inside cited chunks."""
    articles: Set[str] = set()
    for text in texts:
        if not text:
            continue
        for match in _SINGLE_ARTICLE_REF_RE.finditer(text):
            articles.add(match.group(1).strip().lower())
            articles.add(match.group(1).strip())
        for match in _LIST_ARTICLE_REF_RE.finditer(text):
            for num in re.findall(r"\b(\d+[a-zđ]?)\b", match.group(1), flags=re.IGNORECASE):
                articles.add(num.strip().lower())
                articles.add(num.strip())
        for match in _RANGE_ARTICLE_REF_RE.finditer(text):
            start, end = int(match.group(1)), int(match.group(2))
            if 0 < start <= end and (end - start) <= 50:
                for n in range(start, end + 1):
                    articles.add(str(n))
    return articles


def _cleanup_partial_list_sanitization(text: str) -> str:
    """Repairs broken multi-article list replacements if an ungrounded list was partially scrubbed."""
    if not text or "quy định pháp luật" not in text:
        return text
    cleaned = _PARTIAL_LIST_LAW_SUFFIX_RE.sub("quy định pháp luật", text)
    cleaned = _PARTIAL_PLURAL_LIST_RE.sub("các quy định pháp luật", cleaned)
    cleaned = _PARTIAL_PAREN_LIST_RE.sub("(quy định pháp luật)", cleaned)
    return cleaned


def _retrieval_trace(result: ChainExecutionResult, cited_ids: set[str]) -> list[dict]:
    """A bounded view of public legal passages in candidate order, before answer generation."""
    rows = []
    seen = set()
    for chunk in result.retrieved_chunks:
        cid = chunk.get("chunk_id") or chunk.get("id")
        if not cid or cid in seen:
            continue
        seen.add(cid)
        meta = chunk.get("metadata") or chunk
        excerpt = " ".join(str(chunk.get("content") or meta.get("content") or "").split())
        rows.append({
            "chunk_id": cid, "article": meta.get("article_number"), "clause": meta.get("clause_number"),
            "point": meta.get("point"), "document": meta.get("document_no") or meta.get("document_number")
            or meta.get("document_title") or meta.get("doc_id") or cid.split("#")[0],
            "excerpt": excerpt[:300] + ("…" if len(excerpt) > 300 else ""),
            "bm25_rank": chunk.get("bm25_rank"), "dense_rank": chunk.get("dense_rank"),
            "rerank_score": chunk.get("rerank_score"), "graph_relation": chunk.get("graph_relation"),
            "graph_seed": chunk.get("graph_seed"), "cited": cid in cited_ids,
        })
        if len(rows) == 10:
            break
    return rows


class ChatService:
    """Thin adapter providing structured UI responses from the RAG backend."""

    cache_namespace: str = ""

    def __init__(self, chain: Optional[VietLaborRAGChain] = None, cache_namespace: str = ""):
        self.chain = chain or VietLaborRAGChain()
        self.cache_namespace = cache_namespace

    def reset_conversation(self) -> None:
        """Clears conversational working memory for a new session."""
        self.chain.memory.clear()

    def restore_conversation(self, messages: List[Dict[str, Any]]) -> None:
        """Rebuilds this service's private short-term memory from one chat.

        The UI keeps a separate ChatService per Streamlit session.  Replaying
        messages here prevents facts from the previously selected conversation
        from leaking into the newly selected one.
        """
        self.chain.memory.clear()
        pending_user: Optional[str] = None
        for message in messages:
            role = str(message.get("role") or "")
            content = str(message.get("content") or "")
            if role == "user":
                if pending_user is not None:
                    self.chain.memory.add_turn(pending_user, "")
                pending_user = content
            elif role == "assistant" and pending_user is not None:
                data = message.get("structured_data") or {}
                if data.get("is_smalltalk"):
                    pending_user = None  # greetings/thanks carry no legal facts
                    continue
                if isinstance(data.get("needs_clarification"), bool):
                    pending_part = (data.get("evidence_coverage") or {}).get("pending_question")
                    if (data["needs_clarification"] and isinstance(pending_part, str)
                            and pending_part and pending_part in pending_user):
                        self.chain.memory.add_turn(pending_user, content, needs_clarification=True, pending_part=pending_part)
                    else:
                        self.chain.memory.add_turn(pending_user, content, needs_clarification=data["needs_clarification"])
                else:
                    self.chain.memory.add_turn(pending_user, content)
                pending_user = None
        if pending_user is not None:
            self.chain.memory.add_turn(pending_user, "")

    def ask(
        self,
        question: str,
        update_memory: bool = True,
        on_stage: Optional[StageCallback] = None,
        on_token: Optional[TokenCallback] = None,
        bypass_cache: bool = False,
        attachment_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Executes RAG inference and maps output to clean UI response schema.

        on_stage / on_token are optional real-time callbacks (see VietLaborRAGChain.run).
        bypass_cache skips the cache lookup (used by "regenerate"); a fresh
        grounded answer still replaces the cached one.
        attachment_context carries uploaded document text separately from question
        so routing, calculators, decomposition, and embeddings stay unpolluted.
        """
        norm_q = unicodedata.normalize("NFC", question).strip()
        norm_attachment = unicodedata.normalize("NFC", attachment_context).strip() if attachment_context else ""

        # First-turn questions only: follow-ups depend on earlier facts.
        use_cache = answer_cache.enabled() and not self.chain.memory.history
        sources, model = self._cache_context(norm_attachment) if use_cache else ((), "")
        cache_key = answer_cache.make_key(norm_q, namespace=self.cache_namespace, context=repr((sources, model))) if use_cache else ""
        if use_cache and bypass_cache:
            # Regeneration must retire the old answer even if the replacement
            # fails grounding checks and therefore cannot itself be cached.
            answer_cache.evict_question(norm_q, namespace=self.cache_namespace)
        cache_generation = answer_cache.generation()
        if use_cache and not bypass_cache:
            cached = answer_cache.get(cache_key)
            if cached is not None:
                if update_memory:
                    self.chain.memory.add_turn(norm_q, str(cached.get("final_answer") or cached.get("answer") or ""))
                cached["latency_ms"] = 0.0
                cached["cache_hit"] = True
                return cached

        if norm_attachment:
            try:
                uncached_params = inspect.signature(self._ask_uncached).parameters
                accepts_att = "attachment_context" in uncached_params or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in uncached_params.values()
                )
            except (TypeError, ValueError):
                accepts_att = False
            if accepts_att:
                payload = self._ask_uncached(
                    norm_q, update_memory, on_stage, on_token, attachment_context=norm_attachment
                )
            else:
                payload = self._ask_uncached(norm_q, update_memory, on_stage, on_token)
        else:
            payload = self._ask_uncached(norm_q, update_memory, on_stage, on_token)
        payload.setdefault("cache_hit", False)
        if use_cache and answer_cache.is_cacheable(payload):
            fresh_sources, resolved_model = self._cache_context(norm_attachment)
            if fresh_sources == sources:
                # Ollama can resolve the requested model tag during its first call.
                resolved_key = answer_cache.make_key(norm_q, namespace=self.cache_namespace,
                                                     context=repr((sources, resolved_model)))
                answer_cache.put(resolved_key, payload, generation=cache_generation)
        return payload

    def _cache_context(self, norm_attachment: str = "") -> tuple[tuple[Any, ...], str]:
        """Return the source revision and the current Ollama model tag separately."""
        builder = getattr(self.chain, "context_builder", None)
        if builder is not None and hasattr(builder, "refresh_corpus_revision"):
            corpus_rev = builder.refresh_corpus_revision()
        else:
            corpus_rev = getattr(builder, "corpus_revision", ())
        bm25 = getattr(self.chain, "bm25_retriever", None)
        metadata = getattr(bm25, "meta_file", None)
        bm25_meta = Path(metadata) if isinstance(metadata, (Path, str)) else BM25_INDEX_DIR / "index_meta.json"
        try:
            stat = bm25_meta.stat()
            bm25_rev = (str(bm25_meta), stat.st_mtime_ns, stat.st_size)
        except OSError:
            bm25_rev = (str(bm25_meta),)
        llm_mgr = getattr(self.chain, "llm_manager", None)
        model = getattr(llm_mgr, "model_name", "")
        base_url = getattr(llm_mgr, "base_url", "")
        context_tuple: tuple[Any, ...] = (
            __build__,
            corpus_rev,
            bm25_rev,
            base_url,
            vietnam_today().isoformat(),
        )
        if norm_attachment:
            att_hash = hashlib.sha256(norm_attachment.encode("utf-8")).hexdigest()
            context_tuple = (*context_tuple, att_hash)
        return context_tuple, str(model)

    def _ask_uncached(
        self,
        norm_q: str,
        update_memory: bool,
        on_stage: Optional[StageCallback],
        on_token: Optional[TokenCallback],
        attachment_context: Optional[str] = None,
    ) -> Dict[str, Any]:
        run_kwargs: Dict[str, Any] = {}
        try:
            run_params = inspect.signature(self.chain.run).parameters
            has_var_kw = any(
                p.kind == inspect.Parameter.VAR_KEYWORD for p in run_params.values()
            )
        except (TypeError, ValueError):
            run_params = {}
            has_var_kw = True

        for kw_name, kw_val in (
            ("update_memory", update_memory),
            ("on_stage", on_stage),
            ("on_token", (lambda draft: on_token(present_answer(draft, norm_q))) if on_token else None),
        ):
            if has_var_kw or kw_name in run_params:
                run_kwargs[kw_name] = kw_val
        if attachment_context and (has_var_kw or "attachment_context" in run_params):
            run_kwargs["attachment_context"] = attachment_context

        result: ChainExecutionResult = self.chain.run(norm_q, **run_kwargs)
        if result.is_smalltalk:
            fast = answer_smalltalk(norm_q, has_history=bool(self.chain.memory.history))
            if fast is not None:
                fast["latency_ms"] = result.total_latency_ms
                return fast

        val_resp = result.validated_response
        registry = result.formatted_context.chunk_metadata_registry
        # Deterministic calculator/guard branches can return before generation.
        # They must expose complete canonical sources just like model answers.
        if (val_resp.cited_chunk_ids and not val_resp.abstain and not val_resp.needs_clarification
                and not val_resp.verbatim_legal_text and getattr(self.chain, "context_builder", None)):
            from rag.statutory_lookup import full_cited_provisions, verbatim_provisions

            blocks = full_cited_provisions(
                self.chain.context_builder, result.formatted_context, val_resp.cited_chunk_ids,
                query=getattr(result, "resolved_query", "") or norm_q,
            )
            if blocks:
                val_resp.verbatim_legal_text = verbatim_provisions(blocks)
                if requests_verbatim(norm_q):
                    val_resp.final_answer += "\n\n### Nguyên văn điều khoản được viện dẫn\n\n" + val_resp.verbatim_legal_text

        blocks_by_id = {b.chunk_id: b for b in getattr(result.formatted_context, "evidence_blocks", ()) or ()}

        # Build Enriched Citations List
        enriched_citations: List[Dict[str, Any]] = []
        for cid in val_resp.cited_chunk_ids:
            meta = registry.get(cid, {})
            doc_id = meta.get("doc_id", "")
            doc_no = meta.get("document_no", "")
            raw_title = meta.get("document_title", "")
            doc_title = FRIENDLY_DOC_TITLES.get(doc_id) or FRIENDLY_DOC_TITLES.get(doc_no) or raw_title or "Văn bản pháp luật"

            art_num = meta.get("article_number")
            cl_num = meta.get("clause_number")
            pt = meta.get("point")
            art_title = meta.get("article_title", "")

            # Show the same complete provision used for generation, including
            # points assembled under a clause. It is collapsed in the UI.
            block = blocks_by_id.get(cid)
            if block:
                excerpt = block.content
            else:
                builder = getattr(self.chain, "context_builder", None)
                source = (builder._get_chunk_by_id(cid) or {}) if builder else meta
                excerpt = source.get("content") or source.get("text") or ""

            source_url, deep_link_url = citation_links(
                doc_id or cid.split("#")[0], doc_no, art_num, meta.get("official_source") or meta.get("source_url")
            )

            enriched_citations.append({
                "chunk_id": cid,
                "source_chunk_ids": list(getattr(block, "source_chunk_ids", ()) or (cid,)),
                "document_title": doc_title,
                "document_number": doc_no,
                "article": str(art_num) if art_num is not None else "",
                "article_number": str(art_num) if art_num is not None else "",
                "clause": str(cl_num) if cl_num is not None else "",
                "clause_number": str(cl_num) if cl_num is not None else "",
                "point": str(pt) if pt is not None else "",
                "article_title": art_title,
                "excerpt": excerpt,
                "source_url": source_url,
                "deep_link_url": deep_link_url,
            })

        # Build Per-Finding Citations for Compound Issues
        findings_data: List[Dict[str, Any]] = []
        if val_resp.legal_findings:
            for f in val_resp.legal_findings:
                f_cites = []
                f_cids = f.supporting_chunk_ids or []
                for cid in f_cids:
                    matching_c = next((c for c in enriched_citations if c["chunk_id"] == cid), None)
                    if matching_c:
                        f_cites.append(matching_c)
                findings_data.append({
                    "issue_id": f.issue_id or "",
                    "issue": f.issue or "",
                    "text": f.finding,
                    "citations": f_cites,
                    "grounding_status": f.grounding_status,
                    "grounding_reason": f.grounding_reason or "",
                })

        # Determine out_of_scope status
        is_out_of_scope = (
            result.route_decision.strategy == "out_of_scope"
            or val_resp.abstain_reason == "Out of scope"
            or (val_resp.abstain and "ngoài phạm vi" in val_resp.final_answer.lower())
        )

        # Dynamic Suggested Follow-up Chips
        suggested_followups = (
            val_resp.clarification_options
            if (val_resp.needs_clarification and (val_resp.clarification_options
                or val_resp.abstain_reason == "Legal applicability requires clarification"))
            else self._generate_followups(
                question=norm_q,
                needs_clarification=val_resp.needs_clarification,
                is_out_of_scope=is_out_of_scope,
                topic=val_resp.evidence_coverage.get("topic"),
            )
        )

        # Extract Clean Core Answer (strip redundant raw citation footers if already structured)
        clean_answer = val_resp.final_answer
        footer = (val_resp.formatted_citations or "").strip()
        if footer:
            # Remove only the backend-generated footer. A heading with the same
            # name inside the model's explanation must not truncate the answer.
            before, separator, after = clean_answer.rpartition(footer)
            if separator:
                clean_answer = (before.rstrip() + "\n\n" + after.lstrip()).strip()

        phantom_notice = ""
        notice_marker = "\n\n---\n*Lưu ý hệ thống:"
        if notice_marker in clean_answer:
            head_part, sep_notice, tail_notice = clean_answer.rpartition(notice_marker)
            if sep_notice:
                clean_answer = head_part.rstrip()
                phantom_notice = ("---\n*Lưu ý hệ thống:" + tail_notice).strip()

        # Canonical quotations contain legitimate cross-references to other
        # articles. Only model prose passes the phantom-citation scrubber.
        # This field is supplied by the backend, not by model output.
        trusted_quote = getattr(val_resp, "verbatim_legal_text", "")
        verbatim_heading = ""
        if trusted_quote and clean_answer.endswith(trusted_quote):
            clean_answer = clean_answer[:-len(trusted_quote)].rstrip()
            vh_marker = "### Nguyên văn điều khoản được viện dẫn"
            if clean_answer.endswith(vh_marker):
                clean_answer = clean_answer[:-len(vh_marker)].rstrip()
                verbatim_heading = vh_marker
        else:
            trusted_quote = ""

        # Preserve deterministic `### Lưu ý đối chiếu bắt buộc` (verbatim_note) blocks intact
        trusted_verbatim_note = ""
        note_marker = "### Lưu ý đối chiếu bắt buộc"
        if note_marker in clean_answer:
            prose_before, sep_note, note_after = clean_answer.partition(note_marker)
            if sep_note:
                clean_answer = prose_before.rstrip()
                trusted_verbatim_note = (sep_note + note_after).strip()

        # Defensive safety net: if clean_answer still looks like raw JSON, synthesize from findings
        if clean_answer.strip().startswith("{") and (
            '"findings"' in clean_answer or '"issue"' in clean_answer or '"conclusion"' in clean_answer
        ):
            if findings_data:
                from rag.output_validator import OutputValidator

                clean_answer = OutputValidator.synthesize_answer_from_findings(val_resp.legal_findings)
            else:
                try:
                    re_parsed = self.chain.validator.parse_llm_json(clean_answer)
                    if re_parsed.answer and not re_parsed.answer.strip().startswith("{"):
                        clean_answer = re_parsed.answer
                except Exception:
                    pass

        # E-numbers identify blocks in the generation context. The displayed
        # citation list can contain only a subset and can be in a different order.
        if (EvidenceMapper.EVIDENCE_ID_PATTERN.search(clean_answer)
                or any(EvidenceMapper.EVIDENCE_ID_PATTERN.search(fd["text"] or "") for fd in findings_data)):
            mapper = getattr(result.formatted_context, "evidence_mapper", None)
            if mapper is None:
                mapper = EvidenceMapper()
                mapper.register_blocks(getattr(result.formatted_context, "evidence_blocks", []) or [])
            clean_answer = mapper.replace_evidence_tokens_in_text(clean_answer, set(val_resp.cited_chunk_ids))
            for fd in findings_data:
                finding_ids = {citation["chunk_id"] for citation in fd["citations"]}
                fd["text"] = mapper.replace_evidence_tokens_in_text(fd["text"] or "", finding_ids)
        clean_answer = format_answer_markdown(present_answer(clean_answer, norm_q))

        # Phase 5H.3: CitationSanitizer - Sanitize phantom citations on UI boundary,
        # but NEVER mangle deterministic clarification prompts, abstain/out-of-scope
        # replies, verbatim_note blocks, or statutory cross-references inside cited chunks.
        if not (val_resp.needs_clarification or val_resp.abstain or is_out_of_scope):
            allowed_arts: Set[str] = {
                str(c.get("article")).strip()
                for c in enriched_citations
                if c.get("article")
            }
            for lock_cid in (result.locked_chunk_ids or []):
                lock_art = (registry.get(lock_cid) or {}).get("article_number")
                if lock_art is not None and str(lock_art).strip():
                    allowed_arts.add(str(lock_art).strip())
            cross_ref_texts: List[str] = [
                str(c.get("excerpt") or "")
                for c in enriched_citations
                if c.get("excerpt")
            ]
            for cid in val_resp.cited_chunk_ids:
                meta_txt = str((registry.get(cid) or {}).get("content") or "")
                if meta_txt:
                    cross_ref_texts.append(meta_txt)
            if trusted_quote:
                cross_ref_texts.append(trusted_quote)
            allowed_arts.update(_extract_cross_referenced_articles(cross_ref_texts))

            clean_answer, _ = CitationSanitizer.sanitize(clean_answer, allowed_arts)
            clean_answer = _cleanup_partial_list_sanitization(clean_answer)
            for fd in findings_data:
                if fd.get("text"):
                    fd["text"], _ = CitationSanitizer.sanitize(fd["text"], allowed_arts)
                    fd["text"] = _cleanup_partial_list_sanitization(fd["text"])

        clean_answer = number_finding_sections(clean_answer, findings_data)
        # A model may return one unstructured paragraph alongside complete,
        # separately verified explanations. Use those explanations for display.
        if (len(findings_data) > 1 and val_resp.is_fully_grounded
                and not (val_resp.abstain or val_resp.needs_clarification or is_out_of_scope)
                and not re.search(r"(?m)^(?:#|>|\||`{3}|~{3}|\d+[.)]\s)", clean_answer)
                and all(f["grounding_status"] == "grounded" and f["citations"] and f["text"]
                        for f in findings_data)):
            clean_answer = "\n\n".join(
                f"{issue_heading(index, finding['issue'])}\n\n{finding['text']}"
                for index, finding in enumerate(findings_data, 1)
            )

        if trusted_verbatim_note:
            clean_answer = (clean_answer.rstrip() + "\n\n" + trusted_verbatim_note).strip()
        if trusted_quote:
            if verbatim_heading:
                clean_answer = (clean_answer.rstrip() + "\n\n" + verbatim_heading + "\n\n" + trusted_quote).strip()
            else:
                clean_answer = (clean_answer.rstrip() + "\n\n" + trusted_quote).strip()
        if phantom_notice:
            clean_answer = (clean_answer.rstrip() + "\n\n" + phantom_notice).strip()

        return {
            "answer": clean_answer,
            "raw_answer": val_resp.raw_answer,
            "final_answer": val_resp.final_answer,
            "findings": findings_data,
            "citations": enriched_citations,
            "abstain": val_resp.abstain,
            "abstain_reason": val_resp.abstain_reason,
            "phantom_citations": getattr(val_resp, "phantom_citations", []),
            "needs_clarification": val_resp.needs_clarification,
            "clarification_question": val_resp.clarification_question,
            "clarification_options": val_resp.clarification_options,
            "out_of_scope": is_out_of_scope,
            "suggested_followups": suggested_followups,
            "latency_ms": result.total_latency_ms,
            "locked_chunk_ids": result.locked_chunk_ids,
            "case_analysis": val_resp.case_analysis,
            "evidence_coverage": val_resp.evidence_coverage,
            "unresolved_issue_ids": val_resp.unresolved_issue_ids,
            "is_fully_grounded": val_resp.is_fully_grounded,
            "is_smalltalk": False,
            "retrieval_method": result.retrieval_method,
            "retrieval_trace": _retrieval_trace(result, set(val_resp.cited_chunk_ids)),
            "graph_expanded_chunk_ids": result.graph_expanded_chunk_ids,
        }

    def _generate_followups(
        self,
        question: str,
        needs_clarification: bool,
        is_out_of_scope: bool,
        topic: str | None = None,
    ) -> List[str]:
        """Generates dynamic quick-reply chips tailored to conversational state."""
        q_lower = question.lower()

        if topic == "termination_entitlements":
            return [
                "Tiền lương tính trợ cấp thôi việc xác định thế nào?",
                "Chưa nghỉ hết phép năm khi thôi việc có được trả tiền không?",
                "Khi nghỉ việc, công ty phải trả lại giấy tờ nào cho tôi?",
            ]

        if needs_clarification:
            if any(k in q_lower for k in ["thử việc", "thu viec"]):
                return [
                    "Người quản lý doanh nghiệp",
                    "Cao đẳng trở lên",
                    "Trung cấp / kỹ thuật",
                    "Công việc khác",
                    "Tôi không rõ",
                ]
            if any(k in q_lower for k in ["nghỉ việc", "báo trước", "chấm dứt", "thôi việc"]):
                return [
                    "Hợp đồng không xác định thời hạn",
                    "Hợp đồng 12 - 36 tháng",
                    "Hợp đồng dưới 12 tháng",
                    "Tổ lái tàu bay",
                    "Tôi không rõ",
                ]
            if any(k in q_lower for k in ["làm thêm", "tăng ca", "thêm giờ"]):
                return [
                    "Giới hạn trong 01 ngày",
                    "Giới hạn trong 01 tháng",
                    "Giới hạn trong 01 năm",
                    "Tôi không rõ",
                ]
            if any(k in q_lower for k in ["phép năm", "nghỉ phép", "nghi phep"]):
                return [
                    "Điều kiện làm việc bình thường",
                    "Nghề nặng nhọc, độc hại",
                    "Nghề đặc biệt nặng nhọc, độc hại",
                    "Tôi không rõ",
                ]
            return []

        if is_out_of_scope:
            return [
                "Thử việc tối đa bao nhiêu ngày?",
                "Thời hạn báo trước khi nghỉ việc",
                "Làm thêm ngày lễ được tính lương thế nào?",
                "Các hình thức xử lý kỷ luật lao động",
            ]

        # Contextual related questions for regular answers
        if "sa thải" in q_lower and any(term in q_lower for term in ("bỏ việc", "tự ý nghỉ", "vắng mặt")):
            return [
                "Những trường hợp nào được coi là có lý do chính đáng khi bỏ việc để xét sa thải?",
                "Thời hiệu xử lý kỷ luật lao động là bao lâu?",
                "Thời hiệu khởi kiện tranh chấp sa thải là bao lâu?",
            ]
        if any(k in q_lower for k in ["nghỉ việc riêng", "kết hôn", "tang lễ", "nghỉ cưới", "nghỉ tang"]):
            return ["Con kết hôn được nghỉ mấy ngày?", "Anh chị em ruột mất được nghỉ mấy ngày?", "Nghỉ việc riêng có phải thông báo trước không?"]
        if any(k in q_lower for k in ["thai sản", "sinh con"]):
            return ["Lao động nam có vợ sinh con được nghỉ bao nhiêu ngày?", "Nghỉ việc trước khi sinh có được hưởng thai sản không?", "Hồ sơ hưởng chế độ thai sản gồm những gì?"]
        if "trợ cấp thôi việc" in q_lower:
            return ["Thời gian đóng bảo hiểm thất nghiệp có tính trợ cấp thôi việc không?", "Tiền lương tính trợ cấp thôi việc xác định thế nào?", "Trợ cấp thôi việc khác trợ cấp mất việc làm thế nào?"]
        if any(k in q_lower for k in ["nguyên tắc giao kết", "nguyên tắc nền tảng khi giao kết", "giao kết hđlđ dựa trên"]):
            return [
                "Người sử dụng lao động phải cung cấp những thông tin gì?",
                "Người lao động phải cung cấp những thông tin gì?",
                "Hành vi nào bị cấm khi giao kết HĐLĐ?",
            ]
        if any(k in q_lower for k in ["đi làm trước", "vào làm trước", "làm chính thức rồi", "mới ký hđlđ", "chưa ký hợp đồng", "chưa có hợp đồng", "hẹn ký sau", "ký hợp đồng sau"]):
            return [
                "Không ký hợp đồng bằng văn bản bị xử phạt thế nào?",
                "Quyền lợi những ngày làm trước khi ký được tính ra sao?",
                "Hợp đồng dưới 01 tháng có cần lập thành văn bản không?",
            ]
        if any(k in q_lower for k in ["sếp đấm", "sếp đánh", "sếp tát", "hành hung", "đánh đập", "ngược đãi"]):
            return [
                "Tôi cần thu thập chứng cứ gì?",
                "Tôi có được nghỉ việc ngay không cần báo trước?",
                "Khi nào tôi nên trình báo Công an?",
            ]
        if any(k in q_lower for k in ["thỏa thuận công việc", "thoả thuận công việc", "không phải hợp đồng lao động", "giữ giấy tờ", "giấy tờ tùy thân"]):
            return [
                "Thủ tục yêu cầu hòa giải tranh chấp tiền công?",
                "Thời hiệu khởi kiện tranh chấp lao động là bao lâu?",
                "Mức phạt khi giữ giấy tờ tùy thân của người lao động?",
            ]
        if any(k in q_lower for k in ["thử việc"]):
            return [
                "Tiền lương trong thời gian thử việc?",
                "Kết thúc thử việc không báo thì sao?",
                "Có được thử việc 2 lần không?",
            ]
        if any(k in q_lower for k in ["nghỉ việc", "báo trước"]):
            return [
                "Trường hợp nào nghỉ việc không cần báo trước?",
                "Bao lâu sau khi nghỉ việc thì công ty phải thanh toán tiền?",
                "Chưa nghỉ hết phép năm có được thanh toán tiền không?",
            ]
        if any(k in q_lower for k in ["làm thêm giờ", "làm thêm ngày", "lương làm thêm", "tiền lương làm thêm", "tăng ca", "làm ngoài giờ"]):
            return [
                "Làm việc vào ban đêm được trả thêm bao nhiêu %?",
                "Làm thêm ngày lễ được trả bao nhiêu % lương?",
                "Công ty có được ép làm thêm giờ không?",
            ]

        return [
            "Thời gian thử việc tối đa?",
            "Thời hạn báo trước khi nghỉ việc?",
            "Quy định về ngày nghỉ phép năm?",
        ]
