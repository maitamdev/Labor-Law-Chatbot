"""High-confidence question-pattern hints backed by statutory text.

The 1,000 QA answers are intentionally *not* exposed to the model. A close
question match may only nominate cited legal chunks; evidence selection and
citation validation still decide what can be used in the final answer.
"""
from __future__ import annotations

import difflib
import json
import re
import unicodedata
from itertools import zip_longest
from pathlib import Path
from typing import Any

from config.settings import ANCHOR_HARD_LOCK_ENABLED, PRODUCTION_CORPUS_PATH
from rag.anchor_lock_policy import evaluate_anchor_hard_lock, material_facts, statutory_articles
from rag.evidence_mapper import statutory_sort_key

DEFAULT_ANCHORS = Path(__file__).resolve().parents[1] / "data/processed/qa_question_anchors.jsonl"
CANTHO_SITUATIONS = Path(__file__).resolve().parents[1] / "data/processed/cantho_legal_situations.json"


def _normal(text: str) -> str:
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKC", text).lower()).strip()


def _tokens(text: str) -> set[str]:
    return set(re.findall(r"\w+", _normal(text)))


def _resolve_clause_intros(hints: list[dict], retrieved: list[dict]) -> list[dict]:
    """A list introduction is context. Promote the independently retrieved points that state its rules."""
    ranked = []
    used = set()
    for hint in hints:
        cid = hint["chunk_id"]
        if hint.get("content", "").rstrip().endswith(":") and re.fullmatch(r"[^#]+#d\w+(?:-k\w+)?", cid):
            for item in retrieved:
                child = item["chunk_id"]
                if (child.startswith(cid + "-") and child not in used and item.get("content")
                        and not item["content"].rstrip().endswith(":")):
                    ranked.append(item)
                    used.add(child)
            # A heading by itself cannot support an eligibility decision.
            continue
        if cid not in used:
            ranked.append(hint)
            used.add(cid)
    return ranked


def _prioritize_specific_clause(query: str, clauses: list[dict]) -> None:
    """Keep all clauses, but put a uniquely identified fact before unrelated siblings."""
    if len(clauses) < 2 or re.search(r"nguyên văn|toàn (?:bộ|văn)|liệt kê", query, re.I):
        return
    boilerplate = set("có là với khi cho của vào và để này đó được không phải người sử dụng lao động làm việc "
                      "hợp đồng điều khoản tại theo hoặc về thì là có thể các một những trong ra đối thực hiện".split())
    terms = {w for w in _tokens(query) - boilerplate if w.isalpha() and len(w) > 1}
    shared = [terms & _tokens(c.get("content", "")) for c in clauses]
    unique = [sum(sum(term in other for other in shared) == 1 for term in words) for words in shared]
    order = sorted(range(len(clauses)), key=lambda i: unique[i], reverse=True)
    if unique[order[0]] >= 2 and unique[order[0]] - unique[order[1]] >= 2:
        clauses.insert(0, clauses.pop(order[0]))


class QuestionLawAnchorIndex:
    def __init__(self, anchor_path: Path = DEFAULT_ANCHORS, corpus_path: Path = PRODUCTION_CORPUS_PATH):
        self.anchor_path = Path(anchor_path)
        self.corpus_path = Path(corpus_path)
        self._questions: list[tuple[dict[str, Any], str, set[str]]] | None = None
        self._by_article: dict[tuple[str, str], list[dict[str, Any]]] | None = None
        self._by_id: dict[str, dict[str, Any]] | None = None

    def _load(self) -> None:
        if self._questions is not None:
            return
        if not self.anchor_path.is_file() or not self.corpus_path.is_file():
            self._questions, self._by_article, self._by_id = [], {}, {}
            return
        anchors = [json.loads(line) for line in self.anchor_path.read_text(encoding="utf-8").splitlines() if line.strip()]
        existing_norm = {_normal(row["question"]) for row in anchors if row.get("question")}
        for row in self._load_cantho_anchor_rows():
            if _normal(row.get("question", "")) not in existing_norm:
                anchors.append(row)
        # Share the immutable corpus snapshot already used by ContextBuilder.
        # Only conversational state is session-local; re-parsing all legal
        # chunks for each new chat wastes memory and first-response time.
        from rag.context_builder import ContextBuilder

        cache = ContextBuilder(corpus_path=str(self.corpus_path))._corpus_cache or {}
        self._by_article = {key: rows for key, rows in cache.get("by_article", {}).items() if key[0] != "ND_12_2022"}
        by_id: dict[str, dict[str, Any]] = cache.get("by_id") or {}
        self._by_id = by_id
        for row in anchors:
            # Older reviewed rows used BL for the Labor Code. Resolve it only
            # when the row names this law/article and the exact passage exists.
            refs = {(ref["doc_id"], str(ref["article_number"])) for ref in row.get("law_anchors", [])}
            ids = []
            for cid in row.get("reviewed_chunk_ids") or []:
                if cid.startswith("BL#"):
                    canonical = "VBHN_18_2026" + cid[2:]
                    passage = by_id.get(canonical, {})
                    if (passage.get("doc_id"), str(passage.get("article_number"))) in refs:
                        cid = canonical
                ids.append(cid)
            row["reviewed_chunk_ids"] = ids
        self._questions = [(row, _normal(row["question"]), _tokens(row["question"])) for row in anchors]

    @staticmethod
    def _load_cantho_anchor_rows() -> list[dict[str, Any]]:
        """Official PBGDPL Can Tho scenario questions (statutory anchors only, no answer text)."""
        if not CANTHO_SITUATIONS.is_file():
            return []
        rows: list[dict[str, Any]] = []
        for sit in json.loads(CANTHO_SITUATIONS.read_text(encoding="utf-8")):
            law_anchors: list[dict[str, str]] = []
            for art_label in sit.get("articles") or []:
                m = re.search(r"(\d+[a-z]?)", str(art_label), re.IGNORECASE)
                if m:
                    law_anchors.append({"doc_id": "VBHN_18_2026", "article_number": m.group(1)})
            if not law_anchors:
                continue
            rows.append(
                {
                    "id": f"cantho_sit_{int(sit['number']):03d}",
                    "question": sit["question"],
                    "law_anchors": law_anchors,
                    "reviewed_chunk_ids": [],
                    "source": "pbgdpl.cantho.gov.vn",
                }
            )
        return rows

    @staticmethod
    def _match_thresholds(query: str) -> tuple[float, float, float, int]:
        """Return (min_similarity, min_similarity_with_containment, min_containment, min_token_overlap)."""
        if len(_normal(query)) >= 120:
            return 0.78, 0.68, 0.55, 3
        return 0.86, 0.70, 0.60, 4

    def matching_question(self, query: str) -> dict[str, Any] | None:
        scored = self.matching_question_scored(query)
        return scored[0] if scored else None

    def ranked_question_matches(self, query: str, top_n: int = 3) -> list[tuple[dict[str, Any], float, float]]:
        """Return [(row, combined_score, sequence_similarity), ...] best first."""
        self._load()
        if not self._questions:
            return []
        q_text, q_tokens = _normal(query), _tokens(query)
        min_sim, min_sim_contain, min_contain, min_overlap = self._match_thresholds(query)
        if len(q_tokens) < min_overlap:
            return []
        shortlist: list[tuple[float, dict[str, Any], str]] = []
        query_facts = material_facts(q_text)
        for row, text, tokens in self._questions:
            overlap = len(q_tokens & tokens)
            containment = overlap / max(1, len(tokens))
            if overlap >= min_overlap and containment >= min_contain and material_facts(text) == query_facts:
                shortlist.append((containment, row, text))
        shortlist.sort(key=lambda item: (item[2] == q_text, item[0]), reverse=True)
        ranked: list[tuple[dict[str, Any], float, float]] = []
        for containment, row, text in shortlist[:25]:
            seq_sim = difflib.SequenceMatcher(None, q_text, text).ratio()
            if seq_sim >= min_sim or (seq_sim >= min_sim_contain and containment >= 0.85):
                score = seq_sim + 0.1 * containment
                ranked.append((row, score, seq_sim))
        ranked.sort(key=lambda item: item[1], reverse=True)
        return ranked[:top_n]

    def matching_question_scored(self, query: str) -> tuple[dict[str, Any], float] | None:
        ranked = self.ranked_question_matches(query, top_n=1)
        if not ranked:
            return None
        row, score, _seq = ranked[0]
        return row, score

    def chunks_for_confident_statutory_lock(
        self,
        query: str,
        limit: int = 12,
        retrieval_candidates: list[dict[str, Any]] | None = None,
    ) -> list[dict[str, Any]]:
        """Hard-lock only on high-precision pattern match + retrieval agreement."""
        if not ANCHOR_HARD_LOCK_ENABLED:
            return []
        ranked = self.ranked_question_matches(query, top_n=2)
        if not ranked:
            return []
        row, score, seq_sim = ranked[0]
        anchor_arts = {str(a["article_number"]) for a in row.get("law_anchors", [])}
        q_low = (query or "").lower()
        # Guard against noisy Điều 5 general-rights anchor overriding minor/student labor regime (Điều 143-147)
        if any(
            k in q_low
            for k in ("học sinh", "chưa thành niên", "trẻ em", "dưới 15 tuổi", "chưa đủ 15 tuổi", "chưa đến 15 tuổi", "< 15 tuổi", "dưới 18 tuổi", "chưa đủ 18 tuổi")
        ) and not anchor_arts.intersection({"143", "144", "145", "146", "147"}):
            return []
        runner_up = None
        if len(ranked) > 1:
            q0 = _normal(row.get("question", ""))
            for row2, score2, _ in ranked[1:]:
                if _normal(row2.get("question", "")) != q0:
                    runner_up = score2
                    break
        decision = evaluate_anchor_hard_lock(
            query,
            row,
            score,
            seq_sim,
            runner_up,
            retrieval_candidates,
        )
        if not decision.allow_lock:
            return []
        reviewed = list(dict.fromkeys(row.get("reviewed_chunk_ids") or []))
        retrieved = retrieval_candidates or []
        if reviewed:
            # Same article is insufficient: sibling points can govern different people.
            # A reviewed answer with multiple provisions needs support for every one.
            found_ids = {item.get("chunk_id", "") for item in retrieved}
            if len(reviewed) > limit or not all(
                any(cid == ref or cid.startswith(ref + "-") for cid in found_ids) for ref in reviewed
            ):
                return []
            nominated = self.lookup_chunk_ids(reviewed)
            if len(nominated) != len(reviewed):
                return []
            # A verified reference can designate a complete enumerated clause.
            # Supply its points, without pulling in neighboring clauses.
            expanded = []
            for item in nominated:
                meta = item["metadata"]
                if not meta.get("point") and meta.get("clause_number") and item["content"].rstrip().endswith(":"):
                    article = (self._by_article or {}).get((meta["doc_id"], str(meta["article_number"])), [])
                    points = [p["chunk_id"] for p in article if p.get("point")
                              and str(p.get("clause_number")) == str(meta["clause_number"])]
                    if not points:
                        return []
                    expanded.extend(self.lookup_chunk_ids(points))
                else:
                    expanded.append(item)
            nominated = expanded
        else:
            nominated = self.nominate(query, limit=limit)
        chunks = _resolve_clause_intros(nominated, retrieved)
        if len(chunks) > limit:
            return []
        if not chunks:
            return []
        anchors = statutory_articles(row.get("law_anchors") or ())
        selected = statutory_articles(chunks)
        if not (anchors & selected) or (not reviewed and not anchors.issubset(selected)):
            return []
        return chunks

    def nominate(self, query: str, limit: int = 12) -> list[dict[str, Any]]:
        row = self.matching_question(query)
        if not row:
            return []
        anchor_arts = {str(a["article_number"]) for a in row.get("law_anchors", [])}
        q_low = (query or "").lower()
        if any(
            k in q_low
            for k in ("học sinh", "chưa thành niên", "trẻ em", "dưới 15 tuổi", "chưa đủ 15 tuổi", "chưa đến 15 tuổi", "< 15 tuổi", "dưới 18 tuổi", "chưa đủ 18 tuổi")
        ) and "5" in anchor_arts and not anchor_arts.intersection({"143", "144", "145", "146", "147"}):
            return []
        self._load()
        assert self._by_article is not None
        assert self._by_id is not None
        q_tokens = _tokens(query)
        reviewed_ids = [chunk_id for chunk_id in row.get("reviewed_chunk_ids", []) if chunk_id in self._by_id]
        nominated = [self._by_id[chunk_id] for chunk_id in reviewed_ids]

        law_anchors = row.get("law_anchors", []) or []
        per_anchor_clauses: list[list[dict[str, Any]]] = []
        for ref in law_anchors:
            key = (ref["doc_id"], str(ref["article_number"]))
            chunks = self._by_article.get(key, [])
            # Prefer full clause-level chunks (which already contain all sub-points)
            # so sub-point fragments never crowd out sibling clauses.
            clause_chunks = [c for c in chunks if not c.get("point")] or list(chunks)
            clause_chunks.sort(key=lambda c: statutory_sort_key(c.get("clause_number")))
            _prioritize_specific_clause(query, clause_chunks)
            per_anchor_clauses.append(clause_chunks)

        remaining_budget = max(0, limit - len(nominated))
        total_anchor_clauses = sum(len(grp) for grp in per_anchor_clauses)
        if total_anchor_clauses > remaining_budget:
            n_anchors = max(1, len(per_anchor_clauses))
            per_art = max(3, (max(limit, 6) + n_anchors - 1) // n_anchors)
            for i, grp in enumerate(per_anchor_clauses):
                ranked = sorted(
                    grp,
                    key=lambda chunk: (
                        len(q_tokens & _tokens((chunk.get("article_title") or "") + " " + (chunk.get("content") or ""))),
                    ),
                    reverse=True,
                )
                chosen = ranked[:per_art]
                chosen.sort(key=lambda c: statutory_sort_key(c.get("clause_number")))
                per_anchor_clauses[i] = chosen

        # A long first article must not consume every context slot before the
        # clauses of the second issue. Preserve the order within each article.
        for tranche in zip_longest(*per_anchor_clauses):
            nominated.extend(chunk for chunk in tranche if chunk is not None)

        seen = set()
        results = []
        for chunk in nominated:
            if chunk["chunk_id"] in seen:
                continue
            seen.add(chunk["chunk_id"])
            results.append({
                "chunk_id": chunk["chunk_id"],
                "score": 1.0,
                "content": chunk["content"],
                "retrieval_text": chunk.get("retrieval_text") or chunk["content"],
                "metadata": chunk,
            })
            if len(results) >= limit:
                break
        return results

    def lookup_chunk_ids(self, chunk_ids: list[str] | tuple[str, ...]) -> list[dict[str, Any]]:
        """Load exact statutory chunks for a verified legal-concept rule."""
        self._load()
        assert self._by_id is not None
        return [
            {
                "chunk_id": chunk_id,
                "score": 1.0,
                "content": self._by_id[chunk_id]["content"],
                "retrieval_text": self._by_id[chunk_id].get("retrieval_text") or self._by_id[chunk_id]["content"],
                "metadata": self._by_id[chunk_id],
            }
            for chunk_id in chunk_ids if chunk_id in self._by_id
        ]

    def enrich(self, query: str, candidates: list[dict[str, Any]], limit: int = 8) -> list[dict[str, Any]]:
        nominated = self.nominate(query, limit=limit)
        if not nominated:
            return candidates
        # Promote hints only within independently retrieved articles. A suggested
        # sibling can help, but the hint must not supply its own corroboration.
        articles = statutory_articles(candidates[:12])
        hits = {item["chunk_id"]: item for item in candidates}
        supported = _resolve_clause_intros(
            [hits.get(item["chunk_id"], item) for item in nominated if statutory_articles((item,)) & articles],
            candidates[:12],
        )[:limit]
        seen = {item["chunk_id"] for item in supported}
        return supported + [item for item in candidates if item.get("chunk_id") not in seen]
