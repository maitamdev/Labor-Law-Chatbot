# -*- coding: utf-8 -*-
"""
VietLabor AI - Hybrid GraphRAG Retriever (Model 3)
Unifies Dense Vector Search (ChromaDB), Sparse Lexical Search (BM25s),
and Knowledge Graph Traversal (Neo4j) into a single cohesive retrieval engine.
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Tuple, Union

from graph.retriever import LegalGraphRetriever
from graph.schema import normalize_article_number
from rag.benefit_evidence import benefit_request
from rag.bm25_retriever import BM25Retriever
from rag.corpus_effective_status import ranking_event, ranking_provision
from rag.dense_retriever import DenseRetriever
from rag.hybrid_retriever import HybridRetriever
from rag.reranker import DEFAULT_MAX_RERANK_CANDIDATES, CrossEncoderReranker
from rag.retrieval_hints import asks_for_substantive_rule, prefer_applicable_scope, prefer_governing_rule

logger = logging.getLogger(__name__)


class HybridGraphRetriever(HybridRetriever):
    """Hybrid GraphRAG retriever combining:
    1. Lexical retrieval via BM25s (exact keywords, article numbers, fine sums).
    2. Dense retrieval via ChromaDB + BGE-M3 (semantic concepts).
    3. Graph retrieval via Neo4j (statutory bridges, multi-hop penalty and hierarchy tracing).
    4. Single-pass optional Cross-Encoder reranking over the combined candidate pool.
    """

    def __init__(
        self,
        bm25_retriever: Optional[BM25Retriever] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        graph_retriever: Optional[LegalGraphRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        use_reranker: Optional[bool] = None,
        rrf_k: int = 60,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        graph_weight: float = 1.2,
        max_graph_chunks: int = 6,
        index_version: str = "v3",
    ):
        if use_reranker is None:
            # Injected retrieval fixtures/callers keep their chosen ranking.
            if reranker is None and bm25_retriever is None and dense_retriever is None:
                reranker = CrossEncoderReranker.for_local_chat()
            use_reranker = reranker is not None
        super().__init__(
            bm25_retriever=bm25_retriever,
            dense_retriever=dense_retriever,
            reranker=reranker,
            use_reranker=use_reranker,
            rrf_k=rrf_k,
            bm25_weight=bm25_weight,
            dense_weight=dense_weight,
            index_version=index_version,
        )
        self.graph_retriever = graph_retriever or LegalGraphRetriever()
        self.graph_weight = graph_weight
        self.max_graph_chunks = max_graph_chunks
        self.max_chunks_per_related_article = 3
        self.last_graph_expansion: int = 0

    @property
    def graph_available(self) -> bool:
        try:
            return bool(self.graph_retriever.is_available())
        except Exception:
            return False

    def _finalize_candidates(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        out_k: int,
        should_rerank: bool,
        scope_query: str = "",
    ) -> List[Dict[str, Any]]:
        if not candidates or out_k <= 0:
            return []
        benefit = benefit_request(query)
        if benefit:
            candidates = benefit.order(candidates, getattr(self.bm25_retriever, "get_chunk", None))
        substantive = asks_for_substantive_rule(query)
        if substantive:
            candidates = prefer_governing_rule(candidates)
        candidates = prefer_applicable_scope(query, candidates, scope_query)
        if should_rerank and self.reranker is not None:
            pool_cap = int(
                getattr(self.reranker, "max_candidates", DEFAULT_MAX_RERANK_CANDIDATES)
                or DEFAULT_MAX_RERANK_CANDIDATES
            )
            ranked = self.reranker.rerank(query, candidates[:pool_cap], top_k=pool_cap)
            ranked += candidates[pool_cap:]
            if benefit:
                ranked = benefit.order(ranked)
            ranked = prefer_governing_rule(ranked) if substantive else ranked
            return prefer_applicable_scope(query, ranked, scope_query)[:out_k]
        return candidates[:out_k]

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_multiplier: int = 4,
        expand_graph: bool = True,
        *,
        apply_rerank: bool = True,
        rank_query: Optional[str] = None,
        case_query: str = "",
    ) -> List[Dict[str, Any]]:
        """Executes Hybrid GraphRAG retrieval with at-most-once Cross-Encoder reranking.

        1. BM25 + Dense candidates fused with RRF (`apply_rerank=False` to avoid double reranking).
        2. If Neo4j is reachable, the top hits seed a GUIDES/PENALIZES/REFERENCES/AMENDS traversal;
           linked articles are loaded from the canonical corpus and added as candidates
           (tagged retrieval_source="graph"). Candidates that are also graph-linked get a score boost.
        3. Single-pass optional Cross-Encoder reranking over the combined hybrid + graph candidate pool.

        When Neo4j is offline the result is exactly the base hybrid result.
        """
        self.last_graph_expansion = 0
        if top_k <= 0:
            return []

        should_rerank = bool(apply_rerank and getattr(self, "use_reranker", False) and self.reranker is not None)
        if should_rerank:
            pool_cap = int(
                getattr(self.reranker, "max_candidates", DEFAULT_MAX_RERANK_CANDIDATES)
                or DEFAULT_MAX_RERANK_CANDIDATES
            )
            base_top_k = max(top_k, min(top_k * 3, pool_cap))
        else:
            base_top_k = top_k

        base_candidates = super().retrieve(
            query=query,
            top_k=base_top_k,
            candidate_multiplier=candidate_multiplier,
            apply_rerank=False,
            rank_query=rank_query,
            case_query=case_query,
        )
        if not base_candidates:
            return []
        if base_candidates[0].get("retrieval_source") in {"exact_reference", "article_title"}:
            return base_candidates[:top_k]
        if not expand_graph or not self.graph_available:
            return self._finalize_candidates(rank_query or query, base_candidates, top_k, should_rerank, case_query)

        # Seeds: distinct (doc_id, article) among the top hits (capped at 8 seeds).
        seed_window = min(max(top_k, 5), 8)
        seed_scores: Dict[Tuple[str, Union[int, str]], float] = {}
        for cand in base_candidates[:seed_window]:
            meta = cand.get("metadata") or {}
            doc_id = meta.get("doc_id")
            art = normalize_article_number(meta.get("article_number"))
            if doc_id and art is not None and (doc_id, art) not in seed_scores:
                seed_scores[(doc_id, art)] = float(cand.get("score") or 0.0)
        if not seed_scores:
            return self._finalize_candidates(rank_query or query, base_candidates, top_k, should_rerank, case_query)

        try:
            related = self.graph_retriever.expand_related_chunks(
                [{"doc_id": d, "number": n} for d, n in seed_scores],
                limit=self.max_graph_chunks * 8,
            )
        except Exception as exc:  # never let the graph break answering
            logger.warning("Graph expansion failed, using hybrid results only: %s", exc)
            return self._finalize_candidates(rank_query or query, base_candidates, top_k, should_rerank, case_query)

        # Keep top_k base candidates when not reranking; when reranking, allow wider RRF pool + graph chunks
        active_base = base_candidates if should_rerank else base_candidates[:top_k]
        by_id = {c["chunk_id"]: c for c in active_base}
        added: List[Dict[str, Any]] = []
        per_article: Dict[Tuple[Any, Any], int] = {}
        event = ranking_event(rank_query or query, case_query)
        for rec in related:
            cid = rec.get("chunk_id")
            if not cid:
                continue
            seed_art = normalize_article_number(rec.get("seed_article"))
            seed_key = (str(rec.get("seed_doc_id") or ""), seed_art if seed_art is not None else rec.get("seed_article"))
            seed_score = seed_scores.get(seed_key, 0.0)  # type: ignore[arg-type]
            tag = {
                "graph_relation": rec.get("relation"),
                "graph_seed": f"{seed_key[0]} Điều {seed_key[1]}",
            }
            if cid in by_id:
                existing = by_id[cid]
                if not existing.get("has_graph_expansion"):
                    existing["score"] = float(existing.get("score") or 0.0) * self.graph_weight
                    existing.update(tag, has_graph_expansion=True)
                continue
            if len(added) >= self.max_graph_chunks:
                continue
            art_key = (rec.get("doc_id"), normalize_article_number(rec.get("article_number")))
            if per_article.get(art_key, 0) >= self.max_chunks_per_related_article:
                continue
            chunk = self.bm25_retriever.get_chunk(cid, score=seed_score * 0.9)
            if chunk is None:
                continue  # graph node not in the current canonical corpus
            chunk = ranking_provision(chunk, event, self.bm25_retriever.get_chunk)
            if chunk is None or chunk["chunk_id"] in by_id:
                continue
            status = str((chunk.get("metadata") or {}).get("status") or chunk.get("status") or "").upper()
            if status == "REPEALED" and not (event and event.explicit):
                continue
            chunk.update(tag, retrieval_source="graph", has_graph_expansion=True)
            per_article[art_key] = per_article.get(art_key, 0) + 1
            by_id[chunk["chunk_id"]] = chunk
            added.append(chunk)

        self.last_graph_expansion = len(added)
        merged = sorted(by_id.values(), key=lambda x: float(x.get("score") or 0.0), reverse=True)
        return self._finalize_candidates(
            rank_query or query,
            merged,
            out_k=top_k + len(added),
            should_rerank=should_rerank,
            scope_query=case_query,
        )
