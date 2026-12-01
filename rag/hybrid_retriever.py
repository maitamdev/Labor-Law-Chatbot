# -*- coding: utf-8 -*-
"""
VietLabor AI - Hybrid Retriever
Fuses BM25 lexical search and BGE-M3 dense vector search
using Reciprocal Rank Fusion (RRF) to avoid score scaling distortion.
"""
from __future__ import annotations

import logging
from typing import Any, Callable, Dict, List, Optional

from config.settings import BM25_INDEX_DIR, CHROMA_INDEX_DIR, PRODUCTION_CORPUS_PATH, STORAGE_DIR
from rag.benefit_evidence import benefit_request
from rag.bm25_retriever import BM25Retriever
from rag.corpus_effective_status import demote_repealed_candidates, ranking_event, ranking_provision
from rag.dense_retriever import DenseRetriever
from rag.legal_time import assess_source
from rag.query_processor import without_administrative_preamble
from rag.reranker import DEFAULT_MAX_RERANK_CANDIDATES, CrossEncoderReranker
from rag.retrieval_hints import asks_for_substantive_rule, prefer_applicable_scope, prefer_governing_rule
from rag.retrieval_query import prepare_retrieval_query
from rag.statutory_reference import parse_requested_provision, procedural_heading, requested_list_title
from rag.vectorstore import LegalVectorStore

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60


def retrieve_for_issue(retriever: HybridRetriever, question: str, retrieval_query: str, *,
                       top_k: int, case_query: str = "") -> list[dict[str, Any]]:
    """Run issue-aware search, with support for simple retrieval backends."""
    search: Callable[..., list[dict[str, Any]]] | None = getattr(retriever, "retrieve_issue", None)
    if callable(search):
        if case_query and isinstance(retriever, HybridRetriever):
            return search(question, retrieval_query, top_k=top_k, case_query=case_query)
        return search(question, retrieval_query, top_k=top_k)
    return retriever.retrieve(retrieval_query, top_k=top_k)


def fuse_issue_rankings(rankings: Dict[str, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Reserve each issue's first hit, then rank remaining provisions by reciprocal ranks."""
    candidates: dict[str, dict] = {}
    first_hits: dict[str, None] = {}
    for issue_id, rows in rankings.items():
        seen = set()
        for row in rows:
            cid = row.get("chunk_id")
            if not cid or cid in seen:
                continue
            seen.add(cid)
            if len(seen) == 1:
                first_hits[cid] = None
            if cid not in candidates:
                candidates[cid] = dict(row, issue_ranks={})
            candidates[cid]["issue_ranks"][issue_id] = len(seen)
    scores = {cid: sum(1 / (DEFAULT_RRF_K + r) for r in c["issue_ranks"].values())
              for cid, c in candidates.items()}
    remainder = sorted((cid for cid in candidates if cid not in first_hits), key=scores.__getitem__, reverse=True)
    return [candidates[cid] for cid in (*first_hits, *remainder)]


class HybridRetriever:
    """Hybrid legal retriever combining BM25 and Dense retrieval via RRF, with optional Cross-Encoder reranking."""

    def __init__(
        self,
        bm25_retriever: Optional[BM25Retriever] = None,
        dense_retriever: Optional[DenseRetriever] = None,
        reranker: Optional[CrossEncoderReranker] = None,
        use_reranker: bool = False,
        rrf_k: int = DEFAULT_RRF_K,
        bm25_weight: float = 1.0,
        dense_weight: float = 1.0,
        index_version: str = "v3",
    ):
        self.index_version = index_version
        self.use_reranker = use_reranker
        self.reranker = reranker
        if bm25_retriever is not None:
            self.bm25_retriever = bm25_retriever
        else:
            if index_version == "v3":
                self.bm25_retriever = BM25Retriever(
                    persist_dir=BM25_INDEX_DIR,
                    corpus_path=PRODUCTION_CORPUS_PATH,
                )
            elif index_version == "v2" and (STORAGE_DIR / "bm25_v2").exists():
                self.bm25_retriever = BM25Retriever(
                    persist_dir=STORAGE_DIR / "bm25_v2",
                    corpus_path=PRODUCTION_CORPUS_PATH.parent / "legal_documents_v2.jsonl",
                )
            else:
                self.bm25_retriever = BM25Retriever(
                    persist_dir=STORAGE_DIR / "bm25",
                    corpus_path=PRODUCTION_CORPUS_PATH.parent / "legal_documents.jsonl",
                )

        if dense_retriever is not None:
            self.dense_retriever = dense_retriever
            self.dense_ready = True
        else:
            if index_version == "v3":
                self.dense_retriever = DenseRetriever(
                    vectorstore=LegalVectorStore(
                        persist_dir=CHROMA_INDEX_DIR,
                        collection_name="vietlabor_chunks_v3",
                        corpus_path=PRODUCTION_CORPUS_PATH,
                    )
                )

            elif index_version == "v2" and (STORAGE_DIR / "chroma_v2").exists():
                self.dense_retriever = DenseRetriever(
                    vectorstore=LegalVectorStore(
                        persist_dir=STORAGE_DIR / "chroma_v2",
                        collection_name="vietlabor_chunks_v2",
                        corpus_path=PRODUCTION_CORPUS_PATH.parent / "legal_documents_v2.jsonl",
                    )
                )
            else:
                self.dense_retriever = DenseRetriever(
                    vectorstore=LegalVectorStore(
                        persist_dir=STORAGE_DIR / "chroma",
                        collection_name="vietlabor_chunks",
                        corpus_path=PRODUCTION_CORPUS_PATH.parent / "legal_documents.jsonl",
                    )
                )

            # A corpus refresh can leave Chroma only partly synchronized for a
            # while. Never answer from that stale/partial collection. BM25 is
            # complete and provides a fast, deterministic fallback.
            self.dense_ready = self.dense_retriever.vectorstore.is_index_valid(strict=False)
            if not self.dense_ready:
                logger.warning("Dense index is incomplete or stale; using current BM25 index only.")

        self.rrf_k = rrf_k
        self.bm25_weight = bm25_weight
        self.dense_weight = dense_weight
        self.dense_error: Optional[str] = None

    def retrieve_issue(self, question: str, retrieval_query: str, *, top_k: int, case_query: str = ""):
        """Use statutory hints for lexical recall and the user's issue for semantic search."""
        return self.retrieve(without_administrative_preamble(retrieval_query), top_k=top_k,
                             rank_query=without_administrative_preamble(question), case_query=case_query)

    def retrieve(
        self,
        query: str,
        top_k: int = 5,
        candidate_multiplier: int = 4,
        *,
        apply_rerank: bool = True,
        rank_query: Optional[str] = None,
        case_query: str = "",
    ) -> List[Dict[str, Any]]:
        """Retrieves top-k chunks using Reciprocal Rank Fusion (RRF).

        Formula:
            RRF(d) = w_dense / (k + rank_dense(d)) + w_bm25 / (k + rank_bm25(d))

        Args:
            query: User search query.
            top_k: Number of final results to return.
            candidate_multiplier: Number of candidates fetched per retriever (min 20).
            apply_rerank: Whether to apply CrossEncoder reranking on this call
                (subclasses like `HybridGraphRetriever` pass `False` so reranking
                executes once over the combined hybrid + graph pool).

        Returns:
            List of ranked chunk dicts with fused score and provenance metadata.
        """
        clean_query = prepare_retrieval_query(query, source_query=rank_query)
        if not clean_query or top_k <= 0:
            return []

        semantic_query = (rank_query or query).strip()
        reference = parse_requested_provision(rank_query or query)
        if reference and callable(getattr(self.bm25_retriever, "provision_chunks", None)):
            return self.bm25_retriever.provision_chunks(reference.chunk_id, top_k)
        title = requested_list_title(semantic_query)
        if title and callable(getattr(self.bm25_retriever, "scope_for_title", None)):
            scope = self.bm25_retriever.scope_for_title(*title)
            if scope:
                return [dict(hit, retrieval_source="article_title")
                        for hit in self.bm25_retriever.provision_chunks(scope, top_k)]
        n_candidates = max(top_k * candidate_multiplier, 20)

        # 1. Fetch lexical candidates
        bm25_candidates = self.bm25_retriever.retrieve(clean_query, top_k=n_candidates)
        heading = procedural_heading(semantic_query)
        lookup_title = getattr(self.bm25_retriever, "scope_for_title", None)
        if heading and callable(lookup_title):
            scope = lookup_title(*heading)
            if isinstance(scope, str):
                # Document order often starts with a lead-in and its children.
                # Examine the article before limiting how many passages it can displace.
                article = self.bm25_retriever.provision_chunks(scope, n_candidates)
                nominated = prefer_applicable_scope(semantic_query, article)[:4]
                nominated_ids = {hit["chunk_id"] for hit in nominated}
                bm25_candidates = nominated + [hit for hit in bm25_candidates if hit["chunk_id"] not in nominated_ids]

        # 2. Fetch dense vector candidates. The Chroma index can be valid while
        # the embedding model itself fails to load (e.g. a corrupted Hugging
        # Face cache). That must degrade to lexical search, never crash a chat.
        dense_candidates: List[Dict[str, Any]] = []
        if self.dense_ready:
            try:
                dense_candidates = self.dense_retriever.retrieve(semantic_query, top_k=n_candidates)
            except Exception as exc:
                self.dense_ready = False
                self.dense_error = f"{type(exc).__name__}: {exc}"
                logger.warning(
                    "Dense retrieval unavailable (%s). Falling back to BM25-only for this session. "
                    "Fix: delete the cached embedding model and re-download it.",
                    self.dense_error[:300],
                )

        # 3. Fuse via Reciprocal Rank Fusion
        fused_pool: Dict[str, Dict[str, Any]] = {}

        # Process BM25 rankings
        for rank_idx, item in enumerate(bm25_candidates, start=1):
            cid = item["chunk_id"]
            rrf_term = self.bm25_weight / (self.rrf_k + rank_idx)
            if cid not in fused_pool:
                fused_pool[cid] = {
                    "chunk_id": cid,
                    "rrf_score": 0.0,
                    "bm25_rank": rank_idx,
                    "bm25_score": item["score"],
                    "dense_rank": None,
                    "dense_score": None,
                    "content": item["content"],
                    "retrieval_text": item.get("retrieval_text", ""),
                    "metadata": item["metadata"],
                }
            else:
                fused_pool[cid]["bm25_rank"] = rank_idx
                fused_pool[cid]["bm25_score"] = item["score"]
            fused_pool[cid]["rrf_score"] += rrf_term

        # Process Dense rankings
        for rank_idx, item in enumerate(dense_candidates, start=1):
            cid = item["chunk_id"]
            rrf_term = self.dense_weight / (self.rrf_k + rank_idx)
            if cid not in fused_pool:
                fused_pool[cid] = {
                    "chunk_id": cid,
                    "rrf_score": 0.0,
                    "bm25_rank": None,
                    "bm25_score": None,
                    "dense_rank": rank_idx,
                    "dense_score": item["score"],
                    "content": item["content"],
                    "retrieval_text": item.get("retrieval_text", ""),
                    "metadata": item["metadata"],
                }
            else:
                fused_pool[cid]["dense_rank"] = rank_idx
                fused_pool[cid]["dense_score"] = item["score"]
            fused_pool[cid]["rrf_score"] += rrf_term

        benefit = benefit_request(semantic_query)
        find_headings = getattr(self.bm25_retriever, "benefit_candidates", None)
        if benefit and callable(find_headings):
            headings = find_headings(benefit)
            for rank, hit in enumerate(headings if isinstance(headings, list) else (), 1):
                cid = hit["chunk_id"]
                item = fused_pool.setdefault(cid, dict(hit, bm25_rank=None, dense_rank=None, bm25_score=None,
                                                       dense_score=None, rrf_score=0.0))
                item["benefit_heading_rank"] = rank
                item["rrf_score"] += 1 / (self.rrf_k + rank)
                item.pop("score", None)
        # 4. Sort by RRF score descending
        fused_results = list(fused_pool.values())
        fused_results.sort(key=lambda x: x["rrf_score"], reverse=True)
        event = ranking_event(semantic_query, case_query)
        lookup = getattr(self.bm25_retriever, "get_chunk", None)
        applicable = {}
        for hit in fused_results:
            provision = ranking_provision(hit, event, lookup)
            if provision is not None:
                if provision.get("benefit_heading_rank") and (event is None or not assess_source(provision, event)[0]):
                    if not (provision.get("bm25_rank") or provision.get("dense_rank")):
                        continue
                    provision = dict(provision)
                    provision.pop("benefit_heading_rank")
                applicable.setdefault(provision["chunk_id"], provision)
        fused_results = demote_repealed_candidates(list(applicable.values()), case_query or semantic_query)
        if benefit:
            fused_results = benefit.order(fused_results, lookup)
        substantive = asks_for_substantive_rule(semantic_query)
        if substantive:
            fused_results = prefer_governing_rule(fused_results)
        fused_results = prefer_applicable_scope(semantic_query, fused_results, case_query)

        # 5. Optional Cross-Encoder reranking for precision enhancement
        if apply_rerank and self.use_reranker and self.reranker is not None:
            pool_cap = int(getattr(self.reranker, "max_candidates", DEFAULT_MAX_RERANK_CANDIDATES) or DEFAULT_MAX_RERANK_CANDIDATES)
            pool_limit = min(max(top_k * 3, DEFAULT_MAX_RERANK_CANDIDATES), pool_cap)
            rerank_pool = [dict(r, score=r["rrf_score"]) for r in fused_results[:pool_limit]]
            # Keep every already-scored candidate until statutory applicability has been checked.
            head = self.reranker.rerank(semantic_query, rerank_pool, top_k=pool_limit)
            tail = [dict(r, score=r["rrf_score"]) for r in fused_results[pool_limit:top_k]]
            ranked = head + tail
            if benefit:
                ranked = benefit.order(ranked)
            ranked = prefer_governing_rule(ranked) if substantive else ranked
            return prefer_applicable_scope(semantic_query, ranked, case_query)[:top_k]

        # Format standard output items
        return [dict(r, score=r["rrf_score"]) for r in fused_results[:top_k]]
