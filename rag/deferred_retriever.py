"""Resolve expensive retrieval indexes only when a question needs retrieval."""
from __future__ import annotations

from pathlib import Path
from threading import Lock
from typing import Callable

from config.settings import BM25_INDEX_DIR, PRODUCTION_CORPUS_PATH
from rag.bm25_retriever import BM25Retriever
from rag.hybrid_retriever import HybridRetriever, retrieve_for_issue


class _DeferredBM25(BM25Retriever):
    def __init__(self, owner: DeferredHybridRetriever, corpus_path: Path, persist_dir: Path):
        self._owner = owner
        self.corpus_path = corpus_path
        self.persist_dir = persist_dir
        self.meta_file = persist_dir / "index_meta.json"

    def retrieve(self, *args, **kwargs):
        return self._owner.resolve().bm25_retriever.retrieve(*args, **kwargs)


class DeferredHybridRetriever(HybridRetriever):
    """Keep the active corpus available while the shared index future loads.

    A source-only answer never waits on that future. Retrieval and exact-article
    search still use the same shared index; failures propagate normally.
    """
    def __init__(self, loader: Callable[[], HybridRetriever], corpus_path: Path | None = None,
                 *, bm25_dir: Path | None = None):
        self._loader = loader
        self._resolved: HybridRetriever | None = None
        self._lock = Lock()
        self.bm25_retriever = _DeferredBM25(self, corpus_path or PRODUCTION_CORPUS_PATH, bm25_dir or BM25_INDEX_DIR)

    def resolve(self) -> HybridRetriever:
        with self._lock:
            if self._resolved is None:
                self._resolved = self._loader()
            return self._resolved

    def retrieve(self, *args, **kwargs):
        return self.resolve().retrieve(*args, **kwargs)

    def retrieve_issue(self, question: str, retrieval_query: str, *, top_k: int, case_query: str = ""):
        return retrieve_for_issue(self.resolve(), question, retrieval_query, top_k=top_k, case_query=case_query)

    @property
    def dense_ready(self) -> bool:
        # Report the actual fallback after resolving; never trigger loading
        # merely to render a status label for a source-only answer.
        return bool(self._resolved is not None and getattr(self._resolved, "dense_ready", False))

    @property
    def graph_available(self) -> bool:
        return bool(self._resolved is not None and getattr(self._resolved, "graph_available", False))
