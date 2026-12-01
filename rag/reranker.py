# -*- coding: utf-8 -*-
"""
VietLabor AI - Cross-Encoder Reranker
Optimizes candidate precision after BM25 + Dense + Graph retrieval (RRF)
using Cross-Encoder models (e.g., Alibaba-NLP/gte-multilingual-reranker-base or BAAI/bge-reranker-base).
Includes lazy device detection, candidate-pool capping, offline-safe HuggingFace cache loading,
alphanumeric metadata handling, and graceful fallback.
"""
from __future__ import annotations

import logging
import os
import threading
import time
from typing import Any, Dict, List, Optional, Tuple

logger = logging.getLogger(__name__)

DEFAULT_RERANKER_MODEL = os.environ.get(
    "RERANKER_MODEL_NAME", "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
)
DEFAULT_MAX_RERANK_CANDIDATES = 20


def blend_hybrid_evidence(ranked: list[dict], hybrid: list[dict], *, preserve_first: bool) -> list[dict]:
    """Fuse independent ranks without replacing any model scores used by the relevance grader."""
    if not ranked:
        return []
    positions = {hit["chunk_id"]: rank for rank, hit in enumerate(hybrid, 1)}
    start = 1 if preserve_first else 0
    rest = sorted(enumerate(ranked[start:], start + 1),
                  key=lambda pair: -(2 / (20 + pair[0]) + 1 / (20 + positions[pair[1]["chunk_id"]])))
    return [*ranked[:start], *(hit for _, hit in rest)]


def _env_truthy(name: str) -> bool:
    return os.environ.get(name, "").strip().lower() in ("1", "true", "yes", "on")


class CrossEncoderReranker:
    """Cross-Encoder Reranker for Vietnamese legal chunk re-scoring.

    Cross-encoders take (query, document) pairs simultaneously into the Transformer,
    allowing full cross-attention between legal query terms and statutory clauses.
    """

    def __init__(
        self,
        model_name: str = DEFAULT_RERANKER_MODEL,
        device: Optional[str] = None,
        max_length: int = 512,
        batch_size: int = 16,
        enabled: bool = True,
        max_candidates: int = DEFAULT_MAX_RERANK_CANDIDATES,
        allow_remote_download: Optional[bool] = None,
        blend_hybrid_ranks: bool = False,
    ):
        self.model_name = model_name
        self.max_length = max_length
        self.batch_size = max(1, int(batch_size))
        self.enabled = enabled
        self.max_candidates = max(1, int(max_candidates))
        self.blend_hybrid_ranks = blend_hybrid_ranks
        self.allow_remote_download = (
            _env_truthy("RERANKER_ALLOW_DOWNLOAD")
            if allow_remote_download is None
            else bool(allow_remote_download)
        )
        self._model: Any = None
        self._initialized = False
        self._load_lock = threading.RLock()

        if device is not None:
            self.device = device
        elif not enabled:
            self.device = "cpu"
        else:
            try:
                import torch

                self.device = "cuda" if torch.cuda.is_available() else "cpu"
            except Exception:
                self.device = "cpu"

    @property
    def is_initialized(self) -> bool:
        return self._initialized

    @classmethod
    def for_local_chat(cls) -> Optional["CrossEncoderReranker"]:
        """Use a cached cross-encoder; leave GPU memory available to Ollama by default."""
        if os.getenv("VIETLABOR_RERANKER", "auto").lower() in {"0", "false", "off"}:
            return None
        ranker = cls(device=os.getenv("VIETLABOR_RERANK_DEVICE", "cpu"), max_length=256, batch_size=8,
                     blend_hybrid_ranks=True)
        if ranker._resolve_local_model_path(ranker.model_name) or ranker.allow_remote_download:
            return ranker
        return None

    @staticmethod
    def _is_offline_env() -> bool:
        return (
            _env_truthy("HF_HUB_OFFLINE")
            or _env_truthy("TRANSFORMERS_OFFLINE")
            or _env_truthy("RERANKER_OFFLINE_ONLY")
        )

    def _resolve_local_model_path(self, model_name: str) -> Optional[str]:
        """Checks if the model snapshot is already available in local HuggingFace cache."""
        if not model_name:
            return None
        if os.path.isdir(model_name):
            return model_name

        sanitized = "models--" + model_name.replace("/", "--")
        search_dirs: List[str] = []

        for env_key in ("HF_HUB_CACHE", "HUGGINGFACE_HUB_CACHE"):
            env_dir = os.environ.get(env_key, "").strip()
            if env_dir and os.path.isdir(env_dir):
                search_dirs.append(env_dir)

        hf_home = os.environ.get("HF_HOME", "").strip()
        if hf_home and os.path.isdir(hf_home):
            search_dirs.append(os.path.join(hf_home, "hub"))
            search_dirs.append(hf_home)

        search_dirs.append(os.path.expanduser("~/.cache/huggingface/hub"))

        for base in search_dirs:
            snap_dir = os.path.join(base, sanitized, "snapshots")
            if os.path.isdir(snap_dir):
                snapshots = [
                    os.path.join(snap_dir, s)
                    for s in os.listdir(snap_dir)
                    if os.path.isdir(os.path.join(snap_dir, s))
                ]
                valid_snapshots = [
                    s
                    for s in snapshots
                    if os.path.isfile(os.path.join(s, "config.json"))
                    or os.path.isfile(os.path.join(s, "modules.json"))
                ]
                if valid_snapshots:
                    valid_snapshots.sort(key=lambda p: os.path.getmtime(p), reverse=True)
                    return valid_snapshots[0]
        return None

    def load_model(self) -> bool:
        """Loads the CrossEncoder model offline-first without hanging on unreachable networks."""
        if self._initialized:
            return self._model is not None

        with self._load_lock:
            if self._initialized:
                return self._model is not None

            if not self.enabled:
                logger.info("CrossEncoderReranker is disabled via configuration.")
                self._initialized = True
                return False

            try:
                from sentence_transformers import CrossEncoder

                local_snap = self._resolve_local_model_path(self.model_name)
                target = local_snap if local_snap else self.model_name

                logger.info("Loading CrossEncoderReranker (%s) on %s...", target, self.device)
                t0 = time.perf_counter()

                # Always attempt local_files_only=True first so offline environments fail fast (0 network hang)
                try:
                    self._model = CrossEncoder(
                        target,
                        max_length=self.max_length,
                        device=self.device,
                        local_files_only=True,
                    )
                except Exception as e_local:
                    if self._is_offline_env() or not self.allow_remote_download:
                        logger.warning(
                            "CrossEncoder model (%s) unavailable in local HuggingFace cache (%s). "
                            "Skipping network download and retaining RRF ranking.",
                            self.model_name,
                            e_local,
                        )
                        self._model = None
                        self._initialized = True
                        return False

                    logger.warning(
                        "Local cache miss for reranker %s (%s). Attempting remote download...",
                        target,
                        e_local,
                    )
                    self._model = CrossEncoder(
                        self.model_name,
                        max_length=self.max_length,
                        device=self.device,
                    )

                t1 = time.perf_counter()
                logger.info("CrossEncoderReranker loaded successfully in %.2fs.", t1 - t0)
                self._initialized = True
                return True
            except Exception as exc:
                logger.warning(
                    "Could not load CrossEncoder model (%s): %s. Retaining hybrid RRF ranking.",
                    self.model_name,
                    exc,
                )
                self._model = None
                self._initialized = True
                return False

    @staticmethod
    def _format_candidate_passage(candidate: Dict[str, Any]) -> str:
        """Formats candidate passage safely supporting alphanumeric article/clause/point metadata."""
        raw_meta = candidate.get("metadata")
        meta: Dict[str, Any] = raw_meta if isinstance(raw_meta, dict) else {}

        doc_title = str(meta.get("doc_title") or candidate.get("doc_title") or "").strip()
        art_raw = meta.get("article_number") if meta.get("article_number") is not None else candidate.get("article_number")
        art_num = str(art_raw).strip() if art_raw is not None else ""
        art_title = str(meta.get("article_title") or candidate.get("article_title") or "").strip()

        cl_raw = meta.get("clause_number") if meta.get("clause_number") is not None else candidate.get("clause_number")
        clause_num = str(cl_raw).strip() if cl_raw is not None else ""
        pt_raw = meta.get("point") if meta.get("point") is not None else candidate.get("point")
        point = str(pt_raw).strip() if pt_raw is not None else ""

        content = str(candidate.get("content") or candidate.get("retrieval_text") or "").strip()

        header_parts: List[str] = []
        if art_num and art_title:
            header_parts.append(f"Điều {art_num}. {art_title}")
        elif art_num:
            header_parts.append(f"Điều {art_num}")
        if clause_num:
            header_parts.append(f"Khoản {clause_num}")
        if point:
            header_parts.append(f"Điểm {point}")

        prefix = " - ".join(header_parts)
        if prefix:
            prefix += "\n"
        if doc_title:
            prefix = f"[{doc_title}] " + prefix

        return prefix + content

    def rerank(
        self,
        query: str,
        candidates: List[Dict[str, Any]],
        top_k: Optional[int] = None,
        max_candidates: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Reranks candidate legal chunks by cross-encoder score with bounded candidate pool.

        Args:
            query: User's legal question or resolved query.
            candidates: List of chunk dictionaries from retrieval stage.
            top_k: Maximum number of top chunks to return. If None, returns all candidates.
            max_candidates: Optional override capping how many top candidates enter CrossEncoder.

        Returns:
            Reranked list of candidate dictionaries with 'rerank_score' attached.
        """
        if not candidates:
            return []
        if top_k is not None and top_k <= 0:
            return []

        valid_candidates = [c for c in candidates if isinstance(c, dict)]
        if not valid_candidates:
            return []

        clean_query = query.strip() if query else ""
        if not clean_query:
            return valid_candidates[:top_k] if top_k is not None else valid_candidates

        if not self._initialized:
            self.load_model()

        if self._model is None:
            return valid_candidates[:top_k] if top_k is not None else valid_candidates

        pool_cap = max(1, int(max_candidates if max_candidates is not None else self.max_candidates))
        rerank_head = valid_candidates[:pool_cap]
        overflow_tail = valid_candidates[pool_cap:]

        try:
            pairs: List[Tuple[str, str]] = [
                (clean_query, self._format_candidate_passage(c)) for c in rerank_head
            ]

            scores = self._model.predict(
                pairs,
                batch_size=self.batch_size,
                show_progress_bar=False,
            )

            scored_candidates: List[Dict[str, Any]] = []
            for i, chunk in enumerate(rerank_head):
                c_copy = dict(chunk)
                score = float(scores[i])
                c_copy["rerank_score"] = score
                c_copy["initial_score"] = c_copy.get("score", 0.0)
                c_copy["score"] = score
                scored_candidates.append(c_copy)

            scored_candidates.sort(key=lambda x: x["rerank_score"], reverse=True)
            if (self.blend_hybrid_ranks
                    and any(hit.get("dense_rank") for hit in rerank_head)
                    and any(hit.get("bm25_rank") for hit in rerank_head)
                    and all(not hit.get("has_graph_expansion") and (hit.get("dense_rank") or hit.get("bm25_rank"))
                            for hit in rerank_head)):
                scored_candidates = blend_hybrid_evidence(scored_candidates, rerank_head, preserve_first=True)

            if overflow_tail and (top_k is None or top_k > len(scored_candidates)):
                for extra in overflow_tail:
                    extra_copy = dict(extra)
                    extra_copy.setdefault("initial_score", extra_copy.get("score", 0.0))
                    scored_candidates.append(extra_copy)

            return scored_candidates[:top_k] if top_k is not None else scored_candidates

        except Exception as e:
            logger.warning(
                "Error during cross-encoder reranking: %s. Falling back to initial ranking.",
                e,
            )
            return valid_candidates[:top_k] if top_k is not None else valid_candidates
