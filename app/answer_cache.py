# -*- coding: utf-8 -*-
"""
VietLabor AI - Answer cache for repeated first-turn questions.

Design choices (legal domain):
* Exact match after normalization, NOT embedding similarity. "Hợp đồng 12 tháng"
  and "hợp đồng 36 tháng" embed almost identically but have different notice
  periods, so a semantic cache would return confidently wrong answers.
* Only first-turn questions (empty conversation memory) are cached; follow-ups
  depend on facts from earlier turns.
* Only fully grounded, final answers are stored (no clarification requests,
  no partially blocked multi-issue answers).
* In-process LRU with TTL: restarting the app (e.g. after re-indexing the
  corpus) always starts with an empty cache.
"""
from __future__ import annotations

import copy
import hashlib
import os
import re
import threading
import time
import unicodedata
from collections import OrderedDict
from typing import Any, Dict, Optional

MAX_ENTRIES = 256
TTL_SECONDS = 6 * 3600

_lock = threading.Lock()
_store: "OrderedDict[str, tuple[float, Dict[str, Any]]]" = OrderedDict()
_generation = 0
_hits = _misses = _expired = _evictions = 0


def enabled() -> bool:
    return os.environ.get("VIETLABOR_ANSWER_CACHE", "1").strip().lower() not in {"0", "false", "no", "off"}


def normalize_question(question: str) -> str:
    text = unicodedata.normalize("NFC", question or "").lower()
    text = re.sub(r"\s+", " ", text).strip()
    return text.rstrip(" ?.!…")


def make_key(question: str, namespace: str = "", context: str = "") -> str:
    """Build a cache key, optionally scoped to a local account."""
    normalized = normalize_question(question)
    if namespace:
        normalized = f"{namespace}\0{normalized}"
    key = hashlib.sha256(normalized.encode("utf-8")).hexdigest()
    scoped = hashlib.sha256(namespace.encode("utf-8")).hexdigest() + ":" + key if namespace else key
    return scoped + ":" + hashlib.sha256(context.encode("utf-8")).hexdigest() if context else scoped


def is_cacheable(payload: Dict[str, Any]) -> bool:
    ans = str(payload.get("answer") or "")
    return bool(
        ans
        and not payload.get("abstain")
        and not payload.get("is_smalltalk")
        and not payload.get("needs_clarification")
        and not payload.get("unresolved_issue_ids")
        and not payload.get("phantom_citations")
        and "Lưu ý đối chiếu bắt buộc" not in ans
        and "Lưu ý hệ thống: Các viện dẫn điều/khoản không có" not in ans
        and payload.get("is_fully_grounded", False)
    )


def get(key: str) -> Optional[Dict[str, Any]]:
    global _hits, _misses, _expired
    now = time.monotonic()
    with _lock:
        item = _store.get(key)
        if item is None:
            _misses += 1
            return None
        stored_at, payload = item
        if now - stored_at >= TTL_SECONDS:
            del _store[key]
            _expired += 1
            _misses += 1
            return None
        _store.move_to_end(key)
        _hits += 1
    # Stored payloads are immutable snapshots; copy outside the global lock.
    return copy.deepcopy(payload)


def put(key: str, payload: Dict[str, Any], *, generation: int | None = None) -> None:
    global _evictions
    snapshot = copy.deepcopy(payload)
    with _lock:
        if generation is not None and generation != _generation:
            return  # An erase/regenerate/admin reset happened during inference.
        _store[key] = (time.monotonic(), snapshot)
        _store.move_to_end(key)
        while len(_store) > MAX_ENTRIES:
            _store.popitem(last=False)
            _evictions += 1


def generation() -> int:
    with _lock:
        return _generation


def evict_question(question: str, namespace: str = "") -> None:
    """Drops a cached answer (e.g. after a thumbs-down rating)."""
    global _generation
    key_prefix = make_key(question, namespace=namespace)
    with _lock:
        _generation += 1
        for key in list(_store):
            if key == key_prefix or key.startswith(key_prefix + ":"):
                del _store[key]


def clear() -> None:
    global _generation
    with _lock:
        _generation += 1
        _store.clear()


def clear_namespace(namespace: str) -> None:
    """Erase only this account's cached answers when they erase private chats."""
    global _generation
    if not namespace:
        return
    prefix = hashlib.sha256(namespace.encode("utf-8")).hexdigest() + ":"
    with _lock:
        _generation += 1
        for key in list(_store):
            if key.startswith(prefix):
                del _store[key]


def size() -> int:
    return stats()["entries"]


def stats() -> Dict[str, Any]:
    """Aggregate counters only: no account IDs, questions, answers or keys."""
    global _expired
    now = time.monotonic()
    with _lock:
        for key, (stored, _) in list(_store.items()):
            if now - stored >= TTL_SECONDS:
                del _store[key]
                _expired += 1
        total = _hits + _misses
        return {"entries": len(_store), "capacity": MAX_ENTRIES, "hits": _hits, "misses": _misses,
                "hit_rate": round(_hits / total * 100, 1) if total else 0.0,
                "expired": _expired, "evictions": _evictions, "enabled": enabled(), "ttl_seconds": TTL_SECONDS}
