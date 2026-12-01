# -*- coding: utf-8 -*-
"""Normalize legal-document effective status from chunk metadata."""
from __future__ import annotations

import re
from collections.abc import Callable
from typing import Any

from rag.legal_time import (
    EventTime,
    assess_source,
    query_event_time,
    resolve_source_version,
    without_contribution_cutoff,
)

_REPEALED_MARKERS = frozenset(
    {
        "REPEALED",
        "EXPIRED",
        "HET_HIEU_LUC",
        "HẾT_HIỆU_LỰC",
        "HET HIEU LUC",
        "Hết hiệu lực",
    }
)

_HISTORICAL_QUERY_MARKERS = (
    "hết hiệu lực",
    "het hieu luc",
    "đã bị thay thế",
    "da bi thay the",
    "trước ngày",
    "nghị định 12",
    "nd 12",
    "12/2022",
    "so sánh với",
    "lịch sử",
)


def normalized_status(meta: dict[str, Any] | None) -> str:
    if not meta:
        return ""
    raw = meta.get("status") or meta.get("document_status") or ""
    if not isinstance(raw, str):
        return str(raw).upper()
    s = raw.strip()
    if not s:
        return ""
    upper = s.upper()
    if upper in {"CURRENT", "PARTIALLY_EFFECTIVE", "REPEALED", "EXPIRED"}:
        return upper
    if "một phần" in s.lower() or "PARTIALLY" in upper:
        return "PARTIALLY_EFFECTIVE"
    if any(m in s for m in ("Hết hiệu lực", "HẾT HIỆU LỰC", "het hieu luc")):
        return "REPEALED"
    if "còn hiệu lực" in s.lower():
        return "CURRENT"
    return upper


def is_repealed_chunk(meta: dict[str, Any] | None) -> bool:
    st = normalized_status(meta)
    return st in _REPEALED_MARKERS or st == "REPEALED"


def query_allows_repealed_sources(query: str) -> bool:
    if query_event_time(query).explicit:
        return True
    q = re.sub(r"\s+", " ", without_contribution_cutoff(query).lower()).strip()
    return any(m in q for m in _HISTORICAL_QUERY_MARKERS)


def ranking_event(question: str, case_query: str = "") -> EventTime | None:
    """Use the issue's event, inheriting a case date only when the issue has none."""
    event = query_event_time(question)
    if case_query and not event.explicit:
        event = query_event_time(case_query)
    # A comparison/lookup of previous wording may legitimately need both versions.
    q = without_contribution_cutoff(question).lower()
    if event.error or "so sánh với" in q or (not event.explicit and any(m in q for m in _HISTORICAL_QUERY_MARKERS)):
        return None
    return event


def ranking_provision(row: dict, event: EventTime | None, lookup: Callable | None) -> dict | None:
    """Prune known inapplicable hits before they consume a cross-encoder or graph slot."""
    if event is None:
        return row
    usable, reason = assess_source(row, event)
    if usable or reason not in {"outside_labor_scope", "outside_effective_interval"}:
        return row
    if reason == "outside_effective_interval" and event.explicit and callable(lookup):
        version = resolve_source_version(row, event, lookup)
        if version:
            # The canonical lookup has a neutral score. Preserve the retrieval ranks of
            # the matched passage, but give the cross-encoder the applicable wording.
            return {**row, **{key: version[key] for key in ("chunk_id", "metadata", "content", "retrieval_text") if key in version}}
    return None


def demote_repealed_candidates(
    candidates: list[dict[str, Any]],
    query: str,
    *,
    demotion_factor: float = 0.12,
) -> list[dict[str, Any]]:
    """Push REPEALED chunks down unless the user explicitly asks about superseded law."""
    if query_allows_repealed_sources(query):
        return candidates
    adjusted: list[dict[str, Any]] = []
    for item in candidates:
        meta = item.get("metadata") or {}
        if is_repealed_chunk(meta if isinstance(meta, dict) else {}):
            copy = dict(item)
            base = float(copy.get("score") or copy.get("rrf_score") or 0.0)
            copy["score"] = base * demotion_factor
            if "rrf_score" in copy:
                copy["rrf_score"] = float(copy["rrf_score"]) * demotion_factor
            adjusted.append(copy)
        else:
            adjusted.append(item)
    adjusted.sort(key=lambda x: float(x.get("score") or x.get("rrf_score") or 0.0), reverse=True)
    return adjusted
