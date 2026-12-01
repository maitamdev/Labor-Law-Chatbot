# -*- coding: utf-8 -*-
"""
VietLabor AI - UI Formatting Helpers (Phase 6)
"""
from __future__ import annotations

import datetime
from typing import Optional

from config.settings import VIETNAM_TIME


def format_provision_badge(
    article: Optional[str],
    clause: Optional[str] = None,
    point: Optional[str] = None,
) -> str:
    """Formats canonical provision hierarchy: 'Điều 35 · Khoản 1 · Điểm b'."""
    parts = []
    if article:
        label = str(article).strip()
        parts.append(label if label.casefold().startswith(("điều ", "phụ lục ")) else f"Điều {label}")
    if clause:
        parts.append(f"Khoản {clause}")
    if point:
        parts.append(f"Điểm {point}")
    return " · ".join(parts) if parts else "Căn cứ luật định"


def format_timestamp(dt: Optional[datetime.datetime] = None) -> str:
    """Returns clean HH:MM string."""
    d = dt or datetime.datetime.now(VIETNAM_TIME)
    if d.tzinfo is not None:
        d = d.astimezone(VIETNAM_TIME)
    return d.strftime("%H:%M")


def format_relative_date(iso_date_str: str | None, fallback: str = "Gần đây") -> str:
    """Formats an ISO timestamp to 'Hôm nay HH:MM', 'Hôm qua HH:MM', or 'DD/MM HH:MM'."""
    if not iso_date_str:
        return fallback
    try:
        dt = datetime.datetime.fromisoformat(iso_date_str)
        # Earlier application versions saved local Vietnamese time without an offset.
        dt = dt.astimezone(VIETNAM_TIME) if dt.tzinfo else dt.replace(tzinfo=VIETNAM_TIME)
        now = datetime.datetime.now(VIETNAM_TIME)
        if dt.date() == now.date():
            return f"Hôm nay {dt.strftime('%H:%M')}"
        yesterday = now.date() - datetime.timedelta(days=1)
        if dt.date() == yesterday:
            return f"Hôm qua {dt.strftime('%H:%M')}"
        return dt.strftime("%d/%m %H:%M")
    except (TypeError, ValueError, OverflowError):
        return fallback
