"""Resolve legal citations to the official edition and its verified article page."""

from __future__ import annotations

import json
import re
from functools import lru_cache
from pathlib import Path
from urllib.parse import urlsplit

from config.metadata_registry import VERIFIED_METADATA

_BY_NUMBER = {meta["document_no"]: meta for meta in VERIFIED_METADATA.values()}


def official_url(value: object) -> str:
    raw = str(value or "").strip()
    if not raw or len(raw) > 1500 or re.search(r"[\x00-\x20\x7f\\]", raw):
        return ""
    try:
        parsed = urlsplit(raw)
        host = parsed.hostname or ""
        if (parsed.scheme != "https" or parsed.username is not None or parsed.password is not None
                or parsed.port not in (None, 443)):
            return ""
    except ValueError:
        return ""
    if host in {"chinhphu.vn", "gov.vn", "vbpl.vn", "quochoi.vn"} or host.endswith((".gov.vn", ".chinhphu.vn", ".vbpl.vn", ".quochoi.vn")):
        return raw
    return ""


@lru_cache(maxsize=1)
def _article_pages():
    path = Path(__file__).with_name("gazette_article_pages.json")
    return json.loads(path.read_text(encoding="utf-8"))


def citation_links(doc_id: str, document_no: str, article, source: object = "") -> tuple[str, str]:
    meta = VERIFIED_METADATA.get(doc_id)
    if not meta and (not doc_id or doc_id == document_no):
        meta = _BY_NUMBER.get(document_no)
    if not meta:
        return official_url(source), ""
    url = official_url(meta.get("public_lookup_url")) or official_url(meta.get("official_source"))
    for volume in _article_pages().get(meta["doc_id"], ()):
        page = volume["articles"].get(str(article))
        if page:
            return url, f"{volume['pdf']}#page={page}"
    return url, ""
