"""Validate complete document/article/clause/point identities against cited text."""
from __future__ import annotations

import re
from typing import Any

from rag.evidence_mapper import CitationSanitizer, canonical_doc_family

_INSTRUMENT_NUMBER = re.compile(
    r"\b\d{1,4}(?:\.\d+)?/\d{4}/(?:n[đd]-cp|tt-[a-zđ]+(?:-[a-zđ]+)*|nq-[a-zđ]+)\b", re.I,
)
_UNVERIFIED_MENTION = re.compile(
    r"(?:chưa|không)\s+(?:thể\s+)?(?:xác minh|kiểm chứng|đối chiếu|áp dụng|tìm thấy)"
    r"(?:\s+được)?(?:\s+(?:nghị định|thông tư|nghị quyết)(?:\s+số)?)?\s*$", re.I,
)


def unsupported_document_number(text: str, source_texts: list[str], document_numbers: list[str]) -> str | None:
    """A decree, circular or resolution can be cited without naming an article."""
    def normalize(number: str) -> str:
        return number.casefold().replace("đ", "d")

    allowed = {normalize(match[0]) for src in (*document_numbers, *source_texts)
               for match in _INSTRUMENT_NUMBER.finditer(src)}
    for match in _INSTRUMENT_NUMBER.finditer(text):
        if normalize(match[0]) not in allowed and not _UNVERIFIED_MENTION.search(text[:match.start()]):
            return f"Số hiệu {match[0]} không có trong các nguồn được viện dẫn cho kết luận này."
    return None

_SAME_ARTICLE_XREF_RE = re.compile(
    r"(?:(?:các\s+)?điểm\s+([a-zđ]\d*(?:\s*(?:,|và|hoặc)\s*(?:điểm\s+)?[a-zđ]\d*)*)\s+)?"
    r"khoản\s+(\d+[a-zđ]?)\s+điều\s+này",
    re.IGNORECASE,
)
_NUMBER = r"\d+[a-zđ]?"
_JOIN = r"\s*(?:,|\bvà\b|\bhoặc\b)\s*"
_ARTICLE_REF = rf"(?:điểm\s+[a-zđ]\d*\s+)?(?:khoản\s+{_NUMBER}\s+)?(?:các\s+)?điều\s+{_NUMBER}"
_SAME_DOC_XREF_SPAN_RE = re.compile(
    rf"({_ARTICLE_REF}(?:{_JOIN}(?:{_ARTICLE_REF}|{_NUMBER}))*)\s+của\s+"
    r"(?:bộ\s+luật|luật|nghị\s+định|thông\s+tư|văn\s+bản)\s+này\b", re.IGNORECASE,
)
_SINGLE_PROVISION_ITEM_RE = re.compile(
    r"(?:điểm\s+([a-zđ]\d*)\s+)?(?:khoản\s+(\d+[a-zđ]?)\s+)?điều\s+(\d+[a-zđ]?)",
    re.IGNORECASE,
)


def supported_units(rows: list[dict[str, Any]]) -> set[tuple[str, str, str, str]]:
    units: set[tuple[str, str, str, str]] = set()
    for row in rows:
        meta = row.get("metadata") or row
        family = canonical_doc_family(str(meta.get("doc_id") or meta.get("document_no") or row.get("chunk_id") or ""))
        art = str(meta.get("article_number") or "").lower()
        clause = str(meta.get("clause_number") or "").lower()
        point = str(meta.get("point") or "").lower()
        if not family or not art:
            continue
        units.add((family, art, clause, point))
        if point and clause:
            units.add((family, art, clause, ""))
        content = str(row.get("content") or meta.get("content") or "")
        for line in content.splitlines():
            cm = re.match(r"^\s*(\d+[a-zđ]?)\.\s+", line, re.I)
            if cm and (not meta.get("clause_number") or cm[1].lower() == clause):
                clause = cm[1].lower()
                units.add((family, art, clause, ""))
            pm = re.match(r"^\s*([a-zđ]\d*)\)\s+", line, re.I)
            if pm and clause:
                units.add((family, art, clause, pm[1].lower()))
        # Verbatim cross-references literally present inside the cited statutory text:
        for sam in _SAME_ARTICLE_XREF_RE.finditer(content):
            pts_raw, ref_cl = sam.group(1), sam.group(2).lower()
            units.add((family, art, ref_cl, ""))
            if pts_raw:
                cleaned_pts = re.sub(r"\b(?:điểm|và|hoặc|các)\b", " ", pts_raw, flags=re.I)
                for pt_tok in re.findall(r"[a-zđ]\d*", cleaned_pts, flags=re.I):
                    units.add((family, art, ref_cl, pt_tok.lower()))
        for sdm in _SAME_DOC_XREF_SPAN_RE.finditer(content):
            for part in re.split(_JOIN, sdm[1], flags=re.I):
                item = _SINGLE_PROVISION_ITEM_RE.search(part)
                if item is None:
                    # A bare number continues the article list, never the preceding clause/point.
                    units.add((family, part.strip().lower(), "", ""))
                    continue
                ref_pt = (item.group(1) or "").lower()
                ref_cl = (item.group(2) or "").lower()
                ref_art = item.group(3).lower()
                units.add((family, ref_art, ref_cl, ref_pt))
                if ref_pt and ref_cl:
                    units.add((family, ref_art, ref_cl, ""))
        for xm in CitationSanitizer.STATUTORY_PATTERN.finditer(content):
            xfam = canonical_doc_family(xm[2])
            if not xfam:
                continue
            xart = xm[1].lower()
            xcl_m = re.search(r"khoản\s+(\d+[a-zđ]?)", xm[0], re.I)
            xpt_m = re.search(r"điểm\s+([a-zđ]\d*)", xm[0], re.I)
            xcl = xcl_m[1].lower() if xcl_m else ""
            xpt = xpt_m[1].lower() if xpt_m else ""
            units.add((xfam, xart, xcl, xpt))
            if xpt and xcl:
                units.add((xfam, xart, xcl, ""))
    return units


def unsupported_provisions(text: str, rows: list[dict[str, Any]]) -> list[str]:
    units = supported_units(rows)
    rejected = []
    for match in CitationSanitizer.STATUTORY_PATTERN.finditer(text or ""):
        reference = match[0]
        cl = re.search(r"khoản\s+(\d+[a-zđ]?)", reference, re.I)
        pt = re.search(r"điểm\s+([a-zđ]\d*)", reference, re.I)
        if not cl and not pt:
            continue
        family = canonical_doc_family(match[2])
        candidates = [(f, a, c, p) for f, a, c, p in units
                      if a == match[1].lower() and (family is None or family == f)
                      and (cl is None or c == cl[1].lower()) and (pt is None or p == pt[1].lower())]
        if not candidates:
            rejected.append(reference)
    return list(dict.fromkeys(rejected))
