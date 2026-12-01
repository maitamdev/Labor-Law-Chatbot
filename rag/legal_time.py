"""Conservative event-time and provision-level admissibility, shared by all RAG paths.

An issuance/consolidation date is not a commencement date. Unknown validity is
never promoted to valid. A year/month is an interval, not an invented day.
"""
from __future__ import annotations

import calendar
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import date, timedelta
from typing import Any

from config.metadata_registry import VERIFIED_METADATA
from config.provision_validity import HISTORICAL_PROVISION_VERSIONS, provision_metadata
from rag.calculation_inputs import vietnam_today


@dataclass(frozen=True)
class EventTime:
    start: date
    end: date
    explicit: bool = False
    error: str = ""


DATE_REPLY = re.compile(
    r"(?:(?:ngày|ngay)\s+)?(?:\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}|\d{1,2}\.\d{1,2}\.(?:19|20)\d{2}"
    r"|(?:19|20)\d{2}-\d{1,2}-\d{1,2})[.!]?",
    re.I,
)


def merge_clarification(question: str, detail: str) -> str:
    """A date-only reply may refine one previously supplied month or year."""
    if DATE_REPLY.fullmatch(detail.strip()):
        prior = query_event_time(question)
        precise = query_event_time(detail)
        if (prior.explicit and not prior.error and prior.start < prior.end and not precise.error
                and prior.start <= precise.start <= prior.end):
            period = re.compile(r"\b(?:tháng\s+\d{1,2}\s*(?:/|năm\s+)|năm\s+)(?:19|20)\d{2}\b", re.I)
            matches = list(period.finditer(question))
            if len(matches) == 1 and query_event_time(matches[0][0]) == prior:
                return question[:matches[0].start()] + detail.strip().rstrip(".!") + question[matches[0].end():]
    return f"{question.rstrip('?.! ')}? (Thông tin bổ sung: {detail})"


_SELF_BIRTH = re.compile(
    r"(?:^|(?<=[.,;!?]))\s*(?:tôi|toi|em|mình|minh)\s+sinh(?:\s+(?:vào|vao))?\s+"
    r"(?P<date>(?:(?:(?:ngày|ngay|tháng|thang|năm|nam)\s+)|(?:\d{1,2}[ /.-]+)){0,6}(?:19|20)\d{2})"
    r"(?=\s*[,.;!?]|\s*$)", re.I,
)


def worker_age_range(query: str) -> tuple[int, int] | None:
    """Youngest and oldest possible age at the legal event from a self-declared birth date."""
    match = _SELF_BIRTH.search(query)
    if not match:
        return None
    numbers = list(map(int, re.findall(r"\d+", match["date"])))
    if len(numbers) > 3:
        return None
    year = numbers[-1]
    month = numbers[-2] if len(numbers) >= 2 else None
    day = numbers[0] if len(numbers) == 3 else None
    try:
        first = date(year, month if month is not None else 1, day if day is not None else 1)
        last_month = month if month is not None else 12
        last = date(year, last_month, day if day is not None else calendar.monthrange(year, last_month)[1])
    except ValueError:
        return None
    event = query_event_time(query[:match.start()] + " " + query[match.end():])
    if event.error or first > event.end:
        return None

    def age(birth: date, when: date) -> int:
        return when.year - birth.year - ((when.month, when.day) < (birth.month, birth.day))

    return age(last, event.start), age(first, event.end)


def without_contribution_cutoff(query: str) -> str:
    # A contribution-history cutoff can be a prerequisite for an entitlement
    # claimed later. Only the claim/event date should select the applicable law.
    return re.sub(r"\b((?:có |co )?th[oờ]i gian (?:đóng|dong|tham gia) (?:bhxh|bảo hiểm xã hội|bao hiem xa hoi)"
                  r"(?: (?:bắt buộc|tự nguyện|bat buoc|tu nguyen))?) (?:trước|truoc) (?:ngày |ngay )?"
                  r"\d{1,2}[/.-]\d{1,2}[/.-](?:19|20)\d{2}\b", r"\1", query or "", flags=re.I)


_CALENDAR_YEAR = re.compile(r"\b(?:năm|nam) (ngoái|ngoai|nay|sau|tới|toi)\b(?! (?:khi|đó|do)\b)")

_DAY_OFFSETS = {"hôm kia": -2, "hom kia": -2, "hôm qua": -1, "hom qua": -1, "hôm nay": 0, "hom nay": 0,
                "ngày mai": 1, "ngay mai": 1, "ngày mốt": 2}
_RELATIVE_DAY = re.compile(r"\b(?:" + "|".join(_DAY_OFFSETS) + r")\b(?!\s+(?:táng|tang)\b)")
_RELATIVE_MONTH = re.compile(
    r"\b(?:(?:ngày|ngay)\s+(?P<day>\d{1,2})\s+)?(?:tháng|thang)\s+"
    r"(?P<month>trước|truoc|này|nay|tới|toi|sau)\b"
    r"(?!\s+(?:khi|đó|do|ngày|ngay|thời điểm|thoi diem|lúc|luc)\b)"
)


def _expand_relative_dates(text: str, today: date) -> str:
    text = _RELATIVE_DAY.sub(lambda m: (today + timedelta(days=_DAY_OFFSETS[m[0]])).isoformat(), text)

    def month(match: re.Match) -> str:
        # A duration such as “sáu tháng trước” does not name the previous calendar month.
        if not match["day"] and re.search(r"\b(?:\d+|một|mot|hai|ba|bốn|bon|năm|sáu|sau|bảy|bay|tám|tam|chín|chin|mười|muoi|nhiều|nhieu)\s*$",
                                          text[:match.start()]):
            return match[0]
        offset = {"trước": -1, "truoc": -1, "này": 0, "nay": 0}.get(match["month"], 1)
        year, zero_month = divmod(today.year * 12 + today.month - 1 + offset, 12)
        if match["day"]:
            return f"{match['day']}/{zero_month + 1}/{year}"
        return f"tháng {zero_month + 1}/{year}"

    return _RELATIVE_MONTH.sub(month, text)


def _expand_calendar_years(text: str, year: int) -> str:
    def expand(match: re.Match) -> str:
        # “Đóng BHXH 5 năm nay” describes tenure. “24/11 năm sau” is a calendar date.
        prefix = text[:match.start()].rstrip()
        if match[0] == "nam toi" and re.search(r"\b(?:la|là|lao dong|lao động|gioi tinh|giới tính|viet|việt)\s*$", prefix):
            return match[0]
        day_month = re.search(r"\b\d{1,2}[/-]\d{1,2}$", prefix)
        if not day_month and re.search(r"\b(?:\d+|một|hai|ba|bốn|năm|sáu|bảy|tám|chín|mười|nhiều)\s*$", prefix):
            if not re.search(r"\b(?:tháng|thang) \d{1,2}$", prefix):
                return match[0]
        offset = {"ngoái": -1, "ngoai": -1, "nay": 0}.get(match[1], 1)
        return f"năm {year + offset}"

    text = _CALENDAR_YEAR.sub(expand, text)
    return re.sub(r"\b(\d{1,2}[/-]\d{1,2})\s+(?:năm|nam)\s+((?:19|20)\d{2})\b", r"\1/\2", text)


def query_event_time(query: str, today: date | None = None) -> EventTime:
    today = today or vietnam_today()
    q = without_contribution_cutoff(query).lower()
    # For a claim about crediting previous service, keep service dates in the
    # retrieval query, but do not apply the law as it stood when service began.
    if (re.search(r"bhxh|bảo hiểm xã hội|lương hưu|bao hiem xa hoi|luong huu", q)
            and re.search(r"tính thời gian|thời gian công tác|được (?:cộng|tính)|"
                          r"tinh thoi gian|thoi gian cong tac|duoc (?:cong|tinh)", q)
            and not re.search(r"(?:theo )?(?:pháp luật|quy định) (?:khi đó|lúc đó|thời điểm đó)", q)):
        history_date = (r"(?:(?:ngày|ngay) \d{1,2} (?:tháng|thang) \d{1,2} (?:năm|nam) |"
                        r"(?:(?:ngày|ngay|tháng|thang|năm|nam) )?(?:\d{1,2}[/.-]){0,2})(?:19|20)\d{2}\b")
        q = re.sub(r"\b((?:công tác|làm việc|cong tac|lam viec)(?: (?:trong khu vực nhà nước|"
                   r"trong khu vuc nha nuoc))?) (?:từ|trước|tu|truoc) " + history_date +
                   r"(?: (?:đến|tới|den|toi)(?: hết)? " + history_date + r")?", r"\1", q)
    # The start of a worker's contribution history selects a salary averaging
    # bracket. An explicitly stated retirement/claim date remains the legal event.
    if re.search(r"bình quân (?:tiền lương|thu nhập)|binh quan (?:tien luong|thu nhap)", q):
        q = re.sub(r"((?:bắt đầu|bat dau) (?:tham gia|đóng|dong) (?:bhxh|bảo hiểm xã hội|bao hiem xa hoi)"
                   r"(?: (?:bắt buộc|tự nguyện|bat buoc|tu nguyen))?)(?:\s+(?:từ|vào|tu|vao|năm|nam|ngày|ngay))*"
                   r"\s+(?:(?:\d{1,2}[/-]){1,2})?(?:19|20)\d{2}\b", r"\1", q)
    if re.search(r"phép năm|nghỉ phép|ngày phép|nghỉ hằng năm|phep nam|nghi phep|ngay phep|nghi hang nam", q):
        q = _SELF_BIRTH.sub(" ", q)
    # Document numbers must not become dates or event years.
    q = re.sub(r"\b\d+[./]\d{4}/[\wđ-]+", " ", q)
    q = re.sub(r"(?:bộ luật lao động|luật (?:bảo hiểm xã hội|bhxh|việc làm|dân số))\s+(?:năm\s+)?(?:19|20)\d{2}\b",
               lambda m: re.sub(r"(?:19|20)\d{2}", "    ", m.group()), q)
    # Personal birth dates/months/years are subject attributes, not the legal event date.
    q = re.sub(
        r"\b(?:ngày\s+sinh|tháng\s+sinh|năm\s+sinh)\s*(?:là|:|=)?\s*"
        r"(?:\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}|(?:tháng\s+)?(?:\d{1,2}\s*(?:/|năm\s+))?(?:19|20)\d{2})\b",
        " ",
        q,
    )
    q = re.sub(
        r"\bsinh\s+(?:vào\s+)?(?:"
        r"ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+19\d{2}"
        r"|ngày\s+\d{1,2}[/-]\d{1,2}[/-]19\d{2}"
        r"|\d{1,2}[/-]\d{1,2}[/-]19\d{2}"
        r"|tháng\s+\d{1,2}\s*(?:/|năm\s+)19\d{2}"
        r"|\d{1,2}/19\d{2}"
        r"|năm\s+19\d{2})\b",
        " ",
        q,
    )
    # Representative/union term horizons ("nhiệm kỳ ... kéo dài đến tháng 12/2027") are office-term
    # attributes, not a second violation/decision date competing with the act date.
    q = re.sub(
        r"\bnhiệm\s+kỳ(?:\s+[\wđ]+){0,5}\s+(?:kéo\s+dài\s+|còn\s+)?(?:đến|tới|hết)\s+"
        r"(?:ngày\s+\d{1,2}[/-]\d{1,2}[/-](?:19|20)\d{2}"
        r"|ngày\s+\d{1,2}\s+tháng\s+\d{1,2}\s+năm\s+(?:19|20)\d{2}"
        r"|tháng\s+\d{1,2}\s*(?:/|năm\s+)(?:19|20)\d{2}"
        r"|năm\s+(?:19|20)\d{2})\b",
        " ",
        q,
    )
    q = _expand_relative_dates(_expand_calendar_years(q, today.year), today)
    dated_text = q
    spans: list[tuple[date, date]] = []
    patterns = (
        (r"\b(\d{4})-(\d{1,2})-(\d{1,2})\b", "ymd"),
        (r"(?<![\d/])(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})(?!\d)", "dmy"),
        (r"(?<![\d.])(\d{1,2})\.(\d{1,2})\.((?:19|20)\d{2})(?!\d|[./]\d)", "dmy"),
        (r"\b(\d{1,2})\s+(?:tháng|thang)\s+(\d{1,2})\s+(?:năm|nam)\s+((?:19|20)\d{2})\b", "dmy"),
        (r"\b(?:tháng|thang)\s+(\d{1,2})\s*(?:/|(?:năm|nam)\s+)((?:19|20)\d{2})\b", "my"),
        (r"(?<![\d/])(\d{1,2})/((?:19|20)\d{2})(?![\w/])", "my"),
        (r"\b(?:năm|nam)\s+((?:19|20)\d{2})\b", "y"),
    )
    try:
        for pattern, kind in patterns:
            for m in list(re.finditer(pattern, q)):
                v = list(map(int, m.groups()))
                if kind == "ymd":
                    a = b = date(*v)
                elif kind == "dmy":
                    a = b = date(v[2], v[1], v[0])
                elif kind == "my":
                    a, b = date(v[1], v[0], 1), date(v[1], v[0], calendar.monthrange(v[1], v[0])[1])
                else:
                    a, b = date(v[0], 1, 1), date(v[0], 12, 31)
                spans.append((a, b))
            q = re.sub(pattern, " ", q)
    except ValueError:
        return EventTime(today, today, True, "Ngày sự việc không hợp lệ; cần ngày/tháng/năm chính xác.")
    if not spans:
        return EventTime(today, today)
    if len(set(spans)) > 1:
        # An expressly stated effective window is one legal period. Two dates
        # for different actions still need separate attribution.
        dmy = r"(\d{1,2})[/-](\d{1,2})[/-]((?:19|20)\d{2})"
        window = re.search(r"\b(?:trong (?:giai đoạn|thời gian|khoảng thời gian)|giai đoạn áp dụng)"
                           r"\s+(?:từ\s+)?(?:ngày\s+)?" + dmy
                           + r"\s*(?:đến(?:\s+hết)?(?:\s+ngày)?|[–—-])\s*" + dmy + r"\b", dated_text)
        if window:
            d1, m1, y1, d2, m2, y2 = map(int, window.groups())
            start, end = date(y1, m1, d1), date(y2, m2, d2)
            if start <= end and set(spans) == {(start, start), (end, end)}:
                return EventTime(start, end, True)
        # Multiple events (start, end, decision) require allocation, not min/max guessing.
        return EventTime(min(a for a, _ in spans), max(b for _, b in spans), True,
                         "Có nhiều mốc thời gian: cần xác định ngày xảy ra/kết thúc hành vi và ngày ra quyết định riêng.")
    a, b = spans[0]
    return EventTime(a, b, True)


def _date(value: Any) -> date | None:
    try:
        return date.fromisoformat(str(value)) if value else None
    except (ValueError, TypeError):
        return None


def assess_source(chunk: dict[str, Any], event: EventTime) -> tuple[bool, str]:
    """Check exact provision dates, source scope and document dates (inclusive ends)."""
    meta = chunk.get("metadata") or chunk
    cid = str(chunk.get("chunk_id") or meta.get("chunk_id") or "")
    doc_id = str(meta.get("doc_id") or cid.split("#")[0])
    reg = VERIFIED_METADATA.get(doc_id, {})
    effective = {**meta, **reg}
    # Version-specific dates belong to the provision, not the document registry.
    for key in ("provision_effective_from", "provision_effective_to", "provision_status", "temporal_verified"):
        if key in meta:
            effective[key] = meta[key]
    effective.update(provision_metadata(chunk))
    if effective.get("scope_tier") == "excluded" or effective.get("domain") in {"TAX", "OUT_OF_SCOPE"}:
        return False, "outside_labor_scope"
    if event.error:
        return False, "ambiguous_event_time"
    if effective.get("needs_review") or effective.get("provision_status") in {"UNKNOWN", "REPEALED", "QUARANTINED"}:
        return False, "unverified_provision"
    start = _date(effective.get("provision_effective_from") or effective.get("effective_from"))
    end_raw = effective.get("provision_effective_to") or effective.get("effective_to")
    end = _date(end_raw)
    if start is None or (end_raw and end is None) or (end and end < start):
        return False, "unknown_effective_date"
    status = str(effective.get("status") or "").lower()
    if status in {"unknown", "chưa xác định", "pending", "draft"}:
        return False, "unverified_status"
    if status in {"repealed", "expired", "hết hiệu lực"} and end is None:
        return False, "unknown_expiry_date"
    if event.start < start or (end and event.end > end):
        return False, "outside_effective_interval"
    # Consolidated snapshots must not project future amended text backwards.
    # Corpus repairs record dates for every amended provision, including parents.
    if doc_id.startswith("VBHN_") and event.explicit and not effective.get("temporal_verified"):
        issued = _date(effective.get("issued_date"))
        if issued and event.start < issued:
            return False, "historical_version_not_verified"
    # Partial validity requires a reviewed provision boundary; a document flag
    # alone cannot establish that the selected article survived repeal.
    if ("một phần" in status or "partially" in status) and not effective.get("temporal_verified"):
        return False, "partial_validity_not_verified"
    return True, "verified_interval"


def filter_sources(chunks: list[dict[str, Any]], query: str) -> list[dict[str, Any]]:
    event = query_event_time(query)
    return [c for c in chunks if assess_source(c, event)[0]]


def resolve_source_version(chunk: dict[str, Any], event: EventTime,
                           lookup: Callable[[str], dict[str, Any] | None]) -> dict[str, Any] | None:
    """Choose an actual reviewed historical record; never synthesize old wording."""
    cid = str(chunk.get("chunk_id") or "")
    canonical = lookup(cid) or chunk
    visited: set[str] = set()
    while not assess_source(canonical, event)[0]:
        cid = str(canonical.get("chunk_id") or "")
        if not event.explicit or event.error or cid in visited:
            return None
        visited.add(cid)
        historical = None
        for current in sorted(HISTORICAL_PROVISION_VERSIONS, key=len, reverse=True):
            if cid == current or cid.startswith(current + "-"):
                previous, _ = HISTORICAL_PROVISION_VERSIONS[current]
                historical = lookup(previous + cid[len(current):])
                break
        if historical is None:
            return None
        canonical = historical
    # Keep ranking diagnostics while taking identity, dates and wording only
    # from the selected canonical record (never stale nested index metadata).
    result = {k: v for k, v in chunk.items() if k != "metadata"}
    result.update(canonical)
    return result
