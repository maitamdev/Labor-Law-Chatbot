"""Compatibility API backed by the same verified dates as retrieval."""
from dataclasses import dataclass
from datetime import date

from config.metadata_registry import VERIFIED_METADATA
from rag.calculation_inputs import vietnam_today
from rag.legal_time import EventTime, assess_source


@dataclass(frozen=True)
class StatuteValidity:
    code: str
    effective_from: date
    effective_to: date | None = None
    status: str = "active"


STATUTE_REGISTRY = {
    key: StatuteValidity(key, date.fromisoformat(row["effective_from"]),
                        date.fromisoformat(row["effective_to"]) if row.get("effective_to") else None,
                        str(row.get("status", "UNKNOWN")))
    for key, row in VERIFIED_METADATA.items() if row.get("effective_from")
}


def is_valid_at_date(statute_code: str, query_date: date | None = None) -> bool:
    at = query_date or vietnam_today()
    return assess_source({"doc_id": statute_code}, EventTime(at, at, True))[0]
