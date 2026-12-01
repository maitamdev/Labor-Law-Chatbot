"""Extract an explicit job requirement without promoting a personal diploma.

Article25 classifications concern the job being tried. Titles belonging to the
employer, negated management status and a worker's degree do not establish it.
"""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese

CONTRACT_PERIOD = re.compile(r"\b(?:hdld|hop dong(?: lao dong)?)(?: xac dinh thoi han| co thoi han| thoi han)?"
                             r" (?:la |keo dai |dung )?([1-9]\d*|0[1-9]) (thang|nam)\b")

TIER_LABELS = {
    "probation_enterprise_manager": "người quản lý doanh nghiệp",
    "probation_college_degree": "cao đẳng trở lên",
    "probation_intermediate": "trung cấp",
    "probation_other_work": "công việc khác",
}

_SHORT_ANSWERS = {
    "nguoi quan ly doanh nghiep": "probation_enterprise_manager",
    "cao dang tro len": "probation_college_degree",
    "cao dang": "probation_college_degree",
    "dai hoc": "probation_college_degree",
    "trung cap": "probation_intermediate",
    "cong nhan ky thuat": "probation_intermediate",
    "nhan vien nghiep vu": "probation_intermediate",
    "cong viec khac": "probation_other_work",
    "lao dong pho thong": "probation_other_work",
}


def probation_job_tier(text: str) -> str | None:
    folded = re.sub(r"\s+", " ", fold_vietnamese(text)).strip(" .!?;:")
    if folded in _SHORT_ANSWERS:
        return _SHORT_ANSWERS[folded]
    excluded = re.search(r"\bkhong thuoc (?:bat ky |ca |cac |nhung )?(?:nhom |loai )?(.+?)"
                         r"(?= thi | nhung | tuy nhien |$)", folded)
    if excluded and not re.search(r"\b(?:nhung|tuy nhien)\b", folded[excluded.end():]) and all(re.search(group, excluded[1]) for group in (
            r"quan ly doanh nghiep", r"cao dang", r"trung cap", r"cong nhan ky thuat", r"nhan vien nghiep vu")):
        return "probation_other_work"
    # Remove a negated role before considering any positive role elsewhere.
    folded = re.sub(
        r"\b(?:khong|chua)\s+(?:phai\s+)?(?:(?:la|lam|thu viec)\s+)?"
        r"(?:(?:o\s+)?(?:vi tri|chuc danh|cong viec(?: cua)?)\s+)?"
        r"(?:nguoi\s+)?(?:quan ly doanh nghiep|tong giam doc|giam doc)\b", " ", folded,
    )
    manager = r"(?:nguoi quan ly doanh nghiep|quan ly doanh nghiep|tong giam doc|giam doc)"
    if re.search(
        rf"\b(?:toi|em|nguoi lao dong)\s+(?:(?:dang|se|duoc)\s+)?"
        rf"(?:lam|la|thu viec)\s+(?:(?:o\s+)?(?:vi tri|chuc danh|cong viec)\s+)?{manager}\b"
        rf"|\b(?:vi tri|chuc danh|cong viec cua)\s+{manager}\b"
        r"|^nguoi quan ly doanh nghiep\s+(?:duoc |co |thi |thu viec)", folded,
    ):
        return "probation_enterprise_manager"
    # Scope the required qualification to the job; never cross a punctuation
    # boundary to attach a person's diploma to an unrelated requirement.
    for match in re.finditer(
        r"\b(?:cong viec|vi tri|chuc danh)(?:\s+[^,.!?;:]{0,55}?)?\s+"
        r"(?:yeu cau|can|doi hoi)\s+([^,.!?;:]{1,85})", folded,
    ):
        span = match[0]
        if re.search(r"\b(?:khong|chua)\s+(?:can|yeu cau|doi hoi)\b", span):
            continue
        required = match[1]
        if re.search(r"\b(?:dai hoc|cao dang)\b", required):
            return "probation_college_degree"
        if re.search(r"\b(?:trung cap|cong nhan ky thuat|nhan vien nghiep vu)\b", required):
            return "probation_intermediate"
    if re.search(r"\b(?:cong nhan ky thuat|nhan vien nghiep vu)\s+(?:thu viec|duoc thu viec)", folded):
        return "probation_intermediate"
    if re.search(r"\b(?:cong viec khac|lao dong pho thong)\b", folded):
        if not re.search(r"\bkhong\s+(?:phai\s+)?(?:la\s+)?(?:cong viec khac|lao dong pho thong)", folded):
            return "probation_other_work"
    return None


def is_contract_under_one_month(text: str) -> bool:
    """Detect whether the labor contract itself (not the probation period) has a term under 01 month."""
    # At 28–30 calendar days the answer may depend on the dates. A count in
    # working days cannot establish the calendar duration without the schedule.
    return bool(re.search(
        r"\b(?:hdld|hop dong(?: lao dong)?)(?: (?:xac dinh thoi han|thoi vu))?"
        r" (?:(?:chi |co )?thoi han |chi |keo dai )?"
        r"(?:(?:duoi|chua du|khong du|it hon) (?:0?1|mot) thang|"
        r"(?:0?[1-3]|mot|hai|ba) tuan|(?:0?[1-9]|1\d|2[0-7]) ngay(?! lam viec))\b",
        fold_vietnamese(text),
    ))

