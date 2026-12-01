"""Check whether a cited procedural deadline actually governs the action in a claim."""
from __future__ import annotations

import re
from collections import defaultdict

from rag.conversational import fold_accents

_DAYS = re.compile(r"\b(\d+)\s+(ngay lam viec|ngay)\b")
_SCHEDULING = re.compile(r"\b(?:thoa thuan|thong nhat|an dinh|chot)\s+(?:ve\s+)?(?:dia diem|thoi gian|thoi diem|lich)")
_OPENING = re.compile(r"\b(?:thoi gian bat dau thuong luong|bat dau (?:tien hanh )?(?:thuong luong|phien hop)|"
                      r"(?:phai |duoc |se )?(?:to chuc|mo|tien hanh) (?:cac )?(?:phien hop|phien thuong luong))\b")


def _timed_action(sentence: str) -> tuple[str, tuple[int, str]] | None:
    # Keep PDF line wraps within a sentence. Ignore an example or an express
    # denial that a deadline applies to the action mentioned in that example.
    text = " ".join(fold_accents(sentence).replace("*", "").split())
    days = _DAYS.findall(text)
    if len(days) != 1 or re.search(r"\b(?:vi du|chang han|neu|khong (?:dong nghia|phai|co nghia|bat buoc))\b", text):
        return None
    if _SCHEDULING.search(text):
        action = "thỏa thuận lịch"
    elif _OPENING.search(text):
        action = "bắt đầu phiên thương lượng"
    else:
        return None
    number, unit = days[0]
    return action, (int(number), unit)


def conflicting_deadline(claim: str, evidence: list[str]) -> str | None:
    timed = _timed_action(claim)
    if timed is None:
        return None
    action, value = timed
    deadlines: dict[str, set[tuple[int, str]]] = defaultdict(set)
    for passage in evidence:
        if "thuong luong" not in fold_accents(" ".join(passage.split())):
            continue
        for sentence in re.split(r"[.!?;]", passage):
            rule = _timed_action(sentence)
            if rule:
                deadlines[rule[0]].add(rule[1])
    if (len(deadlines.get(action, ())) == 1 and value not in deadlines[action]
            and any(value in values for other, values in deadlines.items() if other != action)):
        return f"Câu trả lời gắn thời hạn của một bước khác vào bước {action}."
    return None


_COURT_LEVEL = re.compile(r"\b(?:toa an(?: nhan dan)?|tand) (?:cap )?(khu vuc|tinh|huyen)\b")


def _strike_court(sentence: str) -> tuple[str, str] | None:
    text = " ".join(fold_accents(sentence).replace("*", "").split())
    court = _COURT_LEVEL.search(text)
    if not court or "dinh cong" not in text or "tinh hop phap" not in text:
        return None
    action = text[court.end():]
    if re.search(r"\bkhong (?:co tham quyen|duoc|phai|xet|giai quyet)", action):
        return None
    if re.search(r"\b(?:giai quyet|xet)(?: cac)? khang (?:cao|nghi)", action):
        return "kháng cáo, kháng nghị", court[1]
    if re.search(r"\bxet (?:don yeu cau |yeu cau )?(?:ve )?tinh hop phap", action):
        return "xét tính hợp pháp của cuộc đình công", court[1]
    return None


def conflicting_court_authority(claim: str, evidence: list[str]) -> str | None:
    requested = _strike_court(claim)
    if not requested:
        return None
    stage, level = requested
    levels = {rule[1] for passage in evidence for sentence in re.split(r"[.!?;]", passage)
              if (rule := _strike_court(sentence)) and rule[0] == stage}
    if len(levels) == 1 and level not in levels:
        return f"Cấp tòa án nêu trong câu trả lời khác với cấp tòa án có thẩm quyền {stage} theo căn cứ."
    return None
