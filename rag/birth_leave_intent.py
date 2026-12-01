"""Shared language recognition for ordinary birth-leave duration questions.

Recognizes the requested subject, never determines entitlement or legal dates.
Medical, monetary and special birth regimes remain with their own handlers.
"""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese

FAMILY_BENEFIT_ARTICLES = {
    "SURROGATE_BIRTH_BENEFIT": 54, "INTENDED_MOTHER_BENEFIT": 55,
    "ADOPTIVE_PARENT_BENEFIT": 56, "CONTRACEPTION_LEAVE": 57,
}


def maternity_return_timing(query: str) -> str | None:
    text = fold_vietnamese(query)
    if not re.search(r"thai san|nghi sinh|sinh con", text):
        return None
    if not re.search(r"di lam (?:tro )?lai|di lam som|tro lai lam viec|quay lai lam|"
                     r"di lam truoc|(?:viec lam|cong viec|vi tri) cu|nhan lai", text):
        return None
    early = bool(re.search(r"som|truoc khi het|chua het|truoc (?:thoi han|han)|"
                           r"nghi (?:thai san )?(?:duoc )?(?:[1-5]|bon|ba|nam) thang", text))
    ended = bool(re.search(r"(?:sau khi|khi da|sau|da) (?:nghi )?het|het (?:ky|thoi gian|thoi han) nghi.{0,35}(?:tro lai|quay lai)", text))
    if early == ended:
        return None
    return "early" if early else "after"


def family_benefit_role(query: str) -> str | None:
    q = fold_vietnamese(query)
    if not re.search(r"thai san|huong (?:che do|tro cap)|tro cap mot lan|"
                     r"(?:duoc|xin|thoi gian) nghi|nghi.{0,30}(?:bao lau|may ngay|bao nhieu)", q):
        return None
    # The party receiving a child and the woman giving birth have different timelines.
    intended = "nho mang thai ho" in q
    carrier = bool(re.search(r"\b(?:toi|nguoi|ben|lao dong nu|phu nu) mang thai ho\b", q))
    if carrier and re.search(r"(?:giao|tra) (?:dua )?(?:con|tre) cho (?:ben|nguoi) nho mang thai ho", q):
        intended = False
    roles = [role for role, applies in (
        ("INTENDED_MOTHER_BENEFIT", intended),
        ("SURROGATE_BIRTH_BENEFIT", carrier),
        ("ADOPTIVE_PARENT_BENEFIT", re.search(r"nhan (?:nuoi )?con nuoi|nhan nuoi tre", q)),
        ("CONTRACEPTION_LEAVE", re.search(r"dat (?:dung cu tranh thai|vong tranh thai)|triet san", q)),
    ) if applies]
    return roles[0] if len(roles) == 1 else None


def is_birth_leave_question(query: str) -> bool:
    q = fold_vietnamese(query)
    # "Sau khi hết thời gian nghỉ" dates the return to work. It does not
    # ask for the length of the leave unless the user also asks for a duration.
    if maternity_return_timing(query) and not re.search(
        r"(?:nghi|thai san).{0,35}(?:bao nhieu|may) (?:ngay|thang)|(?:duoc|thoi gian) nghi (?:la )?bao lau", q
    ):
        return False
    birth = re.search(r"thai san|nghi sinh|cham vo de|\bsinh (?:mo|thuong|con|doi|ba|tu|bon|[2-9]|(?:mot|1|hai|2) (?:con|be))\b", q)
    duration = re.search(r"nghi.*(?:bao nhieu|may|\d+).*(?:ngay|thang)|thoi gian nghi|nghi.*bao lau|"
                         r"chia .{0,45}nhieu dot|nghi (?:lam |thanh )?nhieu dot|nghi lien tuc mot lan|"
                         r"so (?:ngay|thang).{0,35}(?:nghi|thai san)|\b\d+\s+(?:ngay|thang)\s+nghi\b", q)
    return bool(birth and duration)


def birth_leave_subject(query: str) -> str:
    q = fold_vietnamese(query)
    explicit_father = bool(re.search(r"lao dong nam|nguoi cha|nguoi chong|\btoi la nam\b", q))
    explicit_mother = bool(re.search(r"lao dong nu|nguoi me|"
                                     r"\b(?:chi cong nhan|nu cong nhan|nu nhan vien)\b"
                                     r"(?:(?!\b(?:vo|chong|cha)\b).){0,65}\b(?:de|sinh)\b", q))
    # 'Vợ tôi được nghỉ...' asks about the mother's leave. 'Vợ sinh..., tôi
    # được nghỉ...' asks about the father. Do not cross a new subject/clause.
    wife_subject = bool(re.search(r"\bvo (?:cua )?(?:toi|em|minh)\b"
                                  r"(?:(?!\b(?:toi|em|minh)\b)[^.!?;,]){0,100}\bnghi\b", q))
    father = explicit_father or (bool(re.search(r"\bvo\b", q)) and not wife_subject)
    without_wife_possessive = re.sub(r"\bvo (?:cua )?(?:toi|em|minh)\b", "vo", q)
    directly_self_birth = bool(re.search(r"\b(?:toi|em|minh)\s+(?:se |da |vua |moi )?sinh\b", without_wife_possessive))
    # A self-report may put insurance/prior-child facts between 'tôi' and the
    # birth verb. Without another parent as subject, this is still the mother.
    separated_self_birth = (not father and bool(re.search(r"\b(?:toi|em|minh)\b.{0,200}\bsinh\b", q)))
    mother = explicit_mother or wife_subject or directly_self_birth or separated_self_birth
    if father and mother:
        mother_months = bool(
            re.search(
                r"(?:lao dong nu|nguoi me|\bvo\b)"
                r"(?:(?!\b(?:lao dong nam|nguoi cha|nguoi chong)\b)[^.!?;]){0,90}\bthang\b",
                q,
            )
        )
        father_days = bool(
            re.search(
                r"(?:lao dong nam|nguoi cha|nguoi chong)"
                r"(?:(?!\b(?:lao dong nu|nguoi me)\b)[^.!?;]){0,90}\bngay\b",
                q,
            )
        )
        if mother_months and father_days:
            return "both"
        return "ambiguous"
    return "father" if father else "mother" if mother else "unknown"
