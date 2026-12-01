"""Deterministic retirement-age arithmetic grounded in Decree 135/2020.

Only handles ordinary age and the five-year table in Article 5. Ten-year
exceptions belong to other statutory conditions, not invented ND135 clauses.
"""
from __future__ import annotations

import re

from rag.conversational import fold_vietnamese


def retirement_direction(query: str) -> str:
    """Keep the requested departure from ordinary age when both are mentioned."""
    q = fold_vietnamese(query)
    if re.search(r"\b(?:nghi (?:huu )?som|(?:nghi|huong luong) huu truoc|truoc tuoi|"
                 r"tuoi (?:nghi huu )?(?:thap (?:nhat|hon)|som hon)|nghi huu thap hon)\b", q):
        return "early"
    if re.search(r"\b(?:nghi (?:huu )?muon|tuoi (?:nghi huu )?cao hon|nghi huu cao hon)\b", q):
        return "late"
    return "ordinary"


def schedule_ages(content: str, year: int) -> dict[str, str]:
    """Read either age table, including its different open-ended years by sex."""
    ages = {}
    for line in content.splitlines():
        cells = [s.strip() for s in line.strip().strip("|").split("|")]
        if len(cells) != 4:
            continue
        for sex, label, age in (("nam", cells[0], cells[1]), ("nữ", cells[2], cells[3])):
            threshold = re.fullmatch(r"Từ năm (\d{4}) trở đi", label, re.I)
            if label == str(year) or (threshold and year >= int(threshold[1])):
                ages[sex] = age
    return ages

AGE_EVIDENCE_IDS = (
    "ND_135_2020#d4-k1",
    "ND_135_2020#d4-k2",
    "ND_135_2020#d5-k1",
    "ND_135_2020#d5-k2",
)


def request_details(query: str) -> tuple[int, str, str] | None:
    text = query.lower()
    if "nghỉ hưu" not in text:
        return None
    direction = retirement_direction(query)
    if direction == "late" or re.search(r"\bsinh\b|suy giảm|\d\s*%", text):
        return None
    is_early = direction == "early" or "nghỉ ở tuổi thấp hơn" in text
    is_normal_age = any(
        word in text
        for word in ("tuổi nghỉ hưu", "bao nhiêu tuổi", "mấy tuổi", "tính tuổi")
    )
    if not is_early and not is_normal_age:
        return None
    year_match = re.search(r"\bnăm\s+(20\d{2})\b", text)
    if not year_match or len(set(re.findall(r"\b(?:19|20)\d{2}\b", text))) != 1:
        return None
    year = int(year_match.group(1))
    if not 2021 <= year <= 2035:
        return None
    has_female = bool(re.search(r"\b(?:lao động nữ|người lao động nữ|phụ nữ|nữ giới)\b", text))
    has_male = bool(re.search(r"\b(?:lao động nam|người lao động nam|nam giới)\b", text))
    if not is_early:
        if (has_male and has_female) or (not has_male and not has_female):
            return year, "nam_va_nu", "normal"
        return year, ("nữ" if has_female else "nam"), "normal"
    gender = "nữ" if has_female else "nam" if has_male else ""
    if not gender:
        return None
    special_ten = any(phrase in text for phrase in ("hầm lò", "khai thác than"))
    specific_five = any(phrase in text for phrase in ("nặng nhọc", "đặc biệt khó khăn"))
    category = "ten" if special_ten else "five" if specific_five else "general"
    return year, gender, category


def _age_text(total_months: int) -> str:
    years, months = divmod(total_months, 12)
    return f"{years} tuổi" + (f" {months} tháng" if months else "")


def grounded_answer(query: str, available_chunk_ids: set[str]) -> str | None:
    details = request_details(query)
    if details is None or not set(AGE_EVIDENCE_IDS).issubset(available_chunk_ids):
        return None
    year, gender, category = details
    if category in {"ten", "general"}:
        # The caller must retrieve the applicable BHXH conditions instead of
        # treating the ND135 table as all possible pension entitlements.
        return None
    if category == "normal":
        male_months = min(62 * 12, 60 * 12 + 3 + (year - 2021) * 3)
        female_months = min(60 * 12, 55 * 12 + 4 + (year - 2021) * 4)
        male_text = _age_text(male_months)
        female_text = _age_text(female_months)
        if gender == "nam":
            return (
                f"Năm {year}, tuổi nghỉ hưu của lao động nam trong điều kiện lao động bình thường "
                f"là **{male_text}** theo khoản 1 và khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP."
            )
        if gender == "nữ":
            return (
                f"Năm {year}, tuổi nghỉ hưu của lao động nữ trong điều kiện lao động bình thường "
                f"là **{female_text}** theo khoản 1 và khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP."
            )
        return (
            f"Năm {year}, tuổi nghỉ hưu của người lao động trong điều kiện lao động bình thường "
            f"theo khoản 1 và khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP là:\n"
            f"- **Lao động nam**: **{male_text}**.\n"
            f"- **Lao động nữ**: **{female_text}**."
        )
    normal_months = min(62 * 12, 60 * 12 + 3 + (year - 2021) * 3) if gender == "nam" else min(60 * 12, 55 * 12 + 4 + (year - 2021) * 4)
    normal, five = (_age_text(normal_months - offset) for offset in (0, 5 * 12))
    lead = f"Năm {year}, tuổi nghỉ hưu trong điều kiện lao động bình thường của lao động {gender} là {normal} (khoản 2 Điều 4 Nghị định 135/2020/NĐ-CP). "
    return lead + f"Theo bảng tại khoản 2 Điều 5, nhóm thuộc khoản 1 được nghỉ sớm tối đa 05 năm có mốc {five}, trừ trường hợp pháp luật có quy định khác. Phải kiểm tra đầy đủ điều kiện riêng để hưởng lương hưu; số tuổi trong bảng không tự chứng minh đủ điều kiện hưởng."
