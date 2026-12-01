"""Restore grouping lost from NĐ145, Công báo 1203+1204, pages 53–55.

Only the four equations in Articles 56/57 are eligible. Rates, quantities,
definitions and exceptions are preserved exactly.
"""
from __future__ import annotations

import re

_EQUATION = re.compile(
    r"(?P<head>Tiền\s+lương\s+làm\s+(?:thêm\s+giờ\s+|việc\s+)?vào\s+ban\s+đêm\s*=\s*)"
    r"(?P<terms>(?:Tiền\s+lương\s+giờ\s+thực\s+trả|Đơn\s+giá\s+tiền\s+lương\s+sản\s+phẩm).+?)"
    r"(?P<quantity>\s+x\s+Số\s+(?:giờ\s+làm\s+(?:việc|thêm)|sản\s+phẩm\s+làm(?:\s+thêm)?)\s+vào\s+ban\s+đêm)",
    re.S,
)


def restore_night_formula_grouping(text: str, doc_id: str, article: str) -> str:
    """Put every additive wage term inside the quantity multiplier's group."""
    if doc_id != "ND_145_2020" or str(article) not in {"56", "57"}:
        return text

    def restore(match: re.Match[str]) -> str:
        terms = match["terms"].rstrip()
        compact = re.sub(r"\s+", "", terms)
        expected_additions = 1 if str(article) == "56" else 2
        if (terms.count("+") != expected_additions or "30%" not in compact
                or (str(article) == "57" and "20%" not in compact)):
            raise ValueError("Unreviewed night-wage equation layout; inspect the official source")
        return f"{match['head']}({terms}){match['quantity']}"

    return _EQUATION.sub(restore, text)
