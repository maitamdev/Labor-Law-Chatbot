"""Reviewed provision boundaries; evidence and exclusions are documented in the audit.

Keys are internal stable IDs. VBHN_58_2025 is a legacy ID for 19/VBHN-VPQH
(12/02/2026); changing it would break stored citations, not change the law.
"""
from __future__ import annotations

from typing import Any

# Footnotes in the official consolidated PDFs, reviewed 12/11/2026.
AMENDED_PROVISIONS = {
    "VBHN_18_2026#d59-k2-a": "2026-01-01",  # Law 124/2025 Art 43(1)(a)
    "VBHN_18_2026#d61-k3": "2026-01-01",  # footnote 33; Law 124/2025 Art 43
    "VBHN_18_2026#d139-k1": "2026-07-01",  # footnote 44; Law 113/2025 Art 29(1)
    "VBHN_18_2026#d154-k8a": "2026-01-01",  # footnote 55; Law 71/2025 Art 49(4)
    "VBHN_58_2025#d37-k1-a": "2026-03-01",  # footnote 4; Law 142/2025 Art 86(2)
    "VBHN_58_2025#d53-k2-c": "2026-07-01",  # footnote 5; Law 113/2025 Art 29(2)
    "VBHN_58_2025#d66-k3a": "2026-01-01",  # footnote 6; Law 73/2025 Art 40
}

# Reviewed historical counterparts, including explicit renumbering. Only these
# actual source records may replace an inapplicable current clause.
HISTORICAL_PROVISION_VERSIONS = {
    "VBHN_18_2026#d59-k2": ("L_45_2019#d59-k2", "2025-12-31"),
    "VBHN_18_2026#d61-k3": ("L_45_2019#d61-k3", "2025-12-31"),
    "VBHN_18_2026#d139-k1": ("L_45_2019#d139-k1", "2026-06-30"),
    "VBHN_58_2025#d37-k1": ("L_41_2024#d37-k1", "2026-02-28"),
    "VBHN_58_2025#d53-k2": ("L_41_2024#d53-k2", "2026-06-30"),
    "L_41_2024#d53-k2": ("L_58_2014#d34-k2", "2025-06-30"),
    # The old 30-day window is the unlettered final paragraph of clause 2,
    # whereas the new 60-day start window is clause 3. Never copy that new text.
    "VBHN_58_2025#d53-k3": ("L_58_2014#d34-k2", "2025-06-30"),
    # ND 158/2025 Art 44(2)(c) + Phụ lục I replaced ND 135/2020 Phụ lục III from 01/07/2025.
    "ND_158_2025#pl-i": ("ND_135_2020#pl-iii", "2025-06-30"),
    # Law 41/2024 Art 139(1)(a)-(e) amended Law 84/2015 provisions from 01/07/2025.
    "VBHN_58_2025#d139-k1-a": ("L_84_2015#d42-k7", "2025-06-30"),
    "VBHN_58_2025#d139-k1-b": ("L_84_2015#d43-k1", "2025-06-30"),
    "VBHN_58_2025#d139-k1-c": ("L_84_2015#d44-k2-b", "2025-06-30"),
    "VBHN_58_2025#d139-k1-d": ("L_84_2015#d49-k3", "2025-06-30"),
    "VBHN_58_2025#d139-k2-đ": ("L_84_2015#d49-k5", "2025-06-30"),
    "VBHN_58_2025#d139-k2-e": ("L_84_2015#d53-k3", "2025-06-30"),
}

# Article 66(2)-(3) has express deferred commencement, separate from 66(1).
# https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-311-2026-nd-cp-470244.htm
# https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-371-2026-nd-cp-470596/69018.htm
DEFERRED_PROVISIONS = {
    # Art 1(5) ND 140/2018 rewrote all six training groups, notably the exclusions in group 4.
    "VBHN_2279_2023#d17": "2018-10-08",
    "ND_44_2016#d4-k1": "2018-10-08",
    # Article 28(1) of Decree 337: electronic conclusion and performance start on July 1.
    **{f"ND_337_2025#d{a}": "2026-07-01" for a in (5, 6, 7, 8, 9)},
    "ND_283_2026#d61-k2": "2026-09-26",
    "ND_283_2026#d63-k11": "2026-09-26",
    "ND_283_2026#d7-k2-e": "2026-11-15",
    "ND_283_2026#d7-k2-g": "2026-11-15",
    "ND_283_2026#d7-k2-h": "2026-11-15",
    "ND_283_2026#d14": "2026-11-15",
}

# Narrow allowlist. Unreviewed parts of partially effective instruments stay
# unavailable as affirmative evidence, even if their document has a start date.
REVIEWED_PARTIAL_ARTICLES = {
    # ND 338/2025 Article 34(2)(d) repeals Article 52 and Appendix I(6)
    # from 01/01/2026. Only these separately read excerpts are admitted.
    "ND_129_2025": {"42", "43", "45", "67", "68", "69", "80"},
    "VBHN_2279_2023": {"17"},
    "ND_145_2020": {"6", "7", "8", "54", "55", "56", "57", "58", "59", "60", "61",
                    "63", "64", "65", "66", "67", "68", "69", "70", "71", "72", "73", "78", "80", "89", "105"},
    "ND_135_2020": {
        "1", "2", "3", "4", "5", "6", "7", "8", "9",
        "Phụ lục I", "Phụ lục II", "Phụ lục III",
    },
    "ND_176_2025": {str(article) for article in range(1, 9)},
    "ND_35_2022": {"72", "73", "75"},
    # Occupational definitions, safety duties and medical assessments compared clause by clause
    # with the consolidated law, 14/VBHN-VPQH, including the amendments in Law 41/2024 Art 139.
    # https://congbao.chinhphu.vn/van-ban/van-ban-hop-nhat-so-14-vbhn-vpqh-42949.htm
    "L_84_2015": {"3", "6", "12", "18", "21", "23", "24", "25", "28", "31",
                  "38", "39", "45", "46", "47", "48", "49", "50", "51", "52", "54"},
}

# Workplace dialogue and arbitration excerpts checked against the gazetted decree and the amendment history
# (ND 35/2022 Art 73, ND 10/2024 Art 49, and ND 129/2025).
# https://congbao.chinhphu.vn/van-ban/nghi-dinh-so-145-2020-nd-cp-32732.htm
# https://vbpl.moj.gov.vn/bolaodong/Pages/vbpq-thuoctinh.aspx?ItemID=152668
# Stable identifier in the original corpus, whose appendix has no article number.
NO_STRIKE_APPENDIX = ("ND_145_2020#ph-l-c-vi-danh-m-c-n-i-s-d-ng-lao-ng-kh-ng-c-nh-c-ng-"
                      "k-m-theo-ngh-nh-s-145-2020-n-cp-ng-y-14-th-ng-12-n-m-2020-c-a-ch-nh-ph")

REVIEWED_PARTIAL_CLAUSES = {
    NO_STRIKE_APPENDIX,
    # Keep training duties separate from the provider procedures changed by 66.18/2026/NQ-CP.
    "L_84_2015#d7-k2-b", "L_84_2015#d7-k2-c", "L_84_2015#d7-k2-g", "L_84_2015#d14-k2", "L_84_2015#d19-k2-a",
    "L_84_2015#d34-k1-b", "L_84_2015#d34-k1-c", "L_84_2015#d35-k1", "L_84_2015#d35-k2", "L_84_2015#d35-k3",
    "L_84_2015#d35-k4", "L_84_2015#d35-k6", "L_84_2015#d40-k1", "ND_44_2016#d17-k3", "ND_44_2016#d24-k2-a", "ND_44_2016#d35-k4",
    "ND_44_2016#d4-k1", "ND_44_2016#d45-k5",
    # The wording of both provisions is retained on page 14 of consolidation 2279.
    "ND_44_2016#d18-k6", "ND_44_2016#d19-k5",
    "L_84_2015#d32-k1", "L_84_2015#d32-k3-a", "L_84_2015#d32-k3-b", "L_84_2015#d19-k1", "L_84_2015#d14-k4",
    "L_84_2015#d22-k1", "L_84_2015#d22-k2", "L_84_2015#d22-k3",
    # Appointment duration follows the sitting council, including a replacement.
    # https://congbao.chinhphu.vn/tai-ve-van-ban-so-145-2020-nd-cp-32732-33806
    "ND_145_2020#d99-k4",
    "ND_145_2020#d37-k1", "ND_145_2020#d37-k2",
    "ND_145_2020#d37-k3-a", "ND_145_2020#d37-k3-b", "ND_145_2020#d37-k5",
    "ND_145_2020#d38-k1", "ND_145_2020#d38-k2", "ND_145_2020#d40-k1", "ND_145_2020#d40-k2",
    "ND_145_2020#d39-k4", "ND_145_2020#d39-k5", "ND_145_2020#d40-k3", "ND_145_2020#d40-k4",
    "ND_145_2020#d41-k1-đ", "ND_145_2020#d41-k1-e", "ND_145_2020#d41-k2", "ND_145_2020#d102-k2",
    # Compare the workplace regulations in the official text (Art. 48) and the trade union's guidance:
    # https://ldld.daklak.gov.vn/hoi-dap.html
    "ND_145_2020#d48-k1", "ND_145_2020#d48-k2", "ND_145_2020#d48-k3",
    # The locations, deadline and form for overtime notices still apply. The
    # original clause heading uses the former department name; Decree 283/2026
    # Art 24(1)(b) identifies the current recipient as Sở Nội vụ.
    # https://snv.dongnai.gov.vn/vi/news/thong-bao/dong-nai-luu-y-doanh-nghiep-thuc-hien-dung-quy-dinh-ve-lam-them-gio-319.html
    "ND_145_2020#d62-k1-a", "ND_145_2020#d62-k1-b", "ND_145_2020#d62-k2", "ND_145_2020#d62-k3",
}


def provision_metadata(chunk: dict[str, Any]) -> dict[str, Any]:
    meta = chunk.get("metadata") or chunk
    cid = str(chunk.get("chunk_id") or meta.get("chunk_id") or "")
    doc = str(meta.get("doc_id") or cid.split("#")[0])
    art = str(meta.get("article_number") or "")
    updates: dict[str, Any] = {}
    for historical, end in HISTORICAL_PROVISION_VERSIONS.values():
        if cid == historical or cid.startswith(historical + "-"):
            updates.update(temporal_verified=True, provision_effective_to=end)
    if doc in {"VBHN_18_2026", "VBHN_58_2025"}:
        updates["temporal_verified"] = True
        updates["provision_effective_from"] = "2021-01-01" if doc == "VBHN_18_2026" else "2025-07-01"
        # A parent can quote its children; it inherits the newest start among
        # those children, preventing hidden future text in an otherwise old block.
        starts = [start for changed, start in AMENDED_PROVISIONS.items()
                  if cid == changed or changed.startswith(cid + "-")]
        if starts:
            updates["provision_effective_from"] = max(starts)
    if (art in REVIEWED_PARTIAL_ARTICLES.get(doc, set()) or
            any(cid == key or cid.startswith(key + "-") for key in REVIEWED_PARTIAL_CLAUSES)):
        updates["temporal_verified"] = True
    if doc == "ND_176_2025" and (art in {"4", "5", "6"} or cid == "ND_176_2025#d3"
                                 or cid == "ND_176_2025#d3-k1" or cid.startswith("ND_176_2025#d3-k1-")):
        updates.update(temporal_verified=True, provision_effective_to="2026-10-04")
    # ND158/2025 Art44(2)(c), effective 01/07/2025. A whole article can
    # assemble its repealed child, so its old full-text version ends too.
    retired = ("ND_135_2020#d3-k2", "ND_135_2020#d7-k1",
               "ND_135_2020#d7-k3", "ND_135_2020#d8-k2",
               "ND_135_2020#pl-iii")
    if any(cid == old or cid.startswith(old + "-") or old.startswith(cid + "-") for old in retired):
        updates.update(temporal_verified=True, provision_effective_to="2025-06-30")
    # ND 35/2022 Art 72 supplemented ND 152/2020 Art 30(6a); ND 219/2025 Art 35(2)
    # repealed ND 152/2020 foreign-worker provisions from 07/08/2025.
    if cid == "ND_35_2022#d72" or cid.startswith("ND_35_2022#d72-"):
        updates.update(temporal_verified=True, provision_effective_to="2025-08-06")
    if cid == "ND_44_2016#d17" or cid.startswith("ND_44_2016#d17-"):
        updates["provision_effective_to"] = "2018-10-07"
    # Exact household-subject clause reviewed against original signed decree,
    # consolidation 1651/VBHN-BTP and the amendments in 190/2025. Do not mark
    # the remainder of this general administrative-sanctions decree reviewed.
    if cid == "ND_118_2021#d3-k5":
        updates.update(temporal_verified=True, provision_effective_from="2022-01-01")
    deferred = [start for changed, start in DEFERRED_PROVISIONS.items()
                if cid == changed or cid.startswith(changed + "-") or changed.startswith(cid + "-")]
    if deferred:
        updates["temporal_verified"] = True
        updates["provision_effective_from"] = max(deferred)
    return updates
