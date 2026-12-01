# -*- coding: utf-8 -*-
"""
VietLabor AI - Legal Knowledge Graph Ontology & Schema
Defines academic-grade node labels, edge relationships, properties,
and data models for Vietnamese Labor Law Knowledge Graph in Neo4j.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Dict, List, Optional, Union

_ARTICLE_NUM_RE = re.compile(r"^(\d+)([a-zđ]*)$", re.IGNORECASE)


class LegalNodeLabel(str, Enum):
    """Core Node labels in the Legal Knowledge Graph."""
    DOCUMENT = "LegalDocument"        # e.g., VBHN_18_2026, ND_145_2020, ND_12_2022
    CHAPTER = "Chapter"                # e.g., Chương III: HỢP ĐỒNG LAO ĐỘNG
    ARTICLE = "Article"                # Canonical article: e.g., VBHN_18_2026#d35
    CHUNK = "Chunk"                    # Canonical corpus chunk: e.g., VBHN_18_2026#d35-k1-a
    CLAUSE = "Clause"                  # e.g., Khoản 1, Khoản 2, Khoản 8a
    POINT = "Point"                    # e.g., Điểm a, Điểm b
    PENALTY = "Penalty"                # e.g., Phạt tiền từ 5.000.000đ đến 10.000.000đ
    ACTOR = "Actor"                    # e.g., Người lao động, Người sử dụng lao động
    CONCEPT = "LegalConcept"          # e.g., Thử việc, Đơn phương chấm dứt HĐLĐ


class LegalRelationType(str, Enum):
    """Core Relationship types in the Legal Knowledge Graph."""
    # Structural hierarchy (Parent -> Child)
    HAS_CHAPTER = "HAS_CHAPTER"
    HAS_ARTICLE = "HAS_ARTICLE"
    HAS_CHUNK = "HAS_CHUNK"
    HAS_CLAUSE = "HAS_CLAUSE"
    HAS_POINT = "HAS_POINT"

    # Statutory Bridge & Normative Hierarchy
    GUIDES = "GUIDES"                  # Decree/Circular GUIDES framework Law/Article (e.g. NĐ 145/2020 GUIDES Điều 35 BLLĐ)
    AMENDS = "AMENDS"                  # Law/Decree A AMENDS Law/Decree B
    REPLACES = "REPLACES"              # Law/Decree A REPLACES Law/Decree B
    REFERENCES = "REFERENCES"          # Article X REFERENCES Article Y (e.g. Điều 36 viện dẫn Điều 35)

    # Sanctions & Compliance
    PENALIZES = "PENALIZES"            # Sanction node PENALIZES violation of Article (from NĐ 283/2026)
    APPLIES_TO = "APPLIES_TO"          # Article/Penalty APPLIES_TO Actor
    REGULATES = "REGULATES"            # Article REGULATES LegalConcept


def normalize_article_number(value: Any) -> Optional[Union[int, str]]:
    """Normalizes integer ('35' -> 35) and alphanumeric ('21a' -> '21a') article numbers.

    Returns None for empty values, preambles, or non-article appendix labels.
    """
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value if value > 0 else None
    raw = str(value).strip()
    if not raw:
        return None
    match = _ARTICLE_NUM_RE.match(raw)
    if not match:
        return None
    num_part = int(match.group(1))
    if num_part <= 0:
        return None
    suffix = match.group(2).lower()
    return f"{num_part}{suffix}" if suffix else num_part


def make_article_id(doc_id: str, article_number: Union[int, str]) -> str:
    """Returns canonical article identifier `{doc_id}#d{article_number}`."""
    norm = normalize_article_number(article_number)
    token = str(norm if norm is not None else article_number).strip().lower()
    return f"{doc_id}#d{token}"


@dataclass
class LegalEntity:
    """Represents a node entity in the Knowledge Graph."""
    label: LegalNodeLabel
    entity_id: str
    properties: Dict[str, Any] = field(default_factory=dict)


@dataclass
class LegalRelation:
    """Represents a directed edge relationship in the Knowledge Graph."""
    source_id: str
    source_label: LegalNodeLabel
    rel_type: LegalRelationType
    target_id: str
    target_label: LegalNodeLabel
    properties: Dict[str, Any] = field(default_factory=dict)


# Common Statutory Bridge Mappings (Decree -> Framework Law Article)
# Used for deterministic graph construction and query expansion
DEFAULT_STATUTORY_BRIDGES: List[Dict[str, Any]] = [
    {
        "source_doc_id": "ND_145_2020",
        "source_article": 7,
        "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 35,
        "target_clause": "1",
        "target_point": "d",
        "description": "NĐ 145/2020 Điều 7 quy định ngành, nghề đặc thù hướng dẫn Điều 35 K1 Điểm d BLLĐ 2019",
    },
    {
        "source_doc_id": "ND_145_2020",
        "source_article": 8,
        "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 46,
        "description": "NĐ 145/2020 Điều 8 hướng dẫn tính trợ cấp thôi việc quy định tại Điều 46 BLLĐ 2019",
    },
    {
        "source_doc_id": "ND_145_2020",
        "source_article": 55,
        "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 98,
        "description": "NĐ 145/2020 Điều 55 hướng dẫn tính tiền lương làm thêm giờ quy định tại Điều 98 BLLĐ 2019",
    },
    {
        "source_doc_id": "ND_135_2020",
        "source_article": 3,
        "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 169,
        "description": "NĐ 135/2020 hướng dẫn lộ trình tuổi nghỉ hưu theo Điều 169 BLLĐ 2019",
    },
    {
        "source_doc_id": "ND_159_2025", "source_article": 6, "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_58_2025", "target_article": 36, "target_clause": "2", "target_point": "đ",
        "description": "Điều 6 Nghị định 159/2025 quy định mức đóng BHXH tự nguyện một lần cho nhiều năm về sau.",
    },
    {
        "source_doc_id": "ND_159_2025", "source_article": 7, "rel_type": LegalRelationType.GUIDES,
        "target_doc_id": "VBHN_58_2025", "target_article": 36, "target_clause": "2", "target_point": "e",
        "description": "Điều 7 Nghị định 159/2025 quy định đóng một lần cho thời gian còn thiếu để hưởng lương hưu.",
    },
    # Sanctions: NĐ 12/2022 is REPEALED in the corpus (effective_to 2026-09-09,
    # replaced_by 283/2026/NĐ-CP), so penalty bridges point to the current decree.
    # Article pairs verified against data/processed/legal_documents_v3.jsonl
    # (see tests/test_graph_bridges.py).
    {
        "source_doc_id": "ND_283_2026",
        "source_article": 23,
        "rel_type": LegalRelationType.PENALIZES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 97,
        "description": "NĐ 283/2026 Điều 23 xử phạt vi phạm về tiền lương (kỳ hạn trả lương - Điều 97 BLLĐ 2019)",
    },
    {
        "source_doc_id": "ND_283_2026",
        "source_article": 24,
        "rel_type": LegalRelationType.PENALIZES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 107,
        "description": "NĐ 283/2026 Điều 24 xử phạt vi phạm về thời giờ làm việc, làm thêm giờ (Điều 107 BLLĐ 2019)",
    },
    {
        "source_doc_id": "ND_283_2026",
        "source_article": 25,
        "rel_type": LegalRelationType.PENALIZES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 125,
        "description": "NĐ 283/2026 Điều 25 xử phạt vi phạm về kỷ luật lao động, sa thải (Điều 125 BLLĐ 2019)",
    },
    {
        "source_doc_id": "ND_283_2026",
        "source_article": 25,
        "rel_type": LegalRelationType.PENALIZES,
        "target_doc_id": "VBHN_18_2026",
        "target_article": 127,
        "description": "NĐ 283/2026 Điều 25 xử phạt hành vi bị nghiêm cấm khi xử lý kỷ luật lao động (Điều 127 BLLĐ 2019)",
    },
]

# Document-level implementing / technical guidance hierarchy (Decree/Circular -> Framework Law/Decree)
DEFAULT_DOCUMENT_GUIDES: List[Dict[str, str]] = [
    {"source_doc_id": "ND_145_2020", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "TT_10_2020", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "ND_293_2025", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "ND_135_2020", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "TT_09_2020", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "TT_11_2020", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "ND_337_2025", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "TT_08_2026", "target_doc_id": "ND_337_2025"},
    {"source_doc_id": "ND_219_2025", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "ND_24_2018", "target_doc_id": "VBHN_18_2026"},
    {"source_doc_id": "ND_168_2026", "target_doc_id": "LUAT_113_2025"},
    {"source_doc_id": "ND_318_2025", "target_doc_id": "LVL_74_2025"},
    {"source_doc_id": "ND_352_2025", "target_doc_id": "LVL_74_2025"},
    {"source_doc_id": "ND_374_2025", "target_doc_id": "LVL_74_2025"},
    {"source_doc_id": "ND_158_2025", "target_doc_id": "VBHN_58_2025"},
    {"source_doc_id": "ND_159_2025", "target_doc_id": "VBHN_58_2025"},
    {"source_doc_id": "ND_176_2025", "target_doc_id": "VBHN_58_2025"},
    {"source_doc_id": "TT_12_2025", "target_doc_id": "VBHN_58_2025"},
    {"source_doc_id": "ND_39_2016", "target_doc_id": "L_84_2015"},
    {"source_doc_id": "ND_44_2016", "target_doc_id": "L_84_2015"},
    {"source_doc_id": "TT_24_2022", "target_doc_id": "L_84_2015"},
    {"source_doc_id": "VBHN_04_BNV_2026", "target_doc_id": "L_84_2015"},
    {"source_doc_id": "VBHN_05_BNV_2026", "target_doc_id": "L_84_2015"},
    {"source_doc_id": "VBHN_06_BNV_2026", "target_doc_id": "L_84_2015"},
]
