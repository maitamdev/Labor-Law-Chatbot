# -*- coding: utf-8 -*-
"""
VietLabor AI - Legal Graph Retriever
Performs multi-hop graph traversal, lineage lookup, and subgraph extraction in Neo4j,
returning structured relational legal contexts (Framework Laws, Guiding Decrees, Sanctions, Lineage).
"""
from __future__ import annotations

import logging
from typing import Any, Dict, List, Optional, Union

from graph.connector import Neo4jConnector, get_neo4j_connector
from graph.queries import GraphQueries

logger = logging.getLogger(__name__)


class LegalGraphRetriever:
    """Retrieves interconnected legal subgraphs and normative lineage from Neo4j."""

    def __init__(self, connector: Optional[Neo4jConnector] = None):
        self.connector = connector or get_neo4j_connector()

    def is_available(self) -> bool:
        """Returns True if the Neo4j backend is responsive (TTL-cached)."""
        if hasattr(self.connector, "is_available"):
            return bool(self.connector.is_available())
        return bool(self.connector.is_connected())

    def get_statutory_bridges(self, doc_id: str, article_number: Union[int, str]) -> List[Dict[str, Any]]:
        """Retrieves guiding decrees/circulars for a given framework law article."""
        if not self.is_available():
            return []
        return self.connector.run_query(
            GraphQueries.GET_STATUTORY_BRIDGE,
            {"doc_id": doc_id, "article_number": article_number},
        )

    def get_framework_from_decree(
        self, guiding_doc_id: str, guiding_article_number: Union[int, str],
    ) -> List[Dict[str, Any]]:
        """Retrieves framework law articles guided by a decree/circular article."""
        if not self.is_available():
            return []
        return self.connector.run_query(
            GraphQueries.GET_FRAMEWORK_FROM_DECREE,
            {
                "guiding_doc_id": guiding_doc_id,
                "guiding_article_number": guiding_article_number,
            },
        )

    def get_penalties(self, doc_id: str, article_number: Union[int, str]) -> List[Dict[str, Any]]:
        """Retrieves current sanction/penalty regulations linked to a violated article."""
        if not self.is_available():
            return []
        return self.connector.run_query(
            GraphQueries.GET_PENALTIES_FOR_ARTICLE,
            {"doc_id": doc_id, "article_number": article_number},
        )

    def get_references(self, doc_id: str, article_number: Union[int, str]) -> List[Dict[str, Any]]:
        """Retrieves statutory cross-references (REFERENCES) for a given article."""
        if not self.is_available():
            return []
        return self.connector.run_query(
            GraphQueries.GET_REFERENCES_FOR_ARTICLE,
            {"doc_id": doc_id, "article_number": article_number},
        )

    def get_article_lineage(
        self, doc_id: str, article_number: Union[int, str],
    ) -> Optional[Dict[str, Any]]:
        """Retrieves structural hierarchy and REPLACES/AMENDS/GUIDES lineage for an article."""
        if not self.is_available():
            return None
        records = self.connector.run_query(
            GraphQueries.GET_ARTICLE_LINEAGE,
            {"doc_id": doc_id, "article_number": article_number},
        )
        return records[0] if records else None

    def get_document_lineage(self, doc_id: str) -> Optional[Dict[str, Any]]:
        """Retrieves REPLACES, AMENDS, and GUIDES lineage for a legal document."""
        if not self.is_available():
            return None
        records = self.connector.run_query(
            GraphQueries.GET_DOCUMENT_LINEAGE,
            {"doc_id": doc_id},
        )
        return records[0] if records else None

    def retrieve_multi_hop_chain(
        self, doc_id: str, article_number: Union[int, str],
    ) -> Optional[Dict[str, Any]]:
        """Executes full multi-hop traversal: Framework Article -> Guiding Decrees + Penalties."""
        if not self.is_available():
            return None
        records = self.connector.run_query(
            GraphQueries.MULTI_HOP_LEGAL_CHAIN,
            {"doc_id": doc_id, "article_number": article_number},
        )
        return records[0] if records else None

    def expand_related_chunks(self, seeds: List[Dict[str, Any]], limit: int = 40) -> List[Dict[str, Any]]:
        """Returns valid corpus chunk_ids of articles linked to the seed articles.

        Args:
            seeds: [{"doc_id": str, "number": int | str}, ...] taken from lexical/dense hits.
            limit: Maximum number of related chunk records returned.
        """
        if not seeds or not self.is_available():
            return []
        return self.connector.run_query(
            GraphQueries.RELATED_ARTICLE_CHUNKS,
            {"seeds": seeds, "limit": int(limit)},
        )

    def format_graph_context(self, chain_data: Dict[str, Any]) -> str:
        """Formats graph traversal results into a clean, markdown-formatted prompt context."""
        if not chain_data:
            return ""

        lines = [
            "**Căn cứ Đồ thị Tri thức Pháp luật (Knowledge Graph Subgraph):**",
            (
                f"- **Điều luật gốc**: {chain_data.get('framework_doc_id')} "
                f"Điều {chain_data.get('framework_article_number')}: {chain_data.get('framework_title')}"
            ),
        ]

        guidings = [g for g in chain_data.get("guiding_articles", []) if g.get("doc_id")]
        if guidings:
            lines.append("  - **Văn bản hướng dẫn thi hành (Statutory Bridge)**:")
            for g in guidings:
                snippet = str(g.get("content") or "")[:150]
                lines.append(f"    + {g.get('doc_id')} Điều {g.get('article')}: {snippet}...")

        penalties = [p for p in chain_data.get("penalty_articles", []) if p.get("doc_id")]
        if penalties:
            lines.append("  - **Chế tài xử phạt liên quan (Sanctions)**:")
            for p in penalties:
                snippet = str(p.get("content") or "")[:150]
                lines.append(f"    + {p.get('doc_id')} Điều {p.get('article')}: {snippet}...")

        return "\n".join(lines)


# Backward-compatible public alias
GraphRetriever = LegalGraphRetriever
