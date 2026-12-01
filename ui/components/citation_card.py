# -*- coding: utf-8 -*-
"""
VietLabor AI - Compact Citation Card Component (Phase 6)
Matches the approved mockup layout with compact container and expandable statutory basis.
"""
from __future__ import annotations

import html
from typing import Any, Dict

import streamlit as st

from config.citation_sources import citation_links, official_url
from ui.utils.formatting import format_provision_badge


def visible_citations(data: dict) -> list[dict]:
    """Keep verified answers visible while a sibling question awaits clarification."""
    citations = data.get("citations") or []
    if not data.get("needs_clarification") or (data.get("evidence_coverage") or {}).get("complete_provisions"):
        return citations
    unresolved = set(data.get("unresolved_issue_ids") or [])
    verified = (data.get("evidence_coverage") or {}).get("verified_sources_by_issue") or {}
    grounded = set()
    for finding in data.get("findings") or []:
        owner = finding.get("issue_id")
        ids = {c["chunk_id"] for c in finding.get("citations") or [] if c.get("chunk_id")}
        if owner and finding.get("grounding_status") == "grounded" and owner not in unresolved:
            grounded.update(ids)
        elif owner and finding.get("grounding_status") == "partial":
            grounded.update(ids.intersection(verified.get(owner, ())))
    return [c for c in citations if c.get("chunk_id") in grounded]


_safe_official_url = official_url


def displayed_links(citation: dict) -> tuple[str, str]:
    # Stored conversations can carry links from older editions of the application.
    cid = str(citation.get("chunk_id") or "")
    doc_id = str(citation.get("doc_id") or cid.partition("#")[0])
    return citation_links(doc_id, str(citation.get("document_number") or ""),
                          citation.get("article") or citation.get("article_number"), citation.get("source_url"))


def render_citation_card(citation: Dict[str, Any], key_prefix: str = "") -> None:
    """Renders a clean, compact statutory citation card with 'Xem căn cứ' expander."""
    doc_title = str(citation.get("document_title") or "Văn bản pháp luật")
    doc_number = str(citation.get("document_number") or "")
    article = str(citation.get("article") or "")
    clause = str(citation.get("clause") or "")
    point = str(citation.get("point") or "")
    article_title = str(citation.get("article_title") or "")
    excerpt = str(citation.get("excerpt") or "")
    source_url, deep_link_url = displayed_links(citation)

    provision_badge = html.escape(format_provision_badge(article, clause, point))
    safe_doc_title = html.escape(doc_title)
    safe_article_title = html.escape(article_title)

    # Clean Card HTML Header
    card_html = f"""
    <div class="citation-card">
        <div class="citation-doc-title">
            <svg width="16" height="16" viewBox="0 0 24 24" fill="none" stroke="#2563EB" stroke-width="2" stroke-linecap="round" stroke-linejoin="round" style="flex-shrink:0;">
                <path d="M4 19.5v-15A2.5 2.5 0 0 1 6.5 2H20v20H6.5a2.5 2.5 0 0 1-2.5-2.5Z"/>
                <path d="M6 6h10"/>
                <path d="M6 10h10"/>
            </svg>
            <strong>{safe_doc_title}</strong>
        </div>
        <div class="citation-provision-badge">{provision_badge}</div>
        {f'<div class="citation-article-title">{safe_article_title}</div>' if article_title else ''}
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)

    # Expandable "Xem căn cứ" Detail Drawer
    with st.expander("Xem căn cứ pháp lý chi tiết", icon=":material/menu_book:", expanded=False):
        if doc_number:
            st.markdown(f"**Văn bản số:** `{doc_number}`")
        if article_title:
            st.markdown(f"**{format_provision_badge(article)}** ({article_title})")
        if clause or point:
            sub = []
            if clause:
                sub.append(f"Khoản {clause}")
            if point:
                sub.append(f"Điểm {point}")
            st.markdown(f"**Quy định cụ thể:** {' · '.join(sub)}")

        if excerpt:
            st.markdown(f"""
            <div class="citation-excerpt">
                {html.escape(excerpt).replace(chr(10), '<br>')}
            </div>
            """, unsafe_allow_html=True)

        # Dual Navigation Action Buttons
        actions = []
        if deep_link_url:
            actions.append(f"""
            <a href="{html.escape(deep_link_url, quote=True)}" target="_blank" rel="noopener noreferrer" class="citation-btn-primary">
                Mở đúng trang PDF ↗
            </a>
            """)
        if source_url:
            actions.append(f"""
            <a href="{html.escape(source_url, quote=True)}" target="_blank" rel="noopener noreferrer" class="citation-btn-secondary">
                Mở nguồn văn bản ↗
            </a>
            """)

        if actions:
            st.markdown(f"""
            <div class="citation-actions">
                {''.join(actions)}
            </div>
            """, unsafe_allow_html=True)
