# -*- coding: utf-8 -*-
"""
VietLabor AI - Chat Message Component (Phase 6)
Renders User bubbles and Assistant cards adhering to the approved mockup.
"""
from __future__ import annotations

import html
from typing import Any, Callable, Dict, Optional

import streamlit as st

from ui.components.citation_card import render_citation_card, visible_citations
from ui.components.clarification import render_clarification_chips
from ui.utils.branding import get_logo_base64


def render_user_message(content: str, timestamp: str = "") -> None:
    """Renders user query in a right-aligned light blue bubble."""
    escaped_content = html.escape(content).replace("\n", "<br>")
    time_html = f'<div class="user-msg-time">{html.escape(timestamp)}</div>' if timestamp else ""
    user_html = f'<div class="user-msg-wrapper"><div class="user-msg-bubble">{escaped_content}</div>{time_html}</div>'
    st.markdown(user_html, unsafe_allow_html=True)


def render_message_actions(
    msg: Dict[str, Any],
    is_last: bool = False,
    on_regenerate: Optional[Callable[[], None]] = None,
    on_feedback: Optional[Callable[[str, str], None]] = None,
) -> None:
    """Copy / regenerate / 👍👎 row shown under an assistant answer."""
    msg_id = str(msg.get("id", "msg"))
    content = str(msg.get("content", ""))
    data = msg.get("structured_data", {}) or {}
    is_smalltalk = bool(data.get("is_smalltalk"))
    current = msg.get("feedback")

    cols = st.columns([0.09, 0.09, 0.09, 0.09, 0.64], gap="small")
    with cols[0]:
        with st.popover("📋", help="Sao chép câu trả lời"):
            st.caption("Bấm biểu tượng sao chép ở góc phải khung bên dưới.")
            st.code(content, language="markdown", wrap_lines=True)
    if is_smalltalk:
        return
    with cols[1]:
        if is_last and on_regenerate is not None:
            if st.button("🔄", key=f"{msg_id}_regen", help="Tạo lại câu trả lời"):
                on_regenerate()
    if on_feedback is None:
        return
    with cols[2]:
        if st.button(
            "👍", key=f"{msg_id}_fb_up", help="Câu trả lời hữu ích",
            type="primary" if current == "up" else "secondary",
        ):
            on_feedback(msg_id, "up")
    with cols[3]:
        if st.button(
            "👎", key=f"{msg_id}_fb_down", help="Câu trả lời chưa đúng / chưa đủ",
            type="primary" if current == "down" else "secondary",
        ):
            on_feedback(msg_id, "down")
    if current:
        with cols[4]:
            st.caption("Đã ghi nhận đánh giá — cảm ơn bạn!")


def render_assistant_message(
    msg: Dict[str, Any],
    on_chip_click: Optional[Callable[[str], None]] = None,
    is_last: bool = False,
    on_regenerate: Optional[Callable[[], None]] = None,
    on_feedback: Optional[Callable[[str, str], None]] = None,
) -> None:
    """Renders assistant answer card with avatar, findings, citations, and clarification chips."""
    content = msg.get("content", "")
    timestamp = msg.get("timestamp", "")
    msg_id = msg.get("id", "msg")
    data = msg.get("structured_data", {})

    citations = visible_citations(data)
    needs_clarification = data.get("needs_clarification", False)
    followups = data.get("suggested_followups", [])
    evidence_coverage = data.get("evidence_coverage", {}) or {}
    unresolved_issue_ids = data.get("unresolved_issue_ids", []) or []
    is_smalltalk = bool(data.get("is_smalltalk"))

    # Layout with left avatar icon and right message container
    col_avatar, col_content = st.columns([0.08, 0.92], gap="small")

    with col_avatar:
        logo_b64 = get_logo_base64()
        if logo_b64:
            avatar_markup = f'<img src="data:image/png;base64,{logo_b64}" class="assistant-avatar-img" alt="AI" />'
        else:
            avatar_markup = """<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="#FFFFFF" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">
                <path d="m16 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>
                <path d="m2 16 3-8 3 8c-.87.65-1.92 1-3 1s-2.13-.35-3-1Z"/>
                <path d="M7 21h10"/>
                <path d="M12 3v18"/>
                <path d="M3 7h2c2 0 5-1 7-2 2 1 5 2 7 2h2"/>
            </svg>"""

        st.markdown(f'<div class="assistant-avatar">{avatar_markup}</div>', unsafe_allow_html=True)

    with col_content:
        # Render the full structured advisory answer
        st.markdown(content)

        total_issues = int(evidence_coverage.get("total_issue_count") or 0)
        complete_issues = int(evidence_coverage.get("complete_issue_count") or 0)
        if total_issues > 1 and not data.get("abstain") and not needs_clarification:
            if unresolved_issue_ids:
                st.warning(
                    f"Kiểm tra căn cứ: {complete_issues}/{total_issues} vấn đề đủ căn cứ. "
                    "Các vấn đề còn thiếu đã bị chặn kết luận."
                )
            else:
                st.caption(f"Đã kiểm tra độc lập căn cứ cho {complete_issues}/{total_issues} vấn đề pháp lý.")

        # Render deduplicated statutory citations if present
        if citations:
            st.markdown("**Căn cứ pháp lý:**")
            seen_cids = set()
            unique_citations = []
            for c in citations:
                cid = c.get("chunk_id")
                if cid and cid not in seen_cids:
                    seen_cids.add(cid)
                    unique_citations.append(c)
                elif not cid:
                    unique_citations.append(c)

            for c_idx, c in enumerate(unique_citations):
                render_citation_card(c, key_prefix=f"{msg_id}_c{c_idx}")

        # Render quick-reply chips for clarification, or starter questions after small talk
        if (needs_clarification or is_smalltalk) and followups:
            render_clarification_chips(
                chips=followups,
                message_id=msg_id,
                on_chip_click=on_chip_click,
            )

        if timestamp:
            st.markdown(f'<div class="assistant-msg-time">{html.escape(timestamp)}</div>', unsafe_allow_html=True)

        render_message_actions(
            msg, is_last=is_last, on_regenerate=on_regenerate, on_feedback=on_feedback,
        )
