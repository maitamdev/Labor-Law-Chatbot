# -*- coding: utf-8 -*-
"""Comprehensive unit and security tests for platform, UI, cloud history, admin indexing, Docker & CI fixes."""

from __future__ import annotations

import copy
import hashlib
import json
import re
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import fitz
import pytest
import yaml

from app import admin_jobs, answer_cache
from app import main as app_main
from app.chat_service import ChatService
from app.cloud_history import (
    SupabaseSessionManager,
    merge_conversation_messages,
    merge_conversation_payloads,
)
from ui.components.approved_layout import (
    composer,
    layout_markup,
    safe_json_for_script,
)

PROJECT_ROOT = Path(__file__).resolve().parents[1]


def _make_chain_result(
    *,
    final_answer: str,
    needs_clarification: bool = False,
    abstain: bool = False,
    cited_chunk_ids: list[str] | None = None,
    retrieved_chunks: list[dict[str, Any]] | None = None,
    chunk_registry: dict[str, dict[str, Any]] | None = None,
    verbatim_legal_text: str = "",
    strategy: str = "hybrid",
) -> Any:
    chunks = list(retrieved_chunks or [])
    reg = dict(chunk_registry or {})
    for chk in chunks:
        cid = str(chk.get("chunk_id") or chk.get("id") or "")
        if cid and cid not in reg:
            reg[cid] = dict(chk)
    route = SimpleNamespace(
        intent="legal_lookup",
        strategy=strategy,
        confidence=0.95,
        doc_filter=None,
        domain_hint="CORE_LABOR",
        reasoning="test",
    )
    val_resp = SimpleNamespace(
        raw_answer=final_answer,
        final_answer=final_answer,
        formatted_citations="",
        cited_chunk_ids=list(cited_chunk_ids or []),
        invalid_evidence_ids=[],
        raw_validity_rate=1.0,
        final_validity_rate=1.0,
        needs_clarification=needs_clarification,
        clarification_question=final_answer if needs_clarification else None,
        clarification_options=[],
        abstain=abstain,
        abstain_reason=None,
        legal_findings=[],
        verbatim_legal_text=verbatim_legal_text,
        case_analysis=None,
        evidence_coverage={},
        unresolved_issue_ids=[],
        is_fully_grounded=not needs_clarification and not abstain,
    )
    return SimpleNamespace(
        question="test",
        standalone_query="test",
        is_smalltalk=False,
        total_latency_ms=12.5,
        route_decision=route,
        retrieved_chunks=chunks,
        formatted_context=SimpleNamespace(chunk_metadata_registry=reg),
        evidence_blocks=[],
        validated_response=val_resp,
        locked_chunk_ids=[],
        retrieval_method="hybrid",
        graph_expanded_chunk_ids=[],
    )


class _DummyEmbeddingModel:
    model_name = "dummy-bge-m3-test"
    dimension = 4
    device = "cpu"

    def __init__(self) -> None:
        self.calls: list[list[str]] = []

    def embed_documents(
        self,
        texts: list[str],
        batch_size: int = 32,
        show_progress_bar: bool = False,
    ) -> list[list[float]]:
        del batch_size, show_progress_bar
        self.calls.append(list(texts))
        vectors: list[list[float]] = []
        for idx, text in enumerate(texts, start=1):
            seed = float((sum(ord(ch) for ch in text) % 97) + idx)
            vectors.append([seed, 1.0, 0.5, 0.25])
        return vectors

    def embed_query(self, text: str) -> list[float]:
        seed = float((sum(ord(ch) for ch in text) % 97) + 1)
        return [seed, 1.0, 0.5, 0.25]


# ---------------------------------------------------------------------------
# 1. Attachment Context Separation & Cache Isolation
# ---------------------------------------------------------------------------


def test_chat_service_separates_attachment_context_and_isolates_cache(monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setenv("VIETLABOR_ANSWER_CACHE", "1")
    calls: list[tuple[str, str | None]] = []

    class ModernChain:
        def __init__(self) -> None:
            self.memory = SimpleNamespace(
                history=[],
                get_history=lambda: [],
                clear=lambda: None,
                add_turn=lambda q, a: None,
            )

        def run(
            self,
            question: str,
            update_memory: bool = True,
            on_stage: Any = None,
            on_token: Any = None,
            attachment_context: str | None = None,
        ) -> Any:
            del update_memory, on_token
            if on_stage:
                on_stage("analyze", "Đang phân tích")
                on_stage("retrieve", "Đang tra cứu")
            calls.append((question, attachment_context))
            tag = (
                "plain"
                if not attachment_context
                else hashlib.sha256(attachment_context.encode("utf-8")).hexdigest()[:6]
            )
            return _make_chain_result(
                final_answer=f"Kết quả tư vấn ({tag}) theo Điều 25 Bộ luật Lao động.",
                cited_chunk_ids=["VBHN_18_2026#d25-k1"],
                retrieved_chunks=[
                    {
                        "chunk_id": "VBHN_18_2026#d25-k1",
                        "doc_id": "VBHN_18_2026",
                        "document_no": "18/VBHN-VPQH",
                        "article_number": "25",
                        "clause_number": "1",
                        "content": "Thời gian thử việc không quá 60 ngày.",
                    }
                ],
            )

    answer_cache.clear()
    try:
        chain_any: Any = ModernChain()
        service = ChatService(chain=chain_any, cache_namespace="platform-att-test")
        stages_seen: list[tuple[str, str]] = []

        def _record_stage(stage: str, label: str) -> None:
            stages_seen.append((stage, label))

        q = "Hợp đồng này quy định thời gian thử việc có đúng luật không?"
        r_plain = service.ask(q, on_stage=_record_stage)
        r_doc_a = service.ask(q, attachment_context="HỢP ĐỒNG A: Thử việc 90 ngày đối với nhân viên đại học.")
        r_doc_b = service.ask(q, attachment_context="HỢP ĐỒNG B: Thử việc 30 ngày đối với nhân viên đại học.")
        r_doc_a_cached = service.ask(q, attachment_context="HỢP ĐỒNG A: Thử việc 90 ngày đối với nhân viên đại học.")
        r_plain_cached = service.ask(q)

        assert [s for s, _ in stages_seen] == ["analyze", "retrieve"]
        assert len(calls) == 3
        assert calls[0] == (q, None)
        assert calls[1][0] == q and calls[1][1] is not None and "HỢP ĐỒNG A" in calls[1][1]
        assert calls[2][0] == q and calls[2][1] is not None and "HỢP ĐỒNG B" in calls[2][1]
        assert r_plain["answer"] != r_doc_a["answer"]
        assert r_doc_a["answer"] != r_doc_b["answer"]
        assert r_doc_a_cached["answer"] == r_doc_a["answer"]
        assert r_doc_a_cached["cache_hit"] is True
        assert r_plain_cached["answer"] == r_plain["answer"]
        assert r_plain_cached["cache_hit"] is True
    finally:
        answer_cache.clear()


def test_chat_service_falls_back_when_mock_chain_lacks_attachment_param():
    seen_questions: list[str] = []

    class LegacyMockChain:
        def __init__(self) -> None:
            self.memory = SimpleNamespace(
                history=[],
                get_history=lambda: [],
                clear=lambda: None,
                add_turn=lambda q, a: None,
            )

        def run(self, question: str, update_memory: bool = True) -> Any:
            del update_memory
            seen_questions.append(question)
            return _make_chain_result(final_answer="Phản hồi từ legacy mock chain.")

    answer_cache.clear()
    chain_any: Any = LegacyMockChain()
    service = ChatService(chain=chain_any, cache_namespace="platform-legacy-test")
    resp = service.ask("Rà soát hợp đồng", attachment_context="Nội dung đính kèm dài 10.000 ký tự")
    assert "Phản hồi từ legacy mock chain." in resp["answer"]
    assert seen_questions == ["Rà soát hợp đồng"]


def test_streamlit_app_separates_attachment_and_configures_workers():
    streamlit_src = (PROJECT_ROOT / "ui" / "chat_page.py").read_text(encoding="utf-8")
    assert 'os.getenv("VIETLABOR_UI_WORKERS", "4")' in streamlit_src
    assert "pending_attachment_context" in streamlit_src
    assert 'full_query = f"{user_text}\\n\\n--- NỘI DUNG TỆP ĐÍNH KÈM' not in streamlit_src


# ---------------------------------------------------------------------------
# 2. Second-Pass CitationSanitizer Preservation (Clarification, Verbatim Note, Xrefs)
# ---------------------------------------------------------------------------


def test_citation_sanitizer_preserves_clarification_verbatim_note_and_cross_references():
    chunk_d34 = {
        "chunk_id": "VBHN_18_2026#d34-k1",
        "doc_id": "VBHN_18_2026",
        "document_no": "18/VBHN-VPQH",
        "document_title": "Bộ luật Lao động 2019",
        "article_number": "34",
        "clause_number": "1",
        "content": (
            "Các trường hợp chấm dứt hợp đồng lao động thực hiện theo quy định tại "
            "các Điều 35, 36, 37 và từ Điều 143 đến Điều 145 của Bộ luật này."
        ),
    }

    class StubChain:
        def __init__(self) -> None:
            self.memory = SimpleNamespace(
                history=[],
                get_history=lambda: [],
                clear=lambda: None,
                add_turn=lambda q, a: None,
            )
            self.next_result: Any = None

        def run(self, question: str, update_memory: bool = True, **kwargs: Any) -> Any:
            del question, update_memory, kwargs
            return self.next_result

    chain = StubChain()
    chain_any: Any = chain
    service = ChatService(chain=chain_any, cache_namespace="platform-sanitizer-test")

    # Case A (S091 Turn 1): needs_clarification=True with empty citations must NEVER mangle "(Điều 35, 36 BLLĐ)"
    clarify_text = (
        "Để tư vấn chính xác về quyền đơn phương chấm dứt hợp đồng (Điều 35, 36 BLLĐ), "
        "bạn vui lòng cho biết loại hợp đồng lao động đang thực hiện?"
    )
    chain.next_result = _make_chain_result(
        final_answer=clarify_text,
        needs_clarification=True,
        cited_chunk_ids=[],
        retrieved_chunks=[],
    )
    clarify_resp = service.ask("Tôi muốn hỏi về chấm dứt hợp đồng?", bypass_cache=True)
    assert "(Điều 35, 36 BLLĐ)" in clarify_resp["answer"]
    assert "quy định pháp luật, 36" not in clarify_resp["answer"]

    # Case B (S014/S018/S022 + verbatim_note): cross-refs in cited chunk (35, 36, 37, 143..145)
    # and `### Lưu ý đối chiếu bắt buộc` stay intact, while genuine phantom Điều 299 in prose is scrubbed!
    prose_with_note = (
        "Theo Điều 34 Bộ luật Lao động 2019, việc chấm dứt hợp đồng liên quan đến các Điều 35, 36 "
        "và Điều 144 Bộ luật Lao động 2019. Ngoài ra Điều 299 quy định mức thưởng riêng.\n\n"
        "### Lưu ý đối chiếu bắt buộc\n"
        "- Cần đối chiếu thêm Điều 99 và Điều 168 Bộ luật Lao động 2019 khi giải quyết quyền lợi."
    )
    chain.next_result = _make_chain_result(
        final_answer=prose_with_note,
        needs_clarification=False,
        cited_chunk_ids=["VBHN_18_2026#d34-k1"],
        retrieved_chunks=[chunk_d34],
        chunk_registry={"VBHN_18_2026#d34-k1": chunk_d34},
        verbatim_legal_text="> **Điều 34.** Các trường hợp chấm dứt hợp đồng theo các Điều 35, 36, 37.",
    )
    ans_resp = service.ask("Các trường hợp chấm dứt hợp đồng lao động?", bypass_cache=True)
    answer = ans_resp["answer"]

    assert "các Điều 35, 36" in answer
    assert "Điều 144" in answer
    assert "Điều 299" not in answer
    assert "### Lưu ý đối chiếu bắt buộc" in answer
    assert "Điều 99 và Điều 168" in answer


# ---------------------------------------------------------------------------
# 3. UI Layout Security, Single ID, Repealed Laws & Frontend DOM State
# ---------------------------------------------------------------------------


def test_approved_layout_script_breakout_escaping_unique_ids_and_current_decrees():
    malicious_payload = [{"id": "xss", "title": "</script><script>alert(1)</script><!--"}]
    escaped_json = safe_json_for_script(malicious_payload)
    assert "</script>" not in escaped_json
    assert "<\\/script>" in escaped_json
    assert "<!--" not in escaped_json
    assert json.loads(escaped_json) == malicious_payload

    markup = layout_markup(
        "chat",
        [{"id": "u1", "role": "user", "content": "Hỏi về lương tối thiểu?"}],
        [],
        True,
        "conv-1",
        thinking_stage="retrieve",
        streaming_draft="Đang phân tích **Điều 90** <script>evil()</script>",
    )
    # Exactly one #vl-question in full DOM; home composer uses #vl-home-question
    assert markup.count('id="vl-question"') == 1
    assert markup.count('for="vl-question"') == 1
    assert markup.count('id="vl-home-question"') == 1
    assert 'id="custom-id"' in composer(False, "custom-id")

    # Repealed decrees 38/2022 and 12/2022 replaced by 293/2025 and 283/2026
    assert "38/2022" not in markup
    assert "12/2022" not in markup
    assert "Nghị định 293/2025/NĐ-CP" in markup
    assert "Nghị định 283/2026/NĐ-CP" in markup

    # Live stage & safe streaming draft rendering
    assert 'data-stage="retrieve"' in markup
    assert "Đang tra cứu văn bản và điều khoản liên quan..." in markup
    assert "<script>evil()</script>" not in markup
    assert "&lt;script&gt;evil()&lt;/script&gt;" in markup


def test_approved_js_escapes_template_fields_and_preserves_scroll_and_details():
    messages = [
        {"id": "u1", "role": "user", "content": "Câu hỏi 1"},
        {
            "id": "a1",
            "role": "assistant",
            "content": "Trả lời 1",
            "structured_data": {
                "citations": [
                    {
                        "chunk_id": "VBHN_18_2026#d25",
                        "document_title": "Bộ luật Lao động 2019",
                        "article": "25",
                        "excerpt": "Thử việc không quá 60 ngày.",
                        "source_url": "https://congbao.chinhphu.vn/doc",
                    }
                ]
            },
        },
    ]
    base_markup = layout_markup("chat", messages, [], False, "conv-1")
    xss_templates = [
        {
            "id": "hop_dong_lao_dong",
            "title": "<img src=x onerror=alert(2)>Tiêu đề",
            "summary": "<script>alert(3)</script>Mô tả",
            "tag": "<b onmouseover=alert(4)>Nhãn</b>",
            "basis": "<svg onload=alert(5)>Căn cứ",
            "query": '"><script>alert(6)</script>',
            "content": "Nội dung <script>alert(7)</script>",
        }
    ]
    start_tag = '<script type="application/json" id="vl-templates-data">'
    s_idx = base_markup.index(start_tag) + len(start_tag)
    e_idx = base_markup.index("</script>", s_idx)
    injected_markup = (
        base_markup[:s_idx]
        + safe_json_for_script(xss_templates)
        + base_markup[e_idx:]
    )

    node_script = """
import {JSDOM} from 'jsdom';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';

const payload = JSON.parse(readFileSync(0, 'utf8'));
const jsSource = readFileSync('./ui/frontend/approved.js', 'utf8');
const approved = (await import('data:text/javascript;base64,' + Buffer.from(jsSource).toString('base64'))).default;

const dom = new JSDOM('<div id="host"></div>', {url: 'http://localhost/', pretendToBeVisual: true});
const win = dom.window;
win.HTMLDialogElement.prototype.showModal = function() { this.open = true; };
win.HTMLDialogElement.prototype.close = function() { this.open = false; };
win.HTMLElement.prototype.scrollTo = function(opts) {
  if (opts && typeof opts.top === 'number') this.scrollTop = opts.top;
};
globalThis.document = win.document;
globalThis.window = win;
globalThis.sessionStorage = win.sessionStorage;
globalThis.CSS = {escape: s => String(s).replace(/[^a-zA-Z0-9_-]/g, '_')};

const parentElement = win.document.querySelector('#host');
let dispose = approved({
  parentElement,
  data: {markup: payload.markup, messages: payload.messages, conversation_id: 'conv-1'},
  setTriggerValue: () => {},
});

// 1. Verify template modal escapes all fields (zero injected elements)
win.document.querySelector('[data-template="hop_dong_lao_dong"]').click();
const dialogBody = win.document.querySelector('.info-dialog .dialog-body');
assert.equal(dialogBody.querySelectorAll('script, img, svg[onload], b[onmouseover]').length, 0);
assert.ok(dialogBody.textContent.includes('<script>alert(3)</script>Mô tả'));

// 2. Open citation <details>, close first FAQ <details>, and scroll up in .message-feed
const citeGroup = win.document.querySelector('details.citation-group');
citeGroup.open = true;
const faqFirst = win.document.querySelector('details.faq-accordion');
faqFirst.open = false;
const feed = win.document.querySelector('.message-feed');
Object.defineProperty(feed, 'scrollHeight', {configurable: true, value: 1200});
Object.defineProperty(feed, 'clientHeight', {configurable: true, value: 400});
feed.scrollTop = 220;

// Re-render same conversation (simulating Streamlit poll/rerun)
dispose();
dispose = approved({
  parentElement,
  data: {markup: payload.markup, messages: payload.messages, conversation_id: 'conv-1'},
  setTriggerValue: () => {},
});

assert.equal(win.document.querySelector('details.citation-group').open, true);
assert.equal(win.document.querySelector('details.faq-accordion').open, false);
assert.equal(win.document.querySelector('.message-feed').scrollTop, 220);
dispose();
dom.window.close();
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", node_script],
        input=json.dumps({"markup": injected_markup, "messages": messages}),
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, f"JSDOM test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 4. Cloud History Multi-Tab Merge Protection & Migration 0004 (Python + PGlite)
# ---------------------------------------------------------------------------


def test_cloud_history_merges_concurrent_multi_tab_messages_and_respects_pop():
    class SharedCloudBackend:
        def __init__(self) -> None:
            self.rows_store: dict[str, dict[str, Any]] = {}
            self.rpc_calls: list[tuple[str, dict[str, Any]]] = []
            self.tick = 0

        def identity(self):
            return {"id": "user-1"}

        def rows(self, table: str, **kwargs: Any) -> list[dict[str, Any]]:
            assert table == "conversations"
            assert kwargs["filters"] == {"owner_id": "eq.user-1"}
            return [
                {
                    "id": cid,
                    "owner_id": "user-1",
                    "payload": copy.deepcopy(entry["payload"]),
                    "version": entry["version"],
                    "updated_at": entry["updated_at"],
                }
                for cid, entry in self.rows_store.items()
            ]

        def rpc(self, function: str, body: dict[str, Any] | None = None) -> Any:
            if function == "my_history_version":
                return 0
            assert body is not None
            self.rpc_calls.append((function, copy.deepcopy(body)))
            for item in body["changed"]:
                self.tick += 1
                cid = item["id"]
                removed = set(item.get("_removed_msg_ids") or [])
                clean = {k: v for k, v in copy.deepcopy(item).items() if not k.startswith("_")}
                if cid in self.rows_store:
                    existing_msgs = self.rows_store[cid]["payload"].get("messages", [])
                    clean["messages"] = merge_conversation_messages(
                        existing_msgs, clean.get("messages", []), removed_keys=removed
                    )
                self.rows_store[cid] = {
                    "version": self.rows_store.get(cid, {}).get("version", 0) + 1,
                    "payload": clean,
                    "updated_at": f"2026-10-24T10:00:{self.tick:02d}Z",
                }
            for del_id in body["deleted"]:
                self.rows_store.pop(del_id, None)
            return None

    backend = SharedCloudBackend()
    tab_a = SupabaseSessionManager(backend, "user-1")
    conv = tab_a.create_conversation("Hỏi về thai sản")
    cid = conv["id"]
    tab_a.append_message(cid, "user", "Câu hỏi gốc")

    # Tab B loads the same initial state, then appends its own exchange AND creates a second chat
    tab_b = SupabaseSessionManager(backend, "user-1")
    assert len(tab_b.load_conversations()) == 1
    tab_b.append_message(cid, "assistant", "Trả lời ở Tab B")
    conv_b_only = tab_b.create_conversation("Cuộc trò chuyện riêng Tab B")

    # Tab A (whose _snapshot was stale before Tab B wrote!) appends a message
    tab_a.append_message(cid, "user", "Câu hỏi tiếp ở Tab A")

    merged_conv = tab_a.get_conversation(cid)
    assert merged_conv is not None
    contents = [m["content"] for m in merged_conv["messages"]]
    assert contents == ["Câu hỏi gốc", "Trả lời ở Tab B", "Câu hỏi tiếp ở Tab A"]
    # Tab B's separate conversation was NOT wiped out by Tab A's save
    all_ids = {c["id"] for c in tab_a.load_conversations()}
    assert conv_b_only["id"] in all_ids

    # Intentional removal via pop_last_exchange (regenerate) removes popped message cleanly
    tab_a.append_message(cid, "assistant", "Trả lời tạm cần tạo lại")
    popped_q = tab_a.pop_last_exchange(cid)
    assert popped_q == "Câu hỏi tiếp ở Tab A"
    after_pop = [m["content"] for m in (tab_a.get_conversation(cid) or {})["messages"]]
    assert after_pop == ["Câu hỏi gốc", "Trả lời ở Tab B"]

    tab_b.synchronize_privacy()
    assert tab_b.get_conversation(cid) == tab_a.get_conversation(cid)
    tab_b.delete_conversation(cid)
    tab_a.update_conversation_title(cid, "Stale title")
    assert tab_a.get_conversation(cid) is None
    assert cid not in backend.rows_store

    # Direct helper check
    reconciled = merge_conversation_payloads(
        {"id": "c1", "title": "Tiêu đề đã đặt", "messages": [{"id": "1", "role": "user", "content": "A"}]},
        {"id": "c1", "title": "Cuộc trò chuyện mới", "messages": [{"id": "2", "role": "assistant", "content": "B"}]},
    )
    assert reconciled["title"] == "Tiêu đề đã đặt"
    assert [m["id"] for m in reconciled["messages"]] == ["1", "2"]


def test_cloud_merge_keeps_overnight_turn_order_and_remote_message_removals():
    first = {"id": "1", "content": "First day", "timestamp": "23:59", "created_at": "2026-10-24T23:59:00"}
    second = {"id": "2", "content": "Next day", "timestamp": "00:01", "created_at": "2026-10-25T00:01:00"}
    assert merge_conversation_messages([first], [first, second]) == [first, second]
    base = {"id": "chat", "messages": [first, second]}
    merged = merge_conversation_payloads({"id": "chat", "messages": [first]}, {**base, "title": "Edited"}, base_conv=base)
    assert merged["messages"] == [first]


def test_concurrent_append_preserves_remote_title_and_edits():
    base = {"id": "chat", "title": "Tên cũ", "messages": [{"id": "m1", "content": "Ban đầu"}]}
    local = copy.deepcopy(base)
    local["messages"].append({"id": "m2", "content": "Tin mới"})
    remote = {"id": "chat", "title": "Tên mới", "messages": [{"id": "m1", "content": "Đã sửa"}]}
    merged = merge_conversation_payloads(remote, local, base_conv=base)
    assert merged["title"] == "Tên mới"
    assert merged["messages"] == [remote["messages"][0], local["messages"][1]]


def test_retry_after_version_conflict_never_recreates_deleted_chat():
    from unittest.mock import Mock

    from app.accounts import ConversationConflict

    row = {"id": "a", "owner_id": "owner", "version": 3, "payload": {"id": "a", "messages": []}}
    client = Mock()
    client.rows.side_effect = [[row], [row], []]
    client.rpc.side_effect = [0, ConversationConflict("Đã thay đổi")]
    client.identity.return_value = {"id": "owner"}
    manager = SupabaseSessionManager(client, "owner")
    manager.append_message("a", "user", "Tin mới")
    assert manager.load_conversations() == []
    assert client.rpc.call_args.args[1]["changed"][0]["_expected_version"] == 3
    assert client.rpc.call_count == 2


def test_supabase_migrations_contain_zero_hardcoded_emails_and_execute_in_pglite():
    migrations_dir = PROJECT_ROOT / "supabase" / "migrations"
    sql_files = sorted(migrations_dir.glob("*.sql"))
    assert any(f.name == "202610240004_conversation_version_and_bootstrap.sql" for f in sql_files)

    email_pattern = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
    for sql_file in sql_files:
        content = sql_file.read_text(encoding="utf-8")
        assert "maitamit" not in content.lower(), f"Hardcoded PII found in {sql_file.name}"
        emails = email_pattern.findall(content)
        assert emails == [], f"Unexpected hardcoded email(s) in {sql_file.name}: {emails}"

    priv_sql = (migrations_dir / "202610240003_privacy_permissions.sql").read_text(encoding="utf-8")
    assert "current_setting('app.bootstrap_admin_email', true)" in priv_sql

    pglite_script = """
import {PGlite} from '@electric-sql/pglite';
import {readFileSync} from 'node:fs';
import assert from 'node:assert/strict';

const db = new PGlite();
await db.exec(`create role anon; create role authenticated;
create schema auth; create schema storage;
create table auth.users(id uuid primary key, email text, email_confirmed_at timestamptz, raw_user_meta_data jsonb default '{}');
create function auth.uid() returns uuid language sql stable as $$select nullif(current_setting('request.jwt.claim.sub',true),'')::uuid$$;
grant usage on schema auth to authenticated, anon; grant execute on function auth.uid() to authenticated, anon;
create table storage.buckets(id text primary key, name text, public boolean, file_size_limit bigint, allowed_mime_types text[]);
create table storage.objects(id uuid primary key default gen_random_uuid(), bucket_id text, name text);
alter table storage.objects enable row level security;
grant usage on schema storage to authenticated; grant select, insert, delete on storage.objects to authenticated;`);

const u1 = '00000000-0000-0000-0000-000000000011';
const u2 = '00000000-0000-0000-0000-000000000012';
const adminId = '00000000-0000-0000-0000-000000000099';

await db.exec(readFileSync('./supabase/migrations/202610220001_accounts_admin.sql', 'utf8'));
await db.exec(readFileSync('./supabase/migrations/202610220002_admin_workflows.sql', 'utf8'));
await db.query(`insert into auth.users(id, email, email_confirmed_at, raw_user_meta_data) values ($1, 'user1@test.local', now(), '{}'), ($2, 'secadmin@test.local', now(), '{}')`, [u1, adminId]);
await db.query(`update public.profiles set role = 'admin' where id = $1`, [adminId]);

// Run 0003 with unset bootstrap_admin_email -> safe no-op
await db.exec(readFileSync('./supabase/migrations/202610240003_privacy_permissions.sql', 'utf8'));
assert.equal((await db.query(`select count(*)::int as c from public.admin_capabilities`)).rows[0].c, 0);

// Set runtime bootstrap email and apply 0004 -> grants capability + merges concurrent chats
await db.query(`select set_config('app.bootstrap_admin_email', 'secadmin@test.local', false)`);
await db.exec(readFileSync('./supabase/migrations/202610240004_conversation_version_and_bootstrap.sql', 'utf8'));
assert.equal((await db.query(`select count(*)::int as c from public.admin_capabilities where admin_id = $1 and manage_administrators`, [adminId])).rows[0].c, 1);

await db.query(`select set_config('request.jwt.claim.sub', $1, false)`, [u1]);
await db.exec(`set role authenticated`);
await db.query(`select save_my_conversations($1::jsonb, '{}'::text[], 0)`, [
  JSON.stringify([{id: 'conv-shared', title: 'Chat', messages: [{id: 'm1', role: 'user', content: 'Turn 1'}, {id: 'm2', role: 'assistant', content: 'Tab 1 reply'}]}])
]);
// Concurrent Tab 2 only knew about m1 and sends m1 + m3
await db.query(`select save_my_conversations($1::jsonb, '{}'::text[], 0)`, [
  JSON.stringify([{id: 'conv-shared', title: 'Chat', messages: [{id: 'm1', role: 'user', content: 'Turn 1'}, {id: 'm3', role: 'user', content: 'Tab 2 followup'}]}])
]);
const row = (await db.query(`select payload, version::int as version from public.conversations where id = 'conv-shared'`)).rows[0];
assert.equal(row.version, 2);
assert.deepEqual(row.payload.messages.map(m => m.id), ['m1', 'm2', 'm3']);
await db.exec('reset role');
await db.query("insert into auth.users(id,email,email_confirmed_at) values ($1,'user2@test.local',now())", [u2]);
await db.query("select set_config('request.jwt.claim.sub', $1, false)", [u2]);
await db.exec('set role authenticated');
await db.query("select save_my_conversations($1::jsonb, '{}'::text[], 0)", [
  JSON.stringify([{id: 'conv-shared', messages: [{id: 'm1', role: 'user', content: 'Second owner'}]}])
]);
const ownRows = await db.query('select owner_id,payload from public.conversations');
assert.equal(ownRows.rows.length, 1);
assert.equal(ownRows.rows[0].owner_id, u2);
assert.equal(ownRows.rows[0].payload.messages[0].content, 'Second owner');
await db.query("select set_config('request.jwt.claim.sub', $1, false)", [u1]);
const firstOwner = await db.query('select owner_id,payload from public.conversations');
assert.equal(firstOwner.rows.length, 1);
assert.equal(firstOwner.rows[0].owner_id, u1);
assert.deepEqual(firstOwner.rows[0].payload, row.payload);
await db.close();
"""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e", pglite_script],
        text=True,
        capture_output=True,
        cwd=PROJECT_ROOT,
        timeout=30,
        check=False,
    )
    assert proc.returncode == 0, f"PGlite migration test failed:\nSTDOUT: {proc.stdout}\nSTDERR: {proc.stderr}"


# ---------------------------------------------------------------------------
# 5. Admin Delta Indexing, TextCleaner & Staging Directory Cleanup
# ---------------------------------------------------------------------------


def _build_sample_pdf_bytes() -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text(
        (50, 72),
        "CÔNG BÁO/Số 12 + 13/Ngày 01-01-2026\n"
        "NGHỊ ĐỊNH\n"
        "Điều 1. Phạm vi điều chỉnh\n"
        "1. Nghị định này hướng dẫn chế độ tiền lương tối thiểu đối với người lao động.\n"
        "2. Áp dụng đối với người sử dụng lao động theo Bộ luật Lao động.\n",
        fontsize=11,
    )
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def test_admin_jobs_runs_text_cleaner_delta_indexes_only_target_doc_and_cleans_staging(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    from ingestion.cleaner import TextCleaner
    from rag import vectorstore as vs_mod
    from rag.vectorstore import LegalVectorStore

    storage_dir = tmp_path / "storage"
    index_dir = storage_dir / "admin_indexes"
    pointer_path = index_dir / "active.json"
    baseline_chroma = storage_dir / "chroma_v3"
    prod_bm25 = storage_dir / "bm25_v3"
    prod_bm25.mkdir(parents=True)
    corpus_path = tmp_path / "base_corpus.jsonl"

    base_chunks = [
        {
            "chunk_id": f"VBHN_18_2026#d{i}-k1",
            "doc_id": "VBHN_18_2026",
            "doc_title": "Bộ luật Lao động 2019",
            "document_no": "18/VBHN-VPQH",
            "article_number": str(i),
            "article_title": f"Quy định {i}",
            "clause_number": "1",
            "content": f"Nội dung điều {i} quy định quyền lợi người lao động.",
            "source_file": "vbhn18.pdf",
            "status": "CURRENT",
        }
        for i in range(1, 6)
    ]
    corpus_path.write_text(
        "\n".join(json.dumps(c, ensure_ascii=False) for c in base_chunks) + "\n",
        encoding="utf-8",
    )

    dummy_embedder = _DummyEmbeddingModel()
    embedder_any: Any = dummy_embedder
    monkeypatch.setattr(vs_mod, "LocalBGEEmbeddings", lambda *a, **k: embedder_any)

    # Pre-build baseline Chroma index once (5 base chunks)
    base_store = LegalVectorStore(
        persist_dir=baseline_chroma,
        collection_name="vietlabor_chunks_v3",
        corpus_path=corpus_path,
        embedding_model=embedder_any,
    )
    base_store.build_index(force=True, batch_size=32, show_progress=False)
    del base_store
    dummy_embedder.calls.clear()

    # Plant unreferenced staging directories that must be cleaned up safely
    stale_bm25 = storage_dir / "bm25_admin_stale001"
    stale_chroma = storage_dir / "chroma_admin_stale001"
    retired_gen = index_dir / "00000000-0000-0000-0000-000000000099"
    for d in (stale_bm25, stale_chroma, retired_gen):
        d.mkdir(parents=True, exist_ok=True)
        (d / "marker.txt").write_text("stale", encoding="utf-8")

    monkeypatch.setattr(admin_jobs, "STORAGE_DIR", storage_dir)
    monkeypatch.setattr(admin_jobs, "INDEX_DIR", index_dir)
    monkeypatch.setattr(admin_jobs, "POINTER", pointer_path)
    monkeypatch.setattr(admin_jobs, "CHROMA_INDEX_DIR", baseline_chroma)
    monkeypatch.setattr(admin_jobs, "BM25_INDEX_DIR", prod_bm25)
    monkeypatch.setattr(admin_jobs, "PRODUCTION_CORPUS_PATH", corpus_path)

    cleaner_spy_calls: list[str] = []
    real_clean = TextCleaner.clean_text

    def _spy_clean(self: TextCleaner, text: str, page_number: int | None = None) -> str:
        cleaner_spy_calls.append(text)
        return real_clean(self, text, page_number=page_number)

    monkeypatch.setattr(TextCleaner, "clean_text", _spy_clean)

    pdf_bytes = _build_sample_pdf_bytes()
    pdf_sha = hashlib.sha256(pdf_bytes).hexdigest()
    doc_row = {
        "id": "11111111-2222-3333-4444-555555555555",
        "title": "Nghị định hướng dẫn tiền lương",
        "file_name": "nd_luong.pdf",
        "document_no": "293/2025/NĐ-CP",
        "issuer": "Chính phủ",
        "source_url": "https://vanban.chinhphu.vn/?docid=215832&pageid=27160",
        "effective_from": "2026-01-01",
        "validity": "CURRENT",
        "storage_path": "nd_luong.pdf",
        "sha256": pdf_sha,
        "status": "approved",
        "updated_at": "2026-10-24T00:00:00Z",
    }

    class AdminAccountsStub:
        def __init__(self) -> None:
            self.patched: list[dict[str, Any]] = []

        def require_admin(self) -> None:
            return None

        def rows(self, table: str, **kwargs: Any) -> list[dict[str, Any]]:
            assert table == "legal_documents"
            del kwargs
            return [copy.deepcopy(doc_row)]

        def download(self, path: str) -> bytes:
            assert path == "nd_luong.pdf"
            return pdf_bytes

        def rpc(self, fn: str, body: dict[str, Any]) -> None:
            assert fn == "assert_admin_job_lease"
            assert body["requested_lease"] == "lease-1"

        def rest(self, method: str, table: str, *, params: dict[str, Any], body: dict[str, Any]) -> None:
            assert method == "PATCH" and table == "legal_documents"
            self.patched.append({"params": params, "body": body})

    stub = AdminAccountsStub()
    msg = admin_jobs.publish_index(stub, "job-1", "lease-1")
    assert "Đã kích hoạt chỉ mục" in msg

    # 1. TextCleaner ran before LegalParser and stripped Công Báo running header
    assert len(cleaner_spy_calls) >= 1
    active = admin_jobs.active_index()
    assert active is not None
    built_corpus = (active["root"] / "corpus.jsonl").read_text(encoding="utf-8")
    assert "CÔNG BÁO/Số 12" not in built_corpus
    assert "ADMIN_11111111222233334444555555555555" in built_corpus

    # 2. Delta indexing ONLY embedded the newly uploaded ADMIN_* chunks (2 clauses), NOT the 5 base chunks!
    total_embedded_texts = sum(len(batch) for batch in dummy_embedder.calls)
    assert 1 <= total_embedded_texts < len(base_chunks), (
        f"Expected delta embedding (< {len(base_chunks)} chunks), got {total_embedded_texts}"
    )

    # 3. Unreferenced staging dirs & retired generations removed; production & active dirs preserved
    assert not stale_bm25.exists()
    assert not stale_chroma.exists()
    assert not retired_gen.exists()
    assert baseline_chroma.exists()
    assert prod_bm25.exists()
    assert active["root"].exists()
    assert len(stub.patched) == 1 and stub.patched[0]["body"] == {"status": "indexed"}


# ---------------------------------------------------------------------------
# 6. Platform Dispatch (app/main.py), Dockerfile, Compose, Coverage & CI Config
# ---------------------------------------------------------------------------


def test_app_main_dispatches_execvp_on_posix_and_subprocess_on_windows(monkeypatch: pytest.MonkeyPatch):
    exec_calls: list[tuple[str, list[str]]] = []
    chdir_calls: list[Path] = []
    subproc_calls: list[tuple[list[str], Path]] = []

    monkeypatch.setattr(app_main.sys, "platform", "linux")
    monkeypatch.setattr(app_main.os, "chdir", lambda p: chdir_calls.append(Path(p)))
    monkeypatch.setattr(
        app_main.os,
        "execvp",
        lambda file, args: exec_calls.append((file, list(args))) or (_ for _ in ()).throw(SystemExit(0)),
        raising=False,
    )
    with pytest.raises(SystemExit) as exc_info:
        app_main.main()
    assert exc_info.value.code == 0
    assert chdir_calls == [app_main.PROJECT_ROOT]
    assert len(exec_calls) == 1
    assert exec_calls[0][0] == app_main.sys.executable
    assert "-m" in exec_calls[0][1] and "streamlit" in exec_calls[0][1]

    monkeypatch.setattr(app_main.sys, "platform", "win32")
    monkeypatch.setattr(app_main, "_start_local_ollama", lambda: None)

    def _fake_call(cmd: Any, cwd: Any = None) -> int:
        subproc_calls.append((list(cmd), Path(str(cwd or ""))))
        return 0

    monkeypatch.setattr(app_main.subprocess, "call", _fake_call)
    assert app_main.main() == 0
    assert len(subproc_calls) == 1
    assert subproc_calls[0][1] == app_main.PROJECT_ROOT


def test_dockerfile_compose_pyproject_and_ci_security_hardening():
    dockerfile = (PROJECT_ROOT / "Dockerfile").read_text(encoding="utf-8")
    assert re.search(r"^USER\s+vietlabor\s*$", dockerfile, re.MULTILINE)
    assert "HEALTHCHECK" in dockerfile
    assert "pip install --no-cache-dir -r requirements.txt" in dockerfile
    runtime_requirements = (PROJECT_ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
    assert not any(line.startswith(("pytest", "ruff", "pyright")) for line in runtime_requirements)

    compose = yaml.safe_load((PROJECT_ROOT / "docker-compose.yml").read_text(encoding="utf-8"))
    assert isinstance(compose, dict)
    app_svc = compose["services"]["app"]
    app_env = app_svc["environment"]
    assert str(app_env.get("HF_HUB_OFFLINE")) == "1"
    assert str(app_env.get("TRANSFORMERS_OFFLINE")) == "1"
    assert "SUPABASE_URL" in app_env
    assert "NEO4J_URI" in app_env
    assert "env_file" in app_svc
    assert "deploy" not in compose["services"]["ollama"]
    assert compose["services"]["ollama-gpu"]["profiles"] == ["gpu"]

    import tomllib

    pyproject = tomllib.loads((PROJECT_ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    cov_sources = pyproject["tool"]["coverage"]["run"]["source"]
    assert "graph" in cov_sources
    assert "law_crawler" in cov_sources

    ci_path = PROJECT_ROOT / ".github" / "workflows" / "ci.yml"
    assert ci_path.is_file()
    ci_cfg = yaml.safe_load(ci_path.read_text(encoding="utf-8"))
    assert isinstance(ci_cfg, dict)
    assert ci_cfg["permissions"] == {"contents": "read"}
    ci_raw = ci_path.read_text(encoding="utf-8")
    for cmd in ("ruff check", "pyright", "pytest", "test_account_frontend.mjs"):
        assert cmd in ci_raw
