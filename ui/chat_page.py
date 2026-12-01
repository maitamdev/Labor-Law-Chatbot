# -*- coding: utf-8 -*-
"""
VietLabor AI - interactive Streamlit page.
Official user interface matching the approved mockup.
"""
from __future__ import annotations

import inspect
import os
import sys
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

# Enforce 100% offline mode for Hugging Face Hub (zero external network requests, zero warnings, zero progress bars)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ["TRANSFORMERS_OFFLINE"] = "1"
os.environ["HF_HUB_DISABLE_SYMLINKS_WARNING"] = "1"
os.environ["HF_HUB_DISABLE_PROGRESS_BARS"] = "1"

# Ensure project root is on sys.path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import streamlit as st

from app.accounts import AccountError, AccountUnavailable
from app.uploads import UploadError
from ui.account_controller import (
    accounts_client,
    authenticate_action,
    delete_chat_history,
    discard_pending_chat,
    feedback_action,
    open_account_conversation,
    render_account_portal,
    resolve_account,
)
from ui.account_controller import logout as account_logout
from ui.account_controller import route as account_route
from ui.components.approved_layout import NAVIGATION, render_approved_layout
from ui.utils.session import InMemorySessionManager

# 1. Streamlit Page Configuration
st.set_page_config(
    page_title="VietLabor AI - Trợ lý pháp luật lao động",
    page_icon="§",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# 2. Inject Custom CSS
CSS_PATH = PROJECT_ROOT / "ui" / "styles" / "app.css"
if CSS_PATH.exists():
    css_content = CSS_PATH.read_text(encoding="utf-8")
    st.html(f"<style>{css_content}</style>")


def _complete_authentication(action: dict) -> None:
    if not is_authenticated:
        authenticate_action(cloud_accounts, action)


cloud_accounts = accounts_client()
_stored_account = resolve_account(cloud_accounts)
is_authenticated = _stored_account is not None
account_role = str((_stored_account or {}).get("role", "user"))
if is_authenticated:
    account_id = str(_stored_account["id"])
    account_username = str(_stored_account["username"])
else:
    if "guest_session_id" not in st.session_state:
        st.session_state["guest_session_id"] = "guest_" + uuid.uuid4().hex
    account_id = str(st.session_state["guest_session_id"])
    account_username = ""

if st.session_state.get("pending_query") and st.session_state.get("pending_chat_owner") != account_id:
    discard_pending_chat()

_surface_state = st.session_state.get(f"approved_surface::{account_id or 'guest'}")
_early_action = _surface_state.get("action") if isinstance(_surface_state, dict) else None
if isinstance(_early_action, dict):
    _early_id = _early_action.get("action_id") or f"{_early_action.get('type')}_{_early_action.get('text')}_{_early_action.get('id')}_{_early_action.get('view')}"
    if _early_id != st.session_state.get("_last_handled_action_id"):
        if _early_action.get("type") == "navigate" and _early_action.get("view") in {v for v, _, _ in NAVIGATION}:
            # Apply navigation before building component markup. Updating it
            # after render sends the previous pane back to the browser.
            st.session_state["ui_view"] = _early_action["view"]
            st.session_state["_last_handled_action_id"] = _early_id
            st.session_state["_last_navigation_action_id"] = _early_id
        elif not st.session_state.get("pending_query") and _early_action.get("type") == "portal_route":
            st.session_state["_last_handled_action_id"] = _early_id
            account_route(str(_early_action.get("view", "")), _stored_account, cloud_accounts.config.configured, rerun=False)
        elif _early_action.get("type") == "logout":
            st.session_state["_last_handled_action_id"] = _early_id
            account_logout(cloud_accounts)

render_account_portal(cloud_accounts, _stored_account)


# 3. Session-local ChatService.
#
# Never cache the ChatService with st.cache_resource: the chain contains mutable
# conversation memory and a globally cached instance can mix facts between
# browser sessions. Heavy embedding weights are already cached by the model
# wrapper itself.
from app.admin_jobs import active_index
from app.version import __build__

active_generation = active_index()
index_root = active_generation["root"] if active_generation else None
APP_BUILD_VERSION = f"{__build__}::{active_generation['version'] if active_generation else 'v3'}"
service_key = f"chat_service::{APP_BUILD_VERSION}::{account_id}"


def _build_shared_hybrid_retriever(root: Path | None):
    from rag.hybrid_graph_retriever import HybridGraphRetriever
    if root is not None:
        from rag.bm25_retriever import BM25Retriever
        from rag.dense_retriever import DenseRetriever
        from rag.reranker import CrossEncoderReranker
        from rag.vectorstore import LegalVectorStore
        corpus = root / "corpus.jsonl"
        retriever = HybridGraphRetriever(
            reranker=CrossEncoderReranker.for_local_chat(),
            bm25_retriever=BM25Retriever(persist_dir=root/"bm25", corpus_path=corpus),
            dense_retriever=DenseRetriever(vectorstore=LegalVectorStore(persist_dir=root/"chroma", corpus_path=corpus, collection_name="vietlabor_chunks_v3")),
        )
    else:
        retriever = HybridGraphRetriever(index_version="v3")
    # Embeddings warm independently in app.warmup. Do not make a statutory
    # lookup wait for multi-gigabyte model weights before it can read a clause.
    return retriever


@st.cache_resource(show_spinner=False, max_entries=2)
def get_hybrid_retriever_loader(build_version: str, root: Path | None):
    """Load retrieval indexes in the background and share them across sessions."""
    executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="vietlabor-retriever")
    try:
        return executor.submit(_build_shared_hybrid_retriever, root)
    finally:
        executor.shutdown(wait=False)


@st.cache_resource(show_spinner=False)
def reset_answer_cache_for_build(build_version: str) -> bool:
    """Invalidate answers once after a build changes, not on every new session."""
    from app import answer_cache

    answer_cache.clear()
    return True


def _resolve_ui_workers() -> int:
    try:
        return max(1, min(32, int(os.getenv("VIETLABOR_UI_WORKERS", "4"))))
    except ValueError:
        return 4


@st.cache_resource(show_spinner=False)
def get_chat_executor() -> ThreadPoolExecutor:
    """Keep expensive model calls off Streamlit's page-rendering thread."""
    return ThreadPoolExecutor(max_workers=_resolve_ui_workers(), thread_name_prefix="vietlabor-chat")


requested_conv_id = st.session_state.get("active_conv_id")
if is_authenticated:
    requested_conv_id = requested_conv_id or st.query_params.get("chat")
    try:
        session_mgr, resolved_conv = open_account_conversation(
            cloud_accounts,
            _stored_account,
            requested_conv_id,
            prefer_new=not requested_conv_id,
        )
    except AccountError as exc:
        st.error(f"Chưa mở được lịch sử trò chuyện. {exc}")
        st.button("Thử lại", key="retry_account_history")
        if st.button("Đăng xuất", key="logout_after_history_error"):
            account_logout(cloud_accounts)
        st.stop()
else:
    if "guest_history_manager" not in st.session_state:
        st.session_state["guest_history_manager"] = InMemorySessionManager()
    session_mgr = st.session_state["guest_history_manager"]
    resolved_conv = session_mgr.ensure_conversation(requested_conv_id)

def _chat_error_response(exc: Exception | None = None) -> dict:
    if isinstance(exc, (ConnectionError, FileNotFoundError)):
        answer = "Không thể kết nối mô hình AI cục bộ. Vui lòng mở Ollama và kiểm tra mô hình đã được cài đặt, sau đó thử lại."
    else:
        answer = "Hệ thống chưa thể xử lý câu hỏi này. Vui lòng thử lại hoặc diễn đạt câu hỏi ngắn gọn hơn."
    return {
        "answer": answer,
        "findings": [], "citations": [], "needs_clarification": False,
        "clarification_question": None, "suggested_followups": [],
    }


def _run_chat_query(
    service,
    retriever_future,
    messages,
    conv_id,
    sync_memory,
    question,
    bypass_cache,
    cache_namespace,
    generation_root=None,
    attachment_context=None,
    progress_state=None,
):
    """Prepare a session's private memory and answer without blocking Streamlit."""
    try:
        if service is None:
            from app.chat_service import ChatService
            from rag.chain import VietLaborRAGChain
            from rag.deferred_retriever import DeferredHybridRetriever

            retriever = DeferredHybridRetriever(
                retriever_future.result,
                corpus_path=generation_root / "corpus.jsonl" if generation_root is not None else None,
                bm25_dir=generation_root / "bm25" if generation_root is not None else None,
            )
            service = ChatService(chain=VietLaborRAGChain(hybrid_retriever=retriever), cache_namespace=cache_namespace)
            sync_memory = True
        if sync_memory:
            service.restore_conversation(messages)
            service._synced_conv_id = conv_id

        def _on_stage(stage_key: str, label: str) -> None:
            if isinstance(progress_state, dict):
                progress_state["stage"] = str(stage_key or "")
                progress_state["stage_label"] = str(label or "")
                progress_state["updated_at"] = time.monotonic()

        def _on_token(draft_text: str) -> None:
            if isinstance(progress_state, dict):
                progress_state["draft"] = str(draft_text or "")
                progress_state["updated_at"] = time.monotonic()

        ask_kwargs: dict = {
            "update_memory": True,
            "bypass_cache": bypass_cache,
        }
        try:
            ask_params = inspect.signature(service.ask).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in ask_params.values())
        except (TypeError, ValueError):
            ask_params = {}
            has_var_kw = False
        if has_var_kw or "on_stage" in ask_params:
            ask_kwargs["on_stage"] = _on_stage
        if has_var_kw or "on_token" in ask_params:
            ask_kwargs["on_token"] = _on_token
        if attachment_context and (has_var_kw or "attachment_context" in ask_params):
            ask_kwargs["attachment_context"] = attachment_context

        response = service.ask(question, **ask_kwargs)
    except Exception as exc:
        response = _chat_error_response(exc)
    return service, response


@st.fragment(run_every=0.5)
def poll_pending_chat_response():
    """Refresh live stage progress and finalize chat once background answer is ready."""
    future = st.session_state.get("pending_chat_future")
    if future is None:
        return
    if st.session_state.get("pending_chat_owner") != account_id:
        discard_pending_chat()
        st.rerun(scope="app")
    if not future.done():
        progress = st.session_state.get("pending_chat_progress")
        if isinstance(progress, dict):
            stage = str(progress.get("stage") or "")
            label = str(progress.get("stage_label") or "")
            draft = str(progress.get("draft") or "")
            if stage or draft:
                token = (stage, label, len(draft) // 120)
                if token != st.session_state.get("_last_rendered_progress_token"):
                    st.session_state["_last_rendered_progress_token"] = token
                    st.rerun(scope="app")
        return

    if st.session_state.get("pending_chat_save_error"):
        st.warning("Chưa xác nhận được việc lưu câu trả lời. Bạn có thể thử lưu lại khi kết nối ổn định.")
        if not st.button("Thử lưu lại câu trả lời", key="retry_pending_reply"):
            return
        del st.session_state["pending_chat_save_error"]

    try:
        service, response = future.result()
    except Exception as exc:
        service = None
        response = _chat_error_response(exc)

    conv_id = str(st.session_state.get("pending_chat_conv_id") or "")
    question_id = st.session_state.get("pending_chat_question_id")
    try:
        conv = session_mgr.get_conversation(conv_id) if conv_id else None
        if conv and (not question_id or any(m.get("id") == question_id for m in conv.get("messages", []))):
            if "pending_chat_reply_id" not in st.session_state:
                st.session_state["pending_chat_reply_id"] = uuid.uuid4().hex
            message_id = session_mgr.append_message(
                conv_id=conv_id, role="assistant", content=str(response.get("answer", "")), structured_data=response,
                message_id=st.session_state["pending_chat_reply_id"],
            )
            if service is not None and st.session_state.get("pending_chat_build") == APP_BUILD_VERSION:
                st.session_state[service_key] = service
            st.session_state["typing_msg_id"] = message_id
    except AccountUnavailable:
        st.session_state["pending_chat_save_error"] = True
        return
    except AccountError as exc:
        st.session_state["ui_notice"] = str(exc)
        discard_pending_chat()
        st.rerun(scope="app")

    started = st.session_state.pop("pending_query_started", None)
    if started is not None and is_authenticated:
        duration = min(3600000, max(0, int((time.perf_counter() - started) * 1000)))
        def save_duration():
            try:
                cloud_accounts.rest("POST", "query_metrics", body={"duration_ms": duration, "success": bool(response.get("citations") or response.get("needs_clarification") or response.get("is_smalltalk"))})
            except AccountError:
                pass
        get_chat_executor().submit(save_duration)
    discard_pending_chat()
    st.rerun(scope="app")

# Load the local model in the background while the user reads the screen
# (cold first token ~8s -> <1s). Runs once per process; never blocks the UI.
from app.warmup import start_background_warmup

start_background_warmup()

# 4. Initialize Active Conversation State
if st.session_state.get("active_conv_id") != resolved_conv["id"]:
    if requested_conv_id:
        discard_pending_chat()
        st.session_state.pop("submitted_query", None)
        st.session_state.pop("submitted_attachment", None)
    st.session_state["active_conv_id"] = resolved_conv["id"]
    st.session_state["pending_memory_sync"] = resolved_conv["id"]


# 5. Callbacks for Sidebar Actions
def handle_new_chat():
    active_id = st.session_state.get("active_conv_id")
    active_conv = session_mgr.get_conversation(active_id) if isinstance(active_id, str) and active_id else None
    if active_conv and not active_conv.get("messages"):
        st.session_state["ui_view"] = "chat"
        st.rerun()
        return

    new_c = session_mgr.create_conversation("Cuộc trò chuyện mới")
    st.session_state["active_conv_id"] = new_c["id"]
    st.session_state.pop("pending_memory_sync", None)
    for state_key, service in list(st.session_state.items()):
        if state_key.startswith("chat_service::"):
            service.reset_conversation()
            service._synced_conv_id = new_c["id"]
    st.session_state["ui_view"] = "chat"
    st.session_state["ui_notice"] = "Đã bắt đầu cuộc trò chuyện mới."
    st.rerun()


def handle_switch_conv(conv_id: str):
    st.session_state["active_conv_id"] = conv_id
    st.session_state["ui_view"] = "chat"
    st.session_state["pending_memory_sync"] = conv_id
    st.rerun()


def handle_card_submit(query: str):
    st.session_state["submitted_query"] = query
    st.rerun()


def handle_regenerate(answer_id):
    conv_id = st.session_state.get("active_conv_id")
    if not isinstance(conv_id, str) or not conv_id:
        return
    question = session_mgr.pop_last_exchange(conv_id, expected_answer_id=answer_id) if isinstance(answer_id, str) and answer_id else None
    if not question:
        st.session_state["ui_notice"] = "Hãy mở câu trả lời mới nhất để tạo lại. Với câu hỏi có tài liệu, hãy chọn lại tệp."
        st.rerun()
    # Re-align the chain memory with the conversation minus the dropped pair.
    for state_key, state_value in list(st.session_state.items()):
        if state_key.startswith("chat_service::"):
            remaining = (session_mgr.get_conversation(conv_id) or {}).get("messages", [])
            state_value.restore_conversation(remaining)
    st.session_state["submitted_query"] = question
    st.session_state["bypass_answer_cache"] = True
    st.rerun()


def handle_feedback(action):
    try:
        st.session_state["ui_notice"] = feedback_action(cloud_accounts, _stored_account, session_mgr, action)
    except AccountError as exc:
        st.session_state["ui_notice"] = str(exc)
    st.rerun()


# 6. Render the approved interactive application surface.
active_id = str(st.session_state["active_conv_id"])
submitted = st.session_state.pop("submitted_query", None)
submitted_attachment = st.session_state.pop("submitted_attachment", None)
msg_attachment = None
extracted_text = ""
if submitted_attachment is not None:
    from ui.utils.document_reader import extract_attachment_text

    try:
        extracted_text, att_name, size_str = extract_attachment_text(submitted_attachment)
        if att_name:
            msg_attachment = {"name": att_name, "size_formatted": size_str, "file_type": Path(att_name).suffix.lower()}
    except UploadError as exc:
        # Reject the whole request before persistence/inference; error text is
        # never treated as document evidence and no empty chat is created.
        st.session_state["ui_notice"] = str(exc)
        submitted = None
        submitted_attachment = None
if submitted or submitted_attachment:
    active_conv = session_mgr.get_conversation(active_id)
    if not active_conv or (st.session_state.get("ui_view") != "chat" and active_conv.get("messages")):
        new_c = session_mgr.create_conversation("Cuộc trò chuyện mới")
        active_id = new_c["id"]
        st.session_state["active_conv_id"] = active_id
        for state_key, service in list(st.session_state.items()):
            if state_key.startswith("chat_service::"):
                service.reset_conversation()

    content_to_save = (submitted or "").strip()
    if not content_to_save and (msg_attachment or extracted_text):
        att_label = msg_attachment["name"] if msg_attachment and msg_attachment.get("name") else "văn bản đính kèm"
        content_to_save = f"Vui lòng xem và rà soát tính pháp lý của văn bản/hợp đồng đính kèm ({att_label}) theo quy định pháp luật lao động Việt Nam."

    question_id = session_mgr.append_message(
        conv_id=active_id,
        role="user",
        content=content_to_save,
        attachment=msg_attachment,
    )

    # INSTANT FAST-TRACK FOR SMALLTALK & OFF-TOPIC QUERIES:
    # Answer immediately with 0 delay and NO thinking indicator (only when no document text is attached).
    st_reply = None
    if not extracted_text:
        from app.smalltalk import answer_out_of_scope_fast, answer_smalltalk
        conv_messages = (session_mgr.get_conversation(active_id) or {}).get("messages", [])
        has_hist = len(conv_messages) > 1
        last_reply = conv_messages[-2] if has_hist else {}
        awaiting_details = (last_reply.get("role") == "assistant"
                            and bool((last_reply.get("structured_data") or {}).get("needs_clarification")))
        st_reply = answer_smalltalk(content_to_save, has_history=has_hist) or answer_out_of_scope_fast(
            content_to_save, has_history=has_hist, awaiting_details=awaiting_details)

    if st_reply is not None:
        st_aid = session_mgr.append_message(
            conv_id=active_id,
            role="assistant",
            content=str(st_reply.get("answer", "")),
            structured_data=st_reply,
        )
        st.session_state["typing_msg_id"] = st_aid
        st.session_state.pop("pending_attachment_context", None)
        st.session_state["ui_view"] = "chat"
    else:
        # Keep question clean; pass extracted file text separately via pending_attachment_context
        st.session_state["pending_query_started"] = time.perf_counter()
        st.session_state["pending_query"] = content_to_save
        st.session_state["pending_chat_owner"] = account_id
        st.session_state["pending_chat_question_id"] = question_id
        if extracted_text:
            st.session_state["pending_attachment_context"] = extracted_text
        else:
            st.session_state.pop("pending_attachment_context", None)
        st.session_state["ui_view"] = "chat"

active_conv = session_mgr.get_conversation(active_id)
messages = (active_conv or {}).get("messages", [])
pending_query = st.session_state.get("pending_query")
pending_progress = st.session_state.get("pending_chat_progress")
view = st.session_state.get("ui_view", "home")
for key in ("portal", "portal_id"):
    if key in st.query_params:
        del st.query_params[key]
if is_authenticated and view == "chat" and st.query_params.get("chat") != active_id:
    st.query_params["chat"] = active_id
elif (not is_authenticated or view != "chat") and "chat" in st.query_params:
    del st.query_params["chat"]
typing_id = str(st.session_state.pop("typing_msg_id", "") or "")
layout_kwargs: dict = dict(
    view=view,
    messages=messages,
    conversations=[conv for conv in session_mgr.load_conversations() if conv.get("messages")],
    busy=bool(pending_query),
    active_id=active_id,
    notice=st.session_state.pop("ui_notice", ""),
    typing_id=typing_id,
    username=account_username,
    account_id=account_id,
    auth_open=bool(st.session_state.pop("auth_open", False)),
    auth_mode=str(st.session_state.get("auth_mode", "login")),
    auth_error=str(st.session_state.pop("auth_error", "")),
    auth_username=str(st.session_state.get("auth_username", "")),
    role=account_role,
    browser_view=st.session_state.get("_browser_view"),
    navigation_ack=str(st.session_state.get("_last_navigation_action_id", "")),
)
if st.session_state.pop("_open_chat_history", None) == account_id and is_authenticated and view == "chat":
    layout_kwargs["open_history"] = True
if isinstance(pending_progress, dict) and pending_query:
    try:
        layout_sig = inspect.signature(render_approved_layout).parameters
        layout_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in layout_sig.values())
    except (TypeError, ValueError):
        layout_sig = {}
        layout_var_kw = False
    if layout_var_kw or "thinking_stage" in layout_sig:
        layout_kwargs["thinking_stage"] = str(pending_progress.get("stage") or "")
    if layout_var_kw or "thinking_label" in layout_sig:
        layout_kwargs["thinking_label"] = str(pending_progress.get("stage_label") or "")
    if layout_var_kw or "streaming_draft" in layout_sig:
        layout_kwargs["streaming_draft"] = str(pending_progress.get("draft") or "")
ui_result = render_approved_layout(**layout_kwargs)

# Component events are transient, validated again on the Python boundary.
action = ui_result.get("action") if hasattr(ui_result, "get") else getattr(ui_result, "action", None)
if isinstance(action, dict) and (not pending_query or action.get("type") in {"auth_submit", "logout"}):
    action_id = action.get("action_id") or f"{action.get('type')}_{action.get('text')}_{action.get('id')}_{action.get('view')}"
    if action_id != st.session_state.get("_last_handled_action_id"):
        st.session_state["_last_handled_action_id"] = action_id
        kind = action.get("type")
        if kind == "navigate" and action.get("view") in {v for v, _, _ in NAVIGATION}:
            st.session_state["ui_view"] = action["view"]
            st.session_state["_last_navigation_action_id"] = action_id
            # Fallback for an event first exposed by the component return value.
            st.rerun()
        elif kind == "query":
            question = str(action.get("text") or "").strip()
            attachment = action.get("attachment")
            if (question or attachment) and len(question) <= 4000:
                # The normal conversation path performs persistence and memory sync.
                st.session_state["submitted_query"] = question
                st.session_state["submitted_attachment"] = attachment
                st.rerun()
        elif kind == "new_chat":
            handle_new_chat()
        elif kind == "auth_submit":
            _complete_authentication(action)
        elif kind == "logout":
            account_logout(cloud_accounts)
        elif kind == "portal_route":
            account_route(str(action.get("view", "")), _stored_account, cloud_accounts.config.configured)
        elif kind == "switch":
            requested = str(action.get("id") or "")
            if session_mgr.get_conversation(requested):
                handle_switch_conv(requested)
        elif kind == "regenerate":
            handle_regenerate(action.get("id"))
        elif kind == "delete":
            requested = str(action.get("id") or "")
            if requested == "all":
                try:
                    delete_chat_history(cloud_accounts, _stored_account)
                    st.session_state["ui_view"] = "chat"
                    st.session_state["ui_notice"] = "Đã xóa toàn bộ lịch sử trò chuyện."
                except AccountError as exc:
                    st.session_state["ui_notice"] = str(exc)
                st.rerun()
            elif requested:
                session_mgr.delete_conversation(requested)
                if st.session_state.get("active_conv_id") == requested:
                    remaining = session_mgr.load_conversations()
                    if remaining:
                        st.session_state["active_conv_id"] = remaining[0]["id"]
                        active_conv = remaining[0]
                        for state_key, service in list(st.session_state.items()):
                            if state_key.startswith("chat_service::"):
                                service.restore_conversation(active_conv.get("messages", []))
                    else:
                        new_c = session_mgr.create_conversation("Cuộc trò chuyện mới")
                        st.session_state["active_conv_id"] = new_c["id"]
                        for state_key, service in list(st.session_state.items()):
                            if state_key.startswith("chat_service::"):
                                service.reset_conversation()
                st.session_state["ui_view"] = "chat"
                st.session_state["ui_notice"] = "Đã xóa cuộc trò chuyện."
                st.rerun()
        elif kind == "feedback" and action.get("rating") in {"up", "down"}:
            handle_feedback(action)
        elif kind == "general_feedback":
            handle_feedback(action)

# 7. Run RAG inference outside the page-rendering thread so the conversation
# and its thinking indicator remain visible while the local model is working.
if pending_query:
    user_query = str(pending_query)
    pending_attachment_context = st.session_state.get("pending_attachment_context")
    from app.smalltalk import answer_smalltalk

    resp_data = answer_smalltalk(user_query, has_history=len(messages) > 1) if not pending_attachment_context else None
    if resp_data is not None:
        new_aid = session_mgr.append_message(
            conv_id=active_id, role="assistant", content=str(resp_data.get("answer", "")), structured_data=resp_data,
        )
        st.session_state["typing_msg_id"] = new_aid
        st.session_state.pop("pending_query", None)
        st.session_state.pop("pending_attachment_context", None)
        st.rerun()

    if st.session_state.get("pending_chat_future") is None:
        try:
            st.session_state["chat_service_initialized"] = True
            reset_answer_cache_for_build(APP_BUILD_VERSION)
            chat_service = st.session_state.get(service_key)
            if chat_service is None:
                for key in tuple(st.session_state):
                    if key.startswith("chat_service::") and key != service_key:
                        del st.session_state[key]
            sync_memory = bool(st.session_state.pop("pending_memory_sync", None)) or (
                chat_service is None or getattr(chat_service, "_synced_conv_id", None) != active_id
            )
            retriever_future = get_hybrid_retriever_loader(APP_BUILD_VERSION, index_root)
            memory_messages = [dict(message) for message in messages]
            if memory_messages and memory_messages[-1].get("role") == "user":
                # The pending question is already stored in chat history; don't
                # replay it as an earlier turn before asking the model about it.
                memory_messages.pop()
            progress_state: dict = {"stage": "", "stage_label": "", "draft": ""}
            st.session_state["pending_chat_progress"] = progress_state
            st.session_state.pop("_last_rendered_progress_token", None)
            future = get_chat_executor().submit(
                _run_chat_query,
                chat_service,
                retriever_future,
                memory_messages,
                active_id,
                sync_memory,
                user_query,
                bypass_cache=bool(st.session_state.pop("bypass_answer_cache", False)),
                cache_namespace=account_id,
                generation_root=index_root,
                attachment_context=pending_attachment_context,
                progress_state=progress_state,
            )
            st.session_state["pending_chat_future"] = future
            st.session_state["pending_chat_build"] = APP_BUILD_VERSION
            st.session_state["pending_chat_conv_id"] = active_id
        except Exception as exc:
            resp_data = _chat_error_response(exc)
            new_aid = session_mgr.append_message(
                conv_id=active_id, role="assistant", content=str(resp_data.get("answer", "")), structured_data=resp_data,
            )
            st.session_state["typing_msg_id"] = new_aid
            st.session_state.pop("pending_query", None)
            st.session_state.pop("pending_attachment_context", None)
            st.session_state.pop("pending_chat_progress", None)
            st.session_state.pop("_last_rendered_progress_token", None)
            st.rerun()

    poll_pending_chat_response()
