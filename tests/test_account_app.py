"""Exercise the real Streamlit entry point without a Supabase project or model."""

import copy
import json
from concurrent.futures import Future
from itertools import count
from pathlib import Path

import pytest
from streamlit.testing.v1 import AppTest

APP_PATH = str(Path(__file__).resolve().parents[1] / "ui" / "chat_page.py")


@pytest.fixture(autouse=True)
def fresh_component_registration():
    from ui.components.account_portal import get_portal_surface
    from ui.components.approved_layout import get_surface

    get_surface.cache_clear()
    get_portal_surface.cache_clear()
    yield
    get_surface.cache_clear()
    get_portal_surface.cache_clear()


def test_guest_boots_without_supabase_and_keeps_ai_first(monkeypatch):
    import app.warmup

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    assert not app.exception
    ui_view = app.session_state["ui_view"] if "ui_view" in app.session_state else "home"
    assert ui_view == "home"
    assert app.session_state["guest_history_manager"] is not None
    assert not app.session_state["_accounts_client"].session


def test_account_outage_allows_retry_or_a_fresh_private_guest_session(monkeypatch):
    from app.accounts import Accounts, AccountUnavailable
    from config.supabase import SupabaseConfig

    def unavailable(self):
        raise AccountUnavailable("Chưa kết nối được Supabase.")

    monkeypatch.setattr("app.warmup.start_background_warmup", lambda: None)
    monkeypatch.setattr(Accounts, "identity", unavailable)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    client = Accounts(SupabaseConfig())
    client.session["access_token"] = "test-session"
    app.session_state["_accounts_client"] = client
    app.session_state["portal_download"] = {"content": "dữ liệu tài khoản"}
    app.run()
    assert not app.exception and app.button(key="retry_account_connection")
    app.button(key="continue_as_guest").click().run()
    assert not app.exception and not client.session
    assert "portal_download" not in app.session_state
    assert not app.session_state["_accounts_client"].session
    assert app.session_state["guest_history_manager"].load_conversations()[0]["messages"] == []


def test_index_activation_keeps_inflight_sources_together_and_next_turn_uses_new_index(tmp_path, monkeypatch):
    from threading import Event, current_thread
    from types import SimpleNamespace

    from app.version import __build__
    from rag.deferred_retriever import DeferredHybridRetriever

    first, second = tmp_path / "first", tmp_path / "second"
    active = {"version": first.name, "root": first}
    ready, finish = Event(), Event()
    observed = []

    def active_index():
        assert not current_thread().name.startswith(("vietlabor-chat", "vietlabor-retriever"))
        return active.copy()

    class Service:
        def __init__(self, chain, cache_namespace):
            self.retriever = chain

        def restore_conversation(self, messages):
            pass

        def ask(self, question, **kwargs):
            assert isinstance(self.retriever, DeferredHybridRetriever)
            real = self.retriever.resolve()
            assert self.retriever.bm25_retriever.meta_file == real.bm25_retriever.persist_dir / "index_meta.json"
            observed.append((self.retriever.bm25_retriever.corpus_path, real.bm25_retriever.persist_dir,
                             real.dense_retriever.vectorstore.persist_dir))
            ready.set()
            assert finish.wait(10)
            return {"answer": "Đã dùng kho " + str(real.bm25_retriever.persist_dir.parent.name)}

    monkeypatch.setattr("app.warmup.start_background_warmup", lambda: None)
    monkeypatch.setattr("app.admin_jobs.active_index", active_index)
    monkeypatch.setattr("rag.chain.VietLaborRAGChain", lambda hybrid_retriever: hybrid_retriever)
    monkeypatch.setattr("rag.bm25_retriever.BM25Retriever", SimpleNamespace)
    monkeypatch.setattr("rag.dense_retriever.DenseRetriever", SimpleNamespace)
    monkeypatch.setattr("rag.vectorstore.LegalVectorStore", SimpleNamespace)
    monkeypatch.setattr("rag.reranker.CrossEncoderReranker.for_local_chat", lambda: None)
    monkeypatch.setattr("rag.hybrid_graph_retriever.HybridGraphRetriever", SimpleNamespace)
    monkeypatch.setattr("app.chat_service.ChatService", Service)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    owner = app.session_state["guest_session_id"]
    app.session_state["submitted_query"] = "Thử việc được trả lương bao nhiêu?"
    try:
        app.run()
        assert not app.exception and ready.wait(10)
        pending = app.session_state["pending_chat_future"]
        active.update(version=second.name, root=second)
    finally:
        finish.set()
    pending.result(timeout=10)
    app.run()
    key = f"chat_service::{__build__}::{second.name}::{owner}"
    assert not app.exception and key not in app.session_state
    history = app.session_state["guest_history_manager"]
    cid = app.session_state["active_conv_id"]
    assert history.get_conversation(cid)["messages"][-1]["content"] == "Đã dùng kho first"
    app.session_state["submitted_query"] = "Thời gian thử việc là bao lâu?"
    app.run()
    if "pending_chat_future" in app.session_state:
        app.session_state["pending_chat_future"].result(timeout=10)
        app.run()
    assert not app.exception and key in app.session_state
    assert observed == [(root / "corpus.jsonl", root / "bm25", root / "chroma") for root in (first, second)]


@pytest.mark.parametrize("leave_a", ["logout", "expired"])
def test_switch_accounts_with_private_history_and_inflight_reply(monkeypatch, leave_a):
    import app.warmup
    import ui.account_controller as controller
    import ui.components.approved_layout as layout
    from app.accounts import AccountError

    # Both users already have a chat with the same ID. Only the owner distinguishes them.
    stores = {name: {"same-id": {"id": "same-id", "title": name, "messages": []}} for name in ("a", "b")}

    class Accounts:
        def __init__(self, config):
            self.config = config
            self.session = {}

        def login(self, email, password):
            self.session["owner"] = email.split("@")[0]
            return self.identity()

        def identity(self):
            if self.session.get("expired"):
                raise AccountError("Phiên đăng nhập hết hạn.")
            owner = self.session["owner"]
            return {"id": owner, "username": owner, "role": "user"}

        def logout(self):
            self.session.clear()

        def rows(self, table, *, filters, **kwargs):
            owner = self.identity()["id"]
            assert table == "conversations" and filters == {"owner_id": "eq." + owner}
            return [{"id": key, "owner_id": owner, "version": 1, "payload": copy.deepcopy(conv)}
                    for key, conv in stores[owner].items()]

        def rpc(self, name, body=None):
            if name == "my_history_version":
                return 0
            assert name == "save_my_conversations"
            data = stores[self.identity()["id"]]
            for conv in body["changed"]:
                data[conv["id"]] = copy.deepcopy(conv)
            for key in body["deleted"]:
                data.pop(key, None)

    actions = []
    action_ids = count()
    rendered = {}

    def render(**kwargs):
        rendered.update(kwargs)
        return {"action": actions.pop(0)} if actions else {}

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    monkeypatch.setattr(controller, "Accounts", Accounts)
    monkeypatch.setattr(layout, "render_approved_layout", render)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()

    def act(kind, **fields):
        actions.append({"type": kind, "action_id": str(next(action_ids)), **fields})
        app.run()
        assert not app.exception

    def login(owner):
        act("auth_submit", mode="login", username=owner + "@example.test", password="test")
        assert rendered["username"] == owner
        act("switch", id="same-id")

    def user_messages():
        return [m["content"] for m in rendered["messages"] if m["role"] == "user"]

    act("query", text="Chào bạn")
    assert user_messages() == ["Chào bạn"]
    login("a")
    assert user_messages() == [] and len(stores["a"]) == 1
    act("query", text="Xin chào")
    assert user_messages() == ["Xin chào"]
    # A running worker cannot be cancelled. Its eventual result must be detached.
    late = Future()
    late.set_running_or_notify_cancel()
    for key, value in {
        "pending_query": "Lương thử việc", "pending_chat_future": late,
        "pending_chat_owner": "a", "pending_chat_conv_id": rendered["active_id"],
        "pending_attachment_context": "A attachment", "portal_download": {"content": "A export"},
    }.items():
        app.session_state[key] = value
    if leave_a == "logout":
        act("logout")
    else:
        app.session_state["_accounts_client"].session["expired"] = True
        app.run()
        assert not app.exception
    assert not rendered["username"] and user_messages() == []
    assert "pending_chat_future" not in app.session_state and "portal_download" not in app.session_state
    login("b")
    late.set_result((None, {"answer": "A late reply"}))
    assert user_messages() == [] and len(stores["b"]) == 1
    act("query", text="Cảm ơn")
    assert user_messages() == ["Cảm ơn"]
    act("logout")
    login("a")
    assert user_messages() == ["Xin chào"]
    assert all(m["content"] != "A late reply" for m in rendered["messages"])
    assert all(c["title"] != "Chào bạn" for data in stores.values() for c in data.values())


def test_legacy_history_after_login_saves_exports_and_erases_only_the_signed_in_owners_chats(monkeypatch, tmp_path):
    from app.accounts import HistorySchemaUnavailable

    monkeypatch.setenv("VIETLABOR_STATE_DIR", str(tmp_path))
    saved = {owner: [{"id": owner, "messages": [{"role": "user", "content": f"saved-{owner}"}]}] for owner in ("a", "b")}
    deletions = []

    class Accounts:
        def __init__(self, config):
            self.config = config
            self.session = {}

        def login(self, email, password):
            self.session["owner"] = email.split("@")[0]
            return self.identity()

        def identity(self):
            owner = self.session["owner"]
            return {"id": owner, "username": owner, "role": "user"}

        def logout(self):
            self.session.clear()

        def rows(self, table, *, select, filters, order):
            owner = self.identity()["id"]
            assert table == "conversations" and filters == {"owner_id": "eq." + owner}
            if select == "owner_id,id,payload,version":
                raise HistorySchemaUnavailable("Thiếu phiên bản.")
            assert select == "owner_id,id,payload"
            return [{"id": c["id"], "owner_id": owner, "payload": c} for c in saved[owner]]

        def rpc(self, name, body=None):
            if name == "my_history_version":
                return 0
            if name == "my_feedback":
                return []
            if name == "save_my_conversations":
                owner = self.identity()["id"]
                rows = {c["id"]: c for c in saved[owner] if c["id"] not in body["deleted"]}
                for c in body["changed"]:
                    assert "_expected_version" not in c
                    rows[c["id"]] = copy.deepcopy(c)
                saved[owner] = list(rows.values())
                return
            assert name == "delete_my_conversations"
            owner = self.identity()["id"]
            deletions.append(owner)
            saved[owner].clear()

    rendered, portal, actions = {}, {}, []
    event_ids = count()

    def render(**kwargs):
        rendered.update(kwargs)
        return {"action": actions.pop(0)} if actions else {}

    monkeypatch.setattr("app.warmup.start_background_warmup", lambda: None)
    monkeypatch.setattr("ui.account_controller.Accounts", Accounts)
    monkeypatch.setattr("ui.account_controller.render_portal", lambda **kwargs: portal.update(kwargs) or {})
    monkeypatch.setattr("ui.components.approved_layout.render_approved_layout", render)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()

    def act(kind, *, from_portal=False, **fields):
        event = {"type": kind, "action_id": str(next(event_ids)), **fields}
        if from_portal:
            app.session_state["_pending_portal_action"] = event
        else:
            actions.append(event)
        app.run()
        assert not app.exception

    for owner in ("a", "b"):
        act("auth_submit", mode="login", username=owner + "@example.test", password="test")
        assert rendered["username"] == owner and rendered["view"] == "chat"
        assert rendered["messages"] == []
        act("switch", id=owner)
        assert [m["content"] for m in rendered["messages"]] == [f"saved-{owner}"]
        act("portal_route", view="account-profile")
        act("portal_route", view="chat-history", from_portal=True)
        assert rendered["view"] == "chat" and rendered["open_history"] is True
        assert [c["id"] for c in rendered["conversations"]] == [owner]
        assert "_open_chat_history" not in app.session_state
        act("query", text="Xin chào")
        app.run()
        assert [m["role"] for m in rendered["messages"]] == ["user", "user", "assistant"]
        act("portal_route", view="account-privacy")
        act("account_export_history", from_portal=True)
        export = json.loads(portal["download"]["content"])
        assert export["conversations"] == saved[owner]
        assert list(export) == ["conversations"]
        assert next(c for c in saved[owner] if c["id"] == owner)["messages"][1]["content"] == "Xin chào"
        if owner == "a":
            act("portal_route", view="chat", from_portal=True)
            act("delete", id="all")
            assert not rendered["messages"] and deletions == ["a"]
            assert all(not c["messages"] for c in saved["a"])
            act("query", text="Cảm ơn")
        else:
            act("account_delete_history", fields={"confirmed": True}, from_portal=True)
            assert deletions == ["a", "b"] and not saved["b"] and any(c["messages"] for c in saved["a"])
            act("portal_route", view="chat", from_portal=True)
            assert not rendered["messages"]
        act("logout")
        assert not rendered["username"] and not rendered["messages"]


def test_history_permission_error_keeps_retry_in_chat_without_creating_temporary_history(monkeypatch):
    from app.accounts import AccountError

    def denied(*args, **kwargs):
        raise AccountError("Bạn không có quyền truy cập.")

    monkeypatch.setattr("app.warmup.start_background_warmup", lambda: None)
    monkeypatch.setattr("app.accounts.Accounts.identity", lambda self: {"id": "a", "username": "A", "role": "user"})
    monkeypatch.setattr("app.accounts.Accounts.rpc", lambda *args: 0)
    monkeypatch.setattr("app.accounts.Accounts.rows", denied)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    app.session_state["_accounts_client"].session["access_token"] = "test"
    app.run()
    assert not app.exception and "không có quyền" in app.error[0].value
    assert "_temporary_history" not in app.session_state and "portal_view" not in app.session_state
    monkeypatch.setattr("app.accounts.Accounts.rows", lambda *args, **kwargs: [
        {"owner_id": "a", "id": "saved", "version": 1, "payload": {"id": "saved", "messages": []}}
    ])
    app.button(key="retry_account_history").click().run()
    assert not app.exception and app.session_state["active_conv_id"] == "saved" and not app.error


@pytest.mark.parametrize("busy", [False, True])
def test_navigation_is_applied_before_render_and_survives_reruns(monkeypatch, busy):
    import app.warmup
    import ui.components.approved_layout as layout

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    rendered_views = []
    monkeypatch.setattr(
        layout,
        "render_approved_layout",
        lambda **kwargs: rendered_views.append(kwargs["view"]) or {},
    )
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    key = f"approved_surface::{app.session_state['guest_session_id']}"
    if busy:
        future = Future()
        app.session_state["ui_view"] = "chat"
        app.session_state["pending_query"] = "Điều kiện hưởng trợ cấp thôi việc?"
        app.session_state["pending_chat_future"] = future
        app.session_state["pending_chat_owner"] = app.session_state["guest_session_id"]
        app.session_state["pending_chat_conv_id"] = app.session_state["active_conv_id"]
    for index, view in enumerate(["documents", "topics", "templates", "situations", "faq", "news", "graph", "home"]):
        action = {"type": "navigate", "view": view, "action_id": f"navigation-{index}"}
        app.session_state[key] = {"action": action}
        app.run()
        assert not app.exception
        assert rendered_views[-1] == view
        assert app.session_state["ui_view"] == view
        assert app.session_state["_last_navigation_action_id"] == action['action_id']
        # Component triggers expire; an unrelated rerun must retain the page.
        app.session_state[key] = {"action": None}
        app.run()
        assert not app.exception
        assert rendered_views[-1] == view
    if busy:
        future.set_result((None, {"answer": "Test response"}))
        for _ in range(3):
            app.run()
            assert not app.exception
            if "pending_query" not in app.session_state:
                break
        assert "pending_query" not in app.session_state
        assert "pending_chat_future" not in app.session_state
        assert app.session_state["ui_view"] == "home"
        assert rendered_views[-1] == "home"


@pytest.mark.parametrize("outcome", ["before_commit", "after_commit", "deleted_before_retry"])
def test_pending_reply_can_be_saved_again_without_duplicates_or_restoring_a_deleted_turn(monkeypatch, outcome):
    from app.accounts import AccountUnavailable

    monkeypatch.setattr("app.warmup.start_background_warmup", lambda: None)
    monkeypatch.setattr("ui.components.approved_layout.render_approved_layout", lambda **kwargs: {})
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    history = app.session_state["guest_history_manager"]
    cid = app.session_state["active_conv_id"]
    question = "Cách xác định tiền lương thử việc?"
    qid = history.append_message(cid, "user", question)
    completed = Future()
    completed.set_result((None, {"answer": "Câu trả lời đã tạo."}))
    for key, value in {
        "pending_query": question, "pending_chat_owner": app.session_state["guest_session_id"],
        "pending_chat_conv_id": cid, "pending_chat_question_id": qid, "pending_chat_future": completed,
    }.items():
        app.session_state[key] = value
    append = history.append_message
    attempted = []

    def interrupted_append(**fields):
        attempted.append(fields["message_id"])
        if len(attempted) == 1:
            if outcome != "before_commit":
                append(**fields)
            raise AccountUnavailable("Mất kết nối.")
        return append(**fields)

    monkeypatch.setattr(history, "append_message", interrupted_append)
    app.run()
    app.run()
    assert not app.exception and app.session_state["pending_chat_save_error"] and len(attempted) == 1
    if outcome == "deleted_before_retry":
        assert history.pop_last_exchange(cid) == question
    app.button(key="retry_pending_reply").click().run()
    assert not app.exception and "pending_chat_future" not in app.session_state
    replies = [m["id"] for m in history.get_conversation(cid)["messages"] if m["role"] == "assistant"]
    assert replies == ([] if outcome == "deleted_before_retry" else [attempted[0]])
    assert len(set(attempted)) == 1


def test_navigation_rejects_unknown_views(monkeypatch):
    import app.warmup
    import ui.components.approved_layout as layout

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    monkeypatch.setattr(layout, "render_approved_layout", lambda **kwargs: {})
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    app.session_state["ui_view"] = "faq"
    key = f"approved_surface::{app.session_state['guest_session_id']}"
    app.session_state[key] = {"action": {"type": "navigate", "view": "admin-users", "action_id": "invalid-nav"}}
    app.run()
    assert not app.exception
    assert app.session_state["ui_view"] == "faq"


def test_reruns_do_not_patch_asyncio_transport(monkeypatch):
    import sys

    if sys.platform != "win32":
        pytest.skip("Windows Proactor transport")
    from asyncio.proactor_events import _ProactorBasePipeTransport

    import app.warmup

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    original = _ProactorBasePipeTransport._call_connection_lost
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    for _ in range(3):
        app.run()
        assert not app.exception
        assert _ProactorBasePipeTransport._call_connection_lost is original


def test_attachment_metadata_is_saved_once(monkeypatch):
    import app.warmup
    import ui.utils.document_reader

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    monkeypatch.setattr(
        ui.utils.document_reader,
        "extract_attachment_text",
        lambda attachment: ("", "contract.txt", "1 KB"),
    )
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    app.session_state["submitted_query"] = "Xin chào"
    app.session_state["submitted_attachment"] = {"name": "contract.txt"}
    app.run()
    assert not app.exception
    manager = app.session_state["guest_history_manager"]
    conversation = manager.get_conversation(app.session_state["active_conv_id"])
    users = [message for message in conversation["messages"] if message["role"] == "user"]
    assert len(users) == 1
    assert users[0]["attachment"]["name"] == "contract.txt"


@pytest.mark.parametrize("attachment", [
    {"name": "contract.txt", "data": "invalid base64!"},
    {"name": "broken.pdf", "data": "bm90IGEgcGRm"},
    {"name": "script.exe", "data": "ZGF0YQ=="},
    {},
    ["invalid payload"],
])
def test_invalid_attachment_never_creates_chat_or_calls_model(monkeypatch, attachment):
    import app.warmup
    import ui.chat_page as entry
    import ui.components.approved_layout as layout

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    notices = []

    def capture_layout(**kwargs):
        notices.append(kwargs.get("notice"))
        return {}

    monkeypatch.setattr(layout, "render_approved_layout", capture_layout)
    monkeypatch.setattr(entry, "render_approved_layout", capture_layout)
    app = AppTest.from_file(APP_PATH, default_timeout=15).run()
    manager = app.session_state["guest_history_manager"]
    before = manager.load_conversations()
    active_id = app.session_state["active_conv_id"]
    app.session_state["submitted_query"] = "Rà soát giúp tôi tài liệu này"
    app.session_state["submitted_attachment"] = attachment
    app.run()
    assert not app.exception
    assert manager.load_conversations() == before
    assert app.session_state["active_conv_id"] == active_id
    assert "pending_query" not in app.session_state
    assert "pending_chat_future" not in app.session_state
    error_notices = [str(notice).strip() for notice in notices if notice]
    assert error_notices, f"expected upload rejection notice, renders={notices!r}"


def test_forged_admin_route_renders_denial_without_loading_admin_data(monkeypatch):
    import app.warmup

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    app.session_state["portal_view"] = "admin-users"
    app.run()
    assert not app.exception
    assert "guest_history_manager" not in app.session_state


def test_recovery_route_without_one_time_link_is_not_password_form(monkeypatch):
    import app.warmup

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    app.session_state["portal_view"] = "account-recovery"
    app.run()
    assert not app.exception
    assert "_recovery_client" not in app.session_state


@pytest.mark.parametrize("role", ["user", "admin"])
def test_profile_portal_persists_across_browser_reload_and_clears_on_chat_return(monkeypatch, tmp_path, role):
    from time import time
    from types import SimpleNamespace

    import app.warmup
    import ui.account_controller as controller
    import ui.components.approved_layout as layout
    from app.browser_sessions import BrowserAccounts, BrowserSessions, view_tag
    from config.supabase import SupabaseConfig

    monkeypatch.setenv("VIETLABOR_STATE_DIR", str(tmp_path))
    config = SupabaseConfig("https://lab.example.test", "test-key")
    owner_id = f"owner-{role}"
    store = BrowserSessions(tmp_path, config.url)

    class ReloadableBrowserAccounts(BrowserAccounts):
        def identity(self, *, fresh=False):
            del fresh
            return {
                "id": owner_id,
                "username": f"{role}@example.test",
                "email": f"{role}@example.test",
                "full_name": "Người dùng thử nghiệm",
                "role": role,
                "email_verified": True,
            }

        def rows(self, table, *, filters=None, **kwargs):
            del kwargs
            if table == "conversations":
                assert filters == {"owner_id": "eq." + owner_id}
                return [{"id": "conv-1", "owner_id": owner_id, "version": 1, "payload": {"id": "conv-1", "messages": []}}]
            return []

        def rpc(self, name, body=None):
            del body
            if name == "my_history_version":
                return 0
            if name == "admin_permissions":
                return {"manage_admins": False, "configured": True}
            return []

    base_client = SimpleNamespace(
        session={"access_token": "test-access", "refresh_token": "test-refresh", "expires_at": time() + 3600}
    )
    handle = store.create(base_client, owner_id)
    rendered = {}
    portal = {}
    actions = []
    event_ids = count()

    def fake_accounts_client():
        current = controller.st.session_state.get("_accounts_client")
        if not isinstance(current, ReloadableBrowserAccounts):
            current = ReloadableBrowserAccounts(config, handle, owner_id, store)
            controller.st.session_state["_accounts_client"] = current
            controller.st.session_state["_browser_view"] = view_tag(handle)
        return current

    def render_layout(**kwargs):
        rendered.clear()
        rendered.update(kwargs)
        return {"action": actions.pop(0)} if actions else {}

    def render_portal_stub(**kwargs):
        portal.clear()
        portal.update(kwargs)
        return {"action": actions.pop(0)} if actions else {}

    monkeypatch.setattr(app.warmup, "start_background_warmup", lambda: None)
    monkeypatch.setattr(controller, "accounts_client", fake_accounts_client)
    monkeypatch.setattr(controller, "render_portal", render_portal_stub)
    monkeypatch.setattr(layout, "render_approved_layout", render_layout)

    # 1. Start in chat (e.g. ?chat=conv-1) and open user profile ("account-profile")
    app = AppTest.from_file(APP_PATH, default_timeout=15)
    app.query_params["chat"] = "conv-1"
    app.run()
    assert not app.exception
    assert rendered["view"] == "chat"

    actions.append({"type": "portal_route", "view": "account-profile", "action_id": str(next(event_ids))})
    app.run()
    assert not app.exception
    assert portal["view"] == "account-profile"
    assert app.query_params["portal"] in ("account-profile", ["account-profile"])
    assert "chat" not in app.query_params

    # 2. Simulate F5 browser reload: fresh session_state, keeping only URL query_params and session cookie
    reloaded = AppTest.from_file(APP_PATH, default_timeout=15)
    for k, v in app.query_params.items():
        reloaded.query_params[k] = v[0] if isinstance(v, list) else v
    reloaded.run()
    assert not reloaded.exception
    assert reloaded.session_state["portal_view"] == "account-profile"
    assert portal["view"] == "account-profile"
    assert reloaded.query_params["portal"] in ("account-profile", ["account-profile"])
    assert "chat" not in reloaded.query_params

    # 3. Return to chat from profile: portal query param must be cleared and chat param restored
    reloaded.session_state["_pending_portal_action"] = {
        "type": "portal_route",
        "view": "chat",
        "action_id": str(next(event_ids)),
    }
    reloaded.run()
    assert not reloaded.exception
    assert rendered["view"] == "chat"
    assert "portal" not in reloaded.query_params
    assert reloaded.query_params["chat"] in ("conv-1", ["conv-1"])

    # 4. Reloading as guest with leftover ?portal=account-profile falls back cleanly to chat/home
    monkeypatch.setattr(
        controller,
        "accounts_client",
        lambda: SimpleNamespace(config=config, session={}),
    )
    guest_reload = AppTest.from_file(APP_PATH, default_timeout=15)
    guest_reload.query_params["portal"] = "account-profile"
    guest_reload.run()
    assert not guest_reload.exception
    assert "portal_view" not in guest_reload.session_state or not guest_reload.session_state["portal_view"]
    assert "portal" not in guest_reload.query_params
