"""Account boundaries, consent and private persistence without real credentials."""

import copy
import time

import pytest
import requests

from app.accounts import AccountError, Accounts, HistorySchemaUnavailable
from app.admin_service import AdminService, submit_feedback
from config.supabase import SupabaseConfig
from ui.utils.cloud_history import SupabaseSessionManager


class Response:
    def __init__(self, data, status=200):
        self.data = data
        self.ok = status < 400
        self.status_code = status
        self.headers = {"Content-Type": "application/json"}
        self.content = b"{}"

    def json(self):
        return self.data


class Transport:
    def __init__(self, responses):
        self.responses = list(responses)
        self.calls = []

    def request(self, method, url, **kwargs):
        self.calls.append((method, url, kwargs))
        response = self.responses.pop(0)
        if isinstance(response, Exception):
            raise response
        return response


CONFIG = SupabaseConfig("https://example.supabase.co", "public-test", "server-secret")
USER_ID = "00000000-0000-0000-0000-000000000001"
PROFILE = {
    "id": USER_ID,
    "email": "user@example.com",
    "full_name": "Test User",
    "role": "user",
    "status": "active",
    "email_verified": True,
}


def session():
    return {"access_token": "user-access", "refresh_token": "user-refresh", "expires_at": time.time() + 3600}


@pytest.mark.parametrize(("path", "code", "message", "status", "is_history_schema"), [
    ("conversations", "42703", "column conversations.version does not exist", 400, True),
    ("conversations", "PGRST204", "Could not find the 'version' column of 'conversations' in the schema cache", 400, True),
    ("rpc/my_history_version", "PGRST202", "missing function", 404, True),
    ("rpc/my_feedback", "PGRST202", "missing function", 404, False),
    ("profiles", "42703", "column conversations.version does not exist", 400, False),
    ("conversations", "42703", "column conversations.payload does not exist", 400, False),
    ("conversations", "42501", "permission denied", 403, False),
])
def test_only_missing_history_schema_raises_the_specific_schema_error(path, code, message, status, is_history_schema):
    client = Accounts(CONFIG, session(), Transport([Response({"code": code, "message": message}, status)]))
    with pytest.raises(AccountError) as caught:
        if path.startswith("rpc/"):
            client.rpc(path.split("/")[1])
        else:
            client.rows(path, select="owner_id,id,payload,version")
    assert isinstance(caught.value, HistorySchemaUnavailable) is is_history_schema


def test_signup_only_sends_name_not_role_or_password_confirmation():
    transport = Transport([Response({"user": {"id": USER_ID}})])
    client = Accounts(CONFIG, transport=transport)
    client.signup("USER@example.com", "not-a-real-password", "Test User", "not-a-real-password")
    body = transport.calls[0][2]["json"]
    assert body["data"] == {"full_name": "Test User"}
    assert body["email"] == "user@example.com"
    assert not client.session
    assert "server-secret" not in str(transport.calls)


def test_role_comes_from_database_not_user_metadata():
    transport = Transport(
        [
            Response({"id": USER_ID, "email_confirmed_at": "2026-10-22", "user_metadata": {"role": "admin"}}),
            Response([PROFILE]),
        ]
    )
    client = Accounts(CONFIG, session(), transport)
    with pytest.raises(AccountError, match="không có quyền"):
        client.require_admin()


def test_blocked_user_is_rejected_even_with_a_valid_token():
    transport = Transport(
        [Response({"id": USER_ID, "email_confirmed_at": "2026-10-22"}), Response([{**PROFILE, "status": "blocked"}])]
    )
    with pytest.raises(AccountError, match="khóa"):
        Accounts(CONFIG, session(), transport).identity()


def test_login_discards_tokens_when_profile_does_not_match_verified_user():
    transport = Transport([
        Response({"access_token": "new", "refresh_token": "refresh"}),
        Response({"id": USER_ID, "email_confirmed_at": "confirmed"}),
        Response([{**PROFILE, "id": "different-account"}]),
    ])
    client = Accounts(CONFIG, transport=transport)
    with pytest.raises(AccountError):
        client.login("user@example.com", "test-password")
    assert not client.session


def test_session_refresh_is_private_and_not_shared_between_accounts():
    a = Accounts(
        CONFIG,
        {"access_token": "old", "refresh_token": "refresh-a", "expires_at": 0},
        Transport([Response({"access_token": "new-a", "refresh_token": "new-r-a", "expires_in": 3600})]),
    )
    b = Accounts(CONFIG, session(), Transport([]))
    assert a.token() == "new-a"
    assert b.token() == "user-access"


def test_unconfigured_auth_has_actionable_error_without_network():
    transport = Transport([])
    with pytest.raises(AccountError, match="Chưa kết nối Supabase"):
        Accounts(SupabaseConfig(), transport=transport).login("a@example.com", "anything")
    assert not transport.calls


@pytest.mark.parametrize(("setting", "value"), [
    ("SUPABASE_URL", "https:///missing-host"),
    ("SUPABASE_URL", "https://example.test:invalid"),
    ("APP_PUBLIC_URL", "https://name@example.test"),
    ("APP_PUBLIC_URL", "https://example.test/login?next=elsewhere"),
    ("APP_PUBLIC_URL", "http://example.test"),
])
def test_invalid_account_endpoints_are_rejected_without_exposing_the_value(monkeypatch, tmp_path, setting, value):
    monkeypatch.setattr("config.supabase.__file__", str(tmp_path / "config/supabase.py"))
    monkeypatch.setenv("SUPABASE_URL", "https://example.test")
    monkeypatch.setenv("APP_PUBLIC_URL", "http://[::1]:8501/app")
    assert SupabaseConfig.load().public_url.endswith("/app")
    monkeypatch.setenv(setting, value)
    with pytest.raises(ValueError, match=setting) as error:
        SupabaseConfig.load()
    assert value not in str(error.value)


def test_guest_chat_survives_invalid_settings_and_auth_can_recover(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from ui import account_controller as controller

    state = {}
    monkeypatch.setattr(controller, "st", SimpleNamespace(session_state=state, context=SimpleNamespace(headers={})))
    monkeypatch.setattr(SupabaseConfig, "load", Mock(side_effect=[ValueError("fixture"), CONFIG]))
    assert not controller.accounts_client().config.configured
    assert "khách" in state["ui_notice"]
    assert controller.accounts_client().config.configured
    assert "_account_config_error" not in state


def test_raw_server_errors_never_expose_keys_or_response_details():
    transport = Transport([Response({"message": "secret SQL password server-secret"}, 500)])
    with pytest.raises(AccountError) as error:
        Accounts(CONFIG, transport=transport).recover("a@example.com")
    assert "server-secret" not in str(error.value)
    assert "SQL" not in str(error.value)


def test_change_password_checks_current_password_before_mutation():
    transport = Transport(
        [
            Response({"id": USER_ID, "email_confirmed_at": "2026-10-22"}),
            Response([PROFILE]),
            Response({"error_code": "invalid_credentials"}, 400),
        ]
    )
    client = Accounts(CONFIG, session(), transport)
    with pytest.raises(AccountError, match="hiện tại"):
        client.change_password("wrong", "new-test-password", "new-test-password")
    assert not any(method == "PUT" for method, _, _ in transport.calls)


def test_consent_false_discards_message_text_and_identifiers():
    class Client:
        saved = None

        def identity(self):
            return PROFILE

        def rest(self, method, table, body):
            self.saved = body

    client = Client()
    submit_feedback(
        client,
        rating="down",
        question="PRIVATE QUESTION",
        answer="PRIVATE ANSWER",
        comment="Needs source",
        share_consent=False,
    )
    assert client.saved["question"] == client.saved["answer"] == ""
    assert client.saved["comment"] == "Needs source"
    assert not {"conv_id", "msg_id", "title"} & client.saved.keys()
    submit_feedback(client, rating="down", question="SHARED", answer="SHARED ANSWER", share_consent=True)
    assert client.saved["question"] == "SHARED"


def test_admin_loader_never_queries_private_conversations():
    class Client:
        tables = []

        def require_admin(self):
            return {**PROFILE, "role": "admin"}

        def rpc(self, *args):
            return {}

        def pending_feedback_count(self):
            return 3

        def admin_permissions(self):
            return {"manage_admins": False, "configured": True}

        def rows(self, table, **kwargs):
            self.tables.append(table)
            return []

    client = Client()
    for view in [
        "admin-dashboard",
        "admin-users",
        "admin-user-detail",
        "admin-documents",
        "admin-feedback",
        "admin-operations",
        "admin-audit",
        "admin-settings",
    ]:
        data = AdminService(client).load(view)
        if view == "admin-documents":
            assert data["pending_feedback"] == 3
    assert "conversations" not in client.tables
    assert "auth.users" not in client.tables


def test_pending_feedback_badge_counts_without_reading_any_feedback_content():
    response = Response(None)
    response.headers["Content-Range"] = "0-0/157"
    client = Accounts(CONFIG, session(), Transport([response]))
    assert client.pending_feedback_count() == 157
    method, url, args = client.transport.calls[0]
    assert method == "HEAD" and url.endswith("/rest/v1/feedback")
    assert args["params"] == {"select": "id", "status": "neq.resolved", "limit": "1"}
    assert args["headers"]["Prefer"] == "count=exact"


@pytest.mark.parametrize("lost_ack", [False, True])
def test_cloud_history_mutations_are_owner_scoped_and_atomic(lost_ack):
    from app.accounts import RequestOutcomeUnknown

    class Client:
        def __init__(self):
            self.data = []
            self.calls = []

        def identity(self):
            return {"id": USER_ID}

        def rows(self, table, **kwargs):
            assert kwargs["filters"] == {"owner_id": "eq." + USER_ID}
            return [{"id": c["id"], "owner_id": USER_ID, "version": 1, "payload": copy.deepcopy(c)} for c in self.data]

        def rpc(self, function, body=None):
            if function == "my_history_version":
                return 0
            self.calls.append((function, body))
            current = {c["id"]: c for c in self.data}
            for c in body["changed"]:
                current[c["id"]] = copy.deepcopy({k: v for k, v in c.items() if not k.startswith("_")})
            for key in body["deleted"]:
                current.pop(key, None)
            self.data = list(current.values())
            if lost_ack:
                raise RequestOutcomeUnknown("Đã mất phản hồi.")

    client = Client()
    manager = SupabaseSessionManager(client, USER_ID)
    conv = manager.create_conversation()
    manager.append_message(conv["id"], "user", "Question")
    manager.append_message(conv["id"], "assistant", "Answer")
    assert len(manager.get_conversation(conv["id"])["messages"]) == 2
    manager.delete_conversation(conv["id"])
    assert client.data == []
    assert len(client.calls) == 4
    assert all(call[0] == "save_my_conversations" for call in client.calls)


def test_business_backup_excludes_accounts_chats_and_auth(tmp_path, monkeypatch):
    from app import admin_jobs

    class Client:
        tables = []

        def require_admin(self):
            return {**PROFILE, "role": "admin"}

        def rows(self, table, **kwargs):
            self.tables.append(table)
            return []

    client = Client()
    monkeypatch.setattr(admin_jobs, "BACKUP_DIR", tmp_path)
    admin_jobs.create_backup(client)
    assert client.tables == ["legal_documents", "app_settings"]
    assert len(list(tmp_path.glob("*.json"))) == 1


def test_portal_denies_non_admin_and_escapes_untrusted_names():
    from ui.components.account_portal import portal_markup

    html = portal_markup("admin-users", PROFILE, {"profiles": []})
    assert "403" in html
    assert "Mời quản trị viên" not in html
    html = portal_markup("account-profile", {**PROFILE, "full_name": "<script>alert(1)</script>"})
    assert "<script>" not in html
    assert "&lt;script&gt;" in html


@pytest.mark.parametrize(
    "view",
    [
        "admin-dashboard",
        "admin-users",
        "admin-user-detail",
        "admin-documents",
        "admin-document-add",
        "admin-feedback",
        "admin-operations",
        "admin-audit",
        "admin-settings",
        "account-profile",
        "account-password",
        "account-recovery",
        "account-reset-success",
    ],
)
def test_all_portal_views_render_empty_state_without_fake_counts(view):
    from ui.components.account_portal import portal_markup

    html = portal_markup(view, {**PROFILE, "role": "admin"}, data={})
    assert "VietLabor" in html
    assert "1.284" not in html
    assert "128</strong>" not in html
    assert "Dữ liệu minh họa" not in html


def test_password_and_recovery_pages_have_distinct_requirements():
    from ui.components.account_portal import portal_markup

    change = portal_markup("account-password", PROFILE)
    reset = portal_markup("account-recovery")
    assert 'name="current_password"' in change
    assert 'name="current_password"' not in reset
    assert 'data-form="account_reset_password"' in reset


@pytest.mark.parametrize(
    "source",
    [
        "https://congbao.chinhphu.vn/van-ban/test",
        "https://vanban.chinhphu.vn/test",
        "https://chinhphu.vn/test",
        "https://moj.gov.vn/test",
    ],
)
def test_official_source_accepts_the_government_hosts_used_by_the_ui(source):
    from app.admin_service import official_source

    assert official_source(source) == source


@pytest.mark.parametrize(
    "source",
    [
        "https://chinhphu.vn.example.com/test",
        "https://fakechinhphu.vn/test",
        "http://congbao.chinhphu.vn/test",
        "https://user:secret@moj.gov.vn/test",
    ],
)
def test_official_source_rejects_lookalike_hosts_and_unsafe_urls(source):
    from app.admin_service import official_source

    with pytest.raises(AccountError):
        official_source(source)


def test_zero_counts_are_visible_and_empty_chart_has_an_explanation():
    from ui.components.account_portal import portal_markup

    html = portal_markup("admin-dashboard", {**PROFILE, "role": "admin"}, data={"stats": {"users": 0, "queries": 0}})
    assert html.count("<strong>0</strong>") >= 3
    assert "Chưa có lượt tra cứu" in html


def test_user_invite_without_service_credentials_is_explained():
    from ui.components.account_portal import portal_markup

    html = portal_markup(
        "admin-users", {**PROFILE, "role": "admin"}, data={"can_invite": False, "permissions": {"manage_admins": True}}
    )
    assert 'data-open-dialog="invite-admin"' in html
    assert "khóa máy chủ" in html
    assert 'data-form="admin_invite"' not in html


def test_bad_health_result_does_not_break_the_operations_page():
    from ui.components.account_portal import portal_markup

    html = portal_markup(
        "admin-operations",
        {**PROFILE, "role": "admin"},
        data={
            "admin_jobs": [
                {
                    "id": USER_ID,
                    "kind": "health",
                    "status": "succeeded",
                    "result": "not JSON",
                    "created_at": "2026-10-22T00:00:00Z",
                }
            ]
        },
    )
    assert "Vận hành AI" in html
    assert "Mô hình AI" in html


def test_admin_invitation_uses_server_credentials_and_redirect_url():
    transport = Transport(
        [
            Response({"id": USER_ID, "email_confirmed_at": "2026-10-22"}),
            Response([{**PROFILE, "role": "admin"}]),
            Response({"manage_admins": True}),
            Response("test-invitation-id"),
            Response({"id": "new-user"}),
        ]
    )
    client = Accounts(CONFIG, session(), transport)
    client.invite_admin("new-admin@example.com")
    method, url, options = transport.calls[-1]
    assert method == "POST" and url.endswith("/auth/v1/invite")
    assert options["headers"]["apikey"] == CONFIG.service_key
    assert options["params"]["redirect_to"] == CONFIG.public_url


@pytest.mark.parametrize(("outcome", "keep_pending"), [
    (requests.ReadTimeout(), True),
    (Response({}, 504), True),
    (Response({}, 408), True),
    (Response({}, 422), False),
    (Response({}, 429), False),
])
def test_admin_invitation_keeps_a_potentially_delivered_email_valid(outcome, keep_pending):
    transport = Transport([
        Response({"id": USER_ID, "email_confirmed_at": "confirmed"}),
        Response([{**PROFILE, "role": "admin"}]), Response({"manage_admins": True}),
        Response("created-invitation"), outcome, Response(None),
    ])
    client = Accounts(CONFIG, session(), transport)
    with pytest.raises(AccountError) as error:
        client.invite_admin("invited@example.test")
    cancellations = [options["json"] for _, url, options in transport.calls if url.endswith("/cancel_administrator_invitation")]
    assert cancellations == ([] if keep_pending else [{"invitation_id": "created-invitation"}])
    assert ("kiểm tra hộp thư" in str(error.value)) == keep_pending


def test_admin_can_reconcile_rejected_email_when_cancellation_fails():
    transport = Transport([
        Response({"id": USER_ID, "email_confirmed_at": "confirmed"}),
        Response([{**PROFILE, "role": "admin"}]), Response({"manage_admins": True}),
        Response("created-invitation"), Response({}, 422), requests.ReadTimeout(),
    ])
    with pytest.raises(AccountError, match="hủy lời mời nếu còn chờ"):
        Accounts(CONFIG, session(), transport).invite_admin("invited@example.test")
    assert transport.calls[-1][2]["json"] == {"invitation_id": "created-invitation"}


@pytest.mark.parametrize("data,status", [(None, 302), ([], 200), ({"access_token": 7}, 200),
    ({"access_token": "a", "refresh_token": "r", "expires_in": "nan"}, 200)])
def test_login_rejects_unusable_auth_responses(data, status):
    from app.accounts import AccountUnavailable
    transport = Transport([Response(data, status)])
    client = Accounts(CONFIG, transport=transport)
    with pytest.raises(AccountUnavailable):
        client.login("user@example.com", "sample password")
    assert "access_token" not in client.session
    assert transport.calls[0][2]["allow_redirects"] is False


def test_approval_requires_the_version_actually_displayed():
    from unittest.mock import Mock
    client = Mock()
    client.rest.return_value = [{"updated_at": "current", "source_url": "https://vanban.chinhphu.vn/",
                                 "validity": "CURRENT", "effective_from": "2026-01-01"}]
    svc = AdminService(client)
    for stale in ("", "old"):
        with pytest.raises(AccountError):
            svc.approve_document(USER_ID, True, stale)
    client.rpc.assert_not_called()
    svc.approve_document(USER_ID, True, "current")
    client.rpc.assert_called_once_with("approve_legal_document", {"target_document": USER_ID, "expected_updated_at": "current"})


def test_email_link_transport_failure_allows_retry(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from app.accounts import AccountUnavailable
    from ui import account_controller as controller
    state = {"_pending_auth_token_hash": "test-token", "_pending_auth_link_type": "email"}
    verifier = Mock()
    verifier.verify_email_link.side_effect = AccountUnavailable("Thử lại")
    monkeypatch.setattr(controller, "st", SimpleNamespace(session_state=state))
    monkeypatch.setattr(controller, "Accounts", lambda config: verifier)
    controller.dispatch_portal(SimpleNamespace(config=CONFIG), None, {"type": "account_verify_link"})
    assert state["_pending_auth_token_hash"] == "test-token" and state["portal_view"] == "account-link-confirm"


def test_legacy_removal_key_matches_postgresql_utf8():
    from ui.utils.cloud_history import _removed_message_keys
    messages = [{"role": "user", "content": "Đổi ca"}, {"id": " retained "}]
    assert _removed_message_keys({"messages": messages}, {"messages": []}) == [
        "user||a338afe05cde6d423d4bce194013d723", " retained "]


def test_admin_actions_recheck_current_role_even_with_warm_profile_cache():
    user = {"id": USER_ID, "email_confirmed_at": "confirmed"}
    transport = Transport([Response(user), Response([{**PROFILE, "role": "admin"}]), Response(user), Response([PROFILE])])
    client = Accounts(CONFIG, session(), transport)
    client._real_transport = True
    assert client.identity()["role"] == "admin"
    with pytest.raises(AccountError, match="quyền"):
        client.require_admin()


def test_missing_refresh_token_in_an_expired_session_is_a_login_error():
    client = Accounts(CONFIG, {"access_token": "expired", "expires_at": "nan"}, Transport([]))
    with pytest.raises(AccountError, match="hết hạn"):
        client.token()
    assert not client.transport.calls


def test_password_change_reports_committed_update_when_other_logout_is_unavailable():
    client = Accounts(CONFIG, session(), Transport([Response({"id": USER_ID}), Response({}, 503)]))
    warning = client.change_password(None, "new-test-password", "new-test-password", recovery=True)
    assert "Mật khẩu đã đổi" in warning
    assert [call[0] for call in client.transport.calls] == ["PUT", "POST"]


def test_invitation_retry_finishes_without_changing_the_password_again(monkeypatch):
    from types import SimpleNamespace
    from unittest.mock import Mock

    from app.accounts import AccountUnavailable
    from ui import account_controller as controller

    verifier = Mock()
    verifier.change_password.return_value = ""
    verifier.identity.return_value = PROFILE
    verifier.rpc.side_effect = [AccountUnavailable("Thử lại"), None]
    state = {"_recovery_client": verifier, "_recovery_type": "invite"}
    monkeypatch.setattr(controller, "st", SimpleNamespace(session_state=state))
    client = Accounts(CONFIG)
    with pytest.raises(AccountUnavailable):
        controller.dispatch_portal(client, None, {"type": "account_reset_password", "fields": {
            "password": "new-test-password", "confirm_password": "new-test-password"}})
    assert state["portal_view"] == "account-invite-accept"
    controller.dispatch_portal(client, None, {"type": "account_accept_invite"})
    assert state["portal_view"] == "account-reset-success" and "_recovery_client" not in state
    verifier.change_password.assert_called_once()


def test_admin_dashboard_fetches_three_recent_audits_without_preloading_other_lists():
    from unittest.mock import Mock

    client = Mock()
    client.admin_permissions.return_value = {"manage_admins": False, "configured": True}
    client.rows.return_value = []
    AdminService(client).load("admin-dashboard")
    assert [c.args[0] for c in client.rows.call_args_list] == ["app_settings", "admin_audit"]
    assert client.rows.call_args_list[-1].kwargs["limit"] == 3
