"""Streamlit account and admin routing; authorization stays on the server."""

from __future__ import annotations

import csv
import io
import json
import logging
from urllib.parse import urlsplit

import streamlit as st

from app.accounts import AccountError, Accounts, AccountUnavailable
from app.admin_service import AdminService, audit_details, filter_audits, safe_id, submit_feedback
from app.browser_sessions import BrowserAccounts, cookie_name, sessions_for, view_tag
from config.supabase import SupabaseConfig
from ui.components.account_portal import PORTAL_VIEWS, render_portal
from ui.utils.cloud_history import SupabaseSessionManager

logger = logging.getLogger(__name__)

PERSISTENT_PORTAL_VIEWS = {
    v for v in PORTAL_VIEWS
    if v.startswith("admin-") or v in {"account-profile", "account-privacy", "account-password"}
}
PORTAL_SELECTED_VIEWS = {"admin-user-detail", "admin-document-add", "admin-feedback"}


def _clear_portal_query_params():
    query_params = getattr(st, "query_params", None)
    if query_params is None:
        return
    for key in ("portal", "portal_id"):
        if key in query_params:
            del query_params[key]


def _sync_portal_query_params(view: str, selected: str = ""):
    query_params = getattr(st, "query_params", None)
    if query_params is None:
        return
    if "chat" in query_params:
        del query_params["chat"]
    if view in PERSISTENT_PORTAL_VIEWS:
        if query_params.get("portal") != view:
            query_params["portal"] = view
        selected_str = str(selected or "")
        if selected_str and view in PORTAL_SELECTED_VIEWS:
            if query_params.get("portal_id") != selected_str:
                query_params["portal_id"] = selected_str
        elif "portal_id" in query_params:
            del query_params["portal_id"]
    else:
        _clear_portal_query_params()


def accounts_client():
    current = st.session_state.get("_accounts_client")
    if current is None:
        try:
            config = SupabaseConfig.load()
        except (OSError, ValueError):
            if not st.session_state.get("_account_config_error"):
                logger.warning("Could not load the Supabase connection settings.")
                st.session_state["_account_config_error"] = True
                st.session_state["ui_notice"] = "Đăng nhập tạm ngưng do cấu hình kết nối. Bạn vẫn có thể tra cứu với tư cách khách."
            return Accounts(SupabaseConfig())
        st.session_state.pop("_account_config_error", None)
        current = Accounts(config)
    host = st.context.headers.get("x-vietlabor-browser-host")
    if host:
        config = current.config
        handle = st.context.cookies.get(cookie_name(host, config.url), "")
        owner = sessions_for(config).owner(handle) if handle else None
        tag = view_tag(handle) if owner else ""
        if tag != st.session_state.get("_browser_view", ""):
            _clear_session_state()
            current = Accounts(config)
        if owner and not isinstance(current, BrowserAccounts):
            try:
                current = BrowserAccounts(config, handle, owner, sessions_for(config))
            except AccountError:
                current = Accounts(config)
                tag = ""
        st.session_state["_browser_view"] = tag
    st.session_state["_accounts_client"] = current
    return current


def _forget_login(client):
    if isinstance(client, BrowserAccounts):
        client.store.forget(client.handle)
    client.session.clear()


def discard_pending_chat():
    future = st.session_state.pop("pending_chat_future", None)
    if future is not None:
        future.cancel()
    for key in list(st.session_state):
        if key.startswith("pending_") or key == "_last_rendered_progress_token":
            del st.session_state[key]


def _clear_session_state():
    discard_pending_chat()
    for key in list(st.session_state):
        del st.session_state[key]


def resolve_account(client):
    # Custom email templates carry a one-time token_hash, not a password or a
    # reusable refresh token. Stage it for an explicit user click instead of
    # verifying on page load; mail-security scanners often prefetch links.
    token_hash = str(st.query_params.get("token_hash", ""))
    link_type = str(st.query_params.get("type", ""))
    if token_hash:
        for key in ("token_hash", "type"):
            if key in st.query_params:
                del st.query_params[key]
        st.session_state["_pending_auth_token_hash"] = token_hash
        st.session_state["_pending_auth_link_type"] = link_type
        st.session_state["portal_view"] = "account-link-confirm"
        st.rerun()
    if client.session:
        try:
            profile = client.identity()
            query_params = getattr(st, "query_params", None)
            if query_params is not None and "portal_view" not in st.session_state:
                requested_portal = str(query_params.get("portal", "") or "").strip()
                requested_id = str(query_params.get("portal_id", "") or "").strip()
                if requested_portal in PERSISTENT_PORTAL_VIEWS:
                    route(
                        requested_portal,
                        profile,
                        client.config.configured,
                        selected=requested_id,
                        rerun=False,
                    )
            if isinstance(client, BrowserAccounts) and "ui_view" not in st.session_state:
                st.session_state["ui_view"] = "chat"
                if profile["role"] == "admin" and "chat" not in (query_params or {}):
                    st.session_state.setdefault("portal_view", "admin-dashboard")
            return profile
        except AccountUnavailable as exc:
            st.error(str(exc))
            st.button("Thử lại", key="retry_account_connection")
            if st.button("Dùng chế độ khách trên trình duyệt này", key="continue_as_guest"):
                _forget_login(client)
                _clear_session_state()
                _clear_portal_query_params()
                st.session_state["ui_notice"] = "Đã đóng phiên trên trình duyệt này. Bạn đang dùng chế độ khách."
                st.rerun()
            st.stop()
        except AccountError as exc:
            _forget_login(client)
            _clear_session_state()
            _clear_portal_query_params()
            st.session_state["ui_notice"] = str(exc)
            st.rerun()
    return None


def open_account_conversation(client, profile, conversation_id, *, prefer_new=False):
    owner_id = profile["id"]
    manager = st.session_state.get("_cloud_history")
    if manager is None or manager.owner_id != owner_id:
        manager = SupabaseSessionManager(client, owner_id)
        st.session_state["_cloud_history"] = manager
    manager.synchronize_privacy()
    if prefer_new and not conversation_id:
        empty = next((c for c in manager.load_conversations() if not c.get("messages")), None)
        if empty is not None:
            return manager, empty
        return manager, manager.create_conversation("Cuộc trò chuyện mới")
    return manager, manager.ensure_conversation(conversation_id)


def logout(client):
    try:
        client.logout()
    except AccountError:
        client.session.clear()
    _clear_session_state()
    _clear_portal_query_params()
    st.rerun()


def _finish_password_flow(client, view, notice=""):
    try:
        client.logout()
    except AccountError:
        notice = notice or "Mật khẩu đã đổi. Phiên trên trình duyệt này đã đóng. Chưa xác nhận được việc thu hồi phiên trên máy chủ."
    finally:
        client.session.clear()
        _clear_session_state()
    st.session_state["portal_view"] = view
    st.session_state["portal_notice"] = notice
    _clear_portal_query_params()


def authenticate_action(client, action):
    mode = str(action.get("mode", "login"))
    email = str(action.get("username", "")).strip()
    try:
        if mode == "register":
            message = client.signup(
                email,
                str(action.get("password", "")),
                str(action.get("full_name", "")),
                str(action.get("confirm_password", "")),
            )
            st.session_state.update(auth_open=True, auth_mode="verify-sent", ui_notice=message)
        elif mode == "forgot":
            client.recover(email)
            st.session_state.update(auth_open=True, auth_mode="reset-sent")
        elif mode == "login":
            if "_browser_view" in st.session_state:
                raise AccountError("Vui lòng tải lại trang để mở biểu mẫu đăng nhập.")
            profile = client.login(email, str(action.get("password", "")))
            _clear_session_state()
            st.session_state["_accounts_client"] = client
            st.session_state["portal_view"] = "admin-dashboard" if profile["role"] == "admin" else ""
            st.session_state["ui_view"] = "chat"
            st.session_state["ui_notice"] = "Đã đăng nhập."
            if profile["role"] != "admin":
                _clear_portal_query_params()
        else:
            raise AccountError("Yêu cầu xác thực không hợp lệ.")
    except AccountError as exc:
        st.session_state.update(
            auth_open=True, auth_mode=mode if mode in {"login", "register", "forgot"} else "login", auth_error=str(exc)
        )
    st.session_state["auth_username"] = email[:254]
    st.rerun()


def delete_chat_history(client, profile):
    from app.answer_cache import clear_namespace

    owner_id = profile["id"] if profile else st.session_state["guest_session_id"]
    if profile:
        if client.identity()["id"] != owner_id:
            raise AccountError("Phiên đăng nhập đã thay đổi. Vui lòng tải lại.")
        client.rpc("delete_my_conversations")
    clear_namespace(owner_id)
    discard_pending_chat()
    for key in list(st.session_state):
        if key.startswith("chat_service::") or key in {
            "_cloud_history", "guest_history_manager", "active_conv_id", "typing_msg_id",
            "submitted_query", "submitted_attachment", "portal_download",
        }:
            st.session_state.pop(key, None)


def route(view, profile, configured=True, selected="", *, rerun=True):
    if view == "chat-history":
        if profile:
            st.session_state["_open_chat_history"] = profile["id"]
            view = "chat"
        else:
            view = "access-denied"
    allowed = PORTAL_VIEWS | {"home", "chat"}
    if view not in allowed:
        return
    if view in {"home", "chat"}:
        recovery = st.session_state.pop("_recovery_client", None)
        if recovery:
            try:
                recovery.logout()
            except AccountError:
                recovery.session.clear()
        for key in ("_pending_auth_token_hash", "_pending_auth_link_type", "_invite_password_saved",
                    "_password_notice", "_recovery_type"):
            st.session_state.pop(key, None)
        st.session_state["portal_view"] = ""
        st.session_state["ui_view"] = view
        _clear_portal_query_params()
    elif view.startswith("admin-"):
        st.session_state["portal_view"] = view if profile and profile["role"] == "admin" else "access-denied"
    elif (
        view.startswith("account-")
        and not profile
        and view not in {"account-reset-success", "account-password-success"}
    ):
        st.session_state["portal_view"] = "setup" if not configured else "access-denied"
    else:
        st.session_state["portal_view"] = view
    st.session_state["portal_selected"] = str(selected or "")
    if st.session_state.get("portal_view"):
        _sync_portal_query_params(st.session_state["portal_view"], st.session_state["portal_selected"])
    if rerun:
        st.rerun()


def dispatch_portal(client, profile, action, *, rerun_on_route=True):
    kind = action.get("type")
    if not isinstance(kind, str):
        raise AccountError("Thao tác không hợp lệ.")
    fields = action.get("fields") or {}
    if not isinstance(fields, dict):
        raise AccountError("Dữ liệu biểu mẫu không hợp lệ.")
    if kind == "portal_route":
        route(
            str(action.get("view", "")),
            profile,
            client.config.configured,
            action.get("id", ""),
            rerun=rerun_on_route,
        )
        return
    if kind == "logout":
        logout(client)
    if kind == "portal_refresh":
        return
    if kind == "account_verify_link":
        token_hash = st.session_state.get("_pending_auth_token_hash", "")
        link_type = st.session_state.get("_pending_auth_link_type", "")
        verifier = Accounts(client.config)
        try:
            verifier.verify_email_link(token_hash, link_type)
        except AccountUnavailable as exc:
            st.session_state["portal_view"] = "account-link-confirm"
            st.session_state["portal_error"] = str(exc)
            return
        except AccountError as exc:
            st.session_state.pop("_pending_auth_token_hash", None)
            st.session_state.pop("_pending_auth_link_type", None)
            st.session_state["portal_view"] = "account-link-error"
            st.session_state["portal_error"] = str(exc)
            return
        st.session_state.pop("_pending_auth_token_hash", None)
        st.session_state.pop("_pending_auth_link_type", None)
        if link_type in {"recovery", "invite"}:
            _forget_login(client)
            _clear_session_state()
            st.session_state["_recovery_client"] = verifier
            st.session_state["_recovery_type"] = link_type
            st.session_state["portal_view"] = "account-recovery"
        else:
            try:
                verifier.logout()
            except AccountError:
                verifier.session.clear()
            st.session_state["portal_view"] = ""
            st.session_state["auth_open"] = True
            st.session_state["auth_mode"] = "login"
            st.session_state["ui_notice"] = "Email đã được xác minh. Bạn có thể đăng nhập."
        return
    if kind in {"account_reset_password", "account_accept_invite"}:
        verifier = st.session_state.get("_recovery_client")
        if verifier is None:
            raise AccountError("Liên kết khôi phục đã hết hạn. Hãy gửi yêu cầu mới.")
        if kind == "account_accept_invite" and not st.session_state.get("_invite_password_saved"):
            raise AccountError("Cần đặt mật khẩu qua liên kết mời trước khi tiếp tục.")
        if not st.session_state.get("_invite_password_saved"):
            st.session_state["_password_notice"] = verifier.change_password(
                None, str(fields.get("password", "")), str(fields.get("confirm_password", "")), recovery=True
            )
        if st.session_state.get("_recovery_type") == "invite":
            st.session_state["_invite_password_saved"] = True
            st.session_state["portal_view"] = "account-invite-accept"
            # A lost response may follow a successful acceptance. Read the trusted profile on retry.
            if kind != "account_accept_invite" or verifier.identity()["role"] != "admin":
                verifier.rpc("accept_administrator_invitation")
        _finish_password_flow(verifier, "account-reset-success", st.session_state.get("_password_notice") or "")
        return
    if not profile:
        raise AccountError("Bạn cần đăng nhập để tiếp tục.")
    if kind == "account_update_profile":
        client.identity()
        client.update_name(str(fields.get("full_name", "")))
    elif kind == "account_change_password":
        notice = client.change_password(
            str(fields.get("current_password", "")),
            str(fields.get("password", "")),
            str(fields.get("confirm_password", "")),
        )
        _finish_password_flow(client, "account-password-success", notice)
    elif kind == "account_logout_others":
        client.identity()
        client.logout("others")
    elif kind == "account_send_recovery":
        client.recover(client.identity()["email"])
    elif kind == "account_export_history":
        trusted = client.identity()
        owner_id = trusted["id"]
        export = {"conversations": SupabaseSessionManager(client, owner_id).export_conversations()}
        st.session_state["portal_download"] = {
            "name": "lich-su-cua-toi.json", "mime": "application/json",
            "content": json.dumps(export, ensure_ascii=False, indent=2),
        }
    elif kind == "account_delete_history":
        if fields.get("confirmed") is not True:
            raise AccountError("Cần xác nhận trước khi xóa lịch sử của bạn.")
        delete_chat_history(client, profile)
    elif kind in {"account_feedback_withdraw", "account_feedback_delete"}:
        client.identity()
        client.rpc("withdraw_my_feedback_consent" if kind == "account_feedback_withdraw" else "delete_my_feedback",
                   {"feedback_id":safe_id(action.get("id", ""))})
    elif kind.startswith("admin_"):
        client.require_admin()
        service = AdminService(client)
        if kind == "admin_account_update":
            service.account_update(fields)
        elif kind == "admin_invite":
            client.invite_admin(str(fields.get("email", "")))
        elif kind == "admin_invitation_cancel":
            service.cancel_invitation(action.get("id", ""))
        elif kind == "admin_reset_user":
            rows = client.rows("profiles", filters={"id": "eq." + safe_id(action.get("id"))})
            if not rows:
                raise AccountError("Không tìm thấy tài khoản.")
            if rows[0]["role"] == "admin":
                client.require_security_admin()
            client.recover(rows[0]["email"])
        elif kind == "admin_document_save":
            st.session_state["portal_selected"] = service.document_save(fields, action.get("upload"))
        elif kind == "admin_document_approve":
            job = service.approve_document(fields.get("id"), fields.get("confirmed"), fields.get("updated_at"))
            from app.admin_jobs import launch

            launch(client, job)
            st.session_state["portal_view"] = "admin-operations"
        elif kind == "admin_feedback_save":
            service.review_feedback(fields)
        elif kind == "admin_feedback_export":
            rows = client.rows("feedback", select="id,share_consent,question,answer,comment,admin_note",
                               filters={"id": "eq." + safe_id(action.get("id"))})
            if not rows or not rows[0]["share_consent"]:
                raise AccountError("Phản hồi không có nội dung được chia sẻ.")
            row = rows[0]
            st.session_state["portal_download"] = {
                "name": "feedback-case-" + row["id"] + ".json",
                "mime": "application/json",
                "content": json.dumps(
                    {
                        "question": row["question"],
                        "reported_answer": row["answer"],
                        "comment": row["comment"],
                        "admin_note": row["admin_note"],
                        "source": "user_shared_feedback",
                    },
                    ensure_ascii=False,
                    indent=2,
                ),
            }
        elif kind == "admin_settings_save":
            service.save_settings(fields)
        elif kind == "admin_cache_clear":
            service.clear_answer_cache()
        elif kind in {"admin_health", "admin_backup", "admin_restore"}:
            if kind == "admin_restore" and fields.get("confirmed") is not True:
                raise AccountError("Cần xác nhận bản sao lưu trước khi khôi phục.")
            job = service.enqueue(
                {"admin_health": "health", "admin_backup": "backup", "admin_restore": "restore"}[kind],
                payload={"backup_id": fields.get("backup_id")} if kind == "admin_restore" else None,
            )
            from app.admin_jobs import launch

            launch(client, job)
        elif kind == "admin_job_retry":
            from app.admin_jobs import launch

            launch(client, str(action.get("id", "")))
        elif kind == "admin_audit_export":
            rows = filter_audits(client.rows("admin_audit"), action.get("filters"))
            output = io.StringIO()
            writer = csv.writer(output)
            writer.writerow(["Thời gian", "Người thực hiện", "Thao tác", "Đối tượng", "Chi tiết"])
            for row in rows:
                # Prevent spreadsheet formulas when the CSV is opened in Excel.
                writer.writerow(
                    [
                        ("'" + str(v)) if str(v).lstrip().startswith(("=", "+", "-", "@")) else v
                        for v in [row["created_at"], row["actor_id"] or "", row["action"], row["target_id"],
                                  "; ".join(label + ": " + value for label, value in audit_details(row))]
                    ]
                )
            st.session_state["portal_download"] = {
                "name": "nhat-ky-quan-tri.csv",
                "mime": "text/csv;charset=utf-8",
                "content": "\ufeff" + output.getvalue(),
            }
        else:
            raise AccountError("Thao tác quản trị không hợp lệ.")
    else:
        raise AccountError("Thao tác không được hỗ trợ.")


def _capture_portal_action():
    """Queue browser events before the script rerun starts loading page data."""
    state = st.session_state.get("account-admin-portal", {})
    action = state.get("action") if isinstance(state, dict) else None
    if isinstance(action, dict):
        st.session_state["_pending_portal_action"] = dict(action)


def _handle_portal_action(client, profile, action, *, before_render=False):
    if not isinstance(action, dict):
        return False
    action_id = action.get("action_id")
    if not action_id or action_id == st.session_state.get("_last_portal_action"):
        return False
    st.session_state["_last_portal_action"] = action_id
    st.session_state.pop("portal_error", None)
    st.session_state.pop("portal_notice", None)
    st.session_state.pop("_portal_form_draft", None)
    cur_view = str(action.get("current_view") or "")
    if cur_view in PORTAL_VIEWS and action.get("type") != "portal_route":
        st.session_state["portal_view"] = cur_view
        if "current_id" in action:
            st.session_state["portal_selected"] = str(action.get("current_id") or "")
    messages = {
        "portal_refresh": "Dữ liệu đã được cập nhật.",
        "admin_account_update": "Đã cập nhật quyền và trạng thái tài khoản.",
        "admin_invite": "Đã gửi lời mời quản trị viên qua email.",
        "admin_invitation_cancel": "Đã hủy lời mời quản trị viên.",
        "admin_reset_user": "Đã gửi liên kết khôi phục qua email.",
        "admin_document_save": "Đã lưu văn bản. Kiểm tra nội dung trước khi duyệt.",
        "admin_document_approve": "Đã duyệt văn bản và tạo tác vụ lập chỉ mục.",
        "admin_feedback_save": "Đã lưu kết quả xử lý phản hồi.",
        "account_export_history": "Đã chuẩn bị bản xuất lịch sử của chính bạn.",
        "account_delete_history": "Đã xóa lịch sử trò chuyện của bạn trên hệ thống.",
        "account_feedback_withdraw": "Đã thu hồi và xóa đoạn chat đã chia sẻ trong phản hồi này.",
        "account_feedback_delete": "Đã xóa phản hồi của bạn.",
        "admin_settings_save": "Đã lưu cài đặt ứng dụng.",
        "admin_health": "Đã tạo tác vụ kiểm tra dịch vụ.",
        "admin_cache_clear": "Đã làm mới bộ nhớ đệm câu trả lời của tiến trình này. Lịch sử trò chuyện được giữ nguyên.",
        "admin_backup": "Đã tạo tác vụ sao lưu.",
        "admin_restore": "Đã tạo tác vụ khôi phục metadata.",
        "admin_job_retry": "Đã gửi yêu cầu chạy lại tác vụ.",
        "account_update_profile": "Đã cập nhật hồ sơ cá nhân.",
        "account_logout_others": "Đã thu hồi quyền làm mới phiên trên thiết bị khác.",
        "account_send_recovery": "Đã gửi yêu cầu khôi phục. Hãy kiểm tra hộp thư.",
    }
    try:
        dispatch_portal(client, profile, action, rerun_on_route=not before_render)
        if action.get("type") in messages and not action.get("background"):
            st.session_state["portal_notice"] = messages[action["type"]]
    except (AccountError, OSError, ValueError) as exc:
        st.session_state["portal_error"] = (
            str(exc) if isinstance(exc, AccountError)
            else "Không thực hiện được thao tác. Kiểm tra dữ liệu và thử lại."
        )
        fields = action.get("fields")
        if isinstance(fields, dict):
            st.session_state["_portal_form_draft"] = {
                "kind": action.get("type"),
                "fields": {key: value for key, value in fields.items() if "password" not in key.lower()},
            }
    except Exception:
        logger.exception("Unexpected error handling admin portal action %s", action.get("type", "unknown"))
        st.session_state["portal_error"] = "Đã xảy ra lỗi khi xử lý yêu cầu. Tải lại trang rồi thử lại."
    if not before_render:
        st.rerun()
    return True


def render_account_portal(client, profile):
    acted = _handle_portal_action(
        client,
        profile,
        st.session_state.pop("_pending_portal_action", None),
        before_render=True,
    )
    if acted and profile:
        profile = resolve_account(client)
    view = st.session_state.get("portal_view", "")
    if not view:
        return
    if view not in PORTAL_VIEWS:
        st.session_state["portal_view"] = ""
        return
    if view in {"account-recovery", "account-invite-accept"} and not st.session_state.get("_recovery_client"):
        view = "access-denied"
    elif view == "account-invite-accept" and not st.session_state.get("_invite_password_saved"):
        view = "access-denied"
    elif (
        view.startswith("account-")
        and not profile
        and view not in {
            "account-recovery",
            "account-invite-accept",
            "account-link-confirm",
            "account-link-error",
            "account-password-success",
            "account-reset-success",
        }
    ):
        view = "access-denied"
    data = {}
    error = st.session_state.pop("portal_error", "")
    if profile and profile.get("role") == "admin" and view.startswith("admin-"):
        try:
            data = AdminService(client).load(view)
            if not (data.get("permissions") or {}).get("configured"):
                error = "Cần chạy migration 202610240003 trong Supabase để bật đầy đủ các giới hạn quyền riêng tư. Quyền cấp admin đang bị khóa."
            if view in {"admin-operations", "admin-audit"}:
                from app.admin_jobs import resume_jobs

                resume_jobs(client, profile, data.get("admin_jobs", []))
        except AccountError as exc:
            error = str(exc)
        except Exception:
            logger.exception("Unexpected error loading admin view %s", view)
            error = "Không tải được dữ liệu trang này. Hãy thử tải lại; nếu lỗi lặp lại, kiểm tra log máy chủ."
    elif view.startswith("admin-"):
        view = "access-denied"
    elif view == "account-privacy" and profile:
        try:
            client.identity()
            data["my_feedback"] = client.rpc("my_feedback") or []
            data["privacy_configured"] = True
        except AccountError as exc:
            data["privacy_configured"] = False
            if view == "account-privacy":
                error = str(exc)
    data["can_invite"] = bool(client.config.service_key) and (data.get("permissions") or {}).get("manage_admins") is True
    hostname = urlsplit(client.config.url).hostname or ""
    if hostname.endswith(".supabase.co"):
        data["supabase_dashboard"] = "https://supabase.com/dashboard/project/" + hostname.split(".")[0]
    from app.admin_jobs import list_backups

    _sync_portal_query_params(view, st.session_state.get("portal_selected", ""))
    result = render_portal(
        browser_view=st.session_state.get("_browser_view"),
        view=view,
        profile=profile,
        data=data,
        link_type=st.session_state.get("_pending_auth_link_type", ""),
        selected=st.session_state.get("portal_selected", ""),
        message=st.session_state.pop("portal_notice", ""),
        error=error,
        backups=list_backups() if view == "admin-audit" and "admin_audit" in data else [],
        download=st.session_state.pop("portal_download", None),
        on_action_change=_capture_portal_action,
        form_draft=st.session_state.pop("_portal_form_draft", None),
        poll_after=5000 if view in {"admin-operations", "admin-audit"} and any(j.get("status") in {"pending", "running"} for j in data.get("admin_jobs", [])) else 0,
    )
    action = result.get("action") if hasattr(result, "get") else getattr(result, "action", None)
    _handle_portal_action(client, profile, action, before_render=False)
    st.stop()


def feedback_action(client, profile, manager, action):
    if not profile:
        raise AccountError("Vui lòng đăng nhập để gửi phản hồi và theo dõi yêu cầu.")
    conversation = manager.get_conversation(str(st.session_state.get("active_conv_id", ""))) or {}
    messages = conversation.get("messages", [])
    msg_id = str(action.get("id", ""))
    selected = next(
        ((i, m) for i, m in enumerate(messages) if m.get("id") == msg_id and m.get("role") == "assistant"), None
    )
    question = answer = ""
    if selected:
        index, message = selected
        question = next((m.get("content", "") for m in reversed(messages[:index]) if m.get("role") == "user"), "")
        answer = message.get("content", "")
    elif action.get("type") == "feedback":
        raise AccountError("Không tìm thấy câu trả lời trong cuộc trò chuyện của bạn.")
    consent = action.get("share_consent") is True and selected is not None
    submit_feedback(
        client,
        rating=action.get("rating", "down"),
        comment=action.get("comment") or action.get("text", ""),
        question=question,
        answer=answer,
        share_consent=bool(consent),
    )
    if selected:
        manager.set_message_feedback(conversation["id"], msg_id, action["rating"])
    return "Đã gửi phản hồi." + (
        " Đã chia sẻ đoạn bạn chọn." if consent else " Nội dung chat không được gửi cho admin."
    )
