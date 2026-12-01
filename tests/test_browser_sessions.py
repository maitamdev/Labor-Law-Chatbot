"""Regression checks for browser reloads, revocation and refresh-token rotation."""

from concurrent.futures import ThreadPoolExecutor
from time import time

import pytest
from starlette.applications import Starlette
from starlette.testclient import TestClient

from app.accounts import AccountError, Accounts
from app.browser_sessions import BrowserAccounts, BrowserSessions, sessions_for, view_tag
from config.supabase import SupabaseConfig
from ui.session_http import middleware, routes


@pytest.fixture
def project(tmp_path, monkeypatch):
    monkeypatch.setenv("VIETLABOR_STATE_DIR", str(tmp_path))
    config = SupabaseConfig("https://lab.example.test", "test-key")
    monkeypatch.setattr(SupabaseConfig, "load", lambda: config)
    return config


def test_two_reopened_clients_share_one_rotation_and_durable_revocation(project, tmp_path, monkeypatch):
    store = sessions_for(project)
    session = {"access_token": "expired-test-token", "refresh_token": "test-refresh", "expires_at": time() - 1}
    handle = store.create(Accounts(project, session), "owner-a")
    reopened = BrowserSessions(tmp_path, project.url)
    clients = [BrowserAccounts(project, handle, "owner-a", s) for s in (store, reopened)]
    refreshed = []

    def exchange(self, method, path, **kwargs):
        assert path == "/auth/v1/token" and kwargs["body"]["refresh_token"] == "test-refresh"
        refreshed.append(True)
        return {"access_token": "test-access-2", "refresh_token": "test-refresh-2", "expires_in": 3600}

    monkeypatch.setattr(Accounts, "request", exchange)
    with ThreadPoolExecutor(2) as pool:
        assert list(pool.map(lambda c: c.token(), clients)) == ["test-access-2", "test-access-2"]
    assert refreshed == [True]
    assert handle.encode() not in store.path.read_bytes() and b"test-refresh" not in store.path.read_bytes()
    assert not store.owner(view_tag(handle))
    reopened.forget(handle)
    for client in clients:
        with pytest.raises(AccountError, match="kết thúc"):
            client.token()


def test_login_cookie_is_private_and_switch_retires_the_previous_account(project, monkeypatch):
    def login(self, email, password):
        assert password == "test-input"
        self.session.update(access_token="test-access", refresh_token="test-refresh", expires_at=time() + 3600)
        return {"id": email}

    monkeypatch.setattr(Accounts, "login", login)
    monkeypatch.setattr(Accounts, "request", lambda *args, **kwargs: {})
    app = Starlette(routes=routes, middleware=middleware)
    endpoint = "/_vietlabor/session"
    with TestClient(app, base_url="https://accounts.example.test") as browser:
        payload = {"action": "login", "username": "a@example.test", "password": "test-input", "view": ""}
        assert browser.post(endpoint, json=payload).status_code == 403
        browser.headers["Origin"] = "https://accounts.example.test"
        response = browser.post(endpoint, json=payload)
        assert response.status_code == 200
        header = response.headers["set-cookie"]
        assert all(flag in header for flag in ("HttpOnly", "Secure", "SameSite=lax", "Max-Age="))
        handle_a = next(iter(browser.cookies.values()))
        assert set(response.json()) == {"view"} and browser.get(endpoint).json() == {"view": view_tag(handle_a)}
        store = sessions_for(project)
        assert store.owner(handle_a) == "a@example.test"
        response = browser.post(endpoint, json={**payload, "username": "b@example.test", "view": view_tag(handle_a)})
        handle_b = next(iter(browser.cookies.values()))
        assert response.json() == {"view": view_tag(handle_b)}
        assert handle_b != handle_a and store.owner(handle_a) is None and store.owner(handle_b) == "b@example.test"
        assert browser.post(endpoint, json={"action": "logout", "view": view_tag(handle_a)}).status_code == 409
        assert browser.post(endpoint, json={"action": "logout", "view": view_tag(handle_b)}).json() == {"view": ""}
        assert not browser.cookies and store.owner(handle_b) is None
