"""Same-origin browser login and logout beside the Streamlit WebSocket."""

from __future__ import annotations

import json

from starlette.concurrency import run_in_threadpool
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.responses import JSONResponse
from starlette.routing import Route

from app.accounts import AccountError, Accounts, AccountUnavailable
from app.browser_sessions import COOKIE_LIFETIME, BrowserAccounts, cookie_name, sessions_for, view_tag
from config.supabase import SupabaseConfig


class BrowserHostMiddleware:
    def __init__(self, app):
        self.app = app

    async def __call__(self, scope, receive, send):
        if scope["type"] == "websocket":
            key = b"x-vietlabor-browser-host"
            headers = [(k, v) for k, v in scope["headers"] if k.lower() != key]
            host = Headers(scope=scope).get("host", "")
            scope = {**scope, "headers": [*headers, (key, host.encode("latin1"))]}
        await self.app(scope, receive, send)


def _response(data, status=200):
    return JSONResponse(data, status_code=status, headers={"Cache-Control": "no-store", "Vary": "Cookie"})


def _session(request, fields):
    config = SupabaseConfig.load()
    name = cookie_name(request.headers.get("host", ""), config.url)
    handle = request.cookies.get(name, "")
    store = sessions_for(config) if handle or fields is not None else None
    owner = store.owner(handle) if store and handle else None
    tag = view_tag(handle) if owner else ""
    if fields is None:
        return _response({"view": tag})
    if fields.get("view") != tag:
        return _response({"view": tag}, 409)
    action = fields.get("action")
    if action not in ("login", "logout"):
        return _response({}, 400)
    assert store is not None
    replacement = ""
    if action == "login":
        client = Accounts(config)
        profile = client.login(fields.get("username"), fields.get("password"))
        replacement = store.create(client, profile["id"])
    if owner:
        try:
            BrowserAccounts(config, handle, owner, store).logout()
        except AccountError:
            store.forget(handle)
    secure = request.url.scheme == "https"
    response = _response({"view": view_tag(replacement)})
    if replacement:
        response.set_cookie(name, replacement, max_age=COOKIE_LIFETIME, httponly=True, secure=secure, samesite="lax")
    else:
        response.delete_cookie(name, httponly=True, secure=secure, samesite="lax")
    return response


async def browser_session(request):
    fields = None
    if request.method == "POST":
        url = request.url
        if (request.headers.get("origin") != f"{url.scheme}://{url.netloc}"
                or request.headers.get("content-type", "").split(";")[0].lower() != "application/json"
                or (url.scheme != "https" and url.hostname not in {"127.0.0.1", "localhost", "::1"})):
            return _response({}, 403)
        raw = bytearray()
        async for block in request.stream():
            if len(raw) + len(block) > 8192:
                return _response({}, 413)
            raw.extend(block)
        try:
            fields = json.loads(raw)
        except (ValueError, UnicodeError):
            return _response({}, 400)
        if not isinstance(fields, dict):
            return _response({}, 400)
    try:
        return await run_in_threadpool(_session, request, fields)
    except AccountUnavailable as exc:
        return _response({"error": str(exc)}, 503)
    except AccountError as exc:
        return _response({"error": str(exc)}, 400)


routes = [Route("/_vietlabor/session", browser_session, methods=["GET", "POST"])]
middleware = [Middleware(BrowserHostMiddleware)]
