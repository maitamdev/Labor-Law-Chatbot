"""Opaque browser credentials with server-side storage and Supabase token rotation."""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import sqlite3
import time
from contextlib import closing, contextmanager
from functools import lru_cache
from pathlib import Path

from cryptography.fernet import Fernet

from app.accounts import AccountError, Accounts
from app.private_state import state_directory, state_lock

COOKIE_LIFETIME = 365 * 24 * 3600
EXPIRED = "Phiên đăng nhập đã kết thúc. Vui lòng đăng nhập lại."


def _digest(value: str) -> str:
    return hashlib.sha256(value.encode()).hexdigest()


def cookie_name(host: str, project: str) -> str:
    return "vl_session_" + _digest(host.lower() + "/" + project)[:16]


def view_tag(handle: str) -> str:
    # May be shown to the browser for tab synchronization. It cannot authenticate a request.
    return _digest("view/" + handle) if handle else ""


class BrowserSessions:
    def __init__(self, directory: Path, project: str):
        self.path = directory / ("sessions-" + _digest(project)[:24] + ".sqlite3")
        key_path = directory / "sessions.key"
        with state_lock("setup", str(directory)):
            if not key_path.exists():
                # Atomic publication also handles a process exiting during initialization.
                temp = key_path.with_suffix(".new")
                with open(os.open(temp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600), "wb") as output:
                    output.write(Fernet.generate_key())
                    output.flush()
                    os.fsync(output.fileno())
                os.replace(temp, key_path)
            self.cipher = Fernet(key_path.read_bytes())
            with self.connection() as db:
                db.execute("CREATE TABLE IF NOT EXISTS sessions "
                           "(digest TEXT PRIMARY KEY, owner TEXT NOT NULL, tokens BLOB NOT NULL, expires INTEGER NOT NULL)")

    @contextmanager
    def connection(self):
        with closing(sqlite3.connect(self.path, timeout=10)) as db, db:
            yield db

    def _seal(self, session):
        return self.cipher.encrypt(json.dumps(session, allow_nan=False).encode())

    def create(self, client, owner):
        handle = secrets.token_urlsafe(32)
        now = int(time.time())
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE expires<=?", (now,))
            db.execute("INSERT INTO sessions VALUES (?,?,?,?)",
                       (_digest(handle), owner, self._seal(client.session), now + COOKIE_LIFETIME))
        return handle

    def owner(self, handle):
        if not isinstance(handle, str) or not re.fullmatch(r"[A-Za-z0-9_-]{43}", handle):
            return None
        with self.connection() as db:
            row = db.execute("SELECT owner FROM sessions WHERE digest=? AND expires>?",
                             (_digest(handle), time.time())).fetchone()
        return row[0] if row else None

    def credentials(self, handle, owner):
        with self.connection() as db:
            row = db.execute("SELECT tokens FROM sessions WHERE digest=? AND owner=? AND expires>?",
                             (_digest(handle), owner, time.time())).fetchone()
        if row is None:
            raise AccountError(EXPIRED)
        return json.loads(self.cipher.decrypt(row[0]))

    def rotated(self, handle, owner, session):
        with self.connection() as db:
            count = db.execute("UPDATE sessions SET tokens=? WHERE digest=? AND owner=? AND expires>?",
                               (self._seal(session), _digest(handle), owner, time.time())).rowcount
        if not count:
            raise AccountError(EXPIRED)

    def forget(self, handle):
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE digest=?", (_digest(handle),))

    def forget_others(self, handle, owner):
        with self.connection() as db:
            db.execute("DELETE FROM sessions WHERE owner=? AND digest<>?", (owner, _digest(handle)))


@lru_cache(maxsize=16)
def _sessions(directory: Path, project: str) -> BrowserSessions:
    return BrowserSessions(directory, project)


def sessions_for(config):
    return _sessions(state_directory(), config.url)


class BrowserAccounts(Accounts):
    """A WebSocket may outlive its browser login. Recheck the handle on token use."""

    def __init__(self, config, handle, owner, store):
        super().__init__(config, store.credentials(handle, owner))
        self.handle = handle
        self.owner_id = owner
        self.store = store

    def token(self):
        with self._lock:
            session = self.store.credentials(self.handle, self.owner_id)
            if session["expires_at"] >= time.time() + 60:
                self.session.update(session)
                return session["access_token"]
            with state_lock("refresh", self.handle):
                self.session.update(self.store.credentials(self.handle, self.owner_id))
                original = self.session.copy()
                token = super().token()
                if self.session != original:
                    self.store.rotated(self.handle, self.owner_id, self.session)
                return token

    def identity(self, *, fresh=False):
        profile = super().identity(fresh=fresh)
        if profile["id"] != self.owner_id:
            self.store.forget(self.handle)
            raise AccountError(EXPIRED)
        return profile

    def logout(self, scope="local"):
        if scope == "others":
            super().logout(scope)
            self.store.forget_others(self.handle, self.owner_id)
            return
        with state_lock("refresh", self.handle):
            try:
                session = self.store.credentials(self.handle, self.owner_id)
            finally:
                self.store.forget(self.handle)
                self.session.clear()
                self.invalidate_cache()
        Accounts(self.config, session).logout(scope)
