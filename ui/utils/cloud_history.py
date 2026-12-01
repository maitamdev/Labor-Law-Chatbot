"""Private conversation persistence through user-scoped RLS, never service_role."""

from __future__ import annotations

import copy
import hashlib
import threading
import time
from typing import Any

from app.accounts import (
    AccountError,
    AccountUnavailable,
    ConversationConflict,
    HistorySchemaUnavailable,
    RequestOutcomeUnknown,
)
from app.private_state import state_lock
from ui.utils.session import SessionManager


def _message_key(msg: dict[str, Any]) -> str:
    msg_id = str(msg.get("id") or "")
    if msg_id:
        return msg_id
    role = str(msg.get("role") or "")
    ts = str(msg.get("timestamp") or "")
    # PostgreSQL merge_conversation_messages uses md5(text) for this legacy identity.
    digest = hashlib.md5(str(msg.get("content") or "").encode("utf-8"), usedforsecurity=False).hexdigest()
    return f"{role}|{ts}|{digest}"


def _removed_message_keys(
    base_conv: dict[str, Any] | None,
    local_conv: dict[str, Any],
) -> list[str]:
    if not isinstance(base_conv, dict):
        return []
    base_msgs = base_conv.get("messages")
    local_msgs = local_conv.get("messages")
    if not isinstance(base_msgs, list) or not isinstance(local_msgs, list):
        return []
    local_keys = {_message_key(m) for m in local_msgs if isinstance(m, dict)}
    removed: list[str] = []
    for msg in base_msgs:
        if isinstance(msg, dict):
            key = _message_key(msg)
            if key not in local_keys and key not in removed:
                removed.append(key)
    return removed


def merge_conversation_messages(
    remote_messages: list[dict[str, Any]] | None,
    local_messages: list[dict[str, Any]] | None,
    *,
    removed_keys: set[str] | None = None,
    base_messages: list[dict[str, Any]] | None = None,
) -> list[dict[str, Any]]:
    """Merge and deduplicate messages across tabs by message ID/timestamp without losing concurrent turns."""
    remote_list = [m for m in (remote_messages or []) if isinstance(m, dict)]
    local_list = [m for m in (local_messages or []) if isinstance(m, dict)]
    excluded = removed_keys or set()
    base_by_key = {_message_key(msg): msg for msg in (base_messages or []) if isinstance(msg, dict)}

    local_by_key: dict[str, dict[str, Any]] = {}
    for msg in local_list:
        local_by_key[_message_key(msg)] = msg

    merged_entries: list[tuple[int, dict[str, Any]]] = []
    seen: set[str] = set()
    seq = 0

    for r_msg in remote_list:
        key = _message_key(r_msg)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        combined = copy.deepcopy(r_msg)
        if key in local_by_key:
            base = base_by_key.get(key, {})
            combined.update({field: copy.deepcopy(value) for field, value in local_by_key[key].items()
                             if field not in base or value != base[field]})
        merged_entries.append((seq, combined))
        seq += 1

    for l_msg in local_list:
        key = _message_key(l_msg)
        if key in excluded or key in seen:
            continue
        seen.add(key)
        merged_entries.append((seq, copy.deepcopy(l_msg)))
        seq += 1

    if merged_entries and all(item[1].get("created_at") for item in merged_entries):
        merged_entries.sort(key=lambda item: (str(item[1]["created_at"]), item[0]))

    return [item[1] for item in merged_entries]


def merge_conversation_payloads(
    remote_conv: dict[str, Any] | None,
    local_conv: dict[str, Any],
    *,
    base_conv: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Reconcile a local conversation payload against a newer or concurrent remote payload."""
    if not isinstance(remote_conv, dict):
        return copy.deepcopy(local_conv)

    removed = set(_removed_message_keys(base_conv, local_conv)) | set(_removed_message_keys(base_conv, remote_conv))
    merged = copy.deepcopy(remote_conv)
    base = base_conv or {}
    merged.update({field: copy.deepcopy(value) for field, value in local_conv.items()
                   if field != "messages" and (field not in base or value != base[field])})
    merged["messages"] = merge_conversation_messages(
        remote_conv.get("messages"),
        local_conv.get("messages"),
        removed_keys=removed,
        base_messages=base.get("messages"),
    )

    remote_ts = str(remote_conv.get("updated_at") or "")
    local_ts = str(local_conv.get("updated_at") or "")
    if remote_ts or local_ts:
        merged["updated_at"] = max(remote_ts, local_ts)

    default_titles = {"", "Cuộc trò chuyện mới"}
    local_title = str(local_conv.get("title") or "").strip()
    remote_title = str(remote_conv.get("title") or "").strip()
    if local_title in default_titles and remote_title not in default_titles:
        merged["title"] = remote_title

    return merged


class SupabaseSessionManager(SessionManager):
    def __init__(self, accounts, owner_id):
        self._lock = threading.RLock()
        self.accounts = accounts
        self.owner_id = owner_id
        self._snapshot: list[dict[str, Any]] | None = None
        self._history_version: int | None = None
        self._last_sync_at = 0.0
        self._versioned = True

    def _read_history(self):
        if self._versioned:
            try:
                return self._fetch_remote_rows()
            except HistorySchemaUnavailable:
                # Migration 003 guards the owner's erasure generation. Older databases
                # without that RPC already fail in synchronize_privacy before this point.
                self._versioned = False
        return self._fetch_remote_rows(with_versions=False)

    def _fetch_remote_rows(self, *, with_versions: bool = True) -> tuple[list[dict[str, Any]], dict[str, int]]:
        rows = self.accounts.rows(
            "conversations",
            select="owner_id,id,payload,version" if with_versions else "owner_id,id,payload",
            filters={"owner_id": "eq." + self.owner_id},
            order="updated_at.desc,id.asc",
        )
        payloads: list[dict[str, Any]] = []
        versions: dict[str, int] = {}
        for row in rows:
            if not isinstance(row, dict) or row.get("owner_id") != self.owner_id:
                raise AccountError("Không xác nhận được chủ sở hữu lịch sử trò chuyện.")
            payload = row.get("payload")
            cid = row.get("id")
            if not isinstance(cid, str) or not cid or not isinstance(payload, dict) or payload.get("id") != cid:
                raise AccountError("Lịch sử trò chuyện có bản ghi không hợp lệ.")
            if with_versions:
                version = row.get("version")
                if type(version) is not int or version < 1:
                    raise AccountError("Phiên bản lịch sử trò chuyện không hợp lệ.")
                versions[cid] = version
            payloads.append(copy.deepcopy(payload))
        return payloads, versions

    def export_conversations(self):
        """Read the owner's saved chats without requiring the write schema."""
        payloads, _ = self._fetch_remote_rows(with_versions=False)
        return payloads

    def synchronize_privacy(self):
        """Refresh the generation and allow ordinary edits from other tabs to be read."""
        with self._lock:
            now = time.monotonic()
            if (
                getattr(self.accounts, "_real_transport", False)
                and self._history_version is not None
                and self._snapshot is not None
                and (now - self._last_sync_at) < 5.0
            ):
                return
            current = int(self.accounts.rpc("my_history_version"))
            self._last_sync_at = now
            self._snapshot = None
            self._history_version = current

    def load_conversations(self):
        with self._lock:
            if self._history_version is None:
                self.synchronize_privacy()
            if self._snapshot is None:
                self._snapshot, _ = self._read_history()
            return copy.deepcopy(self._snapshot)

    def save_conversations(self, conversations):
        with self._lock:
            base_list = self.load_conversations()
            base_by_id = {str(c["id"]): c for c in base_list if isinstance(c, dict) and c.get("id")}
            current_by_id = {str(c["id"]): c for c in conversations if isinstance(c, dict) and c.get("id")}
            try:
                if not self._versioned:
                    # The legacy RPC replaces payloads. Serialize the entire read/merge/write
                    # across app processes on this host. The RPC checks bulk erasure in SQL.
                    project = getattr(self.accounts.config, "url", "")
                    with state_lock("history", f"{project}/{self.owner_id}"):
                        self._save_changes(base_by_id, current_by_id)
                    return
                # A second tab can commit both its question and its reply while
                # this tab is saving one turn. Re-read the owner and merge afresh.
                for attempt in range(5):
                    try:
                        self._save_changes(base_by_id, current_by_id)
                        return
                    except ConversationConflict:
                        if attempt == 4:
                            raise
                        time.sleep(0.025 * 2**attempt)
            except (AccountError, OSError) as exc:
                self._snapshot = None
                self._history_version = None
                self._last_sync_at = 0.0
                if isinstance(exc, OSError):
                    raise AccountUnavailable("Chưa thể lưu lịch sử. Vui lòng thử lại.") from exc
                raise

    def _save_changes(self, base_by_id, current_by_id):
        remote_list, versions = self._fetch_remote_rows(with_versions=self._versioned)
        remote_by_id = {str(c["id"]): c for c in remote_list if isinstance(c, dict) and c.get("id")}

        deleted = list(base_by_id.keys() - current_by_id.keys())
        deleted_set = set(deleted)

        changed: list[dict[str, Any]] = []
        reconciled_by_id: dict[str, dict[str, Any]] = {}

        for cid, local_conv in current_by_id.items():
            base_conv = base_by_id.get(cid)
            remote_conv = remote_by_id.get(cid)
            if base_conv is not None and remote_conv is None:
                # Another tab deleted this chat after it was loaded.
                continue
            if base_conv == local_conv and remote_conv is not None:
                reconciled_by_id[cid] = remote_conv
                continue
            if remote_conv is not None and remote_conv != base_conv:
                merged_conv = merge_conversation_payloads(remote_conv, local_conv, base_conv=base_conv)
            else:
                merged_conv = copy.deepcopy(local_conv)
            reconciled_by_id[cid] = merged_conv
            if merged_conv != remote_conv:
                rpc_item = dict(merged_conv)
                if self._versioned:
                    rpc_item["_expected_version"] = versions.get(cid, 0)
                    removed_ids = _removed_message_keys(base_conv, local_conv)
                    if removed_ids:
                        rpc_item["_removed_msg_ids"] = removed_ids
                changed.append(rpc_item)

        if changed or deleted:
            if self.accounts.identity()["id"] != self.owner_id:
                raise AccountError("Phiên đăng nhập đã thay đổi. Vui lòng tải lại.")
            try:
                self.accounts.rpc(
                    "save_my_conversations",
                    {"changed": changed, "deleted": deleted, "expected_history_version": self._history_version},
                )
            except RequestOutcomeUnknown:
                # A lost acknowledgement can follow a committed transaction. Read back the
                # owner's rows before reporting a failure or allowing another write.
                stored, _ = self._fetch_remote_rows(with_versions=self._versioned)
                by_id = {c["id"]: c for c in stored}
                if any(cid in by_id for cid in deleted) or any(
                    by_id.get(item["id"]) != reconciled_by_id[item["id"]] for item in changed
                ):
                    raise
                self._snapshot = stored
                return

        # Preserve local ordering while retaining conversations created concurrently in other tabs.
        for cid, remote_conv in remote_by_id.items():
            if cid not in current_by_id and cid not in deleted_set:
                reconciled_by_id[cid] = remote_conv
        self._snapshot = list(reconciled_by_id.values())
