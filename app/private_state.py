"""Private server storage shared by this application's processes."""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

from filelock import FileLock


def state_directory() -> Path:
    custom = os.getenv("VIETLABOR_STATE_DIR")
    base = os.getenv("LOCALAPPDATA") if os.name == "nt" else os.getenv("XDG_STATE_HOME")
    path = Path(custom) if custom else Path(base or Path.home() / ".local" / "state") / "VietLaborAI"
    path.mkdir(parents=True, exist_ok=True, mode=0o700)
    return path


def state_lock(group: str, identifier: str) -> FileLock:
    # A fixed number of buckets bounds lock files across deleted chats and sessions.
    bucket = hashlib.sha256(identifier.encode()).hexdigest()[:2]
    return FileLock(state_directory() / f"{group}-{bucket}.lock", timeout=60, mode=0o600)
