"""Serve the packaged VietLaborAI logo without generating files at runtime."""
from __future__ import annotations

import base64
from functools import lru_cache
from pathlib import Path

_STATIC = Path(__file__).resolve().parents[1] / "static"
PRIMARY_LOGO_PATH = _STATIC / "logo.png"
STATIC_LOGO_RETINA = PRIMARY_LOGO_PATH
STATIC_LOGO_THUMB = _STATIC / "logo_256.png"


def get_logo_path() -> Path:
    return PRIMARY_LOGO_PATH


def ensure_retina_logo() -> Path:
    return STATIC_LOGO_RETINA if STATIC_LOGO_RETINA.is_file() else STATIC_LOGO_THUMB


def get_retina_logo_path() -> Path:
    return ensure_retina_logo()


@lru_cache(maxsize=1)
def get_logo_base64() -> str:
    try:
        return base64.b64encode(get_retina_logo_path().read_bytes()).decode("ascii")
    except OSError:
        return ""
