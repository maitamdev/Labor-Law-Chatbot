"""Streamlit CLI entry point with same-origin browser session endpoints."""

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from ui.session_http import middleware, routes

app = st.App(ROOT / "ui" / "chat_page.py", routes=routes, middleware=middleware)
