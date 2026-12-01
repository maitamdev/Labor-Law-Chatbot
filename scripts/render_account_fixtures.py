"""Render real components with test-only data for frontend interaction checks."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    destination = parser.add_mutually_exclusive_group()
    destination.add_argument("--stdout", action="store_true", help="Write JSON to standard output (default).")
    destination.add_argument("--output", type=Path, help="Save the rendered test fixtures to this file.")
    args = parser.parse_args()
    from ui.components.account_portal import portal_markup
    from ui.components.approved_layout import layout_markup

    profile = {
        "id": "00000000-0000-0000-0000-000000000001",
        "full_name": "Mai Trần Thiện Tâm",
        "email": "tam@example.com",
        "role": "admin",
        "status": "active",
        "email_verified": True,
        "created_at": "2026-10-22T00:00:00Z",
    }
    fixtures = {
        "home": layout_markup("home", [], [], False, ""),
        "chat": layout_markup(
            "chat",
            [
                {"id": "q1", "role": "user", "content": "Private question"},
                {"id": "a1", "role": "assistant", "content": "Private answer", "structured_data": {}},
            ],
            [{"id": "c1", "title": "Cuộc trò chuyện của tôi"}],
            False,
            "c1",
            username="Test User",
        ),
        "account-password": portal_markup("account-password", profile),
        "admin-users": portal_markup("admin-users", profile, {"profiles": [profile]}),
        "admin-documents": portal_markup("admin-documents", profile, {"legal_documents": []}),
    }
    if args.output is None:
        print(json.dumps(fixtures))
        return
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf-8") as handle:
        json.dump(fixtures, handle, ensure_ascii=False)


if __name__ == "__main__":
    main()
