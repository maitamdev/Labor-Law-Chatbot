"""Separate rendered issue metadata from assertions without dropping prose."""
from __future__ import annotations

import re
from collections.abc import Iterable

from rag.answer_presentation import issue_heading


def without_issue_labels(answer: str, issues: Iterable[str | None]) -> str:
    """Remove only exact issue labels produced by the findings renderer.

    An issue may repeat a false premise as a question. The findings themselves
    remain assertions, including when their text happens to equal the issue.
    Unregistered headings and all ordinary prose must still be audited.
    """
    body = answer or ""
    for index, issue in enumerate(issues, 1):
        label = (issue or "").strip()
        if not label:
            continue
        body = re.sub(r"(?m)^[ \t]*- \*\*" + re.escape(label) + r"\*\*:", "-", body)
        heading = label if label.startswith("#") else f"### {label}"
        body = re.sub(r"(?m)^[ \t]*" + re.escape(heading) + r"[ \t]*$", "", body)
        numbered = issue_heading(index, label)
        body = re.sub(r"(?m)^[ \t]*" + re.escape(numbered) + r"[ \t]*$", "", body)
    return body
