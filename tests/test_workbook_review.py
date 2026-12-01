import json

import pytest

from scripts.audit_question_bank import answer_signature, manually_reviewed, position


def test_reopening_last_acceptance_invalidates_replay_and_pending_next_answer(tmp_path):
    rows = [dict(sheet_row=9, question="q1"), dict(sheet_row=10, question="q2")]
    answers = [
        dict(**row, ordinal=i, input_sha256="source", attempt=str(i), action="ask", answer="a", citations=[],
             is_fully_grounded=True, needs_clarification=False, out_of_scope=False, phantom_citations=[],
             abstain=False, abstain_reason=None, cache_hit=False)
        for i, row in enumerate(rows, 1)
    ]
    first, following = answers
    accepted = dict(first, action="accept", reason="verified")
    reopen = dict(first, action="reopen", void_pending_attempt=following["attempt"])
    events = [first, accepted, following]
    with pytest.raises(ValueError):
        position([*events, dict(reopen, void_pending_attempt=None)], rows, "source")
    assert position([*events, reopen], rows, "source") == (0, None)
    journal = tmp_path / "audit.jsonl"
    journal.write_text("\n".join(json.dumps(e) for e in [*events, reopen]), encoding="utf-8")
    assert answer_signature(first) not in manually_reviewed(journal)
