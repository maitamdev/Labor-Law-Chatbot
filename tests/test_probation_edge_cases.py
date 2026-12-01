"""Check the actual source and parser, not a duplicate test-only formula."""
import json
from pathlib import Path

import pytest

from rag.probation_facts import probation_job_tier


@pytest.mark.local_data
def test_other_work_source_says_six_working_days_not_zero():
    path = Path(__file__).resolve().parents[1] / "data/processed/legal_documents_v3.jsonl"
    source = next(r for r in map(json.loads, path.read_text(encoding="utf-8").splitlines())
                  if r["chunk_id"] == "VBHN_18_2026#d25-k4")
    assert "06 ngày làm việc" in source["content"]
    assert probation_job_tier("Tôi làm lao động phổ thông, thử việc bao lâu?") == "probation_other_work"


def test_unknown_job_never_defaults_to_sixty_days():
    assert probation_job_tier("Tôi thử việc ở công ty mới") is None
