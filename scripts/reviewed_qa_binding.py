"""Portable source bindings for reviewed QA; never a semantic approval gate."""
from __future__ import annotations

import copy
import hashlib
import json
import re


def fingerprint(value: object) -> str:
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def plain_answer(template: dict) -> str:
    return re.sub(r"\[SOURCE:[^\]]+\]", "", template["answer"]).strip()


def input_fingerprint(row: dict) -> str:
    fields = ("sheet_row", "question", "answer", "reviewed_target_template",
              "reviewed_chunk_ids", "reviewed_source_hashes", "semantic_review_origin")
    return fingerprint({key: row.get(key) for key in fields})


def portable_target(record: dict) -> dict:
    """Replace only evidence identities, leaving every claim and flag intact."""
    meta = record["metadata"]
    mapping = dict(zip(meta["oracle_evidence_ids"], meta["oracle_chunk_ids"], strict=True))
    target = copy.deepcopy(json.loads(record["messages"][2]["content"]))

    def convert(text: str) -> str:
        return re.sub(r"\[\s*(E\d+)\s*\]", lambda m: f"[SOURCE:{mapping[m[1]]}]", text)

    target["answer"] = convert(target["answer"])
    for finding in target["findings"]:
        finding["conclusion"] = convert(finding["conclusion"])
        finding["evidence_ids"] = [mapping[eid] for eid in finding["evidence_ids"]]
    return target


def bind_target(template: dict, chunk_to_eid: dict[str, str]) -> dict:
    """Bind a portable target to its newly shuffled context without rewriting."""
    if re.search(r"\[\s*E\d+\s*\]", json.dumps(template, ensure_ascii=False)):
        raise ValueError("Reviewed template contains a stale evidence ID")
    target = copy.deepcopy(template)

    def convert(text: str) -> str:
        return re.sub(r"\[SOURCE:([^\]]+)\]", lambda m: f"[{chunk_to_eid[m[1]]}]", text)

    try:
        target["answer"] = convert(target["answer"])
        for finding in target["findings"]:
            finding["conclusion"] = convert(finding["conclusion"])
            finding["evidence_ids"] = [chunk_to_eid[cid] for cid in finding["evidence_ids"]]
    except KeyError as exc:
        raise ValueError(f"Reviewed target cites an unowned source: {exc}") from exc
    return target


def validate_binding(row: dict, corpus: dict[str, dict]) -> None:
    """Detect changed inputs/sources; this does not determine legal correctness."""
    if row.get("reviewed_input_sha256") != input_fingerprint(row):
        raise ValueError(f"Reviewed QA input changed: {row.get('sheet_row')}")
    if row.get("reviewed_answer_segments"):
        raise ValueError("Ambiguous reviewed target and legacy answer segments")
    cids = row.get("reviewed_chunk_ids", [])
    hashes = row.get("reviewed_source_hashes", {})
    if not cids or len(cids) != len(set(cids)) or set(cids) != set(hashes):
        raise ValueError("Reviewed QA source ownership is incomplete")
    for cid in cids:
        if cid not in corpus or fingerprint(corpus[cid]) != hashes[cid]:
            raise ValueError(f"Reviewed QA source changed or missing: {cid}")
    if " ".join(plain_answer(row["reviewed_target_template"]).split()) != " ".join(row["answer"].split()):
        raise ValueError("Reviewed QA answer differs from its portable target")
    bind_target(row["reviewed_target_template"], {cid: f"E{i}" for i, cid in enumerate(cids, 1)})
