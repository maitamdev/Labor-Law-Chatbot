"""Portable data and evaluation checks for the Colab experiment (no app imports).

These checks measure format, evidence IDs and routing flags, not legal correctness.
An adapter is always an experimental artifact until reviewed on legal gold cases.
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import jsonschema

LEGAL_ANSWER_JSON_SCHEMA = {
    "type": "object", "additionalProperties": False,
    "required": ["answer", "findings", "needs_clarification", "clarification_question", "out_of_scope"],
    "properties": {
        "answer": {"type": "string", "minLength": 1},
        "findings": {"type": "array", "items": {
            "type": "object", "additionalProperties": False,
            "required": ["issue_id", "issue", "conclusion", "evidence_ids"],
            "properties": {
                "issue_id": {"type": "string"}, "issue": {"type": "string"},
                "conclusion": {"type": "string", "minLength": 1},
                "evidence_ids": {"type": "array", "uniqueItems": True,
                                 "items": {"type": "string", "pattern": r"^E[1-9]\d*$"}},
            },
        }},
        "needs_clarification": {"type": "boolean"},
        "clarification_question": {"type": ["string", "null"]},
        "out_of_scope": {"type": "boolean"},
    },
}


def cited_ids(answer: dict) -> set[str]:
    result = set(re.findall(r"\[\s*(E\d+)\s*\]", answer["answer"]))
    for finding in answer["findings"]:
        result.update(finding["evidence_ids"])
        result.update(re.findall(r"\[\s*(E\d+)\s*\]", finding["conclusion"]))
    return result


def training_record_fingerprint(row: dict) -> str:
    """Bind the review to the full prompt, target, source ownership and split."""
    return hashlib.sha256(json.dumps(row, ensure_ascii=False, sort_keys=True,
                                     separators=(",", ":")).encode()).hexdigest()


def require_semantic_label_review(directory: Path, manifest: dict, splits: dict) -> None:
    """Coverage gate, not an automated claim that a legal answer is correct.

    Numeric checks, NLI scores and a syntactically valid JSON target cannot stand
    in for a recorded comparison of each question/target with its actual prompt.
    """
    path = directory / "semantic_review.json"
    if not path.is_file():
        raise ValueError("Semantic label review incomplete: missing semantic_review.json")
    payload = path.read_bytes()
    if hashlib.sha256(payload).hexdigest() != manifest.get("semantic_review_sha256"):
        raise ValueError("Semantic label review checksum mismatch")
    audit = json.loads(payload)
    if audit.get("corpus_sha256") != manifest["corpus_sha256"]:
        raise ValueError("Semantic label review corpus mismatch")
    records = audit.get("records", [])
    reviewed = {item["id"]: item for item in records}
    rows = [row for split in splits.values() for row in split]
    if len(reviewed) != len(records) or set(reviewed) != {row["id"] for row in rows}:
        raise ValueError("Semantic label review incomplete: exact row coverage required")
    for row in rows:
        item = reviewed[row["id"]]
        if (item.get("decision") != "source_and_target_reviewed"
                or item.get("record_sha256") != training_record_fingerprint(row)
                or not str(item.get("rationale", "")).strip()
                or not str(item.get("reviewer", "")).strip()
                or set(item.get("source_chunk_ids", [])) != set(row["metadata"].get("oracle_chunk_ids", []))):
            raise ValueError(f"Semantic label review incomplete or stale: {row['id']}")


def load_reviewed_splits(directory: Path, *, for_training: bool = False) -> tuple[dict, dict[str, list[dict]]]:
    """Require reviewed manifest, checksum match and all-oracle article isolation."""
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if not manifest.get("assessed_on") or not manifest.get("corpus_sha256"):
        raise ValueError("Missing reviewed corpus/date provenance")
    splits, groups, seen_ids = {}, {}, set()
    for split in ("train", "val"):
        path = directory / f"vietlabor_raft_{split}.jsonl"
        payload = path.read_bytes()
        if hashlib.sha256(payload).hexdigest() != manifest[split + "_sha256"]:
            raise ValueError(f"Checksum mismatch: {split}")
        rows = [json.loads(line) for line in payload.decode("utf-8").splitlines() if line]
        if not rows or len(rows) != manifest[split + "_count"]:
            raise ValueError(f"Invalid split count: {split}")
        groups[split] = set()
        for row in rows:
            if row["id"] in seen_ids:
                raise ValueError(f"Duplicate record: {row['id']}")
            seen_ids.add(row["id"])
            if [m["role"] for m in row["messages"]] != ["system", "user", "assistant"]:
                raise ValueError(f"Unexpected message roles: {row['id']}")
            meta = row["metadata"]
            if meta.get("generator") == "false_premise_corpus_auto" or row["id"].startswith("raft_skill_false_premise_auto_"):
                raise ValueError(f"Unreviewed automatic false premise: {row['id']}")
            if meta["split"] != split:
                raise ValueError(f"Split ownership mismatch: {row['id']}")
            oracle = set(meta["oracle_evidence_ids"])
            distractors = set(meta["distractor_evidence_ids"])
            if oracle & distractors:
                raise ValueError(f"Oracle/distractor collision: {row['id']}")
            target = json.loads(row["messages"][-1]["content"])
            jsonschema.validate(target, LEGAL_ANSWER_JSON_SCHEMA)
            if not cited_ids(target) <= oracle:
                raise ValueError(f"Unowned target citation: {row['id']}")
            groups[split].update(meta["oracle_articles"])
        splits[split] = rows
    if groups["train"] & groups["val"]:
        raise ValueError("Oracle article leakage between train and validation")
    if for_training:
        if manifest.get("source_corpus_current") is False:
            raise ValueError("Training source corpus requires migration")
        require_semantic_label_review(directory, manifest, splits)
        if manifest.get("training_eligible") is not True or manifest.get("semantic_review_complete") is not True:
            raise ValueError("Training eligibility remains closed in the reviewed manifest")
    return manifest, splits


def render_and_audit(rows: list[dict], tokenizer, max_length: int = 8192) -> list[dict]:
    rendered = []
    for row in rows:
        text = tokenizer.apply_chat_template(row["messages"], tokenize=False, add_generation_prompt=False)
        if not text.rstrip().endswith("<|im_end|>"):
            raise ValueError(f"Missing Qwen end-of-turn marker: {row['id']}")
        # Do not call len(BatchEncoding): that counts keys, not tokens.
        count = len(tokenizer(text, add_special_tokens=False)["input_ids"])
        if count > max_length:
            raise ValueError(f"Would truncate {row['id']}: {count} > {max_length}")
        rendered.append({**row, "text": text, "token_count": count})
    return rendered


def audit_loss_masks(tokenized, originals: list[dict], tokenizer) -> None:
    if len(tokenized) != len(originals):
        raise ValueError("Trainer changed the number of examples")
    for row, original in zip(tokenized, originals, strict=True):
        labels, ids = row["labels"], row["input_ids"]
        start = next((i for i, token in enumerate(labels) if token != -100), None)
        if start is None or start == 0 or len(ids) != len(labels):
            raise ValueError(f"Missing response-only supervision: {original['id']}")
        end = max(i for i, token in enumerate(labels) if token != -100) + 1
        if any(label != token for label, token in zip(labels[start:end], ids[start:end], strict=True)):
            raise ValueError(f"Non-contiguous/truncated response supervision: {original['id']}")
        # Qwen's template ends in <|im_end|> followed by a newline. Unsloth
        # masks that newline; only whitespace/padding may follow supervised EOS.
        eos_id = getattr(tokenizer, "eos_token_id", None)
        if eos_id is not None and ids[end - 1] != eos_id:
            raise ValueError(f"Missing supervised end-of-turn: {original['id']}")
        tail = [t for t in ids[end:] if t != getattr(tokenizer, "pad_token_id", None)]
        if tokenizer.decode(tail, skip_special_tokens=False).strip():
            raise ValueError(f"Truncated response suffix: {original['id']}")
        decoded = tokenizer.decode(labels[start:end], skip_special_tokens=True).strip()
        if json.loads(decoded) != json.loads(original["messages"][-1]["content"]):
            raise ValueError(f"Target changed or truncated: {original['id']}")


def score_prediction(row: dict, raw: str) -> dict:
    meta = row["metadata"]
    result = {"id": row["id"], "category": meta["category"], "json_valid": False,
              "exact_oracle_ids": False, "citation_clean": False, "routing_flags": False,
              "finding_evidence": False, "all_checks": False, "raw_output": raw}
    try:
        parsed = json.loads(raw)
        jsonschema.validate(parsed, LEGAL_ANSWER_JSON_SCHEMA)
    except (ValueError, jsonschema.ValidationError) as exc:
        result["error"] = str(exc)[:500]
        return result  # Invalid JSON stays in EVERY metric denominator.
    result["json_valid"] = True
    ids = cited_ids(parsed)
    oracle = set(meta["oracle_evidence_ids"])
    distractors = set(meta["distractor_evidence_ids"])
    gold = json.loads(row["messages"][-1]["content"])
    # Pure requests for missing user facts need no pretend statutory finding.
    # Only the explicitly reviewed clarification category has this exception.
    expected = set() if (meta.get("clarification_basis") == "missing_user_inputs"
                        and gold["needs_clarification"] and not gold["findings"]
                        and not cited_ids(gold)) else oracle
    result["exact_oracle_ids"] = ids == expected
    result["citation_clean"] = ids <= oracle and ids.isdisjoint(distractors)
    result["routing_flags"] = (
        parsed["out_of_scope"] == gold["out_of_scope"]
        and parsed["needs_clarification"] == gold["needs_clarification"]
        and (not parsed["needs_clarification"] or bool((parsed["clarification_question"] or "").strip()))
        and (not parsed["out_of_scope"] or not parsed["findings"])
    )
    result["finding_evidence"] = (
        all(bool(f["evidence_ids"]) and set(f["evidence_ids"]) <= oracle for f in parsed["findings"])
        and (not gold["findings"] or bool(parsed["findings"]))
    )
    result["unknown_ids"] = sorted(ids - oracle - distractors)
    result["missing_oracle_ids"] = sorted(expected - ids)
    result["all_checks"] = all(result[k] for k in METRICS[:-1])
    return result


METRICS = ("json_valid", "exact_oracle_ids", "citation_clean", "routing_flags", "finding_evidence", "all_checks")


def aggregate_scores(scores: list[dict]) -> dict:
    if not scores:
        raise ValueError("Empty evaluation cannot pass")
    return {"count": len(scores),
            "rates": {k: sum(bool(row[k]) for row in scores) / len(scores) for k in METRICS},
            "by_category": {cat: {"count": sum(r["category"] == cat for r in scores),
                                  "all_checks": sum(r["all_checks"] for r in scores if r["category"] == cat)}
                            for cat in sorted({r["category"] for r in scores})},
            "legal_correctness_measured": False}


def compare_scores(baseline: list[dict], adapted: list[dict]) -> dict:
    if [r["id"] for r in baseline] != [r["id"] for r in adapted]:
        raise ValueError("Baseline and adapter must use the identical ordered validation set")
    before, after = aggregate_scores(baseline), aggregate_scores(adapted)
    no_regression = all(after["rates"][k] >= before["rates"][k] for k in METRICS)
    improved = after["rates"]["all_checks"] > before["rates"]["all_checks"]
    thresholds = {"json_valid": .95, "exact_oracle_ids": .90, "citation_clean": .98,
                  "routing_flags": .95, "finding_evidence": .95}
    passed = no_regression and improved and all(after["rates"][k] >= v for k, v in thresholds.items())
    return {"baseline": before, "adapted": after, "structural_gate_passed": passed,
            "regressed_ids": [a["id"] for b, a in zip(baseline, adapted, strict=True)
                              if b["all_checks"] and not a["all_checks"]],
            "production_approved": False,
            "limitation": "Evidence-ID and format metrics do not establish legal entailment or exact statutory accuracy."}
