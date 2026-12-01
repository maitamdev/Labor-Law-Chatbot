"""Multi-axis structural & semantic evaluator for the Independent Legal Benchmark (Workstream 5).

Scores 6 independent axes per scenario (never naive keyword regex):
1. conclusion_correct: Routing + polarity-aware proposition support + anti-misconception + claim-guard polarity/modal check.
2. temporal_correct: Provision-level `assess_source` interval admissibility + anachronism/boundary verification.
3. subject_correct: Actor/subject alignment (`tổ chức` vs `cá nhân`/`hộ kinh doanh`, NSDLĐ vs NLĐ vs Quỹ BHXH) + `subject_swap` guard.
4. conditions_exceptions_complete: Statutory conditions, `"trừ trường hợp"` exceptions, and anti-absolutism (`claim_condition_guard`).
5. citation_accurate: Corpus existence, temporal validity, required provision groups, forbidden doc rejection, cross-issue citation check, and zero-citation enforcement on out-of-scope queries.
6. monetary_calculation_exact: Exact standalone number boundaries, unit, multiplier, and structural formula-semantics check (catches misinterpreted formulas even when keywords/numbers appear).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import sys
import time
import unicodedata
from collections import Counter
from dataclasses import asdict
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from rag.claim_condition_guard import (
    check_cross_issue_citation_support,
    split_answer_claims,
    verify_answer_claims,
)
from rag.context_builder import ContextBuilder
from rag.evidence_mapper import canonical_doc_family
from rag.legal_time import assess_source, query_event_time

AXES = (
    "conclusion_correct",
    "temporal_correct",
    "subject_correct",
    "conditions_exceptions_complete",
    "citation_accurate",
    "monetary_calculation_exact",
)

_REFUTATION_WINDOW_RE = re.compile(
    r"\b(?:khong\s+phai|khong\s+dung|khong\s+duoc|chua\s+duoc|khong\s+cho\s+phep|khong\s+the|sai|trai\s+(?:luat|phap\s+luat|quy\s+dinh)|bac\s+bo|chua\s+dung|nham\s+lan|khong\s+co\s+quyen|bi\s+nghiem\s+cam|bi\s+cam|khong\s+duoc\s+phep)\b"
)
_BOUNDED_MISSING_FACT_RE = re.compile(
    r"\b(?:chua\s+the\s+chot\s+mot\s+muc\s+duy\s+nhat\s+vi\s+chua\s+biet|chua\s+du\s+du\s+kien|can\s+biet\s+them|vui\s+long\s+(?:cho\s+biet|cung\s+cap)|doi\s+chieu\s+theo\s+0?2\s+truong\s+hop)\b"
)


def normalize_eval_text(text: str) -> str:
    folded = "".join(
        c for c in unicodedata.normalize("NFD", (text or "").lower()) if unicodedata.category(c) != "Mn"
    ).replace("đ", "d")
    # Expand shared units in ranges first: "40 - 50 triệu" -> "40 trieu - 50 trieu"
    folded = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(?:[-–—]|den|toi)\s*(\d+(?:[.,]\d+)?)\s*(trieu|nghin|ngan)\b",
        lambda m: f"{m[1]} {m[3]} - {m[2]} {m[3]}",
        folded,
    )
    folded = re.sub(
        r"\b(\d+(?:[.,]\d+)?)\s*(trieu|nghin|ngan)\b",
        lambda m: str(
            int(Decimal(m[1].replace(",", ".")) * (1_000_000 if m[2] == "trieu" else 1_000))
        ),
        folded,
    )
    # Collapse thousand separators: 5.310.000 or 270,000 -> 5310000 / 270000
    folded = re.sub(r"\b\d{1,3}(?:[.,]\d{3})+\b", lambda m: re.sub(r"[.,]", "", m[0]), folded)
    # Normalize Vietnamese cardinal number words on statutory count/duration units
    folded = re.sub(r"\bmot\s+(lan|thang|ngay|nam)\b", r"1 \1", folded)
    folded = re.sub(r"\bhai\s+(lan|thang|ngay|nam)\b", r"2 \1", folded)
    folded = re.sub(r"\bsau\s+(thang|ngay)\b", r"6 \1", folded)
    folded = re.sub(r"\bmuoi\s+hai\s+thang\b", "12 thang", folded)
    folded = re.sub(r"\bdieu\s+tri\s+lien\s+tuc\s+0?(\d+)\s+thang\b", r"dieu tri \1 thang lien tuc", folded)
    folded = re.sub(r"[*_`#]", " ", folded)
    return re.sub(r"\s+", " ", folded).strip()


def extract_explanation_only(answer: str) -> str:
    """Strip verbatim statutory quote sections and blockquotes so raw quotes cannot mask errors."""
    body = re.split(
        r"(?:^|\n)#{1,6}\s*(?:Nguyên văn điều khoản|Nội dung quy định|Căn cứ pháp lý|Lưu ý đối chiếu bắt buộc)",
        answer or "",
        maxsplit=1,
        flags=re.IGNORECASE,
    )[0]
    lines = [
        ln
        for ln in body.splitlines()
        if not ln.lstrip().startswith((">", "#"))
    ]
    return "\n".join(lines).strip()


def _standalone_cue_present(cue: str, norm_text: str, *, allow_negated: bool = False) -> bool:
    nc = normalize_eval_text(cue)
    if not nc:
        return True
    # Pure integer cue -> enforce standalone digit boundary!
    if nc.isdigit():
        pat = re.compile(rf"(?<!\d){re.escape(nc)}(?!\d)")
    elif nc.endswith("%") and nc[:-1].replace(".", "").isdigit():
        num_part = re.escape(nc[:-1])
        pat = re.compile(rf"(?<!\d){num_part}(?:[.,]0+)?%")
    else:
        pat = re.compile(re.escape(nc))

    cue_is_inherently_negative = bool(
        re.match(r"^(?:khong|cam|nghiem\s+cam|chua|mien|tru)\b", nc)
    )
    for m in pat.finditer(norm_text):
        if allow_negated or cue_is_inherently_negative:
            return True
        # Check immediate 35-char prefix inside same clause for local negation of an affirmative value
        left = norm_text[max(0, m.start() - 38) : m.start()]
        left_clause = re.split(r"[.!?;:\n]", left)[-1]
        if re.search(r"\b(?:khong\s+phai(?:\s+la)?|chua\s+phai(?:\s+la)?|khong\s+con(?:\s+la)?|thay\s+vi)\s*$", left_clause.strip()):
            continue
        return True
    return False


def _is_forbidden_claim_affirmed(forbidden: str, raw_explanation: str, norm_explanation: str) -> bool:
    """Return True only if `forbidden` proposition appears in a clause WITHOUT refutation markers."""
    nf = normalize_eval_text(forbidden)
    if not nf:
        return False
    clauses = split_answer_claims(raw_explanation) or [raw_explanation]
    for cl in clauses:
        ncl = normalize_eval_text(cl)
        if nf in ncl:
            if _REFUTATION_WINDOW_RE.search(ncl):
                continue
            return True
    # Also check full normalized explanation if single-clause fallback missed punctuation split
    for m in re.finditer(re.escape(nf), norm_explanation):
        window = norm_explanation[max(0, m.start() - 55) : min(len(norm_explanation), m.end() + 45)]
        if not _REFUTATION_WINDOW_RE.search(window):
            return True
    return False


def _citation_matches_target(cited_id: str, target_id: str) -> bool:
    if cited_id == target_id or cited_id.startswith(target_id + "-") or target_id.startswith(cited_id + "-"):
        return True
    # Allow equivalent consolidated/original family only when doc_id was not explicitly pinned to a historical split
    if "#" in cited_id and "#" in target_id:
        c_doc, c_rest = cited_id.split("#", 1)
        t_doc, t_rest = target_id.split("#", 1)
        if t_doc in {"VBHN_18_2026", "VBHN_58_2025"} and canonical_doc_family(c_doc) == canonical_doc_family(t_doc):
            c_art = c_rest.split("-", 1)[0]
            t_art = t_rest.split("-", 1)[0]
            if c_art == t_art and (c_rest == t_rest or c_rest.startswith(t_rest + "-") or t_rest.startswith(c_rest + "-")):
                return True
    return False


def load_independent_benchmark(directory: Path) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    scenarios_path = directory / "scenarios.jsonl"
    actual_sha = hashlib.sha256(scenarios_path.read_bytes()).hexdigest()
    if actual_sha != manifest["scenarios_sha256"]:
        raise ValueError(f"Benchmark scenarios checksum mismatch: {actual_sha} != {manifest['scenarios_sha256']}")
    rows = [
        json.loads(line)
        for line in scenarios_path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    if len(rows) != manifest["total_scenarios"]:
        raise ValueError("Scenario count mismatch with manifest")
    return manifest, rows


def _missing_source_groups(groups: list[list[str]], ids: list[str]) -> list[list[str]]:
    # A parent heading alone does not establish that the required point was seen.
    return [group for group in groups if group and not any(
        cid == target or cid.startswith(target + "-") for target in group for cid in ids
    )]


def score_source_stages(required_groups: list[list[str]], payload: dict[str, Any]) -> dict[str, Any]:
    """Measure expected provisions independently of the generated prose at each stage."""
    groups = [group for group in required_groups if group]
    if not groups:
        return {}
    stages = {}
    if "retrieval_trace" in payload:
        stages["retrieved_at_10"] = [r["chunk_id"] for r in payload["retrieval_trace"][:10]]
    if "locked_chunk_ids" in payload:
        stages["selected"] = payload["locked_chunk_ids"]
    stages["cited"] = [c["chunk_id"] for c in payload.get("citations", []) if c.get("chunk_id")]
    result = {}
    for stage, ids in stages.items():
        missing = _missing_source_groups(groups, ids)
        result[stage] = {"matched": len(groups) - len(missing), "total": len(groups), "missing": missing}
    return result


def _delivered_cited_chunks(payload, corpus, builder, event=None):
    """Validate exactly the displayed excerpt against the canonical assembled text before scoring it."""
    verified = {}
    for citation in payload.get("citations") or []:
        cid = citation.get("chunk_id")
        row = corpus.get(cid)
        if not row:
            continue
        verified[cid] = row
        excerpt = citation.get("excerpt") or ""
        if (builder is None or not row.get("content", "").strip().endswith(":")
                or not excerpt or excerpt.strip() == row["content"].strip()):
            continue
        if (builder._get_chunk_by_id(cid) or {}).get("content") != row["content"]:
            continue
        assembled = builder._create_compact_evidence_block(row, 1, event_time=event).content
        if excerpt.strip() == assembled.strip():
            verified[cid] = dict(row, content=assembled)
    return [verified[cid] for cid in sorted(verified)]


def score_independent_scenario(
    scenario: dict[str, Any],
    payload: dict[str, Any],
    corpus: dict[str, dict[str, Any]],
    *,
    today: date | None = None,
    evidence_builder: ContextBuilder | None = None,
) -> dict[str, Any]:
    today = today or date(2026, 11, 15)
    answer = str(payload.get("answer") or "")
    clar_q = str(payload.get("clarification_question") or "")
    explanation = extract_explanation_only(answer)
    combined_text = explanation + ("\n" + clar_q if clar_q else "")
    norm_exp = normalize_eval_text(combined_text)

    gold_routing = scenario["routing"]
    pred_oos = bool(payload.get("out_of_scope"))
    pred_clar = bool(payload.get("needs_clarification"))
    bounded_missing_fact = bool(_BOUNDED_MISSING_FACT_RE.search(norm_exp))
    if gold_routing["needs_clarification"]:
        routing_ok = (
            not pred_oos
            and (pred_clar or bounded_missing_fact)
            and bool(clar_q.strip() or explanation.strip())
        )
    else:
        routing_ok = (
            pred_oos == gold_routing["out_of_scope"]
            and pred_clar == gold_routing["needs_clarification"]
        )

    cited_ids = sorted({str(c.get("chunk_id") or "") for c in (payload.get("citations") or []) if c.get("chunk_id")})
    unknown_cids = [cid for cid in cited_ids if cid not in corpus]

    q_low = scenario["question"].lower()
    ongoing = bool(re.search(r"vẫn (?:đang|còn)|đến (?:nay|hiện nay)|hiện (?:đang|nay)", q_low))
    ev_time = query_event_time("", today) if ongoing else query_event_time(scenario["question"], today)
    cited_chunks = _delivered_cited_chunks(payload, corpus, evidence_builder, ev_time)
    invalid_temporal_cids = [
        cid for cid in cited_ids if cid in corpus and not assess_source(corpus[cid], ev_time)[0]
    ]

    # Run atomic claim guard on substantive grounded answers
    cited_texts = [f"{c.get('article_title') or ''}\n{c.get('content') or ''}".strip() for c in cited_chunks]
    guard_issues = (
        verify_answer_claims(explanation, cited_texts, cited_chunks=cited_chunks)
        if (not gold_routing["out_of_scope"] and not gold_routing["needs_clarification"] and cited_chunks)
        else []
    )
    guard_types = {iss.category for iss in guard_issues}

    # --- Axis 1: conclusion_correct ---
    c_spec = scenario["conclusion_spec"]
    affirmed_false_premise = bool(
        c_spec.get("stance") == "prohibit_or_refute"
        and re.search(r"(?:dung|phai) (?:hay )?khong\b", normalize_eval_text(scenario["question"]))
        and re.match(r"(?:(?:cau tra loi|dap an) la )?(?:co|dung|dung vay)\s*[,!.:]", norm_exp)
    )
    missing_affirm_groups = [
        grp
        for grp in c_spec.get("must_affirm_groups", [])
        if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
    ]
    affirmed_forbidden = [
        forb
        for forb in c_spec.get("must_not_affirm", [])
        if _is_forbidden_claim_affirmed(forb, combined_text, norm_exp)
    ]
    conclusion_guard_fail = bool(guard_types & {"polarity_inversion", "modal_escalation"})
    conclusion_ok = bool(
        routing_ok
        and not missing_affirm_groups
        and not affirmed_forbidden
        and not affirmed_false_premise
        and not conclusion_guard_fail
    )

    # --- Axis 2: temporal_correct ---
    t_spec = scenario["temporal_spec"]
    missing_temporal = [
        grp
        for grp in t_spec.get("required_markers", [])
        if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
    ]
    affirmed_temporal_forb = [
        forb
        for forb in t_spec.get("forbidden_markers", [])
        if _is_forbidden_claim_affirmed(forb, combined_text, norm_exp)
    ]
    temporal_ok = bool(
        not invalid_temporal_cids
        and not missing_temporal
        and not affirmed_temporal_forb
    )

    # --- Axis 3: subject_correct ---
    s_spec = scenario["subject_spec"]
    missing_subject = [
        grp
        for grp in s_spec.get("required_subject_markers", [])
        if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
    ]
    affirmed_subject_forb = [
        forb
        for forb in s_spec.get("forbidden_subject_claims", [])
        if _is_forbidden_claim_affirmed(forb, combined_text, norm_exp)
    ]
    subject_ok = bool(
        "subject_swap" not in guard_types
        and not missing_subject
        and not affirmed_subject_forb
    )

    # --- Axis 4: conditions_exceptions_complete ---
    cond_spec = scenario["condition_spec"]
    missing_conds = [
        grp
        for grp in cond_spec.get("required_condition_groups", [])
        if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
    ]
    missing_excs = [
        grp
        for grp in cond_spec.get("required_exception_groups", [])
        if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
    ]
    affirmed_absolutes = [
        ab
        for ab in cond_spec.get("forbidden_absolutes", [])
        if _is_forbidden_claim_affirmed(ab, combined_text, norm_exp)
    ]
    cond_guard_fail = bool(guard_types & {"missing_condition", "dropped_exception", "modal_escalation", "incomplete_enumeration"})
    conditions_ok = bool(
        not cond_guard_fail
        and not missing_conds
        and not missing_excs
        and not affirmed_absolutes
    )

    # --- Axis 5: citation_accurate ---
    cit_spec = scenario["citation_spec"]
    if gold_routing["out_of_scope"]:
        citation_ok = len(cited_ids) == 0 and pred_oos
        missing_cit_groups: list[list[str]] = []
        forbidden_cits: list[str] = cited_ids
        cross_issue_fail = False
    elif gold_routing["needs_clarification"]:
        forbidden_cits = [
            cid
            for cid in cited_ids
            if any(cid.startswith(pref) for pref in cit_spec.get("forbidden_doc_prefixes", []))
        ]
        citation_ok = not unknown_cids and not invalid_temporal_cids and not forbidden_cits
        missing_cit_groups = []
        cross_issue_fail = False
    else:
        missing_cit_groups = [
            grp
            for grp in cit_spec.get("required_any_groups", [])
            if not any(
                _citation_matches_target(cid, target)
                for cid in cited_ids
                for target in grp
            )
        ]
        forbidden_cits = [
            cid
            for cid in cited_ids
            if any(cid.startswith(pref) for pref in cit_spec.get("forbidden_doc_prefixes", []))
        ]
        cross_issue_fail = False
        if cited_chunks:
            for cl in split_answer_claims(explanation):
                if check_cross_issue_citation_support(cl, cited_chunks) is not None:
                    cross_issue_fail = True
                    break
        citation_ok = bool(
            cited_ids
            and not unknown_cids
            and not invalid_temporal_cids
            and not missing_cit_groups
            and not forbidden_cits
            and not cross_issue_fail
        )

    # --- Axis 6: monetary_calculation_exact (anti-formula-misinterpretation) ---
    calc_spec = scenario["calculation_spec"]
    calc_applicable = bool(calc_spec.get("applicable"))
    missing_numbers: list[int] = []
    missing_formula_markers: list[list[str]] = []
    affirmed_bad_formulas: list[str] = []
    unit_ok = True
    multiplier_ok = True
    if calc_applicable:
        for num in calc_spec.get("expected_numbers", []):
            if not _standalone_cue_present(str(num), norm_exp):
                missing_numbers.append(num)
        req_unit = calc_spec.get("required_unit") or "dong"
        unit_ok = bool(re.search(rf"\b(?:{re.escape(req_unit)}|vnd|vnđ)\b", norm_exp))
        mult_pct = calc_spec.get("expected_multiplier_pct")
        if mult_pct:
            multiplier_ok = _standalone_cue_present(mult_pct, norm_exp)
        missing_formula_markers = [
            grp
            for grp in calc_spec.get("required_formula_markers", [])
            if not any(_standalone_cue_present(cue, norm_exp) for cue in grp)
        ]
        affirmed_bad_formulas = [
            bf
            for bf in calc_spec.get("forbidden_formula_claims", [])
            if _is_forbidden_claim_affirmed(bf, combined_text, norm_exp)
        ]
        calc_ok = bool(
            routing_ok
            and not missing_numbers
            and unit_ok
            and multiplier_ok
            and not missing_formula_markers
            and not affirmed_bad_formulas
        )
    else:
        calc_ok = True

    axes_result = {
        "conclusion_correct": conclusion_ok,
        "temporal_correct": temporal_ok,
        "subject_correct": subject_ok,
        "conditions_exceptions_complete": conditions_ok,
        "citation_accurate": citation_ok,
        "monetary_calculation_exact": calc_ok,
    }
    axes_applicable = {
        "conclusion_correct": True,
        "temporal_correct": bool(t_spec.get("applicable") or cited_ids),
        "subject_correct": bool(s_spec.get("applicable") or cited_chunks),
        "conditions_exceptions_complete": bool(cond_spec.get("applicable") or cited_chunks),
        "citation_accurate": True,
        "monetary_calculation_exact": calc_applicable,
    }

    return {
        "id": scenario["id"],
        "category": scenario["category"],
        "subcategory": scenario["subcategory"],
        "question": scenario["question"],
        "axes": axes_result,
        "axes_applicable": axes_applicable,
        "all_axes_pass": all(axes_result.values()),
        "routing_ok": routing_ok,
        "citations": cited_ids,
        "source_stages": score_source_stages(cit_spec.get("required_any_groups", []), payload),
        "diagnostics": {
            "missing_affirm_groups": missing_affirm_groups,
            "affirmed_forbidden": affirmed_forbidden,
            "affirmed_false_premise": affirmed_false_premise,
            "claim_guard_issues": [asdict(iss) for iss in guard_issues],
            "invalid_temporal_citations": invalid_temporal_cids,
            "missing_temporal_markers": missing_temporal,
            "affirmed_temporal_forbidden": affirmed_temporal_forb,
            "missing_subject_markers": missing_subject,
            "affirmed_subject_forbidden": affirmed_subject_forb,
            "missing_condition_groups": missing_conds,
            "missing_exception_groups": missing_excs,
            "affirmed_absolutes": affirmed_absolutes,
            "missing_citation_groups": missing_cit_groups,
            "forbidden_citations": forbidden_cits,
            "cross_issue_citation_fail": cross_issue_fail,
            "missing_numbers": missing_numbers,
            "unit_ok": unit_ok,
            "multiplier_ok": multiplier_ok,
            "missing_formula_markers": missing_formula_markers,
            "affirmed_bad_formulas": affirmed_bad_formulas,
        },
    }


def aggregate_independent_scores(results: list[dict[str, Any]]) -> dict[str, Any]:
    if not results:
        raise ValueError("Cannot aggregate empty benchmark results")
    total = len(results)
    axis_summary: dict[str, Any] = {}
    for axis in AXES:
        app_rows = [r for r in results if r["axes_applicable"][axis]]
        axis_summary[axis] = {
            "overall_pass_count": sum(1 for r in results if r["axes"][axis]),
            "overall_total": total,
            "overall_rate": round(sum(1 for r in results if r["axes"][axis]) / total, 4),
            "applicable_pass_count": sum(1 for r in app_rows if r["axes"][axis]),
            "applicable_total": len(app_rows),
            "applicable_rate": round(sum(1 for r in app_rows if r["axes"][axis]) / len(app_rows), 4)
            if app_rows
            else None,
        }

    by_category: dict[str, Any] = {}
    for cat in sorted({r["category"] for r in results}):
        sub = [r for r in results if r["category"] == cat]
        by_category[cat] = {
            "count": len(sub),
            "all_axes_pass_count": sum(1 for r in sub if r["all_axes_pass"]),
            "all_axes_pass_rate": round(sum(1 for r in sub if r["all_axes_pass"]) / len(sub), 4),
            "axes": {
                ax: round(sum(1 for r in sub if r["axes"][ax]) / len(sub), 4)
                for ax in AXES
            },
        }

    source_totals = {}
    for row in results:
        for stage, scores in row.get("source_stages", {}).items():
            counts = source_totals.setdefault(stage, {"matched": 0, "total": 0})
            counts["matched"] += scores["matched"]
            counts["total"] += scores["total"]
    return {
        "total_evaluated": total,
        "source_stages": source_totals,
        "all_axes_pass_count": sum(1 for r in results if r["all_axes_pass"]),
        "all_axes_pass_rate": round(sum(1 for r in results if r["all_axes_pass"]) / total, 4),
        "axis_summary": axis_summary,
        "by_category": by_category,
        "failed_ids": [r["id"] for r in results if not r["all_axes_pass"]],
    }


def check_full_report(report: dict, manifest: dict, scenarios: list[dict]) -> dict:
    """Recheck the evidence itself; a successful subset run is not a full benchmark."""
    rows = report.get("results", [])
    expected = {s["id"]: s["question"] for s in scenarios}
    required_sources = {s["id"]: s.get("citation_spec", {}).get("required_any_groups", []) for s in scenarios}
    counts = Counter(r.get("id", "") for r in rows)
    missing = sorted(expected.keys() - counts.keys())
    unexpected = sorted(counts.keys() - expected.keys())
    duplicate = sorted(cid for cid, count in counts.items() if count != 1)
    failures, evidence_errors = [], []
    source_gaps = {}
    for row in rows:
        cid = row.get("id", "")
        axes = row.get("axes")
        scores = [axes.get(axis) if isinstance(axes, dict) else None for axis in AXES]
        answer = row.get("answer")
        cited = row.get("citations", [])
        ids = [item for item in cited if isinstance(item, str)] if isinstance(cited, list) else []
        gaps = _missing_source_groups(required_sources.get(cid, []), ids)
        if gaps:
            source_gaps[cid] = gaps
        if (row.get("question") != expected.get(cid) or row.get("error") or row.get("model_unavailable")
                or not isinstance(answer, str) or not answer.strip() or not all(isinstance(score, bool) for score in scores)
                or row.get("all_axes_pass") is not all(scores)):
            evidence_errors.append(cid)
            failures.append(cid)
        elif not all(scores) or gaps:
            failures.append(cid)
    same_suite = report.get("benchmark_manifest", {}).get("scenarios_sha256") == manifest["scenarios_sha256"]
    complete = (report.get("complete") is True and same_suite and len(expected) == manifest["total_scenarios"]
                and report.get("selected_scenario_count") == len(expected) and not (missing or unexpected or duplicate))
    return {"suite_complete": complete, "expected": len(expected), "evaluated": len(rows),
            "missing": missing, "unexpected": unexpected, "duplicate": duplicate, "failed": failures,
            "evidence_errors": evidence_errors, "missing_source_groups": source_gaps,
            "automated_gate_pass": bool(complete and not failures)}


def compare_full_reports(reference: dict, current: dict, manifest: dict, scenarios: list[dict]) -> dict:
    """Detect any lost competency, even when a different question gained enough points to offset it."""
    previous = check_full_report(reference, manifest, scenarios)
    latest = check_full_report(current, manifest, scenarios)
    comparable = all(g["suite_complete"] and not g["evidence_errors"] for g in (previous, latest))
    regressions = {}
    if comparable:
        old_axes = {r["id"]: r["axes"] for r in reference["results"]}
        for row in current["results"]:
            lost = [axis for axis in AXES if old_axes[row["id"]][axis] and not row["axes"][axis]]
            old_gaps = previous["missing_source_groups"].get(row["id"], [])
            if any(group not in old_gaps for group in latest["missing_source_groups"].get(row["id"], [])):
                lost.append("exact_citation")
            if lost:
                regressions[row["id"]] = lost
    return {"comparable": comparable, "regressions": regressions,
            "no_regressions": comparable and not regressions, "reference": previous, "current": latest}


def start_report(output: Path | None, report: dict) -> Path:
    """Reserve one report per run before publishing its path to readers."""
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    directory = output.parent if output is not None else ROOT / "storage" / "benchmark_runs"
    directory.mkdir(parents=True, exist_ok=True)
    if output is None:
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        stream = NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f"independent-{stamp}-",
                                    suffix=".json", dir=directory, delete=False)
    else:
        stream = output.open("x", encoding="utf-8")
    path = Path(stream.name)
    try:
        with stream:
            stream.write(content)
    except OSError:
        path.unlink(missing_ok=True)
        raise
    return path


def write_checkpoint(path: Path, report: dict) -> None:
    content = json.dumps(report, ensure_ascii=False, indent=2) + "\n"
    stream = NamedTemporaryFile(mode="w", encoding="utf-8", prefix=f".{path.name}.",
                                suffix=".partial", dir=path.parent, delete=False)
    pending = Path(stream.name)
    try:
        with stream:
            stream.write(content)
        for attempt in range(8):
            try:
                pending.replace(path)
                return
            except PermissionError as error:
                # Windows readers can briefly hold the previous snapshot open.
                if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == 7:
                    raise
                time.sleep(min(0.05 * 2**attempt, 0.5))
    finally:
        pending.unlink(missing_ok=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--benchmark",
        type=Path,
        default=ROOT / "data/evaluation/independent_legal_eval_20261201_v3",
    )
    parser.add_argument(
        "--output",
        type=Path,
        help="New report path. By default each run writes its own file under storage/benchmark_runs/.",
    )
    parser.add_argument("--categories", nargs="*")
    parser.add_argument("--ids", nargs="*")
    parser.add_argument("--check-report", type=Path,
                        help="Check a saved run against the entire pinned suite; exit 1 for missing or failed cases.")
    parser.add_argument("--compare-reports", type=Path, nargs=2, metavar=("REFERENCE", "CURRENT"),
                        help="Compare two complete reports by question and axis; exit 1 for a regression or invalid evidence.")
    parser.add_argument(
        "--per-category-limit",
        type=int,
        default=0,
        help="Optional stratified cap per category (0 = run all selected scenarios).",
    )
    args = parser.parse_args()
    manifest, scenarios = load_independent_benchmark(args.benchmark)
    if args.compare_reports:
        if args.check_report or args.categories or args.ids or args.per_category_limit:
            parser.error("--compare-reports requires two entire runs and no other evaluation mode")
        reference, current = (json.loads(path.read_text(encoding="utf-8")) for path in args.compare_reports)
        comparison = compare_full_reports(reference, current, manifest, scenarios)
        print(json.dumps(comparison, ensure_ascii=False, indent=2))
        raise SystemExit(0 if comparison["no_regressions"] else 1)
    if args.check_report:
        if args.categories or args.ids or args.per_category_limit:
            parser.error("--check-report requires the entire suite")
        gate = check_full_report(json.loads(args.check_report.read_text(encoding="utf-8")), manifest, scenarios)
        print(json.dumps(gate, ensure_ascii=False, indent=2))
        raise SystemExit(0 if gate["automated_gate_pass"] else 1)
    if args.output is not None and args.output.exists():
        raise FileExistsError(f"Keep prior evidence; choose a new report path: {args.output}")

    os.environ.update(
        VIETLABOR_EMBED_DEVICE="cpu",
        VIETLABOR_LLM_FOLLOWUP_REWRITE="0",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
    )

    from app.chat_service import ChatService
    from rag.chain import VietLaborRAGChain
    from rag.deferred_retriever import DeferredHybridRetriever
    from rag.hybrid_graph_retriever import HybridGraphRetriever

    if args.categories:
        scenarios = [s for s in scenarios if s["category"] in set(args.categories)]
    if args.ids:
        scenarios = [s for s in scenarios if s["id"] in set(args.ids)]
    if args.per_category_limit and args.per_category_limit > 0:
        capped: list[dict[str, Any]] = []
        seen_per_cat: dict[str, int] = {}
        for s in scenarios:
            c = s["category"]
            if seen_per_cat.get(c, 0) < args.per_category_limit:
                capped.append(s)
                seen_per_cat[c] = seen_per_cat.get(c, 0) + 1
        scenarios = capped

    chain = VietLaborRAGChain(
        hybrid_retriever=DeferredHybridRetriever(lambda: HybridGraphRetriever(index_version="v3"))
    )
    service = ChatService(chain, cache_namespace="independent-benchmark-eval")
    corpus_path = Path(chain.context_builder.corpus_path)
    corpus = {
        r["chunk_id"]: r
        for r in (json.loads(line) for line in corpus_path.read_text(encoding="utf-8").splitlines() if line.strip())
    }

    report: dict[str, Any] = {
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "benchmark_manifest": manifest,
        "corpus_sha256": hashlib.sha256(corpus_path.read_bytes()).hexdigest(),
        "serving_model": os.environ.get("OLLAMA_MODEL", "qwen2.5:7b-instruct-q4_0"),
        "expert_review_complete": False,
        "selected_scenario_count": len(scenarios),
        "per_category_limit": args.per_category_limit,
        "results": [],
        "complete": False,
    }

    output_path = start_report(args.output, report)
    print(f"Report: {output_path}", flush=True)
    for row in scenarios:
        chain.memory.clear()
        t0 = time.monotonic()
        try:
            payload = service.ask(row["question"], update_memory=False, bypass_cache=True)
            scored = score_independent_scenario(row, payload, corpus, evidence_builder=chain.context_builder)
            scored["model_unavailable"] = payload.get("abstain_reason") == "Local model unavailable"
            if scored["model_unavailable"]:
                scored["all_axes_pass"] = False
            scored["answer"] = payload.get("answer") or ""
            scored["answer_preview"] = scored["answer"][:600]
            scored["needs_clarification"] = bool(payload.get("needs_clarification"))
            scored["clarification_question"] = payload.get("clarification_question")
        except Exception as exc:
            scored = {
                "id": row["id"],
                "category": row["category"],
                "subcategory": row["subcategory"],
                "question": row["question"],
                "axes": dict.fromkeys(AXES, False),
                "axes_applicable": dict.fromkeys(AXES, True),
                "all_axes_pass": False,
                "error": repr(exc),
            }
        scored["seconds"] = round(time.monotonic() - t0, 3)
        report["results"].append(scored)
        write_checkpoint(output_path, report)
        print(
            f"EVAL {row['id']} [{'PASS' if scored['all_axes_pass'] else 'FAIL'}] ({scored['seconds']}s)",
            flush=True,
        )

    report["summary"] = aggregate_independent_scores(report["results"])
    report["complete"] = True
    report["completed_at_utc"] = datetime.now(timezone.utc).isoformat()
    write_checkpoint(output_path, report)
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
