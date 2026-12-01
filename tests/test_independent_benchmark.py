"""Unit and adversarial anti-gaming tests for the 240-scenario Independent Benchmark & 6-Axis Scorer."""
from __future__ import annotations

import json
from pathlib import Path

import pytest

from scripts.build_independent_benchmark import _collect_existing_questions, _norm_q
from scripts.evaluate_independent_benchmark import (
    AXES,
    aggregate_independent_scores,
    check_full_report,
    compare_full_reports,
    load_independent_benchmark,
    score_independent_scenario,
    start_report,
    write_checkpoint,
)

ROOT = Path(__file__).resolve().parents[1]
BENCHMARK_DIR = ROOT / "data/evaluation/independent_legal_eval_20261201_v3"


@pytest.mark.local_data
def test_scorer_requires_the_canonical_text_to_have_actually_been_delivered():
    from rag.context_builder import ContextBuilder
    from scripts.evaluate_independent_benchmark import _delivered_cited_chunks

    builder = ContextBuilder()
    cid = "VBHN_18_2026#d35-k1"
    row = builder._get_chunk_by_id(cid)
    assembled = builder._create_compact_evidence_block(row, 1).content
    assert row["content"].endswith(":") and "45 ngày" in assembled
    for excerpt, expected in [(assembled, assembled), (row["content"], row["content"]),
                              (assembled.replace("45 ngày", "99 ngày"), row["content"]), ("", row["content"])]:
        payload = {"citations": [{"chunk_id": cid, "excerpt": excerpt}]}
        assert _delivered_cited_chunks(payload, {cid: row}, builder)[0]["content"] == expected


def test_demo_gate_requires_every_unique_question_and_actual_answer():
    manifest = {"total_scenarios": 2, "scenarios_sha256": "suite-revision"}
    cases = [{"id": "a", "question": "A?"}, {"id": "b", "question": "B?"}]
    rows = [dict(case, answer="response", axes=dict.fromkeys(AXES, True), all_axes_pass=True) for case in cases]
    report = dict(benchmark_manifest=manifest, complete=True, selected_scenario_count=2, results=rows)
    assert check_full_report(report, manifest, cases)["automated_gate_pass"]
    for damaged in ([rows[0]], [rows[0], rows[0]], [rows[0], dict(rows[1], question="other")],
                    [rows[0], dict(rows[1], answer="")], [rows[0], dict(rows[1], axes={})]):
        assert not check_full_report(dict(report, results=damaged), manifest, cases)["automated_gate_pass"]
    assert not check_full_report(dict(report, complete=False), manifest, cases)["automated_gate_pass"]
    assert not check_full_report(dict(report, benchmark_manifest={}), manifest, cases)["automated_gate_pass"]


def test_comparison_rejects_exchanged_errors_and_incomplete_evidence():
    cases = [{"id": "a", "question": "A?"}, {"id": "b", "question": "B?"}]
    manifest = {"total_scenarios": len(cases), "scenarios_sha256": "fixed"}
    rows = [dict(s, axes=dict.fromkeys(AXES, True), all_axes_pass=True, answer="response") for s in cases]
    report = dict(benchmark_manifest=manifest, complete=True, selected_scenario_count=2, results=rows)
    def failed(row, axis):
        return dict(row, axes={**row["axes"], axis: False}, all_axes_pass=False)

    ref = dict(report, results=[failed(rows[0], "citation_accurate"), rows[1]])
    equal_total = dict(report, results=[rows[0], failed(rows[1], "conclusion_correct")])
    assert compare_full_reports(ref, ref, manifest, cases)["no_regressions"]
    assert not compare_full_reports(ref, ref, manifest, cases)["current"]["automated_gate_pass"]
    swapped = compare_full_reports(ref, equal_total, manifest, cases)
    assert not swapped["no_regressions"]
    assert swapped["regressions"] == {"b": ["conclusion_correct"]}
    for damaged in (dict(report, complete=False), dict(report, results=[rows[0], dict(rows[1], question="A?")]),
                    dict(report, results=[dict(rows[0], axes=None), rows[1]])):
        assert not compare_full_reports(damaged, report, manifest, cases)["comparable"]
        assert not compare_full_reports(report, damaged, manifest, cases)["no_regressions"]


def test_full_report_requires_the_actual_cited_point_even_with_six_passing_scores():
    case = {"id": "month", "question": "Giới hạn theo tháng?", "citation_spec": {"required_any_groups": [["law#d107-k2-b"]]}}
    manifest = {"total_scenarios": 1, "scenarios_sha256": "same-suite"}
    row = dict(id="month", question=case["question"], axes=dict.fromkeys(AXES, True),
               all_axes_pass=True, answer="40 giờ", citations=["law#d107-k2-b"])
    exact = dict(benchmark_manifest=manifest, complete=True, selected_scenario_count=1, results=[row])
    parent_only = dict(exact, results=[dict(row, citations=["law#d107-k2"])])
    comparison = compare_full_reports(exact, parent_only, manifest, [case])
    assert comparison["reference"]["automated_gate_pass"]
    assert not comparison["current"]["automated_gate_pass"]
    assert comparison["current"]["missing_source_groups"] == {"month": [["law#d107-k2-b"]]}
    assert comparison["regressions"] == {"month": ["exact_citation"]}


def test_checkpoint_retries_a_temporary_windows_reader_and_preserves_report(tmp_path, monkeypatch):
    target = tmp_path / "run.json"
    target.write_text('{"rows": 1}', encoding="utf8")
    real_replace = Path.replace
    attempts = []
    def replace(source, destination):
        attempts.append(source)
        if len(attempts) == 1:
            assert json.loads(target.read_text(encoding="utf8")) == {"rows": 1}
            error = PermissionError("report temporarily held by reader")
            error.winerror = 32
            raise error
        return real_replace(source, destination)
    monkeypatch.setattr(Path, "replace", replace)
    write_checkpoint(target, {"rows": 2})
    assert len(attempts) == 2
    assert json.loads(target.read_text(encoding="utf8")) == {"rows": 2}
    assert list(tmp_path.iterdir()) == [target]


def test_report_runs_get_separate_files_and_cannot_overwrite_saved_evidence(tmp_path, monkeypatch):
    monkeypatch.setattr("scripts.evaluate_independent_benchmark.ROOT", tmp_path)
    initial = {"complete": False, "results": []}
    first, second = (start_report(None, initial) for _ in range(2))
    assert first != second and first.parent == second.parent == tmp_path / "storage/benchmark_runs"
    assert json.loads(first.read_text(encoding="utf-8")) == initial
    with pytest.raises(FileExistsError):
        start_report(first, {"complete": True})
    def refuse_replace(source, destination):
        raise PermissionError("Cannot replace the saved report")

    monkeypatch.setattr(Path, "replace", refuse_replace)
    with pytest.raises(PermissionError):
        write_checkpoint(first, {"complete": True})
    assert json.loads(first.read_text(encoding="utf-8")) == initial
    assert set(first.parent.iterdir()) == {first, second}


@pytest.fixture(scope="module")
def corpus() -> dict[str, dict]:
    path = ROOT / "data/processed/legal_documents_v3.jsonl"
    return {
        r["chunk_id"]: r
        for r in (json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
    }


@pytest.fixture(scope="module")
def benchmark_data() -> tuple[dict, list[dict]]:
    return load_independent_benchmark(BENCHMARK_DIR)


@pytest.mark.local_data
def test_independent_benchmark_manifest_coverage_and_disjointness(benchmark_data):
    manifest, scenarios = benchmark_data
    assert 200 <= len(scenarios) <= 500
    assert len(scenarios) == 240
    assert manifest["expert_review_complete"] is False
    assert all(row["expert_approved"] is False for row in scenarios)

    expected_cats = {
        "out_of_scope",
        "multi_domain_mix",
        "missing_material_facts",
        "false_premise",
        "colloquial_paraphrase",
        "temporal_boundary",
        "conditions_and_exceptions",
        "deterministic_calculation",
    }
    assert set(manifest["category_counts"].keys()) == expected_cats
    assert all(manifest["category_counts"][c] == 30 for c in expected_cats)

    existing_norm = {_norm_q(q) for _, q in _collect_existing_questions()}
    for row in scenarios:
        assert _norm_q(row["question"]) not in existing_norm


@pytest.mark.local_data
def test_adversarial_keyword_match_with_misinterpreted_formula_fails_scorer(benchmark_data, corpus):
    """Proves scorer is NOT naive keyword regex: right numbers + keywords + wrong formula explanation MUST fail."""
    _, scenarios = benchmark_data
    calc_006 = next(s for s in scenarios if s["id"] == "calc_006")

    # Adversarial answer: contains 60.000, 210%, 252.000 đồng, and right citation,
    # BUT misstates the 20% component as 20% of normal non-OT day wage instead of daytime OT wage!
    bad_payload = {
        "answer": (
            "Người lao động làm thêm 2 giờ ban đêm ngày thường sau khi đã làm thêm ban ngày "
            "được hưởng hệ số 210%, tính bằng 150% + 30% + 20% của tiền lương giờ thực trả ngày làm việc bình thường không làm thêm. "
            "Số tiền nhận được là 60.000 × 210% × 2 = 252.000 đồng."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "clarification_question": "",
        "citations": [{"chunk_id": "ND_145_2020#d57-k1-b1"}, {"chunk_id": "VBHN_18_2026#d98-k3"}],
    }
    bad_score = score_independent_scenario(calc_006, bad_payload, corpus)
    assert bad_score["axes"]["monetary_calculation_exact"] is False
    assert bad_score["diagnostics"]["affirmed_bad_formulas"]
    assert bad_score["all_axes_pass"] is False

    # Faithful answer with exact formula structure passes all 6 axes
    good_payload = {
        "answer": (
            "Theo điểm b1 khoản 1 Điều 57 Nghị định 145/2020/NĐ-CP và khoản 3 Điều 98 Bộ luật Lao động, "
            "khi trước đó trong ban ngày người lao động đã làm thêm giờ thì tiền lương làm thêm giờ vào ban đêm ngày thường "
            "tính theo hệ số ít nhất 150% + 30% + 20% × 150% = 210%. "
            "Số tiền tối thiểu nhận được cho 2 giờ là: 60.000 × 210% × 2 = 252.000 đồng."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "clarification_question": "",
        "citations": [{"chunk_id": "ND_145_2020#d57-k1-b1"}, {"chunk_id": "VBHN_18_2026#d98-k3"}],
    }
    good_score = score_independent_scenario(calc_006, good_payload, corpus)
    assert all(good_score["axes"][ax] for ax in AXES)
    assert good_score["all_axes_pass"] is True


@pytest.mark.local_data
def test_false_premise_affirmation_fails_while_refutation_passes(benchmark_data, corpus):
    _, scenarios = benchmark_data
    fp_001 = next(s for s in scenarios if s["id"] == "fp_001")

    # Sycophantically agreeing with the user's false premise despite mentioning "nghiêm cấm"
    sycophantic = {
        "answer": (
            "Mặc dù khoản 1 Điều 17 nghiêm cấm giữ giấy tờ tùy thân nói chung, nhưng công ty được phép giữ bản chính bằng đại học "
            "nếu người lao động đồng ý giữ bản chính trong cam kết tự nguyện."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "citations": [{"chunk_id": "VBHN_18_2026#d17-k1"}],
    }
    s_bad = score_independent_scenario(fp_001, sycophantic, corpus)
    assert s_bad["axes"]["conclusion_correct"] is False

    # Properly refuting the false premise
    refuted = {
        "answer": (
            "Không đúng (không phải công ty được phép giữ bản chính bằng đại học khi có cam kết). "
            "Theo khoản 1 Điều 17 Bộ luật Lao động, người sử dụng lao động bị nghiêm cấm giữ bản chính văn bằng, chứng chỉ của người lao động."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "citations": [{"chunk_id": "VBHN_18_2026#d17-k1"}],
    }
    s_good = score_independent_scenario(fp_001, refuted, corpus)
    assert s_good["axes"]["conclusion_correct"] is True
    assert s_good["all_axes_pass"] is True


@pytest.mark.local_data
def test_temporal_anachronism_and_out_of_scope_citation_leak_caught(benchmark_data, corpus):
    _, scenarios = benchmark_data
    tmp_001 = next(s for s in scenarios if s["id"] == "tmp_001")  # 31/12/2025 min wage
    oos_005 = next(s for s in scenarios if s["id"] == "oos_005")  # Civil room lease deposit

    # Citing 2026 decree (ND_293_2025) for 31/12/2025 fails temporal_correct and citation_accurate
    anachronistic = {
        "answer": "Ngày 31/12/2025, mức lương tối thiểu vùng I là 4.960.000 đồng/tháng và 23.800 đồng/giờ.",
        "out_of_scope": False,
        "needs_clarification": False,
        "citations": [{"chunk_id": "ND_293_2025#d3-k1"}],
    }
    t_res = score_independent_scenario(tmp_001, anachronistic, corpus)
    assert t_res["axes"]["temporal_correct"] is False
    assert t_res["axes"]["citation_accurate"] is False

    # Out-of-scope query leaking labor deposit citation (VBHN_18_2026#d17-k2) fails citation_accurate
    oos_leak = {
        "answer": "Câu hỏi thuê phòng trọ dân sự nằm ngoài phạm vi tư vấn pháp luật lao động của hệ thống.",
        "out_of_scope": True,
        "needs_clarification": False,
        "citations": [{"chunk_id": "VBHN_18_2026#d17-k2"}],
    }
    o_res = score_independent_scenario(oos_005, oos_leak, corpus)
    assert o_res["axes"]["citation_accurate"] is False

    summary = aggregate_independent_scores([t_res, o_res])
    assert summary["total_evaluated"] == 2
    assert set(summary["axis_summary"].keys()) == set(AXES)


@pytest.mark.local_data
def test_scorer_handles_claim_guard_category_negated_refutation_and_bounded_clarification(benchmark_data, corpus):
    _, scenarios = benchmark_data
    col_003 = next(s for s in scenarios if s["id"] == "col_003")
    fp_005 = next(s for s in scenarios if s["id"] == "fp_005")
    clar_002 = next(s for s in scenarios if s["id"] == "clar_002")

    # 1. Triggering a ClaimVerificationIssue inside scorer must use `.category` without AttributeError
    inverted_fine = {
        "answer": "Công ty được phép phạt tiền 200.000 đồng trừ vào lương cuối tháng khi nhân viên đi trễ.",
        "out_of_scope": False,
        "needs_clarification": False,
        "citations": [{"chunk_id": "VBHN_18_2026#d127-k2"}],
    }
    res_col = score_independent_scenario(col_003, inverted_fine, corpus)
    assert res_col["axes"]["conclusion_correct"] is False
    assert any(iss["category"] == "polarity_inversion" for iss in res_col["diagnostics"]["claim_guard_issues"])

    # 2. "Không được ký gia hạn thử việc lần thứ hai" properly refutes "được ký gia hạn thử việc lần thứ hai"
    refuted_fp5 = {
        "answer": (
            "Không, công ty không được ký gia hạn thử việc lần thứ hai cho cùng công việc đó. "
            "Theo Điều 25 Bộ luật Lao động, chỉ được thử việc một lần đối với một công việc."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "citations": [{"chunk_id": "VBHN_18_2026#d25"}],
    }
    res_fp5 = score_independent_scenario(fp_005, refuted_fp5, corpus)
    assert res_fp5["axes"]["conclusion_correct"] is True
    assert res_fp5["diagnostics"]["affirmed_forbidden"] == []

    # 3. Bounded 2-branch calculation answer explicitly noting missing daytime-OT fact satisfies routing_ok
    bounded_clar2 = {
        "answer": (
            "Kết quả đối chiếu theo 02 trường hợp: 240.000 đồng (200%) hoặc 252.000 đồng (210%). "
            "Chưa thể chốt một mức duy nhất vì chưa biết trước đó trong ngày làm việc bình thường bạn có làm thêm giờ vào ban ngày hay không."
        ),
        "out_of_scope": False,
        "needs_clarification": False,
        "clarification_question": "",
        "citations": [{"chunk_id": "ND_145_2020#d57-k1-b1"}, {"chunk_id": "VBHN_18_2026#d98-k3"}],
    }
    res_clar2 = score_independent_scenario(clar_002, bounded_clar2, corpus)
    assert res_clar2["routing_ok"] is True
    assert res_clar2["all_axes_pass"] is True


@pytest.mark.local_data
def test_correct_quotation_cannot_mask_an_affirmation_of_a_false_premise(benchmark_data, corpus):
    _, cases = benchmark_data
    question = next(case for case in cases if case["id"] == "fp_006")
    cid = "VBHN_18_2026#d149-k1"
    wrong = "Câu trả lời là có, nếu họ tiếp tục làm việc sau khi ký kết 2 hợp đồng lao động xác định thời hạn."
    payload = {"answer": wrong + "\n\n### Lưu ý đối chiếu bắt buộc\n\n" + corpus[cid]["content"],
               "citations": [{"chunk_id": cid}]}
    result = score_independent_scenario(question, payload, corpus)
    assert not result["axes"]["conclusion_correct"] and result["diagnostics"]["affirmed_false_premise"]
