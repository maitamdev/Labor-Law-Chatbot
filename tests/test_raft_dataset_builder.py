# -*- coding: utf-8 -*-
"""Unit and integration tests for ``scripts/build_raft_dataset.py`` and Colab RAFT notebook."""
from __future__ import annotations

import ast
import json
import re
from pathlib import Path
from typing import Any

import jsonschema
import pytest

from config.settings import PROJECT_ROOT
from models.local_llm import LEGAL_ANSWER_JSON_SCHEMA
from rag.evidence_mapper import EvidenceMapper
from rag.output_validator import OutputValidator
from rag.prompts import SYSTEM_PROMPT
from scripts.build_raft_dataset import (
    STRICT_LEGAL_ANSWER_JSON_SCHEMA,
    CorpusIndex,
    build_raft_dataset,
    convert_prose_to_raft_citations,
    generate_false_premise_specs,
    generate_missing_input_clarification_specs,
    generate_out_of_scope_specs,
    main,
    parse_statutory_references,
    validate_assistant_json,
)


def _synthetic_corpus_chunks() -> list[dict[str, Any]]:
    """Compact multi-document legal corpus fixture for fast deterministic unit tests."""
    return [
        {
            "chunk_id": "VBHN_18_2026#d15-k1",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "15",
            "article_title": "Nguyên tắc giao kết hợp đồng lao động",
            "clause_number": "1",
            "point": "",
            "content": "1. Tự nguyện, bình đẳng, thiện chí, hợp tác và trung thực.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d17-k1",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "17",
            "article_title": "Hành vi người sử dụng lao động không được làm khi giao kết, thực hiện hợp đồng lao động",
            "clause_number": "1",
            "point": "",
            "content": "1. Giữ bản chính giấy tờ tùy thân, văn bằng, chứng chỉ của người lao động.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d17-k2",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "17",
            "article_title": "Hành vi người sử dụng lao động không được làm khi giao kết, thực hiện hợp đồng lao động",
            "clause_number": "2",
            "point": "",
            "content": "2. Yêu cầu người lao động phải thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác cho việc thực hiện hợp đồng lao động.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d25-k1",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "25",
            "article_title": "Thời gian thử việc",
            "clause_number": "1",
            "point": "",
            "content": "1. Không quá 180 ngày đối với công việc của người quản lý doanh nghiệp theo quy định của Luật Doanh nghiệp.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d26",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "26",
            "article_title": "Tiền lương thử việc",
            "clause_number": "",
            "point": "",
            "content": "Tiền lương của người lao động trong thời gian thử việc do hai bên thỏa thuận nhưng ít nhất phải bằng 85% mức lương của công việc đó.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d46-k1",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "46",
            "article_title": "Trợ cấp thôi việc",
            "clause_number": "1",
            "point": "",
            "content": "1. Khi hợp đồng lao động chấm dứt người sử dụng lao động có trách nhiệm trả trợ cấp thôi việc cho người lao động đã làm việc thường xuyên từ đủ 12 tháng trở lên, mỗi năm làm việc được trợ cấp một nửa tháng tiền lương.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d98-k1",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "98",
            "article_title": "Tiền lương làm thêm giờ, làm việc vào ban đêm",
            "clause_number": "1",
            "point": "",
            "content": "1. Người lao động làm thêm giờ được trả lương tính theo đơn giá tiền lương như sau: Vào ngày thường ít nhất bằng 150%; vào ngày nghỉ hằng tuần ít nhất bằng 200%; vào ngày nghỉ lễ, tết ít nhất bằng 300%.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "VBHN_18_2026#d127-k2",
            "doc_id": "VBHN_18_2026",
            "document_no": "18/VBHN-VPQH",
            "doc_title": "Văn bản hợp nhất 18/VBHN-VPQH - Bộ luật Lao động",
            "article_number": "127",
            "article_title": "Các hành vi bị nghiêm cấm khi xử lý kỷ luật lao động",
            "clause_number": "2",
            "point": "",
            "content": "2. Phạt tiền, cắt lương thay việc xử lý kỷ luật lao động.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "ND_293_2025#d3-k1",
            "doc_id": "ND_293_2025",
            "document_no": "293/2025/NĐ-CP",
            "doc_title": "Nghị định 293/2025/NĐ-CP - Quy định mức lương tối thiểu",
            "article_number": "3",
            "article_title": "Mức lương tối thiểu",
            "clause_number": "1",
            "point": "",
            "content": "1. Quy định mức lương tối thiểu tháng và mức lương tối thiểu giờ đối với người lao động làm việc cho người sử dụng lao động theo vùng I, II, III, IV.",
            "status": "CURRENT",
        },
        {
            "chunk_id": "ND_145_2020#d62-k2",
            "doc_id": "ND_145_2020",
            "document_no": "145/2020/NĐ-CP",
            "doc_title": "Nghị định 145/2020/NĐ-CP - Quy định chi tiết về điều kiện lao động và quan hệ lao động",
            "article_number": "62",
            "article_title": "Thông báo làm thêm giờ từ trên 200 giờ đến 300 giờ",
            "clause_number": "2",
            "point": "",
            "content": "2. Việc thông báo phải được thực hiện chậm nhất sau 15 ngày kể từ ngày thực hiện làm thêm giờ.",
            "status": "PARTIALLY_EFFECTIVE",
        },
        {
            "chunk_id": "ND_12_2022#d10-k1",
            "doc_id": "ND_12_2022",
            "document_no": "12/2022/NĐ-CP",
            "doc_title": "Nghị định 12/2022/NĐ-CP (Hết hiệu lực)",
            "article_number": "10",
            "article_title": "Vi phạm về thử việc",
            "clause_number": "1",
            "point": "",
            "content": "1. Phạt tiền từ 2.000.000 đồng đến 5.000.000 đồng đối với hành vi vi phạm.",
            "status": "REPEALED",
        },
    ]


def _synthetic_qa_rows() -> list[dict[str, Any]]:
    return [
        {
            "sheet_row": 15,
            "question": "Doanh nghiệp có được giữ bản chính bằng đại học của người lao động không?",
            "answer": 'Không. Khoản 1 Điều 17 Bộ luật Lao động 2019 cấm người sử dụng lao động giữ bản chính "văn bằng", chứng chỉ của người lao động.',
            "source": "Khoản 1 Điều 17 — Bộ luật Lao động số 45/2019/QH14 (VBHN số 18/VBHN-VPQH)\nhttps://vanban.chinhphu.vn/?docid=217002",
        },
        {
            "sheet_row": 16,
            "question": "Công ty yêu cầu ứng viên đặt cọc 20 triệu đồng để bảo đảm HĐLĐ có hợp pháp không?",
            "answer": "Không. Khoản 2 Điều 17 cấm yêu cầu người lao động thực hiện biện pháp bảo đảm bằng tiền hoặc tài sản khác cho việc thực hiện HĐLĐ.",
            "source": "Khoản 2 Điều 17 — Bộ luật Lao động số 45/2019/QH14 (VBHN số 18/VBHN-VPQH)",
        },
        {
            "sheet_row": 381,
            "question": "Thử việc giám đốc điều hành doanh nghiệp trong 150 ngày có vượt giới hạn không?",
            "answer": "Không vượt giới hạn nếu thuộc chức danh người quản lý doanh nghiệp theo Khoản 1 Điều 25 Bộ luật Lao động 2019 (tối đa 180 ngày).",
            "source": "Khoản 1 Điều 25 — Bộ luật Lao động số 45/2019/QH14 (VBHN số 18/VBHN-VPQH)",
        },
        {
            "sheet_row": 248,
            "question": "Thời hạn gửi thông báo tổ chức làm thêm giờ trên 200 đến 300 giờ trong năm là bao lâu?",
            "answer": "Phải gửi thông báo chậm nhất sau 15 ngày kể từ ngày thực hiện làm thêm theo Khoản 2 Điều 62 Nghị định 145/2020/NĐ-CP.",
            "source": "Khoản 2 Điều 62 — Nghị định số 145/2020/NĐ-CP",
        },
        {
            "sheet_row": 11,
            "question": "Nguyên tắc giao kết hợp đồng lao động tại khoản 1 gồm những gì?",
            "answer": "Khoản 1 Điều 15 Bộ luật Lao động quy định các bên giao kết trên cơ sở tự nguyện, bình đẳng, thiện chí, hợp tác và trung thực.",
            "source": "Khoản 1 Điều 15 — Bộ luật Lao động số 45/2019/QH14 (VBHN số 18/VBHN-VPQH)",
        },
        {
            "sheet_row": 236,
            "question": "Mức lương tối thiểu đối với người lao động làm việc theo HĐLĐ được phân theo mấy vùng?",
            "answer": "Khoản 1 Điều 3 Nghị định 293/2025/NĐ-CP quy định mức lương tối thiểu tháng và giờ theo 04 vùng (Vùng I, II, III, IV).",
            "source": "Khoản 1 Điều 3 — Nghị định số 293/2025/NĐ-CP",
        },
    ]


def test_raft_formatting_schema_and_shuffled_distractors() -> None:
    corpus_chunks = _synthetic_corpus_chunks()
    qa_rows = _synthetic_qa_rows()

    res = build_raft_dataset(
        corpus_path=None,
        qa_path=None,
        corpus_chunks=corpus_chunks,
        qa_rows=qa_rows,
        val_ratio=0.25,
        num_distractors=3,
        seed=42,
        include_synthetic_skills=True,
    )

    all_records = res.train_records + res.val_records
    assert len(all_records) >= len(qa_rows) + 10

    # Repealed ND_12_2022 must never appear in oracle or distractor chunks
    for rec in all_records:
        meta = rec["metadata"]
        for cid in meta["oracle_chunk_ids"] + meta["distractor_chunk_ids"]:
            assert not cid.startswith("ND_12_2022"), f"Repealed chunk leaked into RAFT context: {cid}"

    oracle_first_positions: list[str] = []
    validator = OutputValidator()

    for rec in all_records:
        msgs = rec["messages"]
        assert [m["role"] for m in msgs] == ["system", "user", "assistant"]
        assert msgs[0]["content"] == SYSTEM_PROMPT

        user_prompt = msgs[1]["content"]
        assert "[LEGAL_CONTEXT]" in user_prompt
        assert "[CÂU HỎI]" in user_prompt
        assert "[YÊU CẦU CUỐI]" in user_prompt

        meta = rec["metadata"]
        oracle_eids = set(meta["oracle_evidence_ids"])
        distractor_eids = set(meta["distractor_evidence_ids"])
        assert oracle_eids.isdisjoint(distractor_eids)

        context_eids = set(re.findall(r"^\[(E\d+)\]$", user_prompt, flags=re.MULTILINE))
        assert context_eids == (oracle_eids | distractor_eids)

        parsed = validate_assistant_json(
            msgs[2]["content"],
            available_eids=context_eids,
            oracle_eids=oracle_eids,
            distractor_eids=distractor_eids,
        )
        jsonschema.validate(instance=parsed, schema=LEGAL_ANSWER_JSON_SCHEMA)
        jsonschema.validate(instance=parsed, schema=STRICT_LEGAL_ANSWER_JSON_SCHEMA)

        # Compatibility with runtime OutputValidator
        legal_ans = validator.parse_llm_json(msgs[2]["content"])
        if not parsed["out_of_scope"]:
            assert not legal_ans.abstain
            if meta.get("clarification_basis") == "missing_user_inputs":
                assert legal_ans.needs_clarification
                assert not legal_ans.evidence_ids and parsed["findings"] == []
            else:
                assert set(legal_ans.evidence_ids) == oracle_eids
            assert set(legal_ans.evidence_ids).isdisjoint(distractor_eids)
            oracle_first_positions.append(meta["oracle_evidence_ids"][0])

    # Verify oracle [E#] positions are genuinely shuffled (not always E1)
    assert len(set(oracle_first_positions)) >= 2, f"Expected shuffled oracle positions, got {set(oracle_first_positions)}"


def test_three_critical_reasoning_skills_generated_and_valid() -> None:
    index = CorpusIndex(_synthetic_corpus_chunks())

    fp_specs = generate_false_premise_specs(index)
    clar_specs = generate_missing_input_clarification_specs(index)
    oos_specs = generate_out_of_scope_specs(index)

    assert len(fp_specs) >= 4
    assert len(clar_specs) >= 3
    assert len(oos_specs) >= 10

    res = build_raft_dataset(
        corpus_path=None,
        qa_path=None,
        corpus_chunks=_synthetic_corpus_chunks(),
        qa_rows=_synthetic_qa_rows(),
        val_ratio=0.25,
        num_distractors=3,
        seed=7,
        include_synthetic_skills=True,
    )
    by_cat: dict[str, list[dict[str, Any]]] = {}
    for rec in res.train_records + res.val_records:
        by_cat.setdefault(rec["category"], []).append(rec)

    # (a) False premise refutation
    assert "false_premise_refutation" in by_cat
    for rec in by_cat["false_premise_refutation"]:
        payload = json.loads(rec["messages"][2]["content"])
        assert payload["answer"].startswith("SAI.")
        assert payload["findings"][0]["conclusion"].startswith("SAI.")
        assert payload["needs_clarification"] is False
        assert payload["out_of_scope"] is False
        assert set(payload["findings"][0]["evidence_ids"]) == set(rec["metadata"]["oracle_evidence_ids"])

    # (b) Missing material calculation inputs -> needs_clarification=True
    assert "missing_input_clarification" in by_cat
    for rec in by_cat["missing_input_clarification"]:
        payload = json.loads(rec["messages"][2]["content"])
        assert payload["needs_clarification"] is True
        assert isinstance(payload["clarification_question"], str)
        assert len(payload["clarification_question"].strip()) >= 20
        assert payload["out_of_scope"] is False
        if rec["metadata"].get("clarification_basis") == "missing_user_inputs":
            assert payload["findings"] == []
            assert not re.findall(r"\[E\d+\]", payload["answer"])
        else:
            assert len(payload["findings"]) == 1

    # (c) Out-of-scope refusal -> out_of_scope=True, empty findings, zero distractor citations
    assert "out_of_scope_refusal" in by_cat
    oos_with_distractors = 0
    for rec in by_cat["out_of_scope_refusal"]:
        payload = json.loads(rec["messages"][2]["content"])
        assert payload["out_of_scope"] is True
        assert payload["needs_clarification"] is False
        assert payload["clarification_question"] is None
        assert payload["findings"] == []
        assert not re.findall(r"\[E\d+\]", payload["answer"])
        if rec["metadata"]["distractor_evidence_ids"]:
            oos_with_distractors += 1
    assert oos_with_distractors >= 5, "OOS examples should include distractor [E#] blocks to train distractor rejection"


def test_group_by_article_split_zero_leakage_and_determinism() -> None:
    corpus_chunks = _synthetic_corpus_chunks()
    qa_rows = _synthetic_qa_rows()

    run1 = build_raft_dataset(
        corpus_path=None,
        qa_path=None,
        corpus_chunks=corpus_chunks,
        qa_rows=qa_rows,
        val_ratio=0.25,
        num_distractors=3,
        seed=123,
        include_synthetic_skills=True,
    )
    run2 = build_raft_dataset(
        corpus_path=None,
        qa_path=None,
        corpus_chunks=corpus_chunks,
        qa_rows=qa_rows,
        val_ratio=0.25,
        num_distractors=3,
        seed=123,
        include_synthetic_skills=True,
    )

    assert run1.train_records == run2.train_records
    assert run1.val_records == run2.val_records

    train_primary = {r["metadata"]["primary_group"] for r in run1.train_records}
    val_primary = {r["metadata"]["primary_group"] for r in run1.val_records}
    assert train_primary and val_primary
    assert train_primary.isdisjoint(val_primary), f"Primary group leakage: {train_primary & val_primary}"

    train_oracle_arts = {art for r in run1.train_records for art in r["metadata"]["oracle_articles"]}
    val_oracle_arts = {art for r in run1.val_records for art in r["metadata"]["oracle_articles"]}
    assert train_oracle_arts.isdisjoint(val_oracle_arts), f"Oracle article leakage: {train_oracle_arts & val_oracle_arts}"

    # Notice rows 15 & 16 share primary group VBHN_18_2026#17 (plus 2 false-premise items on #17): all must stay together
    art17_splits = {
        r["metadata"]["split"]
        for r in (run1.train_records + run1.val_records)
        if r["metadata"]["primary_group"] == "VBHN_18_2026#17"
    }
    assert len(art17_splits) == 1


def test_benchmark_contamination_guard_blocks_scenarios_100(tmp_path: Path) -> None:
    forbidden_qa = tmp_path / "scenarios_100_2026-11-03.json"
    with pytest.raises(ValueError, match="Benchmark contamination guard"):
        build_raft_dataset(corpus_chunks=_synthetic_corpus_chunks(), qa_path=forbidden_qa)

    forbidden_out = tmp_path / "scenarios_100_leak"
    with pytest.raises(ValueError, match="Benchmark contamination guard"):
        build_raft_dataset(
            corpus_path=None,
            qa_path=None,
            corpus_chunks=_synthetic_corpus_chunks(),
            qa_rows=_synthetic_qa_rows(),
            output_dir=forbidden_out,
        )


def test_prose_citation_conversion_and_evidence_mapper_roundtrip() -> None:
    index = CorpusIndex(_synthetic_corpus_chunks())
    refs = parse_statutory_references(
        "Khoản 1 Điều 17; khoản 1 Điều 25 — Bộ luật Lao động số 45/2019/QH14 (VBHN số 18/VBHN-VPQH)",
        index,
    )
    assert [(r.doc_id, r.article_number, r.clauses) for r in refs] == [
        ("VBHN_18_2026", "17", ("1",)),
        ("VBHN_18_2026", "25", ("1",)),
    ]

    converted = convert_prose_to_raft_citations(
        'Theo Khoản 1 Điều 17 Bộ luật Lao động 2019, cấm giữ "văn bằng" bản chính.',
        oracle_eids=["E3"],
        article_to_eids={"17": ["E3"]},
    )
    assert "[E3]" in converted
    assert "Điều 17" not in converted
    assert '"' not in converted

    mapper = EvidenceMapper()
    mapper.register_blocks([index.format_evidence_block(_synthetic_corpus_chunks()[1], 3)])
    rendered = mapper.replace_evidence_tokens_in_text(converted)
    assert "Điều 17" in rendered
    assert "[E3]" not in rendered


def test_raft_outputs_pass_full_runtime_output_validator_gate() -> None:
    """Verifies RAFT assistant targets pass full OutputValidator.validate_and_format with 0 phantom citations."""
    corpus_chunks = _synthetic_corpus_chunks()
    index = CorpusIndex(corpus_chunks)
    validator = OutputValidator()

    res = build_raft_dataset(
        corpus_path=None,
        qa_path=None,
        corpus_chunks=corpus_chunks,
        qa_rows=_synthetic_qa_rows(),
        val_ratio=0.25,
        num_distractors=3,
        seed=42,
        include_synthetic_skills=True,
    )

    for rec in res.train_records + res.val_records:
        meta = rec["metadata"]
        user_prompt = rec["messages"][1]["content"]
        assistant_raw = rec["messages"][2]["content"]

        # Reconstruct exact EvidenceMapper registry from metadata order in user_prompt
        eid_to_cid: dict[str, str] = {}
        oracle_pairs = list(zip(meta["oracle_evidence_ids"], meta["oracle_chunk_ids"], strict=True))
        distractor_pairs = list(zip(meta["distractor_evidence_ids"], meta["distractor_chunk_ids"], strict=True))
        for eid, cid in oracle_pairs + distractor_pairs:
            eid_to_cid[eid] = cid

        blocks = []
        chunk_registry: dict[str, dict[str, Any]] = {}
        for eid_str in sorted(eid_to_cid, key=lambda s: int(s[1:])):
            cid = eid_to_cid[eid_str]
            chk = index.by_id[cid]
            idx_num = int(eid_str[1:])
            blk = index.format_evidence_block(chk, idx_num)
            blocks.append(blk)
            chunk_registry[cid] = {
                "chunk_id": cid,
                "evidence_id": eid_str,
                "doc_id": chk["doc_id"],
                "document_no": blk.document_no,
                "document_title": blk.document_title,
                "article_number": blk.article_number,
                "clause_number": blk.clause_number,
                "point": blk.point,
            }

        mapper = EvidenceMapper()
        mapper.register_blocks(blocks)
        legal_ans = validator.parse_llm_json(assistant_raw)
        validated = validator.validate_and_format(
            legal_answer=legal_ans,
            available_chunk_ids=set(chunk_registry),
            chunk_registry=chunk_registry,
            evidence_mapper=mapper,
        )
        assert validated.phantom_citations == [], f"Phantom citations in {rec['id']}: {validated.phantom_citations}"
        assert validated.rejected_chunk_ids == []
        assert validated.raw_evidence_validity == 1.0
        if rec["category"] == "out_of_scope_refusal":
            assert validated.abstain is True
            assert validated.cited_chunk_ids == []
        elif meta.get("clarification_basis") == "missing_user_inputs":
            assert validated.needs_clarification
            assert validated.cited_chunk_ids == []
            assert not validated.legal_findings
        else:
            assert validated.is_fully_grounded is True
            assert set(validated.cited_chunk_ids) == set(meta["oracle_chunk_ids"])
            assert set(validated.cited_chunk_ids).isdisjoint(set(meta["distractor_chunk_ids"]))
            assert user_prompt  # non-empty user turn


def test_cli_writes_train_val_and_manifest(tmp_path: Path) -> None:
    corpus_file = tmp_path / "mini_corpus.jsonl"
    qa_file = tmp_path / "mini_qa.jsonl"
    out_dir = tmp_path / "out_raft"

    corpus_file.write_text(
        "".join(json.dumps(ch, ensure_ascii=False) + "\n" for ch in _synthetic_corpus_chunks()),
        encoding="utf-8",
    )
    qa_file.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in _synthetic_qa_rows()),
        encoding="utf-8",
    )

    rc = main(
        [
            "--corpus",
            str(corpus_file),
            "--qa-file",
            str(qa_file),
            "--anchors-file",
            str(tmp_path / "nonexistent_anchors.jsonl"),
            "--output-dir",
            str(out_dir),
            "--val-ratio",
            "0.25",
            "--num-distractors",
            "2",
            "--seed",
            "99",
        ]
    )
    assert rc == 0
    assert (out_dir / "vietlabor_raft_train.jsonl").is_file()
    assert (out_dir / "vietlabor_raft_val.jsonl").is_file()
    manifest = json.loads((out_dir / "vietlabor_raft_manifest.json").read_text(encoding="utf-8"))
    assert manifest["primary_group_overlap"] == 0
    assert manifest["oracle_article_overlap"] == 0
    assert manifest["total_records"] == manifest["train_count"] + manifest["val_count"]


def test_production_corpus_dry_run_full_validation() -> None:
    corpus_path = PROJECT_ROOT / "data" / "processed" / "legal_documents_v3.jsonl"
    qa_path = PROJECT_ROOT / "data" / "evaluation" / "labor_qa_corrected.jsonl"
    if not corpus_path.is_file() or not qa_path.is_file():
        pytest.skip("Production corpus or QA bank not present")

    res = build_raft_dataset(
        corpus_path=corpus_path,
        qa_path=qa_path,
        output_dir=None,
        val_ratio=0.12,
        num_distractors=4,
        seed=42,
    )
    # Explicit source quarantine can reduce candidate counts; never reintroduce
    # excluded rows just to preserve a historical dataset-size threshold.
    qa_rows = [json.loads(line) for line in qa_path.read_text(encoding="utf-8").splitlines() if line]
    excluded_ids = {f"raft_national_qa_{row['sheet_row']}" for row in qa_rows
                    if row.get("training_eligible") is False}
    assert res.manifest["candidate_records"] > 0
    assert res.manifest["total_records"] + res.manifest["quarantined_count"] == res.manifest["candidate_records"]
    kept_ids = {record["id"] for record in res.train_records + res.val_records}
    assert not excluded_ids & kept_ids
    assert all(record["id"] not in kept_ids and record["reason"] for record in res.quarantine_records)
    assert res.manifest["primary_group_overlap"] == 0
    assert res.manifest["oracle_article_overlap"] == 0
    expected_cats = {
        "qa_grounded",
        "false_premise_refutation",
        "missing_input_clarification",
        "out_of_scope_refusal",
    }
    assert set(res.manifest["train_categories"]) == expected_cats
    assert set(res.manifest["val_categories"]) == expected_cats


@pytest.mark.local_data
def test_colab_notebook_valid_json_8192_eval_gate_and_modelfile() -> None:
    nb_path = PROJECT_ROOT / "data/training/VietLabor_SFT_Qwen25_Colab.ipynb"
    assert nb_path.is_file()

    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert isinstance(nb.get("cells"), list) and len(nb["cells"]) >= 12

    code_cells: list[str] = []
    for idx, cell in enumerate(nb["cells"]):
        assert cell["cell_type"] in {"markdown", "code"}
        assert isinstance(cell["source"], list)
        src = "".join(cell["source"])
        if cell["cell_type"] == "code":
            code_cells.append(src)
            # Strip IPython cell magics / shell lines and verify valid Python AST
            py_lines = [
                line
                for line in src.splitlines()
                if not line.lstrip().startswith(("!", "%"))
            ]
            py_src = "\n".join(py_lines).strip()
            if py_src:
                ast.parse(py_src, filename=f"VietLabor_SFT_Qwen25_Colab.ipynb#cell_{idx}")

    full_code = "\n\n".join(code_cells)
    # The notebook delegates GPU work to the same portable, unit-tested modules
    # shipped in the checksum-verified Colab bundle.
    assert "EXPECTED_PACKAGE_SHA256" in full_code
    assert "load_reviewed_splits" in full_code
    from scripts.package_lecturer_colab import CURRENT_NAMESPACE

    assert f"%run {CURRENT_NAMESPACE}/run_lecturer_sft.py" in full_code
    assert "build_raft_dataset(" not in full_code
    full_code += (PROJECT_ROOT / "scripts/run_lecturer_sft.py").read_text(encoding="utf-8")
    full_code += (PROJECT_ROOT / "scripts/raft_training_contract.py").read_text(encoding="utf-8")

    # 1. Context window fixed from 2048 -> 8192
    assert "max_seq_length = 8192" in full_code
    assert "max_seq_length = 2048" not in full_code

    # 2. Separate RAFT train.jsonl and val.jsonl + eval_dataset + save/eval strategy + QLoRA + response-only loss
    assert "vietlabor_raft_train.jsonl" in full_code
    assert "vietlabor_raft_val.jsonl" in full_code
    assert "vietlabor_sft_1000_chatml.jsonl" not in full_code
    assert "eval_dataset=eval_dataset" in full_code
    assert "load_best_model_at_end=True" in full_code
    assert "save_strategy=\"steps\"" in full_code
    assert "train_on_responses_only" in full_code
    assert "<|im_end|>" in full_code
    for proj in ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"):
        assert f'"{proj}"' in full_code

    # 3. Automated post-training validation gate + GGUF q4_k_m + runtime-aligned Modelfile
    assert "jsonschema.validate" in full_code
    assert "oracle_evidence_ids" in full_code
    assert "distractor_evidence_ids" in full_code
    assert "RAFT_QUALITY_GATE_PASSED" in full_code
    assert 'quantization_method="q4_k_m"' in full_code
    assert "PARAMETER num_ctx 8192" in full_code
    assert "PARAMETER num_predict 1800" in full_code
    assert "PARAMETER temperature 0" in full_code
    assert "PARAMETER top_p 0.9" in full_code
    assert "PARAMETER repeat_penalty 1.05" in full_code
