import copy
import hashlib
import json

import pytest

from scripts.raft_training_contract import (
    aggregate_scores,
    audit_loss_masks,
    compare_scores,
    load_reviewed_splits,
    render_and_audit,
    score_prediction,
    training_record_fingerprint,
)


def record():
    target = {"answer": "Kết luận [E1] [E2]", "findings": [{"issue_id": "1", "issue": "Lương",
              "conclusion": "Kết luận [E1] [E2]", "evidence_ids": ["E1", "E2"]}],
              "out_of_scope": False, "needs_clarification": False, "clarification_question": None}
    return {"id": "example", "metadata": {"category": "qa_grounded", "split": "train",
            "oracle_evidence_ids": ["E1", "E2"], "distractor_evidence_ids": ["E3"],
            "oracle_articles": ["LAW#1"]}, "messages": [
                {"role": "system", "content": "system"}, {"role": "user", "content": "question"},
                {"role": "assistant", "content": json.dumps(target, ensure_ascii=False)}]}


def test_partial_oracle_and_unknown_citations_fail():
    row = record()
    assert score_prediction(row, row["messages"][-1]["content"])["all_checks"]
    partial = row["messages"][-1]["content"].replace("[E2]", "").replace(', "E2"', "")
    assert not score_prediction(row, partial)["exact_oracle_ids"]
    unknown = row["messages"][-1]["content"].replace("E2", "E99")
    score = score_prediction(row, unknown)
    assert score["unknown_ids"] == ["E99"]
    assert not score["citation_clean"]


def test_invalid_json_never_shrinks_metric_denominators():
    row = record()
    scores = [score_prediction(row, row["messages"][-1]["content"]), score_prediction(row, "broken")]
    result = aggregate_scores(scores)
    assert result["count"] == 2
    assert all(rate == .5 for rate in result["rates"].values())


def test_plain_clarification_does_not_reward_unrelated_legal_citations():
    row = record()
    row["metadata"]["clarification_basis"] = "missing_user_inputs"
    target = {"answer": "Bạn cần tính khoản tiền nào?", "findings": [],
              "needs_clarification": True, "clarification_question": "Vui lòng nêu tình huống và khoản tiền cần tính.",
              "out_of_scope": False}
    row["messages"][-1]["content"] = json.dumps(target)
    assert score_prediction(row, json.dumps(target))["all_checks"]
    assert score_prediction(row, json.dumps(target))["missing_oracle_ids"] == []
    target["answer"] += " [E1]"
    assert not score_prediction(row, json.dumps(target))["exact_oracle_ids"]
    target["answer"] = "Bạn cần tính khoản tiền nào?"
    del row["metadata"]["clarification_basis"]
    assert not score_prediction(row, json.dumps(target))["all_checks"]


def test_routing_error_blocks_even_with_correct_citations():
    row = record()
    answer = json.loads(row["messages"][-1]["content"])
    answer["out_of_scope"] = True
    assert not score_prediction(row, json.dumps(answer))["all_checks"]


def test_comparison_requires_same_rows_and_improvement():
    row = record()
    ok = score_prediction(row, row["messages"][-1]["content"])
    bad = score_prediction(row, "broken")
    assert not compare_scores([ok], [ok])["structural_gate_passed"]
    result = compare_scores([bad], [ok])
    assert result["structural_gate_passed"]
    assert not result["production_approved"]
    changed = dict(ok, id="different")
    with pytest.raises(ValueError, match="identical"):
        compare_scores([ok], [changed])


class Tokenizer:
    def apply_chat_template(self, messages, **kwargs):
        return messages[-1]["content"] + "<|im_end|>"

    def __call__(self, text, **kwargs):
        return {"input_ids": list(range(len(text))), "attention_mask": [1] * len(text)}

    def decode(self, ids, **kwargs):
        return "".join(chr(x) for x in ids)


def test_length_audit_checks_every_row_and_not_encoding_key_count():
    first = record()
    second = copy.deepcopy(first)
    second["id"] = "long"
    second["messages"][-1]["content"] = "x" * 9000
    with pytest.raises(ValueError, match="long"):
        render_and_audit([first, second], Tokenizer())


def test_all_loss_masks_preserve_full_json_target():
    row = record()
    ids = [ord(c) for c in row["messages"][-1]["content"]]
    good = {"input_ids": [88] + ids, "labels": [-100] + ids}
    audit_loss_masks([good], [row], Tokenizer())
    bad = {"input_ids": [88] + ids[:-1], "labels": [-100] + ids[:-1]}
    with pytest.raises(ValueError):
        audit_loss_masks([good, bad], [row, row], Tokenizer())


def test_qwen_mask_accepts_only_whitespace_after_supervised_eos():
    class QwenTokenizer(Tokenizer):
        eos_token_id = 151645
        pad_token_id = 151643

        def decode(self, ids, skip_special_tokens=False):
            return "".join(chr(x) for x in ids if not (skip_special_tokens and x == self.eos_token_id))

    row = record()
    tok = QwenTokenizer()
    response = [ord(c) for c in row["messages"][-1]["content"]] + [tok.eos_token_id]
    good = {"input_ids": [88] + response + [10], "labels": [-100] + response + [-100]}
    audit_loss_masks([good], [row], tok)
    for broken in (
        {**good, "labels": good["labels"][:-2] + [-100, -100]},
        {**good, "input_ids": good["input_ids"][:-1] + [ord("x")]},
        {**good, "labels": [-100] + response[:10] + [-100] + response[11:] + [-100]},
    ):
        with pytest.raises(ValueError):
            audit_loss_masks([broken], [row], tok)


def test_reviewed_loader_detects_hash_mismatch_and_secondary_article_leak(tmp_path):
    manifest = {"assessed_on": "2026-11-13", "corpus_sha256": "a" * 64}
    for split in ("train", "val"):
        row = record()
        row["id"] = split
        row["metadata"]["split"] = split
        row["metadata"]["oracle_articles"] = [f"LAW#{split}", "LAW#shared"]
        path = tmp_path / f"vietlabor_raft_{split}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        manifest[split + "_count"] = 1
        manifest[split + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError, match="leakage"):
        load_reviewed_splits(tmp_path)
    with (tmp_path / "vietlabor_raft_train.jsonl").open("a") as stream:
        stream.write(" ")
    with pytest.raises(ValueError, match="Checksum"):
        load_reviewed_splits(tmp_path)


def test_old_corpus_cannot_train_even_with_complete_fingerprinted_reviews(tmp_path):
    manifest = {"assessed_on": "2026-11-15", "corpus_sha256": "a" * 64,
                "source_corpus_current": False, "training_eligible": True, "semantic_review_complete": True}
    receipts = []
    for split in ("train", "val"):
        row = record()
        row["id"] = split
        row["metadata"].update(split=split, oracle_articles=[f"LAW#{split}"], oracle_chunk_ids=[f"LAW#{split}"])
        path = tmp_path / f"vietlabor_raft_{split}.jsonl"
        path.write_text(json.dumps(row) + "\n", encoding="utf-8")
        manifest[split + "_count"] = 1
        manifest[split + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        receipts.append({"id": split, "record_sha256": training_record_fingerprint(row),
                         "decision": "source_and_target_reviewed", "source_chunk_ids": [f"LAW#{split}"],
                         "reviewer": "test", "rationale": "Reviewed against frozen original source."})
    audit = tmp_path / "semantic_review.json"
    audit.write_text(json.dumps({"corpus_sha256": manifest["corpus_sha256"], "records": receipts}), encoding="utf-8")
    manifest["semantic_review_sha256"] = hashlib.sha256(audit.read_bytes()).hexdigest()
    path = tmp_path / "manifest.json"
    path.write_text(json.dumps(manifest), encoding="utf-8")
    load_reviewed_splits(tmp_path)
    with pytest.raises(ValueError, match="requires migration"):
        load_reviewed_splits(tmp_path, for_training=True)
    manifest["source_corpus_current"] = True
    path.write_text(json.dumps(manifest), encoding="utf-8")
    load_reviewed_splits(tmp_path, for_training=True)
