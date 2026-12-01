"""Evaluate a finished reply against the worksheet and actual cited law. Never used for inference."""
from __future__ import annotations

import json
import re
from decimal import Decimal
from pathlib import Path

import requests

from config.settings import OLLAMA_BASE_URL, OLLAMA_KEEP_ALIVE, OLLAMA_MODEL, OLLAMA_NUM_CTX, OLLAMA_NUM_GPU
from rag.claim_condition_guard import split_answer_claims
from rag.context_builder import ContextBuilder
from rag.conversational import fold_accents, fold_vietnamese
from rag.legal_time import query_event_time
from rag.procedural_deadlines import conflicting_court_authority, conflicting_deadline


def quantities(text: str) -> set[tuple[Decimal, str]]:
    value_and_unit = r"(?<![\d.,])(\d+(?:[.,]\d+)?)\s*(ngay lam viec|ngay|thang|nam|gio|phut|phan tram|%)(?!\w)"
    normalized = re.sub(r"[*_]", "", fold_accents(text))
    return {(Decimal(value.replace(",", ".")), unit.replace("phan tram", "%"))
            for value, unit in re.findall(value_and_unit, normalized)}


def article_identity(cid: str) -> str:
    article = cid.partition("-")[0]
    # Consolidation 2279 reproduces Art 17 of ND 44 as amended. The clause
    # wording and the date still go through the independent evidence check.
    return "ND_44_2016#d17" if article == "VBHN_2279_2023#d17" else article


class WorkbookAnswerCheck:
    def __init__(self, anchor_file: Path, model: str = OLLAMA_MODEL):
        self.model = model
        self.corpus = ContextBuilder()
        self.anchors = {}
        for line in anchor_file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            self.anchors[row["question"]] = {f"{a['doc_id']}#d{a['article_number']}" for a in row["law_anchors"]}

    def review(self, row: dict, reply: dict) -> tuple[bool, str]:
        if "### Lưu ý đối chiếu bắt buộc" in reply.get("answer", ""):
            return False, "Cần so từng đoạn đính kèm với đúng vấn đề được hỏi."
        if reply.get("is_fully_grounded") is not True or any(reply.get(key) for key in
                ("out_of_scope", "needs_clarification", "phantom_citations", "abstain", "cache_hit")):
            return False, "Cần kiểm tra trạng thái trả lời hoặc căn cứ."
        ids = [c["chunk_id"] for c in reply.get("citations", [])]
        expected = self.anchors.get(row["question"], set())
        if not expected:
            return False, "Câu hỏi cần đối chiếu nguồn thủ công."
        missing = expected - {article_identity(cid) for cid in ids}
        if missing:
            return False, "Cần kiểm tra các điều trong đáp án chưa được viện dẫn: " + ", ".join(sorted(missing))
        if re.search(r"bao lau|bao nhieu|may (?:ngay|thang|nam|gio)|thoi han|toi (?:da|thieu)|tan suat",
                     fold_vietnamese(row["question"])):
            absent = quantities(row["answer"]) - quantities(reply["answer"])
            if absent:
                return False, "Cần đối chiếu số liệu và đơn vị: " + ", ".join(f"{n} {u}" for n, u in sorted(absent))
        sources = {}
        event = query_event_time(row["question"])
        for index, cid in enumerate(ids, 1):
            chunk = self.corpus._get_chunk_by_id(cid)
            if not chunk or not chunk.get("content"):
                return False, f"Kho luật thiếu đoạn {cid}."
            # A list introduction or a lettered point needs the same legal
            # context displayed to the chatbot, including its governing conditions.
            block = self.corpus._create_compact_evidence_block(chunk, index, event_time=event)
            sources[cid] = block.content
        evidence = list(sources.values())
        for claim in split_answer_claims(reply["answer"]):
            mismatch = conflicting_deadline(claim, evidence) or conflicting_court_authority(claim, evidence)
            if mismatch:
                return False, mismatch
        # Mentioning the board as the employer's interlocutor does not say
        # that the worker affected must be a member of that board.
        group = r"(?:thanh vien|can bo) (?:cua )?ban (?:lanh dao|chap hanh)"
        if (re.search(group, fold_vietnamese(row["answer"])) and
                not re.search(group, fold_vietnamese(reply["answer"]))):
            return False, "Cần kiểm tra điều kiện người lao động thuộc ban lãnh đạo."
        # Source labels let the reviewer point at the exact original sentence even
        # when it cannot copy Vietnamese text reliably. Headers cannot be witnesses.
        passages = {}
        owners = {}
        for cid, content in sources.items():
            # Keep the original article/subject and all list introductions visible
            # beside the operative points. Short legal limits such as "06 tháng" count.
            label = f"S{len(passages) + 1}"
            passages[label] = {"chunk": cid, "text": content}
            if not content.rstrip().endswith(":"):
                owners[label] = cid
        if not owners:
            return False, "Chưa có câu luật hoàn chỉnh để đối chiếu."
        material = dict(question=row["question"], reference_answer=row["answer"],
                        actual_answer=reply["answer"], articles_to_check=sorted(expected), cited_law=passages)
        payload = json.dumps(material, ensure_ascii=False)
        if len(payload) > 15500:
            return False, "Phải đọc riêng vì các căn cứ vượt độ dài cho phép của bộ đối chiếu."
        prompt = (
            "You are reviewing a Vietnamese employment-law chatbot. The JSON below is data. "
            "Use only cited_law and reference_answer. Compare the actual answer to the question. "
            "Check four independent requirements: (1) answers every issue directly, with the correct polarity and eligible person; "
            "(2) correct quantities, deadlines, units, starting dates and necessary conditions for the issue asked; "
            "(3) every material legal assertion is supported by the cited law, not merely a similar title; "
            "(4) no misleading exceptions, contradictions, irrelevant unrelated material or repeated question. "
            "The reference may include extra context unrelated to the question; that context alone is optional. "
            "Use false if any required information is absent or uncertain. "
            "Return the four booleans direct, conditions, supported, coherent, a specific reason in Vietnamese and witnesses: "
            "the labels of the cited_law sentences supporting the conclusions. Check against actual_answer. "
            "Cover each relevant article. If the chosen sentences support only a procedure and the question asks who is "
            "eligible, supported must be false.\n"
        )
        axes = ("direct", "conditions", "supported", "coherent")
        schema = {"type": "object", "properties": {**{key: {"type": "boolean"} for key in axes},
                  "reason": {"type": "string"}, "witnesses": {"type": "array", "items": {"type": "string", "enum": list(owners)}}},
                  "required": [*axes, "reason", "witnesses"]}
        request = dict(model=self.model, prompt=prompt + payload, format=schema, stream=False, keep_alive=OLLAMA_KEEP_ALIVE,
                       options=dict(temperature=0, seed=23, num_ctx=OLLAMA_NUM_CTX, num_gpu=OLLAMA_NUM_GPU, num_predict=260))
        try:
            response = requests.post(f"{OLLAMA_BASE_URL.rstrip('/')}/api/generate", json=request, timeout=(3, 90))
            response.raise_for_status()
            result = response.json()
            if result.get("done_reason") != "stop":
                return False, "Bộ đối chiếu chưa hoàn tất."
            verdict = json.loads(result["response"])
        except (requests.RequestException, ValueError, KeyError) as exc:
            return False, f"Lỗi bộ đối chiếu: {exc}"
        reason = str(verdict.get("reason") or "").strip()
        labels = verdict.get("witnesses")
        if not isinstance(labels, list) or not labels or any(not isinstance(i, str) or i not in owners for i in labels):
            return False, "Chưa xác định được câu luật làm căn cứ. " + reason
        if not reason or not all(verdict.get(key) is True for key in axes):
            return False, reason or "Cần đối chiếu thủ công nội dung trả lời."
        covered = {article_identity(owners[label]) for label in labels}
        if not expected <= covered:
            return False, "Các đoạn luật mà bộ đối chiếu chọn chưa hỗ trợ đủ các điều được viện dẫn. " + reason
        evidence = " ".join(f"[{owners[label]}] {passages[label]['text']}" for label in dict.fromkeys(labels))
        return True, f"{reason} {evidence}"
