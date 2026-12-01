# -*- coding: utf-8 -*-
"""Operational resilience regression tests (Workstream 8):
- Live corpus & BM25 index update invalidating AnswerCache and reloading ContextBuilder
- Model tag switch & tag resolution invalidating/aligning AnswerCache
- Multi-turn conversation restoration, smalltalk filtering, and session reset isolation
- Ollama unreachable / missing-model fail-closed behavior
- Missing .env safe loopback defaults and zero tracked credential files
"""
from __future__ import annotations

import importlib
import json
import os
import subprocess
from pathlib import Path
from types import SimpleNamespace
from typing import Any, List

import pytest

from app import answer_cache
from app.chat_service import ChatService
from models.local_llm import LocalLLMManager, resolve_installed_model
from rag.context_builder import ContextBuilder


class _StubMemory:
    def __init__(self) -> None:
        self.history: List[Any] = []

    def add_turn(self, user_query: str, assistant_response: str) -> None:
        self.history.append((user_query, assistant_response))

    def clear(self) -> None:
        self.history.clear()


class _MutableService(ChatService):
    def __init__(self, builder: ContextBuilder, model_name: str = "qwen2.5:7b-instruct-q4_0") -> None:
        self.llm_manager = SimpleNamespace(model_name=model_name, base_url="http://127.0.0.1:11434")
        self.chain = SimpleNamespace(
            memory=_StubMemory(),
            context_builder=builder,
            llm_manager=self.llm_manager,
        )
        self.cache_namespace = "resilience-test"
        self.calls = 0
        self.next_answer = "Đáp án phiên bản 1."
        self.resolve_to_model: str | None = None

    def _ask_uncached(self, norm_q, update_memory, on_stage, on_token, attachment_context=None):
        self.calls += 1
        if self.resolve_to_model:
            self.llm_manager.model_name = self.resolve_to_model
        ans = self.next_answer
        if update_memory:
            self.chain.memory.add_turn(norm_q, ans)
        return {
            "answer": ans,
            "final_answer": ans,
            "is_fully_grounded": True,
            "needs_clarification": False,
            "unresolved_issue_ids": [],
            "citations": [{"chunk_id": "DOC_TEST#d1"}],
        }


@pytest.fixture(autouse=True)
def _clean_answer_cache(monkeypatch):
    monkeypatch.setenv("VIETLABOR_ANSWER_CACHE", "1")
    answer_cache.clear()
    yield
    answer_cache.clear()


def test_live_corpus_update_reloads_builder_and_invalidates_answer_cache(tmp_path: Path):
    corpus_file = tmp_path / "corpus.jsonl"
    row_v1 = {
        "chunk_id": "DOC_TEST#d1",
        "doc_id": "DOC_TEST",
        "article_number": "1",
        "content": "Nội dung điều 1 bản cũ.",
    }
    corpus_file.write_text(json.dumps(row_v1, ensure_ascii=False) + "\n", encoding="utf-8")

    builder = ContextBuilder(corpus_path=str(corpus_file))
    svc = _MutableService(builder)

    r1 = svc.ask("Quy định tại Điều 1 là gì?", update_memory=False)
    assert svc.calls == 1
    assert r1["cache_hit"] is False
    assert r1["answer"] == "Đáp án phiên bản 1."

    r2 = svc.ask("Quy định tại Điều 1 là gì?", update_memory=False)
    assert svc.calls == 1
    assert r2["cache_hit"] is True

    # Modify corpus on disk (different byte size + mtime) while service stays alive.
    row_v2 = {
        "chunk_id": "DOC_TEST#d1",
        "doc_id": "DOC_TEST",
        "article_number": "1",
        "content": "Nội dung điều 1 bản mới đã bổ sung phụ lục chi tiết.",
    }
    corpus_file.write_text(json.dumps(row_v2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.utime(corpus_file, ns=(corpus_file.stat().st_atime_ns, corpus_file.stat().st_mtime_ns + 5_000_000))
    svc.next_answer = "Đáp án phiên bản 2."

    r3 = svc.ask("Quy định tại Điều 1 là gì?", update_memory=False)
    assert svc.calls == 2
    assert r3["cache_hit"] is False
    assert r3["answer"] == "Đáp án phiên bản 2."
    assert "bản mới" in (builder._get_chunk_by_id("DOC_TEST#d1") or {}).get("content", "")


def test_model_switch_and_first_call_tag_resolution_align_cache(tmp_path: Path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps({"chunk_id": "DOC_TEST#d1", "doc_id": "DOC_TEST", "article_number": "1", "content": "A"}) + "\n",
        encoding="utf-8",
    )
    builder = ContextBuilder(corpus_path=str(corpus_file))
    svc = _MutableService(builder, model_name="qwen2.5:7b-instruct-q4_0")
    svc.resolve_to_model = "qwen2.5:7b-instruct"

    r1 = svc.ask("Thử việc tối đa bao lâu?", update_memory=False)
    assert svc.calls == 1
    assert r1["cache_hit"] is False
    assert svc.llm_manager.model_name == "qwen2.5:7b-instruct"

    # Subsequent call with already-resolved tag must hit cache cleanly.
    svc.resolve_to_model = None
    r2 = svc.ask("Thử việc tối đa bao lâu?", update_memory=False)
    assert svc.calls == 1
    assert r2["cache_hit"] is True

    # Switching model invalidates cache immediately.
    svc.llm_manager.model_name = "qwen2.5:7b-experimental-adapter"
    svc.next_answer = "Đáp án từ mô hình mới."
    r3 = svc.ask("Thử việc tối đa bao lâu?", update_memory=False)
    assert svc.calls == 2
    assert r3["cache_hit"] is False
    assert r3["answer"] == "Đáp án từ mô hình mới."


def test_multi_turn_restore_filters_smalltalk_and_reset_isolates_sessions(tmp_path: Path):
    corpus_file = tmp_path / "corpus.jsonl"
    corpus_file.write_text(
        json.dumps({"chunk_id": "DOC_TEST#d1", "doc_id": "DOC_TEST", "article_number": "1", "content": "A"}) + "\n",
        encoding="utf-8",
    )
    svc = _MutableService(ContextBuilder(corpus_path=str(corpus_file)))
    messages = [
        {"role": "user", "content": "Xin chào"},
        {"role": "assistant", "content": "Chào bạn!", "structured_data": {"is_smalltalk": True}},
        {"role": "user", "content": "Tôi ký hợp đồng lao động 24 tháng."},
        {"role": "assistant", "content": "Đã ghi nhận hợp đồng xác định thời hạn 24 tháng.", "structured_data": {}},
    ]
    svc.restore_conversation(messages)
    assert len(svc.chain.memory.history) == 1
    assert svc.chain.memory.history[0][0] == "Tôi ký hợp đồng lao động 24 tháng."

    # Because memory is non-empty, follow-up turns bypass first-turn cache.
    res_followup = svc.ask("Nghỉ việc cần báo trước bao nhiêu ngày?")
    assert res_followup["cache_hit"] is False
    assert svc.calls == 1

    svc.reset_conversation()
    assert svc.chain.memory.history == []


def test_ollama_offline_and_incompatible_model_fail_closed(monkeypatch):
    monkeypatch.setattr(
        "models.local_llm.check_ollama_health",
        lambda base_url: {"online": False, "base_url": base_url, "models": [], "error": "offline"},
    )
    mgr = LocalLLMManager(model_name="qwen2.5:7b-instruct-q4_0", base_url="http://127.0.0.1:11434")
    with pytest.raises(ConnectionError, match="not reachable"):
        mgr.get_llm()

    # Never silently substitute a coder model or wrong parameter size.
    assert resolve_installed_model("qwen2.5:7b-instruct-q4_0", ["qwen2.5-coder:7b", "qwen2.5:14b"]) is None

    monkeypatch.setattr(
        "models.local_llm.check_ollama_health",
        lambda base_url: {"online": True, "base_url": base_url, "models": ["qwen2.5-coder:7b"], "error": None},
    )
    mgr2 = LocalLLMManager(model_name="qwen2.5:7b-instruct-q4_0", base_url="http://127.0.0.1:11434")
    with pytest.raises(FileNotFoundError, match="not installed"):
        mgr2.get_llm()


def test_missing_env_uses_safe_loopback_defaults(monkeypatch):
    for var in (
        "VIETLABOR_HOST",
        "VIETLABOR_PORT",
        "OLLAMA_BASE_URL",
        "OLLAMA_MODEL",
        "NEO4J_PASSWORD",
        "NEO4J_ENABLED",
    ):
        monkeypatch.delenv(var, raising=False)
    import config.settings as settings_mod

    reloaded = importlib.reload(settings_mod)
    assert reloaded.APP_HOST == "127.0.0.1"
    assert reloaded.OLLAMA_BASE_URL == "http://127.0.0.1:11434"
    assert reloaded.OLLAMA_MODEL == "qwen2.5:7b-instruct-q4_0"
    assert reloaded.NEO4J_PASSWORD == ""
    assert reloaded.NEO4J_ENABLED is False


def test_private_config_is_not_tracked():
    project_root = Path(__file__).resolve().parents[1]
    if not (project_root / ".git").exists():
        pytest.skip("Checking tracked files requires a Git checkout")
    proc = subprocess.run(
        ["git", "ls-files"],
        cwd=str(project_root),
        capture_output=True,
        text=True,
        check=True,
    )
    tracked = {line.strip() for line in proc.stdout.splitlines() if line.strip()}
    forbidden = {
        p for p in tracked
        if Path(p).name == ".env"
        or (Path(p).name.startswith(".env.") and Path(p).name != ".env.example")
        or Path(p).name.lower() == "secrets.toml"
    }
    assert not forbidden, f"Tracked secret files found: {forbidden}"
