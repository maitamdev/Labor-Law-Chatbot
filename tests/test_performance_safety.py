"""Cache invalidation, data isolation and bounded admin rendering."""
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from app import answer_cache
from app.accounts import AccountError
from app.admin_service import AdminService
from tests.test_answer_cache import GROUNDED, _CountingService


@pytest.fixture(autouse=True)
def clean_cache(monkeypatch):
    monkeypatch.setenv("VIETLABOR_ANSWER_CACHE", "1")
    answer_cache.clear()
    yield
    answer_cache.clear()


def test_cache_corpus_revisions_do_not_share_answers():
    first = _CountingService(GROUNDED)
    first.chain.context_builder = SimpleNamespace(corpus_revision=("corpus", 1, 100))
    first.ask("Câu hỏi")
    second = _CountingService(GROUNDED)
    second.chain.context_builder = SimpleNamespace(corpus_revision=("corpus", 2, 100))
    second.ask("Câu hỏi")
    assert second.calls == 1


def test_cache_uses_the_selected_bm25_metadata_even_when_corpus_is_unchanged(tmp_path):
    active = tmp_path / "index_meta.json"
    active.write_text("{}", encoding="utf-8")
    service = _CountingService(GROUNDED)
    service.chain.bm25_retriever = SimpleNamespace(meta_file=active)
    service.ask("Câu hỏi")
    service.reset_conversation()
    assert service.ask("Câu hỏi")["cache_hit"]
    assert service.calls == 1
    active.write_text('{"revision": 2}', encoding="utf-8")
    service.reset_conversation()
    assert not service.ask("Câu hỏi")["cache_hit"]
    assert service.calls == 2


def test_answer_started_before_index_change_cannot_fill_the_new_cache(tmp_path, monkeypatch):
    active = tmp_path / "index_meta.json"
    active.write_text("{}", encoding="utf-8")
    service = _CountingService(GROUNDED)
    service.chain.bm25_retriever = SimpleNamespace(meta_file=active)
    compute = service._ask_uncached

    def activate_index_during_answer(*args, **kwargs):
        result = compute(*args, **kwargs)
        active.write_text('{"revision": 2}', encoding="utf-8")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(service, "_ask_uncached", activate_index_during_answer)
        service.ask("Câu hỏi")
    service.reset_conversation()
    assert not service.ask("Câu hỏi")["cache_hit"]
    assert service.calls == 2


def test_cache_changes_at_vietnam_calendar_day(monkeypatch):
    from datetime import date

    monkeypatch.setattr("app.chat_service.vietnam_today", lambda: date(2026, 6, 30))
    _CountingService(GROUNDED).ask("Quy định hiện nay")
    monkeypatch.setattr("app.chat_service.vietnam_today", lambda: date(2026, 7, 1))
    next_day = _CountingService(GROUNDED)
    next_day.ask("Quy định hiện nay")
    assert next_day.calls == 1


@pytest.mark.parametrize("operation", ["clear", "erase", "regenerate"])
def test_inflight_answer_cannot_repopulate_invalidated_cache(operation):
    token = answer_cache.generation()
    key = answer_cache.make_key("private", namespace="user", context="v1")
    if operation == "clear":
        answer_cache.clear()
    elif operation == "erase":
        answer_cache.clear_namespace("user")
    else:
        answer_cache.evict_question("private", namespace="user")
    answer_cache.put(key, GROUNDED, generation=token)
    assert answer_cache.get(key) is None


def test_regeneration_removes_all_corpus_variants_of_question():
    for version in ("old", "new"):
        answer_cache.put(answer_cache.make_key("q", "user", version), GROUNDED)
    answer_cache.put(answer_cache.make_key("q", "other-user", "new"), GROUNDED)
    answer_cache.evict_question("q", "user")
    assert answer_cache.size() == 1


def test_expired_entries_not_in_admin_counts(monkeypatch):
    monkeypatch.setattr(answer_cache.time, "monotonic", lambda: 1)
    answer_cache.put("key", GROUNDED)
    monkeypatch.setattr(answer_cache.time, "monotonic", lambda: 1 + answer_cache.TTL_SECONDS)
    assert answer_cache.stats()["entries"] == 0
    assert answer_cache.get("key") is None


def test_cache_parallel_mutation_is_bounded_and_private():
    def ask(index):
        key = answer_cache.make_key("question-" + str(index), str(index % 3))
        answer_cache.put(key, GROUNDED)
        result = answer_cache.get(key)
        if result:
            result["answer"] = "caller changed"
    with ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(ask, range(600)))
    stats = answer_cache.stats()
    assert stats["entries"] <= stats["capacity"]
    assert "question-" not in str(stats) and GROUNDED["answer"] not in str(stats)


def test_admin_cache_reset_rechecks_role():
    class Denied:
        def require_admin(self):
            raise AccountError("denied")
    answer_cache.put("keep", GROUNDED)
    with pytest.raises(AccountError):
        AdminService(Denied()).clear_answer_cache()
    assert answer_cache.get("keep")
    AdminService(SimpleNamespace(require_admin=lambda: None)).clear_answer_cache()
    assert answer_cache.size() == 0


def test_admin_detail_views_not_prerendered_quadratically(monkeypatch):
    from ui.components import account_portal as portal

    rendered = []
    monkeypatch.setattr(portal, "portal_markup", lambda **kwargs: rendered.append(kwargs) or "<div>page</div>")
    rows = [{"id": str(i)} for i in range(300)]
    views = portal.build_client_views("admin-dashboard", profile={"id": "admin", "role": "admin"},
                                      data={"profiles": rows, "legal_documents": rows, "feedback": rows})
    assert not rendered and views == {}
    views = portal.build_client_views("account-profile", profile={"id": "admin", "role": "admin"})
    assert set(views) == {"account-profile", "account-password"}
    assert all("data" not in call for call in rendered)


@pytest.mark.local_data
def test_qa_anchors_reuse_the_canonical_corpus_snapshot():
    from rag.context_builder import ContextBuilder
    from rag.qa_anchor import QuestionLawAnchorIndex

    builder = ContextBuilder()
    anchors = QuestionLawAnchorIndex()
    anchors._load()
    assert anchors._by_id is builder._corpus_cache["by_id"]


def test_deferred_retriever_reports_live_fallback_without_loading():
    from rag.deferred_retriever import DeferredHybridRetriever

    backend = SimpleNamespace(dense_ready=False, graph_available=True, retrieve=lambda *a, **kw: [])
    calls = []
    deferred = DeferredHybridRetriever(lambda: calls.append(1) or backend)
    assert not deferred.dense_ready and not deferred.graph_available and not calls
    deferred.retrieve("query")
    assert not deferred.dense_ready and deferred.graph_available and calls == [1]


def test_admin_health_uses_active_generation_and_compatible_model(monkeypatch, tmp_path):
    import app.admin_jobs as jobs
    import scripts.health_check as checks

    observed = []
    monkeypatch.setattr(jobs, "active_index", lambda: {"root": tmp_path, "version": "test-generation"})
    monkeypatch.setattr(checks, "run_health_checks", lambda root: observed.append(root) or
                        {"corpus_chunks": 7, "bm25_chunks": 7, "chroma_chunks": 6, "index_counts_match": False,
                         "corpus_error": "private/path"})
    response = SimpleNamespace(raise_for_status=lambda: None, json=lambda: {"models": [{"name": "qwen2.5:7b"}]})
    monkeypatch.setattr(jobs.requests, "get", lambda *a, **kw: response)
    report = jobs.health()
    assert report["ollama"] == "ready" and report["model"] == "qwen2.5:7b"
    assert observed == [tmp_path] and not report["indexes"]["index_counts_match"]
    assert "private/path" not in str(report)
