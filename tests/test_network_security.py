"""Exercise crawler/LLM boundaries without external services."""

from unittest.mock import MagicMock

import pytest
import requests

from law_crawler.vbpl_crawler import VBPLCrawler, build_resilient_session
from models import local_llm


@pytest.mark.parametrize("url", [
    "file:///private/models", "ftp://localhost", "http://user:secret@localhost",
    "http://localhost:99999", "http://localhost/?token=secret", "http://localhost/#part",
    "http://local host", "//localhost", None,
])
def test_ollama_rejects_invalid_endpoints_without_network(url, monkeypatch):
    monkeypatch.setattr(local_llm.requests, "get", lambda *a, **k: pytest.fail("Unexpected request"))
    assert not local_llm.check_ollama_health(url)["online"]
    with pytest.raises(ValueError):
        local_llm.LocalLLMManager(base_url=url)


@pytest.mark.parametrize("url", ["http://127.0.0.1:11434", "http://ollama:11434", "https://inference.example/proxy"])
def test_ollama_accepts_local_docker_and_configured_proxy(url):
    assert local_llm.LocalLLMManager(base_url=url + "/").base_url == url


def response(status=200, payload=None):
    result = MagicMock()
    result.__enter__.return_value = result
    result.status_code = status
    result.json.return_value = payload
    return result


def test_health_filters_malformed_model_entries_and_disables_redirects(monkeypatch):
    http = MagicMock(return_value=response(payload={"models": [
        {"name": "qwen2.5:7b"}, None, {}, {"name": 12}, {"name": ""},
    ]}))
    monkeypatch.setattr(local_llm.requests, "get", http)
    result = local_llm.check_ollama_health()
    assert result["online"] and result["models"] == ["qwen2.5:7b"]
    assert http.call_args.kwargs["allow_redirects"] is False
    assert http.call_args.kwargs["timeout"] == (2, 5)


@pytest.mark.parametrize("status,data", [(302, {}), (500, {}), (200, []), (200, {"models": "invalid"})])
def test_health_handles_redirects_and_bad_responses(monkeypatch, status, data):
    monkeypatch.setattr(local_llm.requests, "get", lambda *a, **k: response(status, data))
    assert not local_llm.check_ollama_health()["online"]


def test_warmup_does_not_follow_redirects(monkeypatch):
    manager = local_llm.LocalLLMManager()
    monkeypatch.setattr(manager, "get_llm", lambda: None)
    http = MagicMock(return_value=response(status=302))
    monkeypatch.setattr(local_llm.requests, "post", http)
    assert manager.warm_up(timeout=3) is False
    assert http.call_args.kwargs["allow_redirects"] is False
    assert http.call_args.kwargs["json"]["stream"] is False


def test_crawler_rejects_plaintext_including_redirect_targets():
    with build_resilient_session() as session:
        with pytest.raises(requests.exceptions.InvalidSchema):
            session.get_adapter("http://vbpl.vn/path")
        assert session.get_adapter("https://vbpl.vn/path") is not None


@pytest.mark.parametrize("item_id", ["../outside", r"..\outside", "1&other=2", "１２３", "1" * 21, ""])
def test_crawler_rejects_path_or_query_injection_before_io(tmp_path, monkeypatch, item_id):
    outside = tmp_path / "outside.json"
    outside.write_text('{"private": true}', encoding="utf-8")
    crawler = VBPLCrawler(output_folder=tmp_path / "downloads")
    monkeypatch.setattr(crawler.session, "get", lambda *a, **k: pytest.fail("Unexpected request"))
    try:
        with pytest.raises(ValueError, match="ItemID"):
            crawler.crawl_document_by_id(item_id)
        assert outside.read_text(encoding="utf-8") == '{"private": true}'
        assert not list(crawler.output_folder.iterdir())
    finally:
        crawler.session.close()


def test_crawler_download_requires_valid_certificate(tmp_path, monkeypatch):
    crawler = VBPLCrawler(output_folder=tmp_path / "downloads")
    http = MagicMock(side_effect=requests.exceptions.SSLError("certificate failed"))
    monkeypatch.setattr(crawler.session, "get", http)
    try:
        assert crawler.session.verify is True
        assert crawler.crawl_document_by_id("146696") is None
        assert http.call_count == 1
        assert not list(crawler.output_folder.iterdir())
    finally:
        crawler.session.close()
