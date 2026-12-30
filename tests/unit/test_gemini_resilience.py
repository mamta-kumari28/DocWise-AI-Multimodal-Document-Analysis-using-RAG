"""Gemini error handling without network access or real credentials."""
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from docwise.generation.llm import GeminiFailure, GeminiProvider, LLMResponse, MockLLM
from docwise.pipeline.engine import DocWiseEngine
from docwise.storage.workspace import Workspace
from docwise.types import Chunk, RetrievedChunk


class ClientError(Exception):
    def __init__(self, code, detail):
        self.code = code
        super().__init__(f"{code} {detail} private-canary")


@pytest.fixture
def provider(monkeypatch):
    from google.genai import types

    monkeypatch.setattr("docwise.generation.llm._daily_usage", {})
    obj = GeminiProvider.__new__(GeminiProvider)
    obj._types = types
    obj.temperature, obj.max_output_tokens = 0.1, 512
    obj.attempts, obj.model = 0, "test-model"
    obj.client = SimpleNamespace(models=SimpleNamespace(generate_content=Mock()))
    return obj


@pytest.mark.parametrize("code,reason,category", [
    (400, "INVALID_ARGUMENT", "invalid_request"),
    (400, "API_KEY_INVALID", "authentication"),
    (401, "unauthorized", "authentication"),
    (403, "permission denied", "authentication"),
    (404, "model missing", "model"),
    (429, "GenerateRequestsPerDay", "quota"),
    (429, "per minute", "rate_limit"),
    (503, "server busy", "unavailable"),
    (504, "deadline", "timeout"),
    (None, "timed out", "timeout"),
])
def test_single_attempt_and_safe_diagnostic(provider, code, reason, category, caplog):
    send = provider.client.models.generate_content
    send.side_effect = ClientError(code, reason) if code else TimeoutError("private-canary")
    with pytest.raises(GeminiFailure) as error:
        provider.generate("secret prompt")
    assert (error.value.code, error.value.category) == (code, category)
    if category != "invalid_request":
        with pytest.raises(GeminiFailure):
            provider.generate("another prompt")
    assert send.call_count == provider.attempts == 1
    assert "private-canary" not in caplog.text + str(error.value)
    assert "secret prompt" not in caplog.text
    if code:
        assert f"HTTP {code}" in caplog.text


def pages():
    return [Chunk(str(i), "doc", "report.pdf", f"Tuition covers laboratory materials for the entire semester on page {i}.",
                  i, i, n_tokens=240) for i in range(1, 101)]


def test_short_summary_one_request(isolated_settings, monkeypatch):
    llm = MockLLM()
    llm.is_live = True
    llm.generate = Mock(return_value=LLMResponse("Tuition covers laboratory materials for the entire semester [p.1]"))
    engine = DocWiseEngine(Workspace(), llm)
    monkeypatch.setattr(engine.ws, "indexed_doc_ids", lambda: {"doc"})
    engine.ws.chunks["doc"] = pages()
    result = engine.summarize()
    assert llm.generate.call_count == 1
    prompt = llm.generate.call_args.args[0]
    assert all(f"[p.{i}]" in prompt for i in (1, 50, 100))
    assert prompt.count("[p.") <= 8
    assert result.citations[0].page_start == 1


@pytest.mark.parametrize("task", ["short", "detailed", "qa"])
def test_cited_fallback(isolated_settings, monkeypatch, provider, task):
    send = provider.client.models.generate_content
    send.side_effect = ClientError(429, "per day")
    engine = DocWiseEngine(Workspace(), provider)
    monkeypatch.setattr(engine.ws, "indexed_doc_ids", lambda: {"doc"})
    engine.ws.chunks["doc"] = pages()
    if task == "qa":
        hits = [RetrievedChunk(pages()[0], 1, 1)]
        monkeypatch.setattr(engine, "retrieve", lambda *a, **kw: (hits, {}))
        result = engine.ask("What does tuition cover?")
    else:
        result = engine.summarize(kind=task)
    assert send.call_count == 1
    assert len(result.warnings) == 1 and "Offline" in result.warnings[0]
    assert result.status == "answered" and "laboratory materials" in result.answer
    assert result.citations[0].page_start == 1 and "[S1]" in result.answer
    assert result.retrieval_debug["http_status"] == 429
    assert "private-canary" not in str(result.to_dict())


@pytest.mark.models
def test_reader_real_retrieval_and_sdk_error(isolated_settings, pdfs, provider, caplog):
    from google.genai.errors import ClientError as SDKClientError
    from docwise.pipeline.service import DocWiseService

    send = provider.client.models.generate_content
    send.side_effect = SDKClientError(429, {"error": {
        "code": 429, "status": "RESOURCE_EXHAUSTED", "message": "private-canary",
        "details": [{"quotaId": "GenerateRequestsPerDayPerProjectPerModel"}]}})
    svc = DocWiseService(Workspace(), provider)
    svc.upload(pdfs["education"].read_bytes(), "notes.pdf")
    assert not send.called
    answer = svc.chat("What is the scholarship eligibility?")
    summary = svc.chat("Give me a short summary of the selected documents.", action="summarize")
    assert send.call_count == 1
    for msg in [answer, summary]:
        assert msg["llm"]["live"] is False
        assert msg["retrieval_debug"]["provider_error"] == "quota"
        assert msg["status"] == "answered" and msg["citations"]
        assert msg["citations"][0]["filename"] == "notes.pdf"
        assert len(msg["warnings"]) == 1
        assert "private-canary" not in str(msg) + caplog.text
    assert "85 percent" in answer["answer"]


def test_retry_after_and_recovery(provider, monkeypatch):
    send = provider.client.models.generate_content
    error = ClientError(429, "minute limit")
    error.response = SimpleNamespace(headers={"Retry-After": "60"})
    send.side_effect = [error, SimpleNamespace(text="Recovered")]
    now = [100]
    monkeypatch.setattr("docwise.generation.llm.time.monotonic", lambda: now[0])
    with pytest.raises(GeminiFailure):
        provider.generate("first")
    now[0] += 45
    with pytest.raises(GeminiFailure):
        provider.generate("still cooling down")
    assert send.call_count == 1
    now[0] += 16
    assert provider.generate("new user request").text == "Recovered"
    assert send.call_count == 2
