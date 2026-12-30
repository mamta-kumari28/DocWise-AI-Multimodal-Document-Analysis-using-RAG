"""LLM provider interface.

* ``GeminiProvider`` – official ``google-genai`` SDK, multimodal (text + PNG page images),
  single attempt with a failure cooldown, request timeout, token-usage accounting.
* ``MockLLM`` – deterministic offline provider for tests. It can be scripted with canned
  responses; by default it answers *extractively* (copies the best-matching evidence sentence
  and cites it). It is NOT a language model and its outputs must never be reported as
  Gemini results.

Add a new provider by subclassing ``LLMProvider`` and registering it in ``get_llm``.
"""
from __future__ import annotations

import json
import logging
import os
import threading
from datetime import datetime, timezone
import re
import time
from dataclasses import dataclass, field
from typing import Optional

from docwise.config import get_settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    pass


class GeminiFailure(LLMError):
    """Only allowlisted descriptions may reach logs, traces or the UI."""

    def __init__(self, code, category, message):
        self.code = code
        self.category = category
        self.message = message
        status = f" (HTTP {code})" if code else ""
        super().__init__(f"Gemini{status} {message}")


def classify_failure(exc):
    response = getattr(exc, "response", None)
    code = getattr(exc, "code", None) or getattr(response, "status_code", None) or getattr(exc, "status_code", None)
    detail = f"{exc} {getattr(exc, 'status', '')} {getattr(exc, 'details', '')}".lower()
    if not str(code).isdigit():
        match = re.match(r"([45]\d\d)\b", detail)
        code = match[1] if match else None
    code = int(code) if code else None
    if code in (401, 403) or any(tag in detail for tag in (
            "api_key_invalid", "api_key_expired", "api key not valid", "api key expired")):
        return GeminiFailure(code, "authentication", "denied access. Check the API key and project permissions.")
    if code == 404:
        return GeminiFailure(code, "model", "could not find the configured model. Check the model ID and API version.")
    if code == 429 or "resource_exhausted" in detail:
        if any(x in detail for x in ("perday", "per day", "daily", "limit: 0", "billing", "quota exhausted")):
            return GeminiFailure(code, "quota", "quota is exhausted. Check the project limits before retrying.")
        return GeminiFailure(code, "rate_limit", "request limit reached. Wait before retrying or check project quota.")
    if code in (408, 504) or "timeout" in type(exc).__name__.lower() or "timed out" in detail:
        return GeminiFailure(code, "timeout", "timed out. Try again later.")
    if code and 400 <= code < 500:
        return GeminiFailure(code, "invalid_request", "rejected the request. Check input size and model settings.")
    return GeminiFailure(code, "unavailable", "is unavailable. Try again later.")


class LLMUnavailable(LLMError):
    """No API key / SDK – the caller should degrade gracefully."""


@dataclass
class LLMResponse:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    model: str = ""
    latency_ms: float = 0.0
    images_sent: int = 0
    raw: dict = field(default_factory=dict)

    def json(self) -> dict:
        """Parse a JSON object from the response (tolerates ```json fences)."""
        t = self.text.strip()
        m = re.search(r"\{.*\}", t, re.S)
        if not m:
            raise LLMError("model did not return JSON")
        return json.loads(m.group(0))


class LLMProvider:
    name = "base"
    model = ""
    is_live = False

    def generate(self, prompt: str, system: str = "", images: Optional[list[bytes]] = None,
                 json_mode: bool = False, max_output_tokens: Optional[int] = None) -> LLMResponse:
        raise NotImplementedError

    def estimate_cost(self, resp: LLMResponse) -> Optional[float]:
        cfg = get_settings()["llm"]
        if cfg.get("price_input_per_m") is None or cfg.get("price_output_per_m") is None:
            return None
        return (resp.input_tokens * cfg.get("price_input_per_m", 0) + resp.output_tokens * cfg.get("price_output_per_m", 0)) / 1e6


_usage_lock = threading.Lock()
_daily_usage = {}


class GeminiProvider(LLMProvider):
    def _reserve_attempt(self):
        """Count retries too. Process-local limits complement provider-side quotas."""
        today = datetime.now(timezone.utc).date()
        with _usage_lock:
            if today not in _daily_usage:
                _daily_usage.clear()
                _daily_usage[today] = 0
            if self.attempts >= int(os.getenv("DOCWISE_SESSION_CALLS", "30")):
                raise GeminiFailure(None, "session_limit", "Session request limit reached.")
            if _daily_usage[today] >= int(os.getenv("DOCWISE_DAILY_CALLS", "100")):
                raise GeminiFailure(None, "daily_limit", "Daily request limit reached.")
            self.attempts += 1
            _daily_usage[today] += 1

    name = "gemini"
    is_live = True

    def __init__(self, api_key: Optional[str] = None, model: Optional[str] = None):
        s = get_settings()
        cfg = s["llm"]
        key = api_key or s.gemini_api_key
        if not key:
            raise LLMUnavailable("GEMINI_API_KEY is not set")
        try:
            from google import genai
            from google.genai import types
        except ImportError as e:  # pragma: no cover
            raise LLMUnavailable("google-genai SDK not installed") from e
        self.attempts = 0
        self._types = types
        self.client = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(cfg["timeout_s"] * 1000), retry_options=types.HttpRetryOptions(attempts=1)))
        self.model = model or cfg["model_id"]
        self.temperature = cfg.get("temperature", 0.1)
        self.max_output_tokens = cfg.get("max_output_tokens", 2048)
        self._blocked_until = 0.0

    def generate(self, prompt, system="", images=None, json_mode=False, max_output_tokens=None) -> LLMResponse:
        types = self._types
        parts = [types.Part.from_text(text=prompt)]
        for img in images or []:
            parts.append(types.Part.from_bytes(data=img, mime_type="image/png"))
        config = types.GenerateContentConfig(
            system_instruction=system or None, temperature=self.temperature,
            max_output_tokens=max_output_tokens or self.max_output_tokens,
            response_mime_type="application/json" if json_mode else None,
        )
        if time.monotonic() < getattr(self, "_blocked_until", 0):
            raise GeminiFailure(*self._failure)
        self._reserve_attempt()
        t = time.perf_counter()
        try:
            r = self.client.models.generate_content(model=self.model, contents=[types.Content(role="user", parts=parts)],
                                                    config=config)
            um = getattr(r, "usage_metadata", None)
            return LLMResponse(text=r.text or "", model=self.model, latency_ms=(time.perf_counter() - t) * 1000,
                               input_tokens=getattr(um, "prompt_token_count", 0) or 0,
                               output_tokens=getattr(um, "candidates_token_count", 0) or 0,
                               images_sent=len(images or []))
        except Exception as exc:
            failure = classify_failure(exc)
            if failure.category != "invalid_request":
                delay = 300 if failure.category in {"authentication", "model", "quota"} else 30
                headers = getattr(getattr(exc, "response", None), "headers", {}) or {}
                retry = str(headers.get("Retry-After", ""))
                if retry.isdigit() and len(retry) <= 9:
                    delay = max(delay, int(retry))
                self._failure = (failure.code, failure.category, failure.message)
                self._blocked_until = time.monotonic() + delay
            log.warning("%s", failure)
        raise failure from None


class MockLLM(LLMProvider):
    """Deterministic stand-in for tests and offline demos. Clearly labelled in every response."""

    name = "mock"
    model = "mock-extractive"
    is_live = False

    def __init__(self, scripted: Optional[list[str]] = None):
        self.scripted = list(scripted or [])
        self.calls: list[dict] = []

    def generate(self, prompt, system="", images=None, json_mode=False, max_output_tokens=None) -> LLMResponse:
        self.calls.append({"prompt": prompt, "system": system, "n_images": len(images or []), "json_mode": json_mode})
        if self.scripted:
            return LLMResponse(text=self.scripted.pop(0), model=self.model, images_sent=len(images or []))
        if json_mode:
            return LLMResponse(text=json.dumps({"needs_calculation": False}), model=self.model)
        return LLMResponse(text=self._extractive(prompt), model=self.model, images_sent=len(images or []))

    @staticmethod
    def _extractive(prompt: str) -> str:
        q = re.search(r"QUESTION:\s*(.+?)\n", prompt)
        if not q:  # summary / reduce prompts: return leading sentences of the source text, clearly labelled
            body = "\n".join(re.findall(r"<source[^>]*>\n(.*?)\n</source>", prompt, re.S))
            sents = [x.strip().lstrip("-• ").strip() for x in re.split(r"(?<=[.!?])\s+|\n", body)
                     if len(x.strip()) > 40 and not x.strip().startswith("[Offline")]
            if not sents:
                return "The uploaded documents do not contain sufficient information to answer this question reliably."
            return "[Offline extractive mode – no LLM] Leading sentences:\n" + "\n".join(f"- {x[:300]}" for x in sents[:5])
        question = q.group(1)
        qtok = {w for w in re.findall(r"[a-z0-9]+", question.lower()) if len(w) > 2}
        qtok -= set("what when where which who why how are was were the for and does did from this that with about report document according explain given notes".split())
        best, best_sid, best_score = "", "", 0.0
        for sid, body in re.findall(r"<source id=\"(S\d+)\"[^>]*>\n(.*?)\n</source>", prompt, re.S):
            for sent in re.split(r"(?<=[.!?])\s+|\n", body):
                toks = set(re.findall(r"[a-z0-9]+", sent.lower()))
                score = len(qtok & toks) / (len(qtok) or 1)
                if score > best_score and len(sent) > 20:
                    best, best_sid, best_score = sent.strip(), sid, score
        if not best or best_score < 0.5:
            return "The uploaded documents do not contain sufficient information to answer this question reliably."
        return f"[Offline extractive mode – no LLM] Most relevant evidence: \"{best[:500]}\" [{best_sid}]"


def get_llm(provider: Optional[str] = None) -> LLMProvider:
    s = get_settings()
    provider = provider or s["llm"]["provider"]
    if provider == "mock":
        return MockLLM()
    if provider == "gemini":
        return GeminiProvider()
    raise ValueError(f"unknown LLM provider {provider!r}")


def get_llm_or_fallback() -> tuple[LLMProvider, Optional[str]]:
    """Return (provider, warning). Falls back to the offline extractive mock when Gemini is unavailable."""
    try:
        return get_llm(), None
    except LLMUnavailable as e:
        return MockLLM(), f"Live LLM unavailable ({e}); running in offline extractive mode."
