"""Milestone 2: Gemini model list, sanitized upstream errors, size/rate limits,
root probe and provider cache telemetry."""

import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from backend import provider_catalog as catalog
from backend.config import Settings
from backend.engine import invoke_main_llm
from backend.provider import (
    AnthropicProvider,
    GeminiProvider,
    OpenAICompatibleProvider,
    ProviderDiagnostic,
    ProviderFailure,
    upstream_failure_error,
)
from backend.security import allowed_models
from backend.storage import SessionStore

GEMINI_KEY = "AIza" + "B" * 35
GEMINI_MODELS = (
    "gemini-3.5-flash-lite",
    "gemini-3.6-flash",
    "gemini-3.8-flash",
    "gemini-4-hydrogen",
    "gemini-4-neon",
    "gemini-4-carbon",
)


def _api(monkeypatch):
    import backend.api as api_module

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(api_module, "store", SessionStore())
    return api_module


def _chat(client, **extra):
    created = client.post("/v1/sessions", json={}).json()
    body = {
        "session_id": created["id"],
        "items": [{"id": "u", "role": "user", "content": "Hello."}],
    }
    body.update(extra)
    return client.post(
        "/v1/chat/completions",
        json=body,
        headers={"X-Session-Token": created["session_token"]},
    )


# ---- Gemini models ------------------------------------------------------


def test_curated_and_allowlist_have_all_gemini_models_in_order(monkeypatch):
    monkeypatch.delenv("VEXEL_GEMINI_ALLOWED_MODELS", raising=False)
    assert catalog.CURATED_MODELS["gemini"] == GEMINI_MODELS
    assert catalog.default_model("gemini") == "gemini-3.5-flash-lite"
    allowed = allowed_models("gemini", "gemini-3.5-flash-lite")
    assert allowed == GEMINI_MODELS
    assert "gemini-4-argon" not in allowed


def test_env_allowlist_extends_instead_of_shrinking(monkeypatch):
    # A stale single-model env value used to collapse the dropdown to one model.
    monkeypatch.setenv("VEXEL_GEMINI_ALLOWED_MODELS", "gemini-3.8-flash")
    assert allowed_models("gemini", "gemini-3.5-flash-lite") == GEMINI_MODELS
    monkeypatch.setenv("VEXEL_GEMINI_ALLOWED_MODELS", "gemini-5-extra")
    assert "gemini-5-extra" in allowed_models("gemini", "gemini-3.5-flash-lite")


def test_detect_returns_every_gemini_model_default_flash_lite(monkeypatch):
    api_module = _api(monkeypatch)
    monkeypatch.delenv("VEXEL_GEMINI_ALLOWED_MODELS", raising=False)
    live = [{"name": f"models/{m}", "supportedGenerationMethods": ["generateContent"]} for m in GEMINI_MODELS]
    transport = httpx.MockTransport(lambda r: httpx.Response(200, json={"models": live}))

    def fake_probe(key, allowed, client, override):
        return catalog.probe(key, allowed, httpx.Client(transport=transport), override)

    monkeypatch.setattr(api_module, "probe_provider", fake_probe)
    body = TestClient(api_module.api).post(
        "/v1/providers/detect", json={"api_key": GEMINI_KEY}
    ).json()
    assert body["provider"] == "gemini"
    assert tuple(body["models"]) == GEMINI_MODELS
    assert body["default_model"] == "gemini-3.5-flash-lite"
    assert body["source"] == "live"


def test_byok_gemini_defaults_to_flash_lite_and_accepts_every_model(monkeypatch):
    api_module = _api(monkeypatch)
    seen = []

    def complete(self, prompt, api_key=None, json_mode=False):
        seen.append(self.model)
        from backend.provider import ProviderResult

        return ProviderResult(text="ok", input_tokens=1, output_tokens=1, total_tokens=2)

    monkeypatch.setattr(GeminiProvider, "complete", complete)
    client = TestClient(api_module.api)
    assert _chat(client, provider="gemini", api_key=GEMINI_KEY, comparison_enabled=False).status_code == 200
    for model in GEMINI_MODELS:
        r = _chat(client, provider="gemini", api_key=GEMINI_KEY, main_model=model, comparison_enabled=False)
        assert r.status_code == 200, model
    assert seen[0] == "gemini-3.5-flash-lite"
    assert _chat(client, provider="gemini", api_key=GEMINI_KEY, main_model="gemini-4-argon").status_code == 422


# ---- clean upstream failures -------------------------------------------


def _failure(code, status=None, category="provider_unavailable"):
    return ProviderFailure(
        category,
        diagnostic=ProviderDiagnostic(
            role="main", model="gemini-3.5-flash-lite", endpoint="Gemini generateContent",
            http_status=code, provider_status=status, category=category,
            retry_after_seconds=None, duration_ms=1.0, elapsed_ms=1.0, attempts=2,
        ),
    )


def test_503_after_retry_is_clean_structured_and_logs_no_internal_error(monkeypatch, caplog):
    api_module = _api(monkeypatch)

    def fail(self, prompt, api_key=None, json_mode=False):
        raise _failure(503, "UNAVAILABLE")

    monkeypatch.setattr(GeminiProvider, "complete", fail)
    client = TestClient(api_module.api)
    with caplog.at_level(logging.INFO):
        response = _chat(client, provider="gemini", api_key=GEMINI_KEY, comparison_enabled=False)
    assert response.status_code == 200
    body = response.json()
    assert body["provider_status"] == "failed:provider_unavailable"
    assert body["upstream_error"]["message"] == (
        "503 UNAVAILABLE: model temporarily overloaded — try switching models"
    )
    assert body["upstream_error"]["upstream_status"] == 503
    assert "internal_error" not in caplog.text
    assert GEMINI_KEY not in response.text and GEMINI_KEY not in caplog.text
    assert "Traceback" not in response.text


def test_invoke_main_llm_failure_does_not_log_internal_error(caplog):
    class Failing:
        def complete(self, prompt, api_key=None, json_mode=False):
            raise ProviderFailure("rate_limited")

    with caplog.at_level(logging.DEBUG):
        _, status, _, _, _ = invoke_main_llm(Failing(), "hi", "k")
    assert status == "failed:rate_limited"
    assert "internal_error" not in caplog.text


@pytest.mark.parametrize(
    "category,code,expected",
    [
        ("authentication_failed", 401, "401: invalid API key"),
        ("authentication_failed", 403, "403: invalid API key"),
        ("rate_limited", 429, "429: rate limit or quota exceeded"),
        ("quota_exhausted", 429, "429: rate limit or quota exceeded"),
        (
            "provider_unavailable",
            503,
            "503 UNAVAILABLE: model temporarily overloaded — try switching models",
        ),
    ],
)
def test_upstream_error_mapping(category, code, expected):
    config = Settings(main_provider="gemini", main_model="gemini-3.8-flash")
    diagnostic = _failure(code, "UNAVAILABLE" if code == 503 else None, category).diagnostic.to_dict()
    status, detail = upstream_failure_error(config, category, diagnostic)
    assert detail["message"] == expected
    assert detail["code"] == "upstream_error"
    assert set(detail) == {"code", "message", "provider", "model", "category", "upstream_status"}
    assert status in (401, 429, 503)


def test_unknown_category_is_sanitized_to_unavailable():
    config = Settings(main_provider="gemini", main_model="gemini-3.8-flash")
    _, detail = upstream_failure_error(config, "sk-secret leaked text", None)
    assert detail["category"] == "provider_unavailable"
    assert "secret" not in str(detail)


# ---- body cap, rate limit, root ----------------------------------------


def test_default_body_cap_is_2mb(monkeypatch):
    client = TestClient(_api(monkeypatch).api)
    ok = client.post(
        "/v1/sessions", content=b'{"label":"x"' + b" " * 1_500_000 + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert ok.status_code == 201
    big = client.post(
        "/v1/prune", content=b"{" + b" " * 2_200_000 + b"}",
        headers={"Content-Type": "application/json"},
    )
    assert big.status_code == 413
    assert big.json()["error"]["code"] == "request_too_large"


def test_rate_limit_returns_429_with_retry_after(monkeypatch):
    api_module = _api(monkeypatch)
    monkeypatch.setitem(api_module.rate_limiter.rules, "prune", (2, 60))
    client = TestClient(api_module.api)
    payload = {"items": [{"id": "a", "role": "user", "content": "hi"}]}
    assert client.post("/v1/prune", json=payload).status_code == 200
    assert client.post("/v1/prune", json=payload).status_code == 200
    limited = client.post("/v1/prune", json=payload)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error"]["code"] == "rate_limited"


def test_root_get_and_head_return_200(monkeypatch):
    client = TestClient(_api(monkeypatch).api)
    got = client.get("/")
    assert got.status_code == 200 and got.json()["status"] == "ok"
    assert client.head("/").status_code == 200


# ---- provider cache telemetry ------------------------------------------


def _http(provider, body):
    provider._post = lambda client, headers, payload: httpx.Response(200, json=body)
    return provider.complete("hello", "test-key-12345678")


def test_openai_cached_tokens():
    p = OpenAICompatibleProvider(Settings(main_provider="openai", main_model="gpt-4o-mini"), "main")
    r = _http(p, {
        "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 2000, "completion_tokens": 5,
                  "prompt_tokens_details": {"cached_tokens": 1536}},
    })
    assert r.cached_input_tokens == 1536 and r.cache_creation_tokens is None


def test_openai_compatible_without_details_reports_none():
    p = OpenAICompatibleProvider(Settings(main_provider="groq", main_model="llama-3.3-70b-versatile"), "main")
    r = _http(p, {"choices": [{"message": {"content": "hi"}}], "usage": {"prompt_tokens": 3, "completion_tokens": 1}})
    assert r.cached_input_tokens is None


def test_anthropic_cache_read_and_creation_tokens():
    p = AnthropicProvider(Settings(main_provider="anthropic", main_model="claude-sonnet-4-5"), "main")
    r = _http(p, {
        "content": [{"type": "text", "text": "hi"}], "stop_reason": "end_turn",
        "usage": {"input_tokens": 10, "output_tokens": 4,
                  "cache_read_input_tokens": 900, "cache_creation_input_tokens": 64},
    })
    assert (r.cached_input_tokens, r.cache_creation_tokens) == (900, 64)


def test_gemini_cached_content_token_count(monkeypatch):
    class Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text="hi",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=100, candidates_token_count=2,
                    thoughts_token_count=0, total_token_count=102,
                    cached_content_token_count=64,
                ),
            )

    monkeypatch.setattr(
        "backend.provider.genai.Client", lambda **kw: SimpleNamespace(models=Models())
    )
    r = GeminiProvider(Settings(main_provider="gemini", main_model="gemini-3.8-flash"), "main").complete("x", GEMINI_KEY)
    assert r.cached_input_tokens == 64


def test_chat_response_surfaces_cached_tokens(monkeypatch):
    api_module = _api(monkeypatch)
    from backend.provider import ProviderResult

    def complete(self, prompt, api_key=None, json_mode=False):
        return ProviderResult(
            text="ok", input_tokens=100, output_tokens=2, total_tokens=102,
            cached_input_tokens=64,
        )

    monkeypatch.setattr(GeminiProvider, "complete", complete)
    body = _chat(
        TestClient(api_module.api), provider="gemini", api_key=GEMINI_KEY, comparison_enabled=False
    ).json()
    assert body["usage"]["main_cached_input_tokens"] == 64
    assert body["usage"]["main_cache_creation_tokens"] is None
