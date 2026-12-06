import json

import httpx
import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend import provider as provider_mod
from build_memora_context_management_system.backend import provider_catalog as catalog
from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.provider import (
    AnthropicProvider,
    OpenAICompatibleProvider,
    ProviderFailure,
    main_llm_provider,
)
from build_memora_context_management_system.backend.storage import SessionStore

_REAL_CLIENT = httpx.Client
SECRET = "sk-test-SECRET-key-1234567890"
OPENAI_KEY = "sk-proj-" + "A" * 40
ANTHROPIC_KEY = "sk-ant-api03-" + "a" * 50
GEMINI_KEY = "AIza" + "B" * 35
GROQ_KEY = "gsk_" + "c" * 52


def test_curated_defaults_match_contract():
    assert catalog.default_model("ollama") == "gpt-oss:20b"
    assert catalog.default_model("gemini") == "gemini-3.8-flash"
    assert catalog.default_model("anthropic") == "claude-sonnet-4-5"
    assert catalog.default_model("openai") == "gpt-4o-mini"
    assert catalog.default_model("groq") == "llama-3.3-70b-versatile"
    assert catalog.default_model("unknown") is None


def _client(handler):
    return _REAL_CLIENT(transport=httpx.MockTransport(handler))


def test_probe_live_narrows_to_models_the_key_can_use():
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers.get("authorization")
        return httpx.Response(
            200, json={"data": [{"id": "gpt-4o"}, {"id": "o4-mini"}, {"id": "dall-e-3"}]}
        )

    result = catalog.probe(OPENAI_KEY, client=_client(handler))
    assert result.valid is True and result.source == "live"
    assert result.models == ("gpt-4o", "o4-mini")
    assert result.default_model == "gpt-4o"
    assert seen["url"].startswith("https://api.openai.com/v1/models")
    assert seen["auth"] == f"Bearer {OPENAI_KEY}"


def test_probe_anthropic_matches_dated_ids_and_gemini_strips_prefix():
    ant = catalog.probe(
        ANTHROPIC_KEY,
        client=_client(
            lambda r: httpx.Response(
                200, json={"data": [{"id": "claude-sonnet-4-5-20250929"}]}
            )
        ),
    )
    assert ant.models == ("claude-sonnet-4-5",) and ant.valid is True
    gem = catalog.probe(
        GEMINI_KEY,
        client=_client(
            lambda r: httpx.Response(
                200,
                json={
                    "models": [
                        {"name": "models/gemini-2.5-pro", "supportedGenerationMethods": ["generateContent"]},
                        {"name": "models/embedding-001", "supportedGenerationMethods": ["embedContent"]},
                    ]
                },
            )
        ),
    )
    assert gem.models == ("gemini-2.5-pro",)


def test_probe_rejected_key_and_network_failures_fall_back_to_curated():
    bad = catalog.probe(GROQ_KEY, client=_client(lambda r: httpx.Response(401)))
    assert bad.valid is False and bad.source == "curated"
    assert bad.models == catalog.CURATED_MODELS["groq"]

    def boom(request):
        raise httpx.ConnectTimeout("slow")

    slow = catalog.probe(GROQ_KEY, client=_client(boom))
    assert slow.valid is None and slow.models == catalog.CURATED_MODELS["groq"]
    server = catalog.probe(GROQ_KEY, client=_client(lambda r: httpx.Response(503)))
    assert server.valid is None and server.source == "curated"
    unknown = catalog.probe("whatever-key")
    assert unknown.provider == "unknown" and unknown.valid is False and unknown.models == ()


def _provider_with(monkeypatch, handler):
    real = _REAL_CLIENT
    monkeypatch.setattr(
        provider_mod.httpx,
        "Client",
        lambda **kw: real(transport=httpx.MockTransport(handler), **{k: v for k, v in kw.items() if k != "trust_env"}),
    )


def _cfg(provider, model):
    return Settings(main_provider=provider, main_model=model)


def test_openai_compatible_provider_request_and_usage(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["auth"] = request.headers["authorization"]
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                "usage": {"prompt_tokens": 11, "completion_tokens": 3, "total_tokens": 14},
            },
        )

    _provider_with(monkeypatch, handler)
    p = main_llm_provider(_cfg("openai", "gpt-4o-mini"))
    assert isinstance(p, OpenAICompatibleProvider)
    r = p.complete("hello", SECRET)
    assert (r.text, r.input_tokens, r.output_tokens, r.total_tokens) == ("hi", 11, 3, 14)
    assert r.usage_complete and r.finish_reason == "stop"
    assert seen["url"] == "https://api.openai.com/v1/chat/completions"
    assert seen["auth"] == f"Bearer {SECRET}"
    assert seen["body"]["max_tokens"] == 1024 and seen["body"]["temperature"] == 0

    p = main_llm_provider(_cfg("openai", "o4-mini"))
    p.complete("hello", SECRET)
    assert "max_tokens" not in seen["body"] and "temperature" not in seen["body"]
    assert seen["body"]["max_completion_tokens"] == 2048

    p = main_llm_provider(_cfg("groq", "llama-3.3-70b-versatile"))
    p.complete("hello", SECRET)
    assert seen["url"] == "https://api.groq.com/openai/v1/chat/completions"


def test_anthropic_provider_request_and_usage(monkeypatch):
    seen = {}

    def handler(request):
        seen["url"] = str(request.url)
        seen["headers"] = request.headers
        seen["body"] = json.loads(request.content)
        return httpx.Response(
            200,
            json={
                "content": [{"type": "text", "text": "he"}, {"type": "text", "text": "llo"}],
                "usage": {"input_tokens": 9, "output_tokens": 2},
                "stop_reason": "end_turn",
            },
        )

    _provider_with(monkeypatch, handler)
    p = main_llm_provider(_cfg("anthropic", "claude-sonnet-4-5"))
    assert isinstance(p, AnthropicProvider)
    r = p.complete("hi", ANTHROPIC_KEY)
    assert (r.text, r.input_tokens, r.output_tokens, r.total_tokens) == ("hello", 9, 2, 11)
    assert seen["url"] == "https://api.anthropic.com/v1/messages"
    assert seen["headers"]["x-api-key"] == ANTHROPIC_KEY
    assert seen["headers"]["anthropic-version"] == "2023-06-01"
    assert seen["body"]["messages"] == [{"role": "user", "content": "hi"}]


@pytest.mark.parametrize(
    "status,category",
    [(401, "authentication_failed"), (404, "model_not_found"), (400, "invalid_request")],
)
def test_http_provider_failures_are_categorised_and_never_leak_key(monkeypatch, caplog, status, category):
    _provider_with(
        monkeypatch,
        lambda r: httpx.Response(status, json={"error": {"message": f"bad key {SECRET}"}}),
    )
    p = main_llm_provider(_cfg("openai", "gpt-4o-mini"))
    with caplog.at_level("DEBUG"), pytest.raises(ProviderFailure) as info:
        p.complete("hello", SECRET)
    assert info.value.category == category
    assert SECRET not in caplog.text
    assert SECRET not in repr(info.value.diagnostic)


def test_missing_key_and_empty_reply_and_retry(monkeypatch):
    p = main_llm_provider(_cfg("anthropic", "claude-sonnet-4-5"))
    with pytest.raises(ProviderFailure) as info:
        p.complete("hi", None)
    assert info.value.category == "missing_api_key"

    _provider_with(monkeypatch, lambda r: httpx.Response(200, json={"choices": [{"message": {"content": " "}}]}))
    with pytest.raises(ProviderFailure) as info:
        main_llm_provider(_cfg("groq", "llama-3.3-70b-versatile")).complete("x", GROQ_KEY)
    assert info.value.category == "empty_response"

    calls = {"n": 0}

    def flaky(request):
        calls["n"] += 1
        if calls["n"] == 1:
            return httpx.Response(503)
        return httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}]})

    monkeypatch.setattr(provider_mod.time, "sleep", lambda s: None)
    _provider_with(monkeypatch, flaky)
    r = main_llm_provider(_cfg("openai", "gpt-4o-mini")).complete("x", SECRET)
    assert r.text == "ok" and r.attempts == 2 and r.usage_complete is False


def _api(monkeypatch):
    import importlib

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    module = importlib.import_module("build_memora_context_management_system.backend.api")
    monkeypatch.setattr(module, "store", SessionStore())
    return module


def test_detect_endpoint_never_echoes_key_and_uses_probe(monkeypatch):
    module = _api(monkeypatch)
    captured = {}

    def fake_probe(key, allowed=None, client=None, override=None):
        captured["key"] = key
        captured["allowed"] = allowed
        return catalog.probe(key, allowed, override=override, client=_client(lambda r: httpx.Response(200, json={"data": [{"id": "gpt-4o"}]})))

    monkeypatch.setattr(module, "probe_provider", fake_probe)
    client = TestClient(module.api)
    response = client.post("/v1/providers/detect", json={"api_key": OPENAI_KEY})
    assert response.status_code == 200
    body = response.json()
    assert body["provider"] == "openai" and body["valid"] is True and body["models"] == ["gpt-4o"]
    assert OPENAI_KEY not in response.text
    assert response.headers["cache-control"] == "no-store"
    assert captured["key"] == OPENAI_KEY and "gpt-4o-mini" in captured["allowed"]["openai"]
    empty = client.post("/v1/providers/detect", json={})
    assert empty.json()["provider"] == "ollama" and empty.json()["default_model"] == "gpt-oss:20b"


def test_chat_routes_openai_key_end_to_end_without_analyzer(monkeypatch):
    module = _api(monkeypatch)
    seen = {"calls": 0}

    def handler(request):
        seen["calls"] += 1
        seen["auth"] = request.headers["authorization"]
        seen["model"] = json.loads(request.content)["model"]
        return httpx.Response(
            200,
            json={
                "choices": [{"message": {"content": "answer"}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 4, "total_tokens": 24},
            },
        )

    _provider_with(monkeypatch, handler)
    client = TestClient(module.api)
    session = client.post("/v1/sessions", json={}).json()
    headers = {"X-Session-Token": session["session_token"]}
    payload = {
        "session_id": session["id"],
        "provider": "openai",
        "main_model": "gpt-4o-mini",
        "api_key": SECRET,
        "comparison_enabled": False,
        "items": [{"id": "u", "role": "user", "content": "Say hi."}],
    }
    response = client.post("/v1/chat/completions", json=payload, headers=headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["answer"] == "answer" and body["provider"] == "openai"
    assert body["optimization"]["analyzer_calls"] == 0
    assert seen["auth"] == f"Bearer {SECRET}" and seen["model"] == "gpt-4o-mini"
    assert SECRET not in response.text

    missing = client.post("/v1/chat/completions", json={**payload, "api_key": None}, headers=headers)
    assert missing.status_code == 422
    assert missing.json()["error"]["code"] == "api_key_required" or "api_key_required" in missing.text
    bad_model = client.post("/v1/chat/completions", json={**payload, "main_model": "gpt-9"}, headers=headers)
    assert bad_model.status_code == 422 and "model_not_allowed" in bad_model.text
