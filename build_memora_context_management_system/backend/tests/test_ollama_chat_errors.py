"""Chat endpoint behavior when the Ollama main provider is unavailable."""

import httpx
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
    chat_main_provider_http_error,
)
from build_memora_context_management_system.backend.storage import SessionStore


def _isolated(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setattr(api_module, "store", SessionStore())
    return api_module


def _session(client):
    created = client.post("/v1/sessions", json={}).json()
    return created, {"X-Session-Token": created["session_token"]}


def _chat(client, session, headers, **extra):
    body = {
        "session_id": session["id"],
        "items": [{"id": "u", "role": "user", "content": "Hello."}],
    }
    body.update(extra)
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_chat_whitespace_only_ollama_content_is_empty_response(monkeypatch):
    api_module = _isolated(monkeypatch)

    class WhitespaceClient:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "   \n\t  "}}],
                    "usage": {"prompt_tokens": 3, "completion_tokens": 1, "total_tokens": 4},
                },
            )

        def close(self):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        WhitespaceClient,
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(
        client,
        session,
        headers,
        comparison_enabled=False,
        items=[{"id": "u", "role": "user", "content": "Say something."}],
    ).json()
    assert body["provider_status"] == "failed:empty_response"
    assert body["answer"] is None


def test_chat_main_provider_http_error_mapping():
    config = Settings(main_provider="ollama", main_model="gpt-oss:20b")
    assert chat_main_provider_http_error(config, "success") is None
    assert chat_main_provider_http_error(config, "failed:empty_response") is None
    status, detail = chat_main_provider_http_error(
        config, "failed:connection_failed"
    )
    assert status == 503
    assert detail["code"] == "provider_unavailable"
    assert detail["provider"] == "ollama"
    assert detail["category"] == "connection_failed"
    assert "Ollama" in detail["message"]
    gemini = Settings(main_provider="gemini", main_model="gemini-3.8-flash")
    assert chat_main_provider_http_error(gemini, "failed:connection_failed") is None


def test_chat_ollama_connection_refused_returns_structured_503(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(
            main_provider="ollama",
            main_model="gpt-oss:20b",
            ollama_base_url="http://127.0.0.1:9/v1",
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers, comparison_enabled=False)
    assert response.status_code == 503
    body = response.json()
    assert body["error"]["code"] == "provider_unavailable"
    assert body["error"]["provider"] == "ollama"
    assert body["error"]["category"] == "connection_failed"
    assert "127.0.0.1:9" in body["error"]["message"]
    assert body["error"]["model"] == "gpt-oss:20b"


def test_chat_ollama_model_not_found_returns_structured_503(monkeypatch):
    api_module = _isolated(monkeypatch)

    class EmptyClient:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return httpx.Response(
                404,
                json={"error": {"message": "model 'missing' not found"}},
            )

        def close(self):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        EmptyClient,
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers, comparison_enabled=False)
    assert response.status_code == 503
    err = response.json()["error"]
    assert err["code"] == "model_not_found"
    assert err["category"] == "model_not_found"
    assert "ollama pull" in err["message"].lower()


def test_chat_ollama_success_unchanged(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 5, 3, total_tokens=8
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers, comparison_enabled=False)
    assert response.status_code == 200
    assert response.json()["answer"] == "ok"


def test_chat_gemini_main_failure_stays_200_with_embedded_status(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gemini-3.8-flash")

    def fail_complete(self, prompt, api_key=None, json_mode=False):
        raise ProviderFailure("provider_unavailable")

    monkeypatch.setattr(GeminiProvider, "complete", fail_complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(
        client,
        session,
        headers,
        comparison_enabled=False,
        provider="gemini",
        api_key="test-api-key-12345678",
    )
    assert response.status_code == 200
    assert response.json()["provider_status"] == "failed:provider_unavailable"


def test_health_unchanged_when_ollama_down(monkeypatch):
    api_module = _isolated(monkeypatch)
    client = TestClient(api_module.api)
    health = client.get("/v1/health").json()
    assert health["status"] == "ok"
    assert health["main_provider"] == "ollama"
