from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderResult,
)
from build_memora_context_management_system.backend.storage import SessionStore


def _isolated(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setattr(api_module, "store", SessionStore())
    return api_module


def test_chat_returns_provider_comparison_with_main_only_memora_usage(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return ProviderResult("baseline", 100, 40, total_tokens=140)
        return ProviderResult("memora", 70, 35, total_tokens=105)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session = client.post("/v1/sessions", json={}).json()
    headers = {"X-Session-Token": session["session_token"]}
    response = client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [
                {"id": "u", "role": "user", "content": "Compare tokens."},
                {
                    "id": "t1",
                    "role": "tool",
                    "content": "Duplicate note for drop.",
                },
                {
                    "id": "t2",
                    "role": "tool",
                    "content": "Duplicate note for drop.",
                },
            ],
            "comparison_enabled": True,
            "use_analyzer": False,
        },
        headers=headers,
    ).json()
    ps = response["prompt_savings"]
    pc = ps["provider_comparison"]
    assert pc is not None
    assert pc["baseline"]["total_tokens"] == 140
    assert pc["memora"]["total_tokens"] == 105
    assert pc["total_tokens_saved"] == 35
    assert ps["memora_total_tokens"] == 105
    assert ps["analyzer"]["status"] == "not_attempted"
    assert ps["input_tokens_original"] is not None
    assert pc["input_tokens_saved"] == (
        pc["baseline"]["input_tokens"] - pc["memora"]["input_tokens"]
    )


def test_chat_main_model_override_is_used(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setenv("MEMORA_OLLAMA_ALLOWED_MODELS", "qwen2.5:7b")
    seen = {"model": None}

    def complete(self, prompt, api_key=None, json_mode=False):
        seen["model"] = self.model
        return ProviderResult("ok", 5, 3, total_tokens=8)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session = client.post("/v1/sessions", json={}).json()
    headers = {"X-Session-Token": session["session_token"]}
    client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [{"id": "u", "role": "user", "content": "Hi"}],
            "comparison_enabled": False,
            "main_model": "qwen2.5:7b",
        },
        headers=headers,
    )
    assert seen["model"] == "qwen2.5:7b"


def test_chat_comparison_off_nulls_provider_comparison(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 5, 3, total_tokens=8
        ),
    )
    client = TestClient(api_module.api)
    session = client.post("/v1/sessions", json={}).json()
    headers = {"X-Session-Token": session["session_token"]}
    response = client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [{"id": "u", "role": "user", "content": "Hi"}],
            "comparison_enabled": False,
        },
        headers=headers,
    ).json()
    assert response["prompt_savings"]["provider_comparison"] is None
