import logging
from types import SimpleNamespace

import httpx
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.engine import prompt_savings_record
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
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


def _chat(client, session, headers, content, item_id="task", **extra):
    body = {
        "session_id": session["id"],
        "items": [{"id": item_id, "role": "user", "content": content}],
    }
    body.update(extra)
    return client.post("/v1/chat/completions", json=body, headers=headers)


def test_demo_and_byok_share_chat_and_select_the_main_provider(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = []
    original = api_module.optimize

    def record_optimize(*args, **kwargs):
        calls.append("optimize")
        return original(*args, **kwargs)

    monkeypatch.setattr(api_module, "optimize", record_optimize)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "demo-answer", 8, 4, total_tokens=12
        ),
    )
    captured = {}

    class Models:
        def generate_content(self, **kwargs):
            captured["model"] = kwargs["model"]
            return SimpleNamespace(
                text="byok-answer",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=12,
                    candidates_token_count=6,
                    thoughts_token_count=1,
                    total_token_count=19,
                ),
            )

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
        lambda **kwargs: captured.update(api_key=kwargs["api_key"])
        or SimpleNamespace(models=Models()),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    demo = _chat(client, session, headers, "Explain a Python list.").json()
    byok = _chat(
        client,
        session,
        headers,
        "Explain a Python list.",
        item_id="byok",
        provider="gemini",
        api_key="byok-user-key",
    ).json()
    assert calls == ["optimize", "optimize"]
    assert demo["provider"] == "ollama"
    assert demo["main_model"] == "gpt-oss:20b"
    assert demo["answer"] == "demo-answer"
    assert demo["usage"]["main_input_tokens"] == 8
    assert demo["usage"]["main_output_tokens"] == 4
    assert demo["usage"]["main_total_tokens"] == 12
    assert demo["comparison_enabled"] is True
    assert demo["prompt_savings"]["baseline_total_tokens"] == 12
    assert demo["prompt_savings"]["saved_tokens"] == 0
    assert byok["provider"] == "gemini"
    assert byok["main_model"] == "gemini-3.8-flash"
    assert byok["answer"] == "byok-answer"
    assert captured["api_key"] == "byok-user-key"
    assert captured["model"] == "gemini-3.8-flash"
    assert byok["usage"]["main_input_tokens"] == 12
    assert byok["usage"]["main_output_tokens"] == 7
    assert byok["usage"]["main_total_tokens"] == 19
    assert byok["prompt_savings"]["provider"] == "gemini"
    assert byok["comparison_enabled"] is True
    assert byok["prompt_savings"]["baseline_total_tokens"] == 19
    assert byok["prompt_savings"]["saved_tokens"] == 0
    dumped = repr(byok) + repr(api_module.store.get_metrics(session["id"]))
    assert "byok-user-key" not in dumped


def test_three_prompts_keep_steps_and_do_not_share_cumulative(monkeypatch):
    api_module = _isolated(monkeypatch)
    counter = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        counter["n"] += 1
        return ProviderResult("ok", 3, 2, total_tokens=counter["n"] * 10)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    first, headers = _session(client)
    prompts = ("Explain a list.", "Explain a comprehension.", "Give an example.")
    rows = [
        _chat(client, first, headers, text, item_id=f"p{index}").json()
        for index, text in enumerate(prompts)
    ]
    assert [row["prompt_savings"]["step"] for row in rows] == [0, 1, 2]
    assert [row["usage"]["main_total_tokens"] for row in rows] == [20, 40, 60]
    assert [row["prompt_savings"]["saved_tokens"] for row in rows] == [
        -10,
        -10,
        -10,
    ]
    assert rows[-1]["prompt_savings"]["cumulative_saved_tokens"] == -30
    seeded, seeded_headers = _session(client)
    api_module.store.add_metric(
        seeded["id"],
        prompt_savings_record(
            0, "ollama", "gpt-oss:20b", 1000, 0, 1000, 500, 0, 500,
            40, 20, 1, 0, 0, 0, 0,
        ),
    )
    api_module.store.add_metric(
        seeded["id"],
        prompt_savings_record(
            1, "ollama", "gpt-oss:20b", 1000, 0, 1000, 1050, 0, 1050,
            40, 40, 1, 0, 0, 0, 500,
        ),
    )
    carried = _chat(
        client,
        seeded,
        seeded_headers,
        "Another prompt.",
        item_id="later",
        comparison_enabled=False,
    ).json()
    assert carried["prompt_savings"]["step"] == 2
    assert carried["prompt_savings"]["saved_tokens"] is None
    assert carried["prompt_savings"]["cumulative_saved_tokens"] == 450
    other, other_headers = _session(client)
    fresh = _chat(client, other, other_headers, "A new session.").json()
    assert fresh["prompt_savings"]["step"] == 0
    assert fresh["prompt_savings"]["saved_tokens"] == -10
    assert fresh["prompt_savings"]["cumulative_saved_tokens"] == -10
    stored = [
        row
        for row in api_module.store.get_metrics(seeded["id"])
        if row.get("type") == "prompt_savings"
    ]
    assert [row["cumulative_saved_tokens"] for row in stored] == [500, 450, 450]
    assert all(row["created_at"] for row in stored)


def test_chat_failure_modes_leave_savings_null(monkeypatch, caplog):
    api_module = _isolated(monkeypatch)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(
            main_provider="ollama",
            main_model="gpt-oss:20b",
            ollama_base_url="http://127.0.0.1:9/v1",
            analyzer_model="gemini-3.5-flash-lite",
        ),
    )
    with caplog.at_level(logging.WARNING):
        down = _chat(client, session, headers, "Hello from a closed port.")
    assert down.status_code == 503
    err = down.json()["error"]
    assert err["code"] == "provider_unavailable"
    assert err["category"] == "connection_failed"
    assert err["provider"] == "ollama"

    class EmptyClient:
        def __init__(self, *args, **kwargs):
            pass

        def post(self, *args, **kwargs):
            return httpx.Response(
                200,
                json={"choices": [{"message": {"content": ""}}], "usage": {}},
            )

        def close(self):
            pass

    monkeypatch.setattr(api_module, "settings", lambda: Settings())
    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        EmptyClient,
    )
    empty = _chat(client, session, headers, "Return something.", item_id="empty").json()
    assert empty["provider_status"] == "failed:empty_response"
    assert empty["prompt_savings"]["memora_total_tokens"] is None
    assert empty["prompt_savings"]["saved_tokens"] is None

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        httpx.Client,
    )
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "partial", 4, 1, total_tokens=None, usage_complete=False
        ),
    )
    missing = _chat(client, session, headers, "Missing usage.", item_id="missing").json()
    assert missing["prompt_savings"]["saved_tokens"] is None
    assert missing["prompt_savings"]["memora_total_tokens"] is None

    secret = "byok-invalid-key"
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(main_provider="ollama", main_model="gpt-oss:20b"),
    )

    class Rejected(Exception):
        code = 401

        def __str__(self):
            return secret

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
        lambda **kwargs: (_ for _ in ()).throw(Rejected()),
    )
    with caplog.at_level(logging.WARNING):
        denied = _chat(
            client,
            session,
            headers,
            "Use my key.",
            item_id="denied",
            provider="gemini",
            api_key=secret,
        ).json()
    assert denied["provider_status"] == "failed:authentication_failed"
    assert secret not in repr(denied)
    assert secret not in repr(api_module.store.get_metrics(session["id"]))
    assert secret not in caplog.text


def test_analyzer_failure_keeps_context_and_still_calls_main(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(
            main_provider="ollama",
            main_model="gpt-oss:20b",
            roi_min_savings=0,
            roi_min_ratio=0,
        ),
    )
    monkeypatch.setattr(
        GeminiProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: (_ for _ in ()).throw(
            ProviderFailure("timeout")
        ),
    )
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "kept", 6, 3, total_tokens=9
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = client.post(
        "/v1/chat/completions",
        headers=headers,
        json={
            "session_id": session["id"],
            "items": [
                {
                    "id": "note",
                    "role": "tool",
                    "content": "A long observation. " * 40,
                }
            ],
        },
    ).json()
    assert response["provider"] == "ollama"
    assert response["answer"] == "kept"
    assert response["optimization"]["status"] == "analyzer_fallback_keep_all"
    assert response["optimization"]["decisions"][0]["action"] == "KEEP"
    assert response["prompt_savings"]["keep_count"] == 1
    assert response["prompt_savings"]["saved_tokens"] == 0
