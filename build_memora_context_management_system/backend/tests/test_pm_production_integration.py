"""Production chat path: optimizer → gated Progress Memory → main LLM."""

import json
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.progress_memory import (
    LLMProgressAnalyzer,
    progress_memory_config,
)
from build_memora_context_management_system.backend.provider import ProviderResult
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    _api,
    _chat,
    _payload,
    _session,
    op,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    ScriptedProvider as PmScriptedProvider,
)


def test_progress_memory_disabled_by_default(monkeypatch):
    monkeypatch.delenv("PROGRESS_MEMORY_ENABLED", raising=False)
    cfg = progress_memory_config()
    assert cfg.enabled is False


def test_progress_memory_does_not_receive_request_byok_api_key(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: LLMProgressAnalyzer(PmScriptedProvider(lambda p: {"ops": []})),
    )
    pm_keys: list[object] = []
    main_keys: list[str] = []
    real_pm = api_module.run_progress_memory

    def track_pm(*args, **kwargs):
        pm_keys.append(kwargs.get("api_key"))
        return real_pm(*args, **kwargs)

    monkeypatch.setattr(api_module, "run_progress_memory", track_pm)

    class Models:
        def generate_content(self, **kwargs):
            return SimpleNamespace(
                text="byok-main",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=5,
                    candidates_token_count=2,
                    thoughts_token_count=0,
                    total_token_count=7,
                ),
            )

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
        lambda **kwargs: (
            main_keys.append(kwargs["api_key"]) or SimpleNamespace(models=Models())
        ),
    )
    user_key = "user-gemini-byok-key"
    client = TestClient(api_module.api)
    session, headers = _session(client)
    _chat(
        client,
        {
            "session_id": session["id"],
            "items": _payload(session["id"])["items"],
            "provider": "gemini",
            "api_key": user_key,
            "comparison_enabled": False,
            "use_analyzer": False,
        },
        headers,
    )
    assert pm_keys == [None]
    assert main_keys == [user_key]


def test_chat_runs_optimizer_before_progress_memory(monkeypatch):
    api_module, _ = _api(monkeypatch)
    order: list[str] = []
    real_opt = api_module.optimize
    real_pm = api_module.run_progress_memory

    def track_opt(*args, **kwargs):
        order.append("optimize")
        return real_opt(*args, **kwargs)

    def track_pm(*args, **kwargs):
        order.append("progress_memory")
        return real_pm(*args, **kwargs)

    monkeypatch.setattr(api_module, "optimize", track_opt)
    monkeypatch.setattr(api_module, "run_progress_memory", track_pm)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: LLMProgressAnalyzer(PmScriptedProvider(lambda p: {"ops": []})),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    _chat(client, _payload(session["id"]), headers)
    assert order == ["optimize", "progress_memory"]


def test_pm_analyzer_not_invoked_when_gate_skips(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "999999")
    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: pytest.fail("PM analyzer must not be constructed when gate skips"),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, _payload(session["id"]), headers).json()
    assert body["progress_memory"]["analysis"]["attempted"] is False
    assert body["progress_memory"]["analysis"]["status"].startswith("skipped:")


def test_no_memory_injection_when_nothing_retrieved(monkeypatch):
    api_module, prompts = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "999999")
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, _payload(session["id"], last="Hello"), headers).json()
    assert body["progress_memory"]["retrieval"]["injected_entries"] == 0
    assert all("PROJECT MEMORY" not in p for p in prompts)


def test_pm_analyzer_tokens_not_mixed_into_prompt_savings_analyzer(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    real_opt = api_module.optimize

    def opt_with_optimizer_analyzer_usage(*args, **kwargs):
        result = real_opt(*args, **kwargs)
        return result.model_copy(
            update={
                "analyzer_calls": 1,
                "analyzer_input_tokens": 40,
                "analyzer_output_tokens": 10,
                "analyzer_total_tokens": 50,
                "analyzer_usage_status": "complete",
            }
        )

    monkeypatch.setattr(api_module, "optimize", opt_with_optimizer_analyzer_usage)
    pm_ops = {"ops": [op("CREATE", "database", "Supabase", ids=("u-1",))]}

    class PmTokenProvider:
        def complete(self, prompt, api_key=None, json_mode=False):
            text = json.dumps(pm_ops)
            return ProviderResult(text, 200, 50, total_tokens=250)

    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: LLMProgressAnalyzer(PmTokenProvider()),
    )

    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(
        client,
        {
            "session_id": session["id"],
            "items": _payload(session["id"])["items"],
            "optimize": True,
            "use_analyzer": True,
        },
        headers,
    ).json()
    assert body["progress_memory"]["analysis"]["total_tokens"] == 250
    assert body["prompt_savings"]["analyzer"]["total_tokens"] == 50
    assert body["prompt_savings"]["analyzer"]["input_tokens"] == 40
    assert body["usage"]["analyzer_total_tokens"] == 50
    assert body["usage"]["total_tokens"] == body["usage"]["main_total_tokens"] + 50


def test_ollama_demo_chat_unchanged_with_pm_enabled(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "999999")
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, _payload(session["id"]), headers).json()
    assert body["provider"] == "ollama"
    assert body["answer"] == "ok"
    assert body["usage"]["main_total_tokens"] == 100


def test_gemini_byok_chat_with_pm_enabled(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "999999")
    captured = {}

    class Models:
        def generate_content(self, **kwargs):
            captured["model"] = kwargs["model"]
            return SimpleNamespace(
                text="byok-ok",
                usage_metadata=SimpleNamespace(
                    prompt_token_count=11,
                    candidates_token_count=5,
                    thoughts_token_count=0,
                    total_token_count=16,
                ),
            )

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
        lambda **kwargs: captured.update(api_key=kwargs["api_key"])
        or SimpleNamespace(models=Models()),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(
        client,
        {
            "session_id": session["id"],
            "items": _payload(session["id"])["items"],
            "provider": "gemini",
            "api_key": "user-gemini-key",
        },
        headers,
    ).json()
    assert body["provider"] == "gemini"
    assert body["answer"] == "byok-ok"
    assert captured["api_key"] == "user-gemini-key"
    assert "progress_memory" in body


def test_stale_memory_not_presented_as_current_in_injected_block(monkeypatch):
    """API path: updated state shows current only (unit logic, end-to-end inject)."""
    api_module, prompts = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    first_ops = {"ops": [op("CREATE", "database", "MongoDB", ids=("u-1",))]}
    second_ops = {
        "ops": [
            op(
                "UPDATE",
                "database",
                "Supabase",
                ids=("u-2",),
                status="implemented",
            )
        ]
    }
    calls = {"n": 0}

    def script(prompt):
        calls["n"] += 1
        return first_ops if calls["n"] == 1 else second_ops

    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: LLMProgressAnalyzer(PmScriptedProvider(script)),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    _chat(
        client,
        {
            "session_id": session["id"],
            "items": [
                {"id": "u-1", "role": "user", "content": "We decided to use MongoDB."},
            ],
        },
        headers,
    )
    _chat(
        client,
        {
            "session_id": session["id"],
            "items": [
                {"id": "u-1", "role": "user", "content": "We decided to use MongoDB."},
                {
                    "id": "u-2",
                    "role": "user",
                    "content": "Switch the architecture to Supabase now.",
                },
            ],
        },
        headers,
    )
    window = {
        "session_id": session["id"],
        "items": [{"id": "u-9", "role": "user", "content": "Which database now?"}],
    }
    _chat(client, window, headers)
    injected = prompts[-1]
    assert "database: Supabase (previously: MongoDB)" in injected
    assert "database: MongoDB" not in injected
