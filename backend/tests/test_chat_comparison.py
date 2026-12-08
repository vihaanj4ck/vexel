import json

from fastapi.testclient import TestClient

from backend.config import Settings
from backend.provider import (
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)
from backend.storage import SessionStore
from backend.tests.test_llm_comparison import (
    ControlledProvider,
)


def _isolated(monkeypatch):
    import backend.api as api_module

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
    # The web UI always sends comparison_enabled; omitting it means off (S7).
    body = {
        "session_id": session["id"],
        "items": [{"id": "task", "role": "user", "content": "Explain lists."}],
        "comparison_enabled": True,
    }
    body.update(extra)
    return client.post("/v1/chat/completions", json=body, headers=headers)


class TrackingProvider:
    def __init__(self, inner):
        self.inner = inner
        self.main_calls: list[tuple[str, str | None, bool]] = []
        self.analyzer_calls: list[tuple[str, str | None]] = []

    def complete(self, prompt, api_key=None, json_mode=False):
        if json_mode:
            self.analyzer_calls.append((prompt, api_key))
            return self.inner.complete(prompt, api_key, json_mode)
        self.main_calls.append((prompt, api_key, json_mode))
        return self.inner.complete(prompt, api_key, json_mode)


def test_api_defaults_comparison_off_when_omitted(monkeypatch):
    # A direct API client that omits comparison_enabled must not pay for a
    # second (baseline) provider call.
    api_module = _isolated(monkeypatch)
    calls = []

    def complete(self, prompt, api_key=None, json_mode=False):
        # Never reach a real Ollama daemon (absent in CI).
        calls.append(json_mode)
        return ProviderResult("stub-answer", 50, 10, total_tokens=60)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = {
        "session_id": session["id"],
        "items": [{"id": "task", "role": "user", "content": "Explain lists."}],
    }
    response = client.post("/v1/chat/completions", json=body, headers=headers).json()
    assert response["comparison_enabled"] is False
    assert response["comparison"]["enabled"] is False
    assert calls.count(False) == 1  # one main call, no baseline arm
    explicit = _chat(client, session, headers).json()
    assert explicit["comparison_enabled"] is True and calls.count(False) == 3


def test_demo_runs_baseline_and_vexel_with_same_provider(monkeypatch):
    api_module = _isolated(monkeypatch)
    optimize_calls = []
    original = api_module.optimize

    def record_optimize(*args, **kwargs):
        optimize_calls.append(kwargs.get("api_key"))
        return original(*args, **kwargs)

    monkeypatch.setattr(api_module, "optimize", record_optimize)
    main_calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        main_calls["n"] += 1
        tag = "baseline" if main_calls["n"] == 1 else "vexel"
        return ProviderResult(f"{tag}-answer", 50, 10, total_tokens=60)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers).json()
    assert main_calls["n"] == 2
    assert len(optimize_calls) == 1
    assert optimize_calls[0] is None
    assert response["provider"] == "ollama"
    assert response["main_model"] == "gpt-oss:20b"
    assert response["answer"] == "vexel-answer"
    assert response["comparison"]["baseline_status"] == "completed"
    assert response["comparison"]["vexel_status"] == "completed"
    assert response["prompt_savings"]["baseline_total_tokens"] == 60
    assert response["prompt_savings"]["vexel_total_tokens"] == 60
    assert response["prompt_savings"]["saved_tokens"] == 0
    dumped = json.dumps(response)
    assert "baseline-answer" not in dumped


def test_byok_two_main_calls_and_analyzer_uses_the_user_key(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("GEMINI_API_KEY", "vexel-analyzer-server-key")
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(roi_min_savings=0, roi_min_ratio=0),
    )
    tracker = TrackingProvider(ControlledProvider())
    monkeypatch.setattr(
        api_module,
        "main_llm_provider",
        lambda config: tracker,
    )
    monkeypatch.setattr(
        api_module,
        "analyzer_llm_provider",
        lambda config: tracker,
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    user_key = "byok-main-user-key-12345678"
    response = _chat(
        client,
        session,
        headers,
        provider="gemini",
        api_key=user_key,
        items=[
            {
                "id": "observation",
                "role": "tool",
                "content": "Repeated status. " * 100,
            }
        ],
    ).json()
    assert len(tracker.main_calls) == 2
    assert all(call[1] == user_key for call in tracker.main_calls)
    assert tracker.analyzer_calls
    # BYOK policy: the caller's key pays for the analyzer too.
    assert all(call[1] == user_key for call in tracker.analyzer_calls)
    assert user_key not in json.dumps(response)
    assert user_key not in repr(api_module.store.get_metrics(session["id"]))


def test_byok_comparison_disabled_single_main_call(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        return ProviderResult("only", 10, 5, total_tokens=15)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(
        client, session, headers, comparison_enabled=False
    ).json()
    assert calls["n"] == 1
    assert response["comparison_enabled"] is False
    assert response["comparison"]["baseline_status"] == "not_attempted"
    assert response["prompt_savings"]["baseline_total_tokens"] is None
    assert response["prompt_savings"]["saved_tokens"] is None
    assert response["prompt_savings"]["savings_percent"] is None


def test_negative_savings_preserved(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return ProviderResult("baseline", 10, 5, total_tokens=100)
        return ProviderResult("vexel", 20, 10, total_tokens=150)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    savings = _chat(client, session, headers).json()["prompt_savings"]
    assert savings["saved_tokens"] == -50
    assert savings["savings_percent"] == -50.0


def test_cumulative_savings_across_comparison_prompts(monkeypatch):
    api_module = _isolated(monkeypatch)
    # Chat 1 (comparison on): baseline 200, vexel 120. Chat 2 (off): vexel 250 only.
    # Chat 3 (on): baseline 400, vexel 350 → saved 50, cumulative 130.
    totals = iter([200, 120, 250, 400, 350])

    def complete(self, prompt, api_key=None, json_mode=False):
        total = next(totals, 100)
        return ProviderResult("ok", total - 5, 5, total_tokens=total)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    first = _chat(
        client,
        session,
        headers,
        items=[{"id": "a", "role": "user", "content": "Explain lists."}],
    ).json()
    second = _chat(
        client,
        session,
        headers,
        comparison_enabled=False,
        items=[{"id": "b", "role": "user", "content": "Explain lists."}],
    ).json()
    third = _chat(
        client,
        session,
        headers,
        items=[{"id": "c", "role": "user", "content": "Explain lists."}],
    ).json()
    assert first["prompt_savings"]["saved_tokens"] == 80
    assert first["prompt_savings"]["cumulative_saved_tokens"] == 80
    assert second["prompt_savings"]["saved_tokens"] is None
    assert second["prompt_savings"]["cumulative_saved_tokens"] == 80
    assert third["prompt_savings"]["saved_tokens"] == 50
    assert third["prompt_savings"]["cumulative_saved_tokens"] == 130


def test_baseline_failure_still_returns_vexel_answer(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            raise ProviderFailure("timeout")
        return ProviderResult("vexel-only", 8, 2, total_tokens=10)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers).json()
    assert response["answer"] == "vexel-only"
    assert response["comparison"]["baseline_status"] == "failed"
    assert response["comparison"]["vexel_status"] == "completed"
    assert response["prompt_savings"]["baseline_total_tokens"] is None
    assert response["prompt_savings"]["saved_tokens"] is None


def test_vexel_failure_never_returns_baseline_answer(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return ProviderResult("secret-baseline", 10, 5, total_tokens=15)
        raise ProviderFailure("empty_response")

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers).json()
    assert response["answer"] is None
    assert response["provider_status"] == "failed:empty_response"
    assert "secret-baseline" not in json.dumps(response)
    assert response["prompt_savings"]["baseline_total_tokens"] == 15


def test_missing_baseline_total_yields_null_savings(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = {"n": 0}

    def complete(self, prompt, api_key=None, json_mode=False):
        calls["n"] += 1
        if calls["n"] == 1:
            return ProviderResult(
                "baseline", 4, 1, total_tokens=None, usage_complete=False
            )
        return ProviderResult("vexel", 8, 2, total_tokens=10)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    savings = _chat(client, session, headers).json()["prompt_savings"]
    assert savings["baseline_total_tokens"] is None
    assert savings["vexel_total_tokens"] == 10
    assert savings["saved_tokens"] is None


def test_explicit_comparison_true_matches_default(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 5, 5, total_tokens=10
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    explicit = _chat(
        client, session, headers, comparison_enabled=True
    ).json()
    assert explicit["comparison_enabled"] is True
    assert explicit["prompt_savings"]["baseline_total_tokens"] == 10
