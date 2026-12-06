"""Integration tests: /v1/chat/completions JSON contract for telemetry."""

from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)
from build_memora_context_management_system.backend.config import Settings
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


def _duplicate_tool_payload(session_id: str):
    return {
        "session_id": session_id,
        "items": [
            {"id": "task", "role": "user", "content": "Explain binary search."},
            {
                "id": "note-a",
                "role": "tool",
                "content": "The same stable lookup note.",
            },
            {
                "id": "note-b",
                "role": "tool",
                "content": "The same stable lookup note.",
            },
        ],
    }


def _assert_canonical_input_telemetry(body: dict) -> dict:
    ps = body["prompt_savings"]
    opt = body["optimization"]
    required = (
        "input_tokens_original",
        "input_tokens_pruned",
        "input_tokens_saved",
        "input_reduction_pct",
        "cumulative_input_tokens_saved",
        "estimated_before_tokens",
        "estimated_after_tokens",
        "estimated_context_reduction",
    )
    for key in required:
        assert key in ps, f"missing prompt_savings.{key}"
    assert ps["input_tokens_original"] == opt["before_tokens"]
    assert ps["input_tokens_pruned"] == opt["after_tokens"]
    assert ps["estimated_before_tokens"] == ps["input_tokens_original"]
    assert ps["estimated_after_tokens"] == ps["input_tokens_pruned"]
    assert ps["input_tokens_saved"] == (
        ps["input_tokens_original"] - ps["input_tokens_pruned"]
    )
    assert ps["estimated_context_reduction"] == ps["input_tokens_saved"]
    if ps["input_tokens_saved"] == 0:
        assert ps["input_reduction_pct"] == 0.0
    elif ps["input_tokens_original"]:
        expected_pct = round(
            ps["input_tokens_saved"] / ps["input_tokens_original"] * 100, 6
        )
        assert ps["input_reduction_pct"] == expected_pct
    return ps


def test_chat_canonical_telemetry_with_duplicate_context(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 80, 20, total_tokens=100
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = client.post(
        "/v1/chat/completions",
        json=_duplicate_tool_payload(session["id"]),
        headers=headers,
    ).json()
    ps = _assert_canonical_input_telemetry(body)
    assert ps["input_tokens_saved"] > 0
    assert ps["drop_count"] >= 1
    assert body["comparison_enabled"] is True
    assert ps["baseline_total_tokens"] == 100
    assert ps["memora_total_tokens"] == 100
    assert ps["saved_tokens"] == 0
    assert ps["output_tokens_baseline"] == ps["baseline_output_tokens"] == 20
    assert ps["output_tokens_memora"] == ps["memora_output_tokens"] == 20


def test_chat_cumulative_input_telemetry_across_requests(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 80, 20, total_tokens=100
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    payload = _duplicate_tool_payload(session["id"])
    first = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    second = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    ps1 = _assert_canonical_input_telemetry(first)
    ps2 = _assert_canonical_input_telemetry(second)
    assert ps2["cumulative_input_tokens_saved"] == (
        ps1["cumulative_input_tokens_saved"] + ps2["input_tokens_saved"]
    )


def test_chat_comparison_disabled_keeps_input_telemetry_nulls_provider_savings(
    monkeypatch,
):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 80, 20, total_tokens=100
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = client.post(
        "/v1/chat/completions",
        json={
            **_duplicate_tool_payload(session["id"]),
            "comparison_enabled": False,
        },
        headers=headers,
    ).json()
    ps = _assert_canonical_input_telemetry(body)
    assert body["comparison_enabled"] is False
    assert ps["saved_tokens"] is None
    assert ps["savings_percent"] is None
    assert ps["baseline_total_tokens"] is None
    assert ps["input_tokens_saved"] > 0


def test_chat_negative_provider_savings_not_clamped(monkeypatch):
    api_module = _isolated(monkeypatch)
    totals = iter([200, 250])

    def complete(self, prompt, api_key=None, json_mode=False):
        total = next(totals)
        return ProviderResult("ok", total - 5, 5, total_tokens=total)

    monkeypatch.setattr(OllamaProvider, "complete", complete)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [{"id": "u", "role": "user", "content": "Hello."}],
        },
        headers=headers,
    ).json()
    ps = body["prompt_savings"]
    assert ps["saved_tokens"] == -50
    assert ps["savings_percent"] == -25.0
    _assert_canonical_input_telemetry(body)


def test_chat_use_analyzer_false_reports_not_attempted(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 10, 5, total_tokens=15
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [{"id": "u", "role": "user", "content": "Hi."}],
            "use_analyzer": False,
        },
        headers=headers,
    ).json()
    assert body["optimization"]["analyzer_calls"] == 0
    assert body["optimization"]["analyzer_usage_status"] == "not_attempted"
    assert body["prompt_savings"]["analyzer_calls"] == 0
    _assert_canonical_input_telemetry(body)


def test_chat_analyzer_fallback_still_returns_telemetry(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(roi_min_savings=0, roi_min_ratio=0),
    )

    class FailingAnalyzer:
        def complete(self, prompt, api_key=None, json_mode=False):
            if json_mode:
                raise ProviderFailure("timeout")
            return ProviderResult("unused", 0, 0, total_tokens=0)

    monkeypatch.setattr(
        api_module,
        "analyzer_llm_provider",
        lambda config: FailingAnalyzer(),
    )
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 10, 5, total_tokens=15
        ),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    long_tool = "Observation line. " * 200
    body = client.post(
        "/v1/chat/completions",
        json={
            "session_id": session["id"],
            "items": [
                {"id": "u", "role": "user", "content": "Summarize logs."},
                {"id": "t", "role": "tool", "content": long_tool},
            ],
        },
        headers=headers,
    ).json()
    assert body["optimization"]["status"] == "analyzer_fallback_keep_all"
    assert body["optimization"]["analyzer_calls"] >= 1
    _assert_canonical_input_telemetry(body)
