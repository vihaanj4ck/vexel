"""Focused tests for product-validation harness (no live Ollama)."""

from __future__ import annotations

import json

import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.eval.product_validation.grading import (
    grade_answer,
    grade_recovery_turns,
)
from build_memora_context_management_system.backend.eval.product_validation.harness import (
    build_report,
)
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    RunConfig,
    build_items,
    replay_conversation,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    USER_TURNS,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    turn_from_response,
)
from build_memora_context_management_system.backend.progress_memory import ProgressMemoryStore
from build_memora_context_management_system.backend.provider import OllamaProvider, ProviderResult
from build_memora_context_management_system.backend.storage import SessionStore
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    _api,
    _session,
)


class MockTransport:
    def __init__(self, responder):
        self.responder = responder
        self.sessions: list[str] = []
        self.requests: list[list[dict]] = []

    def create_session(self, label: str) -> tuple[str, str]:
        sid = f"s-{len(self.sessions)}"
        self.sessions.append(sid)
        return sid, f"tok-{sid}"

    def chat(self, session_id, session_token, items):
        self.requests.append(items)
        return self.responder(session_id, items)


def test_build_items_matches_frontend_window_cap():
    history = [{"id": f"h-{i}", "role": "user", "content": "x", "step": i} for i in range(90)]
    user = {"id": "u-99", "role": "user", "content": "new", "step": 99}
    items = build_items(history, user)
    assert len(items) == 80
    assert items[-1]["id"] == "u-99"


def test_identical_user_payloads_across_pm_flags():
    calls = []

    def responder(sid, items):
        calls.append([i["content"] for i in items if i["role"] == "user"])
        return {
            "answer": "ok",
            "provider_status": "success",
            "usage": {"main_input_tokens": 10, "main_output_tokens": 2, "main_total_tokens": 12},
            "prompt_savings": {"input_tokens_saved": 3, "input_reduction_pct": 10.0},
        }

    turns = USER_TURNS[:3]
    off = replay_conversation(MockTransport(responder), turns, RunConfig(False))
    on = replay_conversation(MockTransport(responder), turns, RunConfig(True))
    assert len(off.turns) == len(on.turns) == 3
    # Same user-message sequences (history growth is deterministic).
    assert calls[0] == calls[3]
    assert calls[1] == calls[4]


def test_telemetry_separates_pm_analyzer_from_optimizer_savings():
    body = {
        "answer": "MongoDB then Supabase",
        "provider_status": "success",
        "usage": {
            "main_input_tokens": 100,
            "main_output_tokens": 20,
            "main_total_tokens": 120,
            "analyzer_total_tokens": 15,
        },
        "prompt_savings": {
            "input_tokens_original": 200,
            "input_tokens_pruned": 120,
            "input_tokens_saved": 80,
            "input_reduction_pct": 40.0,
            "analyzer_calls": 1,
            "analyzer": {"input_tokens": 10, "output_tokens": 5, "total_tokens": 15},
        },
        "progress_memory": {
            "analysis": {
                "attempted": True,
                "status": "applied",
                "input_tokens": 50,
                "output_tokens": 10,
                "total_tokens": 60,
            },
            "retrieval": {"injected_entries": 1, "injected_tokens": 40, "keys": ["database"]},
        },
    }
    row = turn_from_response(1, "u-1", None, body)
    assert row.input_tokens_saved == 80
    assert row.optimizer_analyzer_total == 15
    assert row.pm_analyzer_total == 60
    assert row.pm_injected_keys == ["database"]


def test_grading_mongodb_recovery():
    good = grade_answer(
        "q3_transition_summary",
        "We moved from MongoDB to Supabase due to write scaling limits.",
    )
    assert good.passed
    bad = grade_answer("q1_original_db", "We use Supabase only.")
    assert not bad.passed
    assert "original_database_mongodb" in bad.missing


def test_sessions_isolated_between_runs(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "false")
    client = TestClient(api_module.api)
    s1, h1 = _session(client)
    s2, h2 = _session(client)
    assert s1["id"] != s2["id"]


def test_pm_flag_changes_api_progress_memory_block(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "assistant reply", 12, 4, total_tokens=16
        ),
    )
    client = TestClient(api_module.api)

    monkeypatch.delenv("PROGRESS_MEMORY_ENABLED", raising=False)
    s_off, h_off = _session(client)
    off = client.post(
        "/v1/chat/completions",
        json={
            "session_id": s_off["id"],
            "items": [{"id": "u-1", "role": "user", "content": USER_TURNS[8].content}],
            "comparison_enabled": False,
        },
        headers={"X-Session-Token": h_off["X-Session-Token"]},
    ).json()
    assert "progress_memory" not in off

    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    from build_memora_context_management_system.backend.progress_memory import (
        LLMProgressAnalyzer,
    )
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        ScriptedProvider,
        op,
    )

    ops = {"ops": [op("CREATE", "database", "MongoDB", ids=("u-1",))]}
    monkeypatch.setattr(
        api_module,
        "progress_analyzer_factory",
        lambda c: LLMProgressAnalyzer(ScriptedProvider(lambda p: ops)),
    )
    api_module.progress_store = ProgressMemoryStore()
    s_on, h_on = _session(client)
    on = client.post(
        "/v1/chat/completions",
        json={
            "session_id": s_on["id"],
            "items": [{"id": "u-1", "role": "user", "content": USER_TURNS[8].content}],
            "comparison_enabled": False,
        },
        headers={"X-Session-Token": h_on["X-Session-Token"]},
    ).json()
    assert on.get("progress_memory") is not None


def test_build_report_comparison_fields():
    off = replay_conversation(
        MockTransport(lambda s, i: {"answer": "x", "provider_status": "success"}),
        USER_TURNS[:2],
        RunConfig(False),
    )
    on = replay_conversation(
        MockTransport(
            lambda s, i: {
                "answer": "MongoDB to Supabase for scaling",
                "provider_status": "success",
                "progress_memory": {
                    "analysis": {"attempted": True, "total_tokens": 99},
                    "retrieval": {"injected_entries": 1, "keys": ["database"]},
                },
            }
        ),
        USER_TURNS[:2],
        RunConfig(True),
    )
    on.recovery_answers = {
        "q1_original_db": "MongoDB",
        "q2_migration_reason": "write scaling",
        "q3_transition_summary": "MongoDB to Supabase",
        "q4_continue": "Continue on Supabase",
    }
    report = build_report(off, on)
    assert report.comparison["pm_analyzer_tokens"]["on"] >= 99
    assert json.loads(json.dumps(report.to_dict()))["scenario_id"]
