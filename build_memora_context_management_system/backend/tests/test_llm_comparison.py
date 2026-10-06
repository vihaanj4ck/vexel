import json

import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.api import api
from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.correctness import CRITERIA, evaluate_answer
from build_memora_context_management_system.backend.engine import TASKS, run_llm_benchmark, run_llm_pair
from build_memora_context_management_system.backend.models import ContextItem, DemoRequest, BenchmarkRequest
from build_memora_context_management_system.backend.optimizer import AnalyzerBudget, optimize
from build_memora_context_management_system.backend.provider import GeminiProvider, ProviderFailure, ProviderResult
from build_memora_context_management_system.backend.storage import SessionStore


class ControlledProvider:
    def __init__(self, analyzer_text: str | None = None):
        self.calls: list[tuple[str, bool, str | None]] = []
        self.analyzer_text = analyzer_text

    def complete(
        self, prompt: str, api_key: str | None = None, json_mode: bool = False
    ) -> ProviderResult:
        self.calls.append((prompt, json_mode, api_key))
        if json_mode:
            text = self.analyzer_text
            if text is None:
                ids = [
                    item["id"]
                    for item in json.loads(prompt.split("Items: ", 1)[1])
                ]
                text = json.dumps(
                    {
                        "decisions": [
                            {"id": item, "action": "KEEP"} for item in ids
                        ]
                    }
                )
            return ProviderResult(
                text, 30, 9, thoughts_tokens=7, total_tokens=41
            )
        return ProviderResult(
            "A hypothesis; no verification yet.", 100, 20, total_tokens=125
        )


def test_controlled_correctness_rubric_matches_only_fixture_evidence():
    answer = (
        "Missing application configuration could be the cause in "
        "config/settings.py. Check and verify the configuration; the fix "
        "has not been verified."
    )
    assert evaluate_answer("null-config-crash", answer) == {
        "task_success": True,
        "correctness_score": 1.0,
        "missing_requirements": [],
        "correctness_unavailable_reason": None,
    }
    missing_fact = evaluate_answer(
        "null-config-crash",
        "Missing application configuration might be involved. Check the "
        "configuration before drawing a conclusion.",
    )
    assert missing_fact["task_success"] is False
    assert missing_fact["correctness_score"] == 0.75
    assert missing_fact["missing_requirements"] == ["config_settings_path"]
    unsupported = evaluate_answer(
        "null-config-crash",
        "Missing application configuration might be involved in "
        "config/settings.py; check the configuration. The fix is already verified.",
    )
    assert unsupported["task_success"] is False
    assert unsupported["correctness_score"] == 0.75
    assert unsupported["missing_requirements"] == ["no_unverified_fix_claim"]
    assert evaluate_answer("auth-redirect-loop", answer) == {
        "task_success": None,
        "correctness_score": None,
        "missing_requirements": [],
        "correctness_unavailable_reason": "unknown_task",
    }
    asserted_cause = evaluate_answer(
        "null-config-crash",
        "Missing application configuration might be involved at "
        "config/settings.py. Check the configuration. The root cause is "
        "missing configuration.",
    )
    assert asserted_cause["missing_requirements"] == ["no_unverified_fix_claim"]


def test_unknown_fixture_arm_evaluation_is_unavailable():
    result = run_llm_pair(
        TASKS[1],
        Settings(),
        ControlledProvider(),
        max_steps=1,
        use_analyzer=False,
    )
    for arm in ("baseline", "memora"):
        assert result[arm]["task_success"] is None
        assert result[arm]["correctness_score"] is None
        assert result[arm]["missing_requirements"] == []
        assert result[arm]["correctness_unavailable_reason"] == "unknown_task"


def test_roi_skips_calls_and_invalid_response_keeps_all_with_real_usage():
    item = ContextItem(
        id="probe", role="tool", content="A long observation. " * 150
    )
    provider = ControlledProvider("not json")
    skipped = optimize(
        [item],
        Settings(roi_min_savings=100000),
        budget=AnalyzerBudget(),
        provider=provider,
    )
    assert skipped.roi_status == "below_threshold"
    assert skipped.analyzer_calls == 0
    assert not provider.calls
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
        analyzer_input_price_per_million=1,
        analyzer_output_price_per_million=2,
    )
    budget = AnalyzerBudget()
    failed = optimize([item], config, budget=budget, provider=provider)
    assert failed.status == "analyzer_fallback_keep_all"
    assert failed.roi_status == "attempted_fallback"
    assert (
        failed.analyzer_input_tokens,
        failed.analyzer_output_tokens,
        failed.analyzer_total_tokens,
    ) == (30, 9, 41)
    assert failed.analyzer_usage_status == "complete"
    assert failed.analyzer_cost_usd == 0.000048
    assert failed.analyzer_latency_ms >= 0
    assert budget.calls == 1
    assert [decision.action for decision in failed.decisions] == ["KEEP"]
    for text in (
        '{"decisions":[{"id":"unknown","action":"KEEP"}]}',
        '{"decisions":[{"id":"probe","action":"ERASE"}]}',
    ):
        invalid = optimize([item], config, provider=ControlledProvider(text))
        assert invalid.status == "analyzer_fallback_keep_all"
        assert invalid.analyzer_usage_status == "complete"
        assert (
            invalid.analyzer_input_tokens,
            invalid.analyzer_output_tokens,
            invalid.analyzer_total_tokens,
        ) == (30, 9, 41)
        assert invalid.analyzer_cost_usd == 0.000048
        assert [decision.action for decision in invalid.decisions] == ["KEEP"]


def test_provider_failure_partial_usage_is_counted():
    class Failing:
        def __init__(self, usage: ProviderResult | None):
            self.usage = usage

        def complete(self, prompt, api_key=None, json_mode=False):
            raise ProviderFailure("timeout", self.usage)

    item = ContextItem(
        id="probe", role="tool", content="A long observation. " * 150
    )
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=10,
        main_output_price_per_million=20,
        analyzer_input_price_per_million=1,
        analyzer_output_price_per_million=2,
    )
    result = optimize(
        [item],
        config,
        provider=Failing(ProviderResult("", 4, 8, total_tokens=13)),
    )
    assert result.status == "analyzer_fallback_keep_all"
    assert (
        result.analyzer_input_tokens,
        result.analyzer_output_tokens,
        result.analyzer_total_tokens,
    ) == (4, 8, 13)
    assert result.analyzer_usage_status == "complete"
    assert result.analyzer_cost_usd == 0.00002
    incomplete = optimize(
        [item],
        config,
        provider=Failing(
            ProviderResult("", 4, 8, total_tokens=13, usage_complete=False)
        ),
    )
    assert (
        incomplete.analyzer_input_tokens,
        incomplete.analyzer_output_tokens,
        incomplete.analyzer_total_tokens,
    ) == (4, 8, 13)
    assert incomplete.analyzer_usage_status == "incomplete"
    assert incomplete.analyzer_cost_usd is None
    missing = optimize([item], config, provider=Failing(None))
    assert missing.analyzer_usage_status == "incomplete"
    assert (
        missing.analyzer_input_tokens,
        missing.analyzer_output_tokens,
        missing.analyzer_total_tokens,
    ) == (0, 0, 0)
    assert missing.analyzer_cost_usd is None


def test_equal_fixture_conditions_and_net_analyzer_overhead(monkeypatch):
    monkeypatch.delenv("MAIN_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    provider = ControlledProvider()
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
        analyzer_input_price_per_million=1,
        analyzer_output_price_per_million=2,
    )
    result = run_llm_pair(
        TASKS[0], config, provider, api_key="fake-key", max_steps=2
    )
    calls = provider.calls
    assert len(calls) == 6
    assert all(key == "fake-key" for _, _, key in calls)
    baseline_prompts = [prompt for prompt, mode, _ in calls if not mode]
    assert len(baseline_prompts) == 4
    assert baseline_prompts[0] == baseline_prompts[2]
    assert baseline_prompts[1] == baseline_prompts[3]
    assert result["baseline"]["steps"] == result["memora"]["steps"] == 2
    assert (
        result["baseline"]["main_model"]
        == result["memora"]["main_model"]
        == "gpt-oss:20b"
    )
    assert result["baseline"]["analyzer_model"] is None
    assert result["memora"]["analyzer_model"] == "gemini-3.5-flash-lite"
    assert result["baseline"]["main_latency_ms"] >= 0
    assert result["memora"]["main_latency_ms"] >= 0
    assert result["memora"]["analyzer_latency_ms"] >= 0
    assert (
        result["baseline"]["main_total_tokens"]
        == result["memora"]["main_total_tokens"]
        == 250
    )
    assert result["memora"]["analyzer_calls"] == 2
    assert result["memora"]["analyzer_total_tokens"] == 82
    assert result["memora"]["total_tokens"] == 332
    assert result["net_tokens_saved"] == -82
    assert result["net_cost_saved_usd"] == pytest.approx(-0.000096)
    assert result["baseline"]["task_success"] is False
    assert result["memora"]["task_success"] is False
    assert result["baseline"]["correctness_score"] == 0.25
    assert result["memora"]["missing_requirements"] == list(CRITERIA[:3])
    assert result["memora"]["keep_count"] > 0
    assert result["baseline"]["compression_ratio"] is None
    assert result["memora"]["compression_ratio"] is not None
    assert result["baseline"]["main_cost_usd"] == 0.00028
    assert result["memora"]["analyzer_cost_usd"] == 0.000096
    assert result["memora"]["total_cost_usd"] == 0.000376
    assert (
        result["memora"]["estimated_cost_usd"]
        == result["memora"]["total_cost_usd"]
    )
    assert result["memora"]["main_input_tokens"] == 200
    assert result["memora"]["main_output_tokens"] == 40
    assert result["memora"]["analyzer_input_tokens"] == 60
    assert result["memora"]["analyzer_output_tokens"] == 18
    assert result["memora"]["input_tokens"] == 260
    assert result["memora"]["output_tokens"] == 58
    assert sum(
        result["memora"][f"{action}_count"]
        for action in ("keep", "compress", "drop")
    ) == len(
        [
            event
            for event in result["events"]
            if event["type"] == "decision" and event["variant"] == "memora"
        ]
    )
    decisions = [
        event for event in result["events"] if event["type"] == "decision"
    ]
    assert decisions and all("original_item" in event for event in decisions)
    assert all(
        event["item_id"] == event["original_item"]["id"]
        and event["before_tokens"] == event["original_tokens"]
        and event["after_tokens"] == event["resulting_tokens"]
        and event["content_hash"]
        and event["timestamp"] > 0
        and 0 <= event["score"] <= 1
        for event in decisions
    )


def test_llm_decision_original_precedes_compression_and_is_restorable(
    monkeypatch,
):
    from build_memora_context_management_system.backend.storage import store

    monkeypatch.setattr(store, "persistence_status", "unavailable_tables")
    session = store.create("llm restore")
    result = run_llm_pair(
        TASKS[0],
        Settings(roi_min_savings=0, roi_min_ratio=0),
        ControlledProvider(),
        store,
        session["id"],
        max_steps=3,
    )
    assert result["memora"]["steps"] == 3
    decisions = [
        event
        for event in store.get_events(session["id"])
        if event["type"] == "decision"
        and event["action"] in ("COMPRESS", "DROP")
    ]
    assert decisions
    for event in decisions:
        response = TestClient(api).get(
            f"/v1/sessions/{session['id']}/events/{event['id']}/restore",
            headers={"X-Session-Token": session["session_token"]},
        )
        assert response.status_code == 200
        assert response.json() == {
            "action": event["action"],
            "original_item": event["original_item"],
        }


def test_llm_failures_explicit_and_persisted_original_sanitized(monkeypatch):
    class FailureProvider(ControlledProvider):
        def complete(self, prompt, api_key=None, json_mode=False):
            if not json_mode:
                raise ProviderFailure(
                    "timeout", ProviderResult("", 6, 0, total_tokens=6)
                )
            return super().complete(prompt, api_key, json_mode)

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    store = SessionStore()
    session = store.create("test")
    result = run_llm_pair(
        TASKS[0],
        Settings(roi_min_savings=0, roi_min_ratio=0),
        FailureProvider(),
        store,
        session["id"],
        max_steps=1,
    )
    assert result["provider_status"] == "failed"
    assert result["baseline"]["llm_status"] == "failed:timeout"
    for arm in ("baseline", "memora"):
        assert result[arm]["task_success"] is None
        assert result[arm]["correctness_score"] is None
        assert result[arm]["missing_requirements"] == []
        assert result[arm]["correctness_unavailable_reason"] == "incomplete_run"
    assert result["memora"]["main_total_tokens"] == 6
    assert result["net_tokens_saved"] is None
    assert result["net_input_tokens_saved"] is None
    assert result["net_output_tokens_saved"] is None
    assert result["net_cost_saved_usd"] is None
    metrics = store.get_metrics(session["id"])
    assert sum(row.get("type") != "prompt_savings" for row in metrics) == 2
    assert sum(row.get("type") == "prompt_savings" for row in metrics) == 1
    events = store.get_events(session["id"])
    assert any(
        event.get("original_item", {}).get("content")
        for event in events
        if event["type"] == "decision"
    )
    store.add_event(
        session["id"],
        {
            "type": "decision",
            "original_item": {
                "id": "goal",
                "role": "user",
                "kind": "message",
                "step": 0,
                "content": "API_KEY=private-value",
            },
        },
    )
    assert "private-value" not in str(store.get_events(session["id"]))


def test_compression_ratio_uses_measured_optimization_context(monkeypatch):
    import build_memora_context_management_system.backend.engine as engine

    original_optimize = engine.optimize
    contexts = []

    def measured_optimize(*args, **kwargs):
        result = original_optimize(*args, **kwargs)
        contexts.append((result.before_tokens, result.after_tokens))
        return result

    monkeypatch.setattr(engine, "optimize", measured_optimize)
    result = run_llm_pair(
        TASKS[0],
        Settings(roi_min_savings=0, roi_min_ratio=0),
        ControlledProvider(),
        max_steps=3,
    )
    assert len(contexts) == 3
    assert result["memora"]["compression_ratio"] == round(
        sum(after for _, after in contexts)
        / sum(before for before, _ in contexts),
        6,
    )
    assert result["baseline"]["compression_ratio"] is None
    unpriced = run_llm_pair(
        TASKS[0], Settings(), ControlledProvider(), max_steps=1
    )
    for arm in ("baseline", "memora"):
        assert all(
            unpriced[arm][key] is None
            for key in (
                "main_cost_usd",
                "analyzer_cost_usd",
                "total_cost_usd",
                "estimated_cost_usd",
            )
        )
    assert unpriced["net_cost_saved_usd"] is None

    class SecondArmFails(ControlledProvider):
        def __init__(self):
            super().__init__()
            self.main_calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            if not json_mode:
                self.main_calls += 1
                if self.main_calls == 2:
                    raise ProviderFailure(
                        "timeout", ProviderResult("", 9, 1, total_tokens=11)
                    )
            return super().complete(prompt, api_key, json_mode)

    partial = run_llm_pair(
        TASKS[0],
        Settings(
            main_input_price_per_million=1, main_output_price_per_million=2
        ),
        SecondArmFails(),
        max_steps=1,
        use_analyzer=False,
    )
    assert partial["baseline"]["llm_status"] == "success"
    assert partial["memora"]["llm_status"] == "failed:timeout"
    assert partial["memora"]["main_total_tokens"] == 11
    assert partial["net_tokens_saved"] is None
    assert partial["net_cost_saved_usd"] is None


def test_final_successful_reply_scored_separately_per_arm_and_not_persisted(
    monkeypatch,
):
    class DistinctAnswers(ControlledProvider):
        def __init__(self):
            super().__init__()
            self.main_calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            if json_mode:
                return super().complete(prompt, api_key, json_mode)
            self.main_calls += 1
            answers = (
                "The crash is fixed.",
                "Missing application configuration may be involved at "
                "config/settings.py. Check the configuration; this is not "
                "a verified fix.",
                "Missing application configuration could be involved at "
                "config/settings.py. Check the configuration; verification "
                "is still needed.",
                "Missing application configuration may be involved at "
                "config/settings.py. Check the configuration. The fix is "
                "already verified.",
            )
            return ProviderResult(
                answers[self.main_calls - 1], 100, 20, total_tokens=125
            )

    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    store = SessionStore()
    session = store.create("rubric")
    result = run_llm_pair(
        TASKS[0],
        Settings(),
        DistinctAnswers(),
        store,
        session["id"],
        api_key="private-test-byok",
        max_steps=2,
        use_analyzer=False,
    )
    assert result["baseline"]["task_success"] is True
    assert result["baseline"]["correctness_score"] == 1.0
    assert result["memora"]["task_success"] is False
    assert result["memora"]["missing_requirements"] == [
        "no_unverified_fix_claim"
    ]
    assert result["memora"]["correctness_score"] == 0.75
    metrics = store.get_metrics(session["id"])
    assert sum(row.get("type") != "prompt_savings" for row in metrics) == 2
    assert sum(row.get("type") == "prompt_savings" for row in metrics) == 2
    for data in (
        result,
        store.get_events(session["id"]),
        store.get_metrics(session["id"]),
    ):
        assert "private-test-byok" not in repr(data)
        assert "The crash is fixed." not in repr(data)
        assert "The fix is already verified." not in repr(data)


def test_incomplete_after_a_success_does_not_score_partial_answer():
    class Partial(ControlledProvider):
        def __init__(self):
            super().__init__()
            self.main_calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            if not json_mode:
                self.main_calls += 1
                if self.main_calls == 2:
                    raise ProviderFailure("timeout")
                return ProviderResult(
                    "Missing application configuration may be involved at "
                    "config/settings.py. Check the configuration; not yet verified.",
                    100,
                    20,
                    total_tokens=125,
                )
            return super().complete(prompt, api_key, json_mode)

    result = run_llm_pair(
        TASKS[0], Settings(), Partial(), max_steps=2, use_analyzer=False
    )
    assert result["baseline"]["steps"] == 1
    assert result["baseline"]["task_success"] is None
    assert result["baseline"]["correctness_score"] is None
    assert (
        result["baseline"]["correctness_unavailable_reason"] == "incomplete_run"
    )
    assert result["memora"]["task_success"] is True


def test_benchmark_excludes_failed_pairs_from_means_and_savings(monkeypatch):
    import build_memora_context_management_system.backend.engine as engine

    class FirstFails(ControlledProvider):
        def __init__(self):
            super().__init__()
            self.main_calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            if not json_mode:
                self.main_calls += 1
                if self.main_calls == 1:
                    raise ProviderFailure(
                        "timeout", ProviderResult("", 7, 0, total_tokens=7)
                    )
            return super().complete(prompt, api_key, json_mode)

    monkeypatch.setattr(engine, "TASKS", TASKS[:1])
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
        analyzer_input_price_per_million=1,
        analyzer_output_price_per_million=2,
    )
    task = run_llm_benchmark(3, config, FirstFails(), max_steps=1)["tasks"][0]
    assert task["successful_pairs"] == 2
    assert task["failed_attempts"] == 1
    assert task["runs"][0]["baseline"]["main_total_tokens"] == 7
    assert task["runs"][0]["baseline"]["llm_status"] == "failed:timeout"
    assert task["runs"][0]["net_tokens_saved"] is None
    assert task["runs"][0]["net_cost_saved_usd"] is None
    assert task["mean_baseline_tokens"] == 125
    assert task["mean_net_tokens_saved"] == -41
    assert task["mean_memora_analyzer_cost_usd"] == 0.000048
    assert task["mean_net_cost_saved_usd"] == -0.000048

    class AlwaysFails(ControlledProvider):
        def complete(self, prompt, api_key=None, json_mode=False):
            if not json_mode:
                raise ProviderFailure("timeout")
            return super().complete(prompt, api_key, json_mode)

    failed = run_llm_benchmark(3, config, AlwaysFails(), max_steps=1)["tasks"][
        0
    ]
    assert failed["successful_pairs"] == 0
    assert failed["failed_attempts"] == 3
    assert all(
        failed[key] is None
        for key in (
            "mean_baseline_tokens",
            "mean_memora_tokens",
            "mean_net_tokens_saved",
            "mean_baseline_cost_usd",
            "mean_memora_analyzer_cost_usd",
            "mean_net_cost_saved_usd",
        )
    )


def test_chat_usage_includes_analyzer_and_partial_failure(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module

    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
        analyzer_input_price_per_million=1,
        analyzer_output_price_per_million=2,
    )
    monkeypatch.setattr(api_module, "settings", lambda: config)
    monkeypatch.setattr(api_module, "store", SessionStore())
    monkeypatch.setattr(
        api_module.store, "persistence_status", "unavailable_tables"
    )
    provider = ControlledProvider()
    monkeypatch.setattr(
        GeminiProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: provider.complete(
            prompt, api_key, json_mode
        ),
    )
    client = TestClient(api)
    session = client.post("/v1/sessions", json={}).json()
    payload = {
        "session_id": session["id"],
        "api_key": "test-only-byok-key",
        "items": [
            {
                "id": "observation",
                "role": "tool",
                "content": "Repeated status. " * 100,
            }
        ],
    }
    headers = {"X-Session-Token": session["session_token"]}
    success = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    usage = success["usage"]
    assert success["main_model"] == usage["main_model"] == "gemini-3.8-flash"
    assert (
        success["analyzer_model"]
        == usage["analyzer_model"]
        == "gemini-3.5-flash-lite"
    )
    assert usage["model_role"] == "main"
    assert usage["analyzer_model_role"] == "analyzer"
    assert usage["main_latency_ms"] >= 0
    assert usage["analyzer_latency_ms"] >= 0
    assert usage["main_total_tokens"] == 125
    assert usage["analyzer_total_tokens"] == 41
    assert usage["total_tokens"] == 166
    assert usage["input_tokens"] == 130
    assert usage["output_tokens"] == 29
    assert usage["main_cost_usd"] == 0.00014
    assert usage["analyzer_cost_usd"] == 0.000048
    assert usage["estimated_cost_usd"] == usage["total_cost_usd"] == 0.000188
    assert success["metrics"]["total_tokens"] == 166
    assert success["metrics"]["analyzer_calls"] == 1

    def fail_main(self, prompt, api_key=None, json_mode=False):
        if json_mode:
            return provider.complete(prompt, api_key, json_mode)
        raise ProviderFailure(
            "timeout", ProviderResult("", 4, 2, total_tokens=7)
        )

    monkeypatch.setattr(GeminiProvider, "complete", fail_main)
    failure = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    assert failure["provider_status"] == "failed:timeout"
    assert failure["usage"]["main_total_tokens"] == 7
    assert failure["usage"]["total_tokens"] == 48
    assert failure["usage"]["total_cost_usd"] == 0.000056
    assert failure["metrics"]["total_cost_usd"] == 0.000056
    assert "test-only-byok-key" not in repr(
        api_module.store.get_metrics(session["id"])
    )

    def fail_without_usage(self, prompt, api_key=None, json_mode=False):
        if json_mode:
            return provider.complete(prompt, api_key, json_mode)
        raise ProviderFailure("timeout")

    monkeypatch.setattr(GeminiProvider, "complete", fail_without_usage)
    failure = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    assert failure["usage"]["main_total_tokens"] is None
    assert failure["usage"]["total_tokens"] is None
    assert failure["usage"]["usage_status"] == "incomplete"
    assert failure["usage"]["analyzer_total_tokens"] == 41
    assert failure["usage"]["total_cost_usd"] is None
    monkeypatch.setattr(
        api_module,
        "settings",
        lambda: Settings(roi_min_savings=0, roi_min_ratio=0),
    )
    unpriced = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    assert unpriced["usage"]["estimated_cost_usd"] is None
    assert unpriced["metrics"]["analyzer_cost_usd"] is None
    payload["use_analyzer"] = False
    no_usage = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    assert no_usage["provider_status"] == "failed:timeout"
    assert no_usage["usage"] is None
    assert no_usage["metrics"]["input_tokens"] is None
    assert no_usage["metrics"]["total_tokens"] is None
    assert no_usage["metrics"]["estimated_cost_usd"] is None


def test_benchmark_real_repeats_and_api_modes_without_live_provider(
    monkeypatch,
):
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    provider = ControlledProvider()
    result = run_llm_benchmark(
        3, Settings(roi_min_savings=100000), provider, max_steps=1
    )
    assert result["task_count"] == 8
    assert len([call for call in provider.calls if not call[1]]) == 48
    assert all(task["mean_baseline_tokens"] == 125 for task in result["tasks"])
    assert all(
        task["mean_memora_analyzer_tokens"] == 0 for task in result["tasks"]
    )
    with pytest.raises(ValueError):
        run_llm_benchmark(2, Settings(), provider)
    assert (
        DemoRequest().execution_mode
        == BenchmarkRequest().execution_mode
        == "deterministic"
    )
    assert DemoRequest().max_steps == 3
    import build_memora_context_management_system.backend.api as api_module

    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.setattr(
        api_module.store, "persistence_status", "unavailable_tables"
    )
    monkeypatch.setattr(
        GeminiProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: (
            ControlledProvider().complete(prompt, api_key, json_mode)
        ),
    )
    client = TestClient(api)
    response = client.post(
        "/v1/demo/run",
        json={"execution_mode": "llm", "max_steps": 1, "use_analyzer": False},
    )
    assert response.status_code == 200
    demo = response.json()
    assert demo["execution_mode"] == "llm"
    assert demo["main_model"] == "gemini-3.8-flash"
    assert demo["analyzer_model"] is None
    assert demo["model_role"] == "main"
    assert demo["analyzer_model_role"] is None
    assert demo["result"]["baseline"]["steps"] == 1
    assert demo["result"]["baseline"]["main_model"] == "gemini-3.8-flash"
    assert demo["result"]["memora"]["analyzer_model"] is None
    eligible_demo = client.post(
        "/v1/demo/run",
        json={"execution_mode": "llm", "max_steps": 1, "use_analyzer": True},
    )
    assert eligible_demo.status_code == 200
    eligible_data = eligible_demo.json()
    assert eligible_data["main_model"] == "gemini-3.8-flash"
    assert eligible_data["analyzer_model"] == "gemini-3.5-flash-lite"
    assert eligible_data["model_role"] == "main"
    assert eligible_data["analyzer_model_role"] == "analyzer"
    assert eligible_data["result"]["baseline"]["analyzer_model"] is None
    assert (
        client.post(
            "/v1/demo/run", json={"execution_mode": "llm", "max_steps": 11}
        ).status_code
        == 422
    )
    monkeypatch.setattr(api_module, "run_llm_benchmark", lambda *args: result)
    monkeypatch.setattr(api_module.store, "save_benchmark", lambda row: None)
    benchmark_response = client.post(
        "/v1/benchmarks/run", json={"execution_mode": "llm", "repeats": 3}
    )
    assert benchmark_response.status_code == 200
    benchmark_data = benchmark_response.json()
    assert benchmark_data["execution_mode"] == "llm"
    assert benchmark_data["main_model"] == "gemini-3.8-flash"
    assert benchmark_data["analyzer_model"] == "gemini-3.5-flash-lite"
    assert benchmark_data["model_role"] == "main"
    assert benchmark_data["analyzer_model_role"] == "analyzer"
    assert (
        benchmark_data["tasks"][0]["runs"][0]["baseline"]["main_model"]
        == "gemini-3.8-flash"
    )
