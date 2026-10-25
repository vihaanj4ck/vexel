import subprocess
from dataclasses import asdict

import pytest

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.eval.product_validation import (
    harness,
)
from build_memora_context_management_system.backend.eval.product_validation.grading import (
    grade_recovery_turns,
)
from build_memora_context_management_system.backend.eval.product_validation.report import (
    interpretation_block,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
    aggregate_turns,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import (
    AnalyzerBudget,
    _analyze_prompt,
    compress,
    optimize,
    protected,
    roi_eligible,
    tokens,
)
from build_memora_context_management_system.backend.provider import ProviderResult
from build_memora_context_management_system.backend.security import parse_rate


class CountingAnalyzer:
    def __init__(self):
        self.calls = 0

    def complete(self, prompt, api_key=None, json_mode=False):
        self.calls += 1
        return ProviderResult('{"decisions":[]}', 10, 10)


def _long_window() -> list[ContextItem]:
    notes = [
        ContextItem(id=f"u{i}", role="user", content=f"Plain user note number {i}. " * 20)
        for i in range(30)
    ]
    chatter = [
        ContextItem(id=f"a{i}", role="assistant", content="A long observation. " * 60)
        for i in range(3)
    ]
    return notes + chatter


def test_roi_gate_counts_real_analyzer_prompt_cost():
    items = _long_window()
    analyzer = CountingAnalyzer()
    assert not roi_eligible(items, Settings(), AnalyzerBudget())
    result = optimize(items, Settings(), AnalyzerBudget(), analyzer)
    assert analyzer.calls == 0
    assert result.roi_status == "below_threshold"


def test_roi_gate_still_allows_large_compressible_output():
    big = ContextItem(id="t", role="tool", content="A long observation. " * 600)
    assert roi_eligible([big], Settings(), AnalyzerBudget())


def test_roi_gate_boundary_is_exactly_ratio_times_measured_prompt():
    items = _long_window()
    opportunity = sum(
        tokens(i.content) - tokens(compress(i.content)) for i in items if not protected(i)
    )
    cost = tokens(_analyze_prompt(items))
    assert cost > 250
    at = Settings(roi_min_savings=0, roi_min_ratio=opportunity / cost * 0.999)
    above = Settings(roi_min_savings=0, roi_min_ratio=opportunity / cost * 1.01)
    assert roi_eligible(items, at, AnalyzerBudget())
    assert not roi_eligible(items, above, AnalyzerBudget())


def test_roi_gate_keeps_configured_estimate_as_minimum_cost():
    big = ContextItem(id="t", role="tool", content="A long observation. " * 600)
    config = Settings(roi_min_savings=0, roi_min_ratio=1, analyzer_estimated_tokens=100000)
    assert not roi_eligible([big], config, AnalyzerBudget())


def test_eligible_large_output_still_compresses_with_unchanged_accounting():
    big = ContextItem(id="t", role="tool", content="A long observation. " * 600)

    class Compressor:
        calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            Compressor.calls += 1
            return ProviderResult('{"decisions":[{"id":"t","action":"COMPRESS"}]}', 300, 20)

    result = optimize([big], Settings(), AnalyzerBudget(), Compressor())
    assert Compressor.calls == 1
    assert [d.action for d in result.decisions] == ["COMPRESS"]
    decision = result.decisions[0]
    assert result.before_tokens - result.after_tokens == (
        decision.original_tokens - decision.resulting_tokens
    )
    assert result.analyzer_input_tokens == 300


def test_harness_server_logs_never_use_an_undrained_pipe(monkeypatch, tmp_path):
    seen = {}

    def fake_popen(cmd, **kwargs):
        seen.update(kwargs)
        return object()

    monkeypatch.setattr(harness.subprocess, "Popen", fake_popen)
    log = tmp_path / "run" / "pm_off.server.log"
    harness.start_api_server(False, 8765, log)
    assert subprocess.PIPE not in (seen["stdout"], seen["stderr"])
    assert seen["stderr"] == subprocess.STDOUT
    assert log.exists()


def test_harness_raises_the_real_rate_limit_buckets(monkeypatch):
    monkeypatch.delenv("MEMORA_RATE_LIMIT_CHAT", raising=False)
    env = harness._server_env(True, 8765)
    assert parse_rate("chat", env["MEMORA_RATE_LIMIT_CHAT"])[0] >= 1000
    assert parse_rate("sessions", env["MEMORA_RATE_LIMIT_SESSIONS"])[0] >= 1000


def test_context_preflight_rejects_truncating_ollama(monkeypatch):
    monkeypatch.setattr(harness, "ollama_prompt_tokens_read", lambda m, n: 2050)
    with pytest.raises(RuntimeError, match="OLLAMA_CONTEXT_LENGTH"):
        harness.require_untruncated_context("gpt-oss:20b", 16000)
    monkeypatch.setattr(harness, "ollama_prompt_tokens_read", lambda m, n: 16004)
    harness.require_untruncated_context("gpt-oss:20b", 16000)
    harness.require_untruncated_context("gpt-oss:20b", 0)


def test_truncated_turns_are_flagged_and_invalidate_the_report():
    ok = TurnTelemetry(turn=1, user_item_id="u-1", main_input_tokens=5100, input_tokens_pruned=5000)
    cut = TurnTelemetry(turn=2, user_item_id="u-2", main_input_tokens=2050, input_tokens_pruned=6000)
    small = TurnTelemetry(turn=3, user_item_id="u-3", main_input_tokens=300, input_tokens_pruned=600)
    assert not ok.prompt_truncation_suspected
    assert cut.prompt_truncation_suspected
    assert not small.prompt_truncation_suspected
    compacted = TurnTelemetry(
        turn=4, user_item_id="u-4", main_input_tokens=5000,
        input_tokens_pruned=12640, pm_actual_tokens_removed=8000,
        pm_injected_tokens=400,
    )
    really_cut = TurnTelemetry(
        turn=5, user_item_id="u-5", main_input_tokens=2000,
        input_tokens_pruned=12640, pm_actual_tokens_removed=8000,
        pm_injected_tokens=400,
    )
    assert compacted.prompt_tokens_sent == 5040
    assert not compacted.prompt_truncation_suspected
    assert really_cut.prompt_truncation_suspected
    assert TurnTelemetry(**asdict(cut)) == cut
    totals = aggregate_turns([ok, cut, small])
    assert totals.truncated_turns == 1
    recovery = {"score": "0/4", "passed": 0}
    assert "INVALID RUN" in interpretation_block(recovery, recovery, totals, totals)
    clean = aggregate_turns([ok])
    assert "INVALID RUN" not in interpretation_block(recovery, recovery, clean, clean)


def _recovery_row(qid, **kw):
    return TurnTelemetry(turn=1, user_item_id="u-1", recovery_id=qid, **kw)


def test_turn_outcomes_distinguish_failure_kinds():
    cases = {
        "answered": dict(provider_status="success", answer_preview="Supabase"),
        "malformed_response": dict(provider_status="success", answer_preview=None),
        "empty_response": dict(provider_status="failed:empty_response"),
        "provider_timeout": dict(provider_status="failed:timeout"),
        "provider_error": dict(provider_status="failed:rate_limited"),
        "harness_timeout": dict(error="TimeoutError: timed out"),
        "http_error": dict(error="RuntimeError: HTTP 429 /v1/chat/completions: {}"),
        "transport_error": dict(error="ConnectionResetError: reset"),
    }
    rows = [_recovery_row(None, **kw) for kw in cases.values()]
    assert [r.answer_outcome for r in rows] == list(cases)
    assert aggregate_turns(rows).outcomes == {k: 1 for k in cases}


def test_recovery_grades_name_the_failure_cause_without_changing_scores():
    answers = {
        "q1_original_db": "We first chose MongoDB.",
        "q2_migration_reason": None,
        "q3_transition_summary": None,
        "q4_continue": "We continue on MySQL.",
    }
    turns = [
        _recovery_row("q1_original_db", provider_status="success", answer_preview="MongoDB"),
        _recovery_row("q2_migration_reason", provider_status="failed:timeout"),
        _recovery_row(
            "q3_transition_summary",
            provider_status="failed:empty_response",
            main_input_tokens=2050,
            input_tokens_pruned=8000,
        ),
        _recovery_row("q4_continue", provider_status="success", answer_preview="MySQL"),
    ]
    plain = grade_recovery_turns(answers)
    explained = grade_recovery_turns(answers, turns)
    assert plain["score"] == explained["score"] == "1/4"
    q = {g["question_id"]: g for g in explained["questions"]}
    assert q["q1_original_db"]["failure_cause"] is None
    assert q["q2_migration_reason"]["failure_cause"] == "provider_timeout"
    assert q["q3_transition_summary"]["failure_cause"] == "empty_response"
    assert q["q3_transition_summary"]["prompt_truncated"] is True
    assert q["q4_continue"]["failure_cause"] == "graded_fail"
    assert [g["missing"] for g in plain["questions"]] == [g["missing"] for g in explained["questions"]]


def test_harness_uses_long_eval_timeout_without_overriding_operator(monkeypatch):
    monkeypatch.delenv("MEMORA_TIMEOUT_MS", raising=False)
    assert harness._server_env(True, 8765)["MEMORA_TIMEOUT_MS"] == "120000"
    monkeypatch.setenv("MEMORA_TIMEOUT_MS", "60000")
    assert harness._server_env(True, 8765)["MEMORA_TIMEOUT_MS"] == "60000"
    assert Settings().timeout_ms <= 120000


def test_suite_never_points_the_store_at_live_supabase():
    from build_memora_context_management_system.backend import storage

    assert storage.store.persistence_status == "not_configured"
