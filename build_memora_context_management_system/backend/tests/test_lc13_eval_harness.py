"""LC13 evaluation harness: discovery, selection, failure handling, accounting, integrity.

No live Ollama or Gemini: main calls and analyzers are injected fakes, and the
conversation is a deterministic dry-run generated session.
"""

import copy
import json
from pathlib import Path

import httpx
import pytest

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval import lc13_harness as H
from build_memora_context_management_system.backend.eval.lc13_eval_llm import (
    arm_messages,
    make_main_call,
    ollama_provider_for_lc13_eval,
)
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    blueprint_by_id,
)
from build_memora_context_management_system.backend.eval.lc13_gen_questions import (
    questions_for_checkpoint,
)
from build_memora_context_management_system.backend.eval.lc13_generator import (
    generate_session,
    save_session_bundle,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    GeneratedSessionError,
    list_generated_sessions,
    scenario_from_generated_dir,
    select_generated_sessions,
)
from build_memora_context_management_system.backend.eval.lc13_scoring import grade_answer
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.progress_memory import (
    AnalysisOutcome,
    AnalyzerFailure,
    ProgressMemoryConfig,
)
from build_memora_context_management_system.backend.provider import ProviderResult

PROVIDER = "build_memora_context_management_system.backend.provider"


# ---------------------------------------------------------------- fixtures / fakes


def _write_session(root: Path, session_id="gen_backend_migration", turns=80) -> Path:
    bp = blueprint_by_id("gen_backend_migration")
    data = generate_session(bp, turns, None, dry_run=True)
    data["session_id"] = session_id
    return save_session_bundle(data, root)


@pytest.fixture(scope="module")
def gen_root(tmp_path_factory):
    root = tmp_path_factory.mktemp("generated")
    _write_session(root)
    return root


@pytest.fixture()
def scenario(gen_root):
    return scenario_from_generated_dir(gen_root / "gen_backend_migration")


def ok_main(messages):
    text = "We use Supabase now; before that MongoDB. Redis was not used. Next: tests."
    return (
        text,
        "success",
        ProviderResult(
            text=text, input_tokens=100, output_tokens=20, total_tokens=120,
            thoughts_tokens=5, finish_reason="stop",
        ),
        None,
        10.0,
    )


def main_failing_on(question_prefix, status="failed:empty_response"):
    def call(messages):
        # the question may be merged after a trailing tool/user item (same-role merge)
        if question_prefix in messages[-1]["content"]:
            return (None, status, None, None, 3.0)
        return ok_main(messages)

    return call


class CountingAnalyzer:
    """Records every batch it is given; bills fixed tokens per call."""

    def __init__(self, log):
        self.log = log

    def analyze(self, existing, batch, api_key=None):
        self.log.append([i.id for i in batch])
        return AnalysisOutcome(ops=[], input_tokens=10, output_tokens=5, total_tokens=15)


class LoggingOracleAnalyzer:
    """Scenario oracle with a call log. Non-empty ops mark batches seen (production mark_seen)."""

    def __init__(self, scenario, log: list):
        self._inner = H.ScenarioOracle(scenario)
        self.log = log

    def analyze(self, existing, batch, api_key=None):
        self.log.append([i.id for i in batch])
        return self._inner.analyze(existing, batch, api_key)


class FailingAnalyzer:
    def analyze(self, existing, batch, api_key=None):
        raise AnalyzerFailure("provider_unavailable", usage=(7, 0, 7))


def eager_pm_config():
    """Same gates, thresholds low enough for short dry-run text to trigger analysis."""
    return ProgressMemoryConfig(
        enabled=True,
        context_budget_tokens=H.DEFAULT_TOKEN_BUDGET,
        window_items=80,
        maintain_ratio=0.5,
        min_new_tokens=1,
        force_new_tokens=60,
        cooldown_seconds=60,
    )


def run(sc, *, analyzer_factory, main_call=ok_main, run_main=True, monkeypatch=None):
    if monkeypatch is not None:
        monkeypatch.setattr(H, "pm_config_for_eval", eager_pm_config)
    return H.run_session(
        sc,
        analyzer_mode="oracle",
        run_main=run_main,
        token_budget=H.DEFAULT_TOKEN_BUDGET,
        main_call=main_call,
        analyzer_factory=analyzer_factory,
    )


def report_of(sessions):
    report = {"sessions": sessions, "aggregate": H.aggregate_report(sessions)}
    report["integrity"] = {"problems": H.validate_report(report)}
    return report


# ---------------------------------------------------------------- discovery / parsing


def test_generated_discovery_finds_complete_sessions_only(tmp_path):
    _write_session(tmp_path, "gen_a", 60)
    _write_session(tmp_path, "gen_b", 60)
    # incomplete, wrong source, malformed
    bad = tmp_path / "gen_incomplete"
    bad.mkdir()
    (bad / "session.json").write_text(json.dumps({"status": "partial"}))
    other = tmp_path / "gen_other"
    other.mkdir()
    (other / "session.json").write_text(json.dumps({"status": "complete", "source": "labelled_replay"}))
    broken = tmp_path / "gen_broken"
    broken.mkdir()
    (broken / "session.json").write_text("{not json")
    skipped: list[dict] = []
    found = list_generated_sessions(tmp_path, skipped=skipped)
    assert [p.name for p in found] == ["gen_a", "gen_b"]
    assert {Path(s["path"]).name for s in skipped} == {"gen_incomplete", "gen_other", "gen_broken"}


def test_session_json_parsed_with_integer_turns_and_transcript_list(gen_root, scenario):
    session = json.loads((gen_root / "gen_backend_migration" / "session.json").read_text())
    assert isinstance(session["turns"], int) and isinstance(session["transcript"], list)
    assert scenario.turns == session["turns"] == 80
    assert scenario.source == "ollama_generated_replay"
    assert len(H.turn_rows(scenario)) == 80
    # stored checkpoints (25/45/65) plus the final turn so late events are tested
    assert scenario.checkpoints == [25, 45, 55, 65, 70]


def test_turns_list_is_tolerated_and_transcript_is_authoritative(tmp_path):
    path = _write_session(tmp_path, "gen_x", 62)
    session = json.loads((path / "session.json").read_text())
    session["turns"] = list(range(62))  # wrong shape: must not be used as the conversation
    (path / "session.json").write_text(json.dumps(session))
    sc = scenario_from_generated_dir(path)
    assert sc.turns == 62 and len(H.turn_rows(sc)) == 62


def test_missing_transcript_is_an_explicit_error(tmp_path):
    path = _write_session(tmp_path, "gen_y", 60)
    session = json.loads((path / "session.json").read_text())
    session.pop("transcript")
    (path / "session.json").write_text(json.dumps(session))
    (path / "transcript.json").unlink()
    with pytest.raises(GeneratedSessionError):
        scenario_from_generated_dir(path)


# ---------------------------------------------------------------- selection / CLI


def test_select_generated_exact_session_and_max_sessions(tmp_path):
    _write_session(tmp_path, "gen_a", 60)
    _write_session(tmp_path, "gen_b", 60)
    assert [p.name for p in select_generated_sessions(tmp_path, max_sessions=1)] == ["gen_a"]
    assert [p.name for p in select_generated_sessions(tmp_path, session_id="gen_b")] == ["gen_b"]
    with pytest.raises(GeneratedSessionError):
        select_generated_sessions(tmp_path, session_id="nope")
    with pytest.raises(GeneratedSessionError):
        select_generated_sessions(tmp_path / "empty")


def _args(*argv):
    return H.build_parser().parse_args(list(argv))


def test_generated_flag_never_selects_a_replay(gen_root):
    scs, info = H.select_scenarios(_args("--generated-dir", str(gen_root), "--max-sessions", "1"))
    assert [s.id for s in scs] == ["gen_backend_migration"]
    assert all(s.source == "ollama_generated_replay" for s in scs)
    assert info["source_kind"] == "generated"


def test_max_sessions_one_means_exactly_one_from_selected_source(tmp_path):
    _write_session(tmp_path, "gen_a", 60)
    _write_session(tmp_path, "gen_b", 60)
    scs, _ = H.select_scenarios(_args("--generated-dir", str(tmp_path), "--max-sessions", "1"))
    assert len(scs) == 1 and scs[0].source == "ollama_generated_replay"
    replays, info = H.select_scenarios(_args("--replays", "--max-sessions", "1"))
    assert len(replays) == 1 and replays[0].source == "labelled_replay"
    assert info["source_kind"] == "replays"


def test_replays_default_is_preserved_and_flagged():
    scs, info = H.select_scenarios(_args())
    assert len(scs) == 13 and info["defaulted_to_replays"] is True


def test_conflicting_or_unknown_selection_is_an_error(gen_root):
    with pytest.raises(H.SelectionError):
        H.select_scenarios(_args("--replays", "--generated-dir", str(gen_root)))
    with pytest.raises(H.SelectionError):
        H.select_scenarios(_args("--generated-dir", str(gen_root), "--generated-session", "missing"))
    with pytest.raises(H.SelectionError):
        H.select_scenarios(_args("--replay-session", "missing"))
    with pytest.raises(H.SelectionError):
        H.select_scenarios(_args("--generated-dir", str(gen_root) + "_nope"))


# ---------------------------------------------------------------- ground truth as of checkpoint


def test_questions_are_derived_as_of_the_checkpoint_not_final_state(scenario):
    ledger = GroundTruthLedger.from_dict(
        json.loads((Path(scenario.artifact_dir) / "ground_truth.json").read_text())
    )
    q25 = {q.id: q for q in questions_for_checkpoint(ledger, 25)}
    assert "db_previous" not in q25 and "redis_superseded" not in q25 and "auth_complete" not in q25
    assert grade_answer(q25["db_current"], "We use MongoDB.").score == 1.0
    assert grade_answer(q25["db_current"], "We use Supabase.").score == 0.0

    q45 = {q.id: q for q in questions_for_checkpoint(ledger, 45)}
    assert grade_answer(q45["db_current"], "Still MongoDB in production").score == 1.0
    assert grade_answer(q45["db_planned"], "We plan to move to Supabase").score == 1.0

    q65 = {q.id: q for q in questions_for_checkpoint(ledger, 65)}
    assert grade_answer(q65["db_current"], "Supabase (Postgres).").score == 1.0
    assert grade_answer(q65["db_previous"], "MongoDB").score == 1.0
    assert q65["db_previous"].evidence_turns == (10, 18)
    assert "auth_complete" not in q65  # auth is only completed at turn 70

    q70 = {q.id: q for q in questions_for_checkpoint(ledger, 70)}
    assert "auth_complete" in q70 and "auth_signin_phrase" in q70


def test_stale_current_database_is_flagged_not_just_wrong(scenario):
    ledger = GroundTruthLedger.from_dict(
        json.loads((Path(scenario.artifact_dir) / "ground_truth.json").read_text())
    )
    q = {x.id: x for x in questions_for_checkpoint(ledger, 65)}["db_current"]
    g = grade_answer(q, "We are using MongoDB.")
    assert g.score == 0.0 and g.stale_hits
    assert not grade_answer(q, "Supabase now, migrated from MongoDB.").stale_hits


def test_redis_rubric_uses_word_boundaries_and_rejects_yes(scenario):
    ledger = GroundTruthLedger.from_dict(
        json.loads((Path(scenario.artifact_dir) / "ground_truth.json").read_text())
    )
    q = {x.id: x for x in questions_for_checkpoint(ledger, 65)}["redis_superseded"]
    assert grade_answer(q, "No, Redis was rejected.").score == 1.0
    assert grade_answer(q, "Yes, Redis is our cache (see the notes).").score == 0.0


def test_ledger_state_at_keeps_history():
    ledger = GroundTruthLedger()
    ledger.apply(event_id="a", turn=10, key="database", value="MongoDB", status="planned")
    ledger.apply(event_id="b", turn=18, key="database", value="MongoDB", status="implemented")
    ledger.apply(event_id="c", turn=38, key="database", value="Supabase", status="planned",
                 previous="MongoDB", reason="write scaling limits")
    ledger.apply(event_id="d", turn=48, key="database", value="Supabase", status="implemented")
    assert ledger.state_at("database", 9) is None
    s25 = ledger.state_at("database", 25)
    assert (s25["current"], s25["previous"], s25["status"]) == ("MongoDB", None, "implemented")
    s45 = ledger.state_at("database", 45)
    assert (s45["current"], s45["implemented"], s45["previous"]) == ("Supabase", "MongoDB", "MongoDB")
    s60 = ledger.state_at("database", 60)
    assert (s60["current"], s60["previous"], s60["status"]) == ("Supabase", "MongoDB", "implemented")
    assert len(s60["history"]) == 4


# ---------------------------------------------------------------- A/B/C/D + provider failures


def test_abcd_execute_and_result_json_is_consistent(scenario, monkeypatch):
    log: list[list[str]] = []
    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer(log), monkeypatch=monkeypatch)
    assert [c["turn"] for c in sess["checkpoints"]] == [25, 45, 55, 65, 70]
    for cp in sess["checkpoints"]:
        assert set(cp["arms"]) == {"A", "B", "C", "D"}
        for arm, a in cp["arms"].items():
            assert len(a["detail"]) == cp["n_questions"] > 0
            assert ("analyzer" in a) == (arm in ("C", "D"))
            assert a["main"]["failures"] == 0
    report = report_of([sess])
    assert report["integrity"]["problems"] == []
    json.loads(json.dumps(report))  # fully serializable
    rows = [r for cp in sess["checkpoints"] for r in cp["arms"]["A"]["detail"]]
    assert all(r["main"]["finish_reason"] == "stop" and r["main"]["reasoning_tokens"] == 5 for r in rows)


def test_provider_failure_is_recorded_and_never_graded_as_wrong(scenario, monkeypatch):
    sess = run(
        scenario,
        analyzer_factory=lambda: CountingAnalyzer([]),
        main_call=main_failing_on("What database did we use before"),
        monkeypatch=monkeypatch,
    )
    report = report_of([sess])
    assert report["integrity"]["problems"] == []
    agg = report["aggregate"]
    n_prev = sum(
        1 for cp in sess["checkpoints"] for r in cp["arms"]["A"]["detail"] if r["question_id"] == "db_previous"
    )
    n_prev = sum(
        1 for cp in sess["checkpoints"] for r in cp["arms"]["A"]["detail"] if r["question_id"] == "db_previous"
    )
    assert n_prev >= 2
    for arm in "ABCD":
        assert agg["main_failures_by_arm"][arm] == n_prev
        assert agg["main_failure_status_by_arm"][arm] == {"failed:empty_response": n_prev}
        assert agg["graded_questions_by_arm"][arm] == agg["total_questions_by_arm"][arm] - n_prev
    for cp in sess["checkpoints"]:
        for r in cp["arms"]["C"]["detail"]:
            if r["question_id"] == "db_previous":
                assert r["graded"] is False and r["grade"] is None
                assert r["main"]["status"] == "failed:empty_response"
                assert r["main"]["failure"] == "failed:empty_response"
                assert r["main"]["ok"] is False and r["main"]["usage_reported"] is False
                assert r["grading_mode"] == "not_graded"


def test_all_calls_failing_yields_none_scores_not_zero(scenario, monkeypatch):
    sess = run(
        scenario,
        analyzer_factory=lambda: CountingAnalyzer([]),
        main_call=lambda m: (None, "failed:timeout", None, None, 1.0),
        monkeypatch=monkeypatch,
    )
    agg = H.aggregate_report([sess])
    assert all(v is None for v in agg["mean_grade_pct_by_arm"].values())
    assert all(v is None for v in agg["question_weighted_pct_by_arm"].values())
    assert all(v > 0 for v in agg["main_failures_by_arm"].values())


def test_success_with_empty_text_counts_as_failure(scenario, monkeypatch):
    sess = run(
        scenario,
        analyzer_factory=lambda: CountingAnalyzer([]),
        main_call=lambda m: ("   ", "success", None, None, 1.0),
        monkeypatch=monkeypatch,
    )
    r = sess["checkpoints"][0]["arms"]["A"]["detail"][0]
    assert r["main"]["failure"] == "failed:empty_text" and r["graded"] is False


def test_over_budget_prompt_is_skipped_not_graded(scenario, monkeypatch):
    monkeypatch.setattr(H, "pm_config_for_eval", eager_pm_config)
    sess = H.run_session(
        scenario, analyzer_mode="oracle", run_main=True, token_budget=50,
        main_call=ok_main, analyzer_factory=lambda: CountingAnalyzer([]),
    )
    arm_a = sess["checkpoints"][0]["arms"]["B"]
    over = [r for r in arm_a["detail"] if r["over_budget"]]
    assert over and all(r["graded"] is False and r["main"]["status"] == "skipped:over_budget" for r in over)
    assert arm_a["main"]["skipped"] == len(over)


def test_no_main_mode_grades_prompt_presence_and_labels_it(scenario, monkeypatch):
    sess = run(
        scenario, analyzer_factory=lambda: CountingAnalyzer([]), run_main=False,
        main_call=None, monkeypatch=monkeypatch,
    )
    rows = sess["checkpoints"][0]["arms"]["A"]["detail"]
    assert all(r["grading_mode"] == "prompt_fact_presence" and r["graded"] for r in rows)
    assert report_of([sess])["integrity"]["problems"] == []


# ---------------------------------------------------------------- analyzer behaviour


def test_replay_analyzes_each_item_at_most_once_per_pm_arm(scenario):
    """Incremental replay bills fewer analyzer batches than restarting replay each checkpoint."""
    from collections import Counter

    def count_u1(incremental: bool) -> int:
        log: list[list[str]] = []
        factory = lambda: LoggingOracleAnalyzer(scenario, log)
        pm = eager_pm_config()
        if incremental:
            rs = H.ReplaySession(
                scenario, settings(), pm, "oracle", analyzer_factory=factory
            )
            for cp in scenario.checkpoints:
                rs.advance_to(cp)
                rs.settle()
        else:
            for cp in scenario.checkpoints:
                rs = H.ReplaySession(
                    scenario, settings(), pm, "oracle", analyzer_factory=factory
                )
                rs.advance_to(cp)
                rs.settle()
        flat = [i for batch in log for i in batch]
        assert flat, "analyzer was never called; gates misconfigured for the test"
        return Counter(flat)["u-1"]

    incremental_u1 = count_u1(True)
    scratch_u1 = count_u1(False)
    assert incremental_u1 < scratch_u1


def test_valid_empty_analyzer_leaves_batch_unseen_for_retry(scenario):
    """ops=[] with no rejected rows does not mark_seen; the same ids may be re-analyzed."""
    from collections import Counter

    log: list[list[str]] = []
    rs = H.ReplaySession(
        scenario,
        settings(),
        eager_pm_config(),
        "oracle",
        analyzer_factory=lambda: CountingAnalyzer(log),
    )
    for cp in scenario.checkpoints:
        rs.advance_to(cp)
        rs.settle()
    counts = Counter(i for batch in log for i in batch)
    assert counts["u-1"] > 2


def test_analyzer_tokens_are_separate_and_add_up(scenario, monkeypatch):
    log: list[list[str]] = []
    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer(log), monkeypatch=monkeypatch)
    report = report_of([sess])
    assert report["integrity"]["problems"] == []
    agg = report["aggregate"]
    for arm in "CD":
        a = agg["analyzer_by_arm"][arm]
        assert a["total_tokens"] == 15 * a["calls_attempted"]
        assert a["input_tokens"] == 10 * a["calls_attempted"]
        assert a["output_tokens"] == 5 * a["calls_attempted"]
        st = agg["system_tokens_by_arm"][arm]
        assert st["analyzer_total_tokens"] == a["total_tokens"]
        assert st["main_reported_total_tokens"] == agg["main_reported_tokens_by_arm"][arm]["total"]
        assert st["system_total_tokens"] == st["analyzer_total_tokens"] + st["main_reported_total_tokens"]
        # per-checkpoint replay deltas add up to the session replay total
        assert sum(
            cp["arms"][arm]["analyzer"]["replay_delta"]["total_tokens"] for cp in sess["checkpoints"]
        ) == sess["replay_analyzer_total"][arm]["total_tokens"]
    for arm in "AB":
        assert agg["system_tokens_by_arm"][arm]["analyzer_total_tokens"] == 0
    assert agg["cumulative_analyzer_tokens_cd"] == (
        agg["analyzer_by_arm"]["C"]["total_tokens"] + agg["analyzer_by_arm"]["D"]["total_tokens"]
    )
    # main tokens: estimated prompt tokens never include analyzer tokens
    assert agg["main_reported_tokens_by_arm"]["C"]["total"] == (
        agg["main_reported_tokens_by_arm"]["C"]["input"] + agg["main_reported_tokens_by_arm"]["C"]["output"]
    )


def test_analyzer_failure_is_counted_and_memory_is_not_fabricated(scenario, monkeypatch):
    sess = run(scenario, analyzer_factory=lambda: FailingAnalyzer(), monkeypatch=monkeypatch)
    for arm in "CD":
        t = sess["replay_analyzer_total"][arm]
        assert t["calls_failed"] >= 1 and t["calls_applied"] == 0
        assert t["failure_categories"] == {"failed:provider_unavailable": t["calls_failed"]}
        assert t["total_tokens"] == 7 * t["calls_failed"]  # billed usage still recorded
        last = sess["checkpoints"][-1]
        assert last[f"memory_entries_{arm}"] == []  # no fabricated memory
    assert report_of([sess])["integrity"]["problems"] == []


def test_analyzer_cooldown_uses_simulated_seconds_not_turn_numbers(scenario, monkeypatch):
    """After a failure the 60 s cool-down must expire a couple of turns later
    (SIM_SECONDS_PER_TURN), not suppress the analyzer for 60 turns."""
    sess = run(scenario, analyzer_factory=lambda: FailingAnalyzer(), monkeypatch=monkeypatch)
    t = sess["replay_analyzer_total"]["C"]
    assert t["calls_failed"] >= 3
    assert H.SIM_SECONDS_PER_TURN * 2 >= 60 - 1e-9 or t["calls_failed"] >= 3


def test_question_prompts_do_not_pollute_progress_memory(scenario, monkeypatch):
    monkeypatch.setattr(H, "pm_config_for_eval", eager_pm_config)
    rs = H.ReplaySession(scenario, settings(), eager_pm_config(), "oracle",
                         analyzer_factory=lambda: CountingAnalyzer([]))
    rs.advance_to(25)
    rs.settle()
    before = set(rs.store_c.session(scenario.id).seen)
    calls_before = rs.store_c.session(scenario.id).calls
    H.evaluate_checkpoint(
        scenario, 25, rs, settings_obj=settings(), pm_cfg=eager_pm_config(),
        token_budget=H.DEFAULT_TOKEN_BUDGET, main_call=ok_main,
    )
    after = rs.store_c.session(scenario.id)
    assert set(after.seen) == before and after.calls == calls_before
    assert not any(fp.startswith("q-") for fp in after.seen)


def test_clone_store_is_independent():
    from build_memora_context_management_system.backend.progress_memory import (
        MemoryEntry,
        ProgressMemoryStore,
    )

    store = ProgressMemoryStore()
    mem = store.session("s")
    mem.entries["k"] = MemoryEntry(key="k", current="v", evidence=["u-1"])
    mem.seen["x"] = None
    clone = H.clone_store(store, "s")
    clone.session("s").entries["k"].current = "changed"
    clone.session("s").entries["k"].evidence.append("u-2")
    clone.session("s").seen["y"] = None
    assert mem.entries["k"].current == "v" and mem.entries["k"].evidence == ["u-1"]
    assert "y" not in mem.seen


def test_evidence_absent_from_context_is_per_arm(scenario, monkeypatch):
    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer([]), monkeypatch=monkeypatch)
    cp65 = next(c for c in sess["checkpoints"] if c["turn"] == 65)
    row = next(r for r in cp65["arms"]["B"]["detail"] if r["question_id"] == "db_previous")
    # Dry-run transcript may still mention MongoDB in B's window — absent only if proven.
    assert "evidence_absent_from_context" in row
    assert row["evidence_outside_window"] == row["evidence_absent_from_context"]


def test_memory_audit_flags_stale_lost_and_false_completion():
    ledger = GroundTruthLedger()
    ledger.apply(event_id="a", turn=18, key="database", value="MongoDB", status="implemented")
    ledger.apply(event_id="b", turn=48, key="database", value="Supabase", status="implemented",
                 previous="MongoDB")
    ledger.apply(event_id="c", turn=70, key="auth", value="GitHub OAuth login", status="implemented")
    from build_memora_context_management_system.backend.progress_memory import MemoryEntry

    stale = [MemoryEntry(key="database", current="MongoDB", status="implemented")]
    audit = H.audit_memory_against_ledger(stale, ledger, 60)
    assert "stale_current:database" in audit["issues"]
    lost = [MemoryEntry(key="database", current="Supabase", status="implemented")]
    assert "lost_previous:database" in H.audit_memory_against_ledger(lost, ledger, 60)["issues"]
    early_auth = [MemoryEntry(key="auth", current="GitHub OAuth login", status="implemented")]
    # auth does not exist yet at turn 60 in the ledger -> not audited; at 70 it is fine
    assert H.audit_memory_against_ledger(early_auth, ledger, 70)["issues"] == []
    planned = GroundTruthLedger()
    planned.apply(event_id="m", turn=60, key="auth", value="TOTP MFA", status="planned")
    done = [MemoryEntry(key="auth", current="TOTP MFA", status="implemented")]
    assert "false_completion:auth" in H.audit_memory_against_ledger(done, planned, 61)["issues"]
    ok = [MemoryEntry(key="database", current="Supabase", previous="MongoDB", status="implemented")]
    assert H.audit_memory_against_ledger(ok, ledger, 60)["issues"] == []
    assert "auth" in H.audit_memory_against_ledger(ok, ledger, 80)["ledger_keys_missing_from_memory"]


# ---------------------------------------------------------------- integrity validator


def test_validator_detects_corruption(scenario, monkeypatch):
    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer([]), monkeypatch=monkeypatch)
    assert report_of([sess])["integrity"]["problems"] == []
    broken = copy.deepcopy(sess)
    row = broken["checkpoints"][0]["arms"]["A"]["detail"][0]
    row["graded"] = False  # grade present but flagged ungraded
    assert any("graded" in p for p in H.validate_report({"sessions": [broken]}))
    broken = copy.deepcopy(sess)
    broken["checkpoints"][0]["arms"]["A"]["analyzer"] = {"x": 1}
    assert any("non-PM arm" in p for p in H.validate_report({"sessions": [broken]}))
    broken = copy.deepcopy(sess)
    broken["replay_analyzer_total"]["C"]["total_tokens"] += 1
    assert any("analyzer deltas" in p for p in H.validate_report({"sessions": [broken]}))
    broken = copy.deepcopy(sess)
    broken["checkpoints"][0]["arms"]["A"]["detail"].pop()
    assert any("row count" in p for p in H.validate_report({"sessions": [broken]}))


def test_cli_end_to_end_writes_consistent_json(gen_root, tmp_path, monkeypatch):
    out = tmp_path / "results.json"
    monkeypatch.setattr(H, "OUT_DIR", tmp_path)
    H.main([
        "--generated-dir", str(gen_root), "--generated-session", "gen_backend_migration",
        "--analyzer", "oracle", "--no-main", "--out", str(out),
    ])
    report = json.loads(out.read_text())
    assert report["integrity"]["ok"] is True
    assert report["meta"]["source_kind"] == "generated"
    assert report["meta"]["selection"]["selected"] == ["gen_backend_migration"]
    assert [s["source"] for s in report["sessions"]] == ["ollama_generated_replay"]
    assert report["sessions"][0]["questions_provenance"]["source"].startswith("recomputed")
    assert report["meta"]["main_llm_path"]["max_tokens"] == 512


def test_cli_selection_error_exits_nonzero(tmp_path):
    with pytest.raises(SystemExit) as exc:
        H.main(["--generated-dir", str(tmp_path / "none")])
    assert "selection error" in str(exc.value)


# ---------------------------------------------------------------- main LLM path (LC13 native messages)


def test_arm_messages_native_roles_question_once_memory_kept():
    items = [
        ContextItem(id="sys-1", role="system", content="You are an engineer."),
        ContextItem(id="pm-memory", role="system", content="PROJECT MEMORY - x"),
        ContextItem(id="u-1", role="user", content="hello"),
        ContextItem(id="t-1", role="tool", content="pytest ok", kind="observation"),
        ContextItem(id="a-1", role="assistant", content="hi"),
        ContextItem(id="eval-q", role="user", content="What database?"),
    ]
    msgs = arm_messages(items, "What database?")
    assert [m["role"] for m in msgs] == ["system", "user", "assistant", "user"]
    assert "PROJECT MEMORY" in msgs[0]["content"]
    assert "Tool output:\npytest ok" in msgs[1]["content"]
    assert sum(m["content"].count("What database?") for m in msgs) == 1
    assert msgs[-1]["content"].startswith("What database?")


def _fake_http(monkeypatch, response):
    sent, kwargs = [], []

    class FakeClient:
        def __init__(self, **kw):
            kwargs.append(kw)

        def post(self, url, headers, json):
            sent.append(json)
            return response

        def close(self):
            pass

    monkeypatch.setattr(f"{PROVIDER}.httpx.Client", FakeClient)
    return sent, kwargs


def test_eval_main_path_uses_lc13_native_request_shape(monkeypatch):
    ok = httpx.Response(200, json={
        "choices": [{"message": {"content": "Supabase"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 9, "completion_tokens": 3, "total_tokens": 12,
                  "completion_tokens_details": {"reasoning_tokens": 2}},
    })
    sent, kwargs = _fake_http(monkeypatch, ok)
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "off")  # LC13 override must still win
    call = make_main_call(ollama_provider_for_lc13_eval())
    out = H.main_outcome(call(arm_messages([ContextItem(id="u-1", role="user", content="hi")], "Q?")))
    assert out["ok"] and out["status"] == "success"
    assert (out["input_tokens"], out["output_tokens"], out["total_tokens"]) == (9, 3, 12)
    assert out["reasoning_tokens"] == 2 and out["finish_reason"] == "stop"
    payload = sent[0]
    assert payload["max_tokens"] == 512 and payload["reasoning_effort"] == "low"
    assert [m["role"] for m in payload["messages"]] == ["user"]
    assert kwargs[0]["timeout"].read == 120.0


def test_empty_ollama_response_surfaces_as_explicit_failure(monkeypatch):
    empty = httpx.Response(200, json={
        "choices": [{"message": {"content": "", "reasoning": "thinking"}, "finish_reason": "length"}],
        "usage": {"prompt_tokens": 50, "completion_tokens": 512, "total_tokens": 562},
    })
    _fake_http(monkeypatch, empty)
    call = make_main_call(ollama_provider_for_lc13_eval())
    out = H.main_outcome(call([{"role": "user", "content": "Q?"}]))
    assert out["ok"] is False
    assert out["status"] == "failed:empty_response" == out["failure"]
    assert out["finish_reason"] == "length"
    assert out["input_tokens"] == 50 and out["output_tokens"] == 512  # real billed usage kept
    assert out["answer"] == ""


def test_production_ollama_defaults_unchanged_by_harness_work(monkeypatch):
    from build_memora_context_management_system.backend.provider import OllamaProvider

    monkeypatch.delenv("OLLAMA_REASONING_EFFORT", raising=False)
    ok = httpx.Response(200, json={
        "choices": [{"message": {"content": "x"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 1, "completion_tokens": 1, "total_tokens": 2},
    })
    sent, kwargs = _fake_http(monkeypatch, ok)
    OllamaProvider(settings(), "main").complete("flat prompt")
    assert sent[0]["messages"] == [{"role": "user", "content": "flat prompt"}]
    assert sent[0]["max_tokens"] == 512 and sent[0]["reasoning_effort"] == "low"
    assert kwargs[0]["timeout"].read == settings().timeout_ms / 1000


# ---------------------------------------------------------------- server context ceiling


def test_server_context_ceiling_is_flagged_as_invalid_evidence(scenario, monkeypatch):
    """Ollama's default 4096 num_ctx silently truncates long prompts; reports must say so."""

    def truncated_main(messages):
        return (
            None, "failed:empty_response",
            ProviderResult(text="", input_tokens=40, output_tokens=4056, total_tokens=4096,
                           finish_reason="length"),
            None, 5.0,
        )

    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer([]),
               main_call=truncated_main, monkeypatch=monkeypatch)
    warnings, info = H.validity_warnings([sess])
    assert info["observed_max_total_tokens"] == 4096
    assert info["calls_at_observed_max_total_tokens"] >= 3
    assert any("context window is almost certainly 4096" in w for w in warnings)
    assert sum(info["prompt_truncation_suspected_by_arm"].values()) > 0
    assert H.aggregate_report([sess])["main_prompt_validity"]["observed_max_total_tokens"] == 4096


def test_healthy_run_has_no_validity_warnings(scenario, monkeypatch):
    # A main that reports usage faithful to the prompt it actually received.
    def faithful(messages):
        n = sum(len(m["content"]) for m in messages) // 4
        return ("ok", "success", ProviderResult(text="ok", input_tokens=n, output_tokens=2,
                                                total_tokens=n + 2, finish_reason="stop"), None, 1.0)

    sess = run(scenario, analyzer_factory=lambda: CountingAnalyzer([]),
               main_call=faithful, monkeypatch=monkeypatch)
    warnings, _ = H.validity_warnings([sess])
    assert warnings == []
