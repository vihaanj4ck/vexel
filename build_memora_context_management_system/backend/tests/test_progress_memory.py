"""Progress Memory (experimental, feature-flagged) - behaviour and safety."""

import json
import re
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

import build_memora_context_management_system.backend.progress_memory as pm
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import (
    AnalyzerBudget,
    optimize,
    tokens,
)
from build_memora_context_management_system.backend.progress_memory import (
    AnalysisOutcome,
    AnalyzerFailure,
    LLMProgressAnalyzer,
    ProgressMemoryConfig,
    ProgressMemoryStore,
    run_progress_memory,
)
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)
from build_memora_context_management_system.backend.storage import SessionStore

# Always-active, no-volume-gate config so unit tests exercise engine logic.
CFG = ProgressMemoryConfig(
    enabled=True,
    window_items=10,
    maintain_ratio=0.0,
    min_new_tokens=0,
    force_new_tokens=0,
    cooldown_seconds=60,
)


def item(id_, role, content, step=0, kind="message"):
    return ContextItem(id=id_, role=role, content=content, step=step, kind=kind)


class ScriptedProvider:
    """Stands in for any LLMProvider. ``script(prompt) -> dict|str|Exception``."""

    def __init__(self, script):
        self.script = script
        self.prompts: list[str] = []

    def complete(self, prompt, api_key=None, json_mode=False):
        self.prompts.append(prompt)
        out = self.script(prompt)
        if isinstance(out, Exception):
            raise out
        text = out if isinstance(out, str) else json.dumps(out)
        return ProviderResult(
            text, tokens(prompt), tokens(text), total_tokens=tokens(prompt) + tokens(text)
        )


def op(kind, key, current=None, ids=("m1",), **extra):
    row = {"op": kind, "key": key, "evidence": list(ids), **extra}
    if current is not None:
        row["current"] = current
    return row


def run(store, items, provider, cfg=CFG, prompt_items=None, sid="s1", **kw):
    analyzer = LLMProgressAnalyzer(provider)
    return run_progress_memory(
        store=store,
        session_id=sid,
        items=items,
        prompt_items=prompt_items if prompt_items is not None else items,
        current_tokens=sum(tokens(i.content) for i in items),
        cfg=cfg,
        analyzer_factory=lambda: analyzer,
        **kw,
    )


# 1 -------------------------------------------------------------------------
def test_no_meaningful_progress_creates_no_memory():
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: {"ops": []})
    _, t = run(store, [item("m1", "user", "thanks, sounds good")], provider)
    assert t["analysis"]["status"] == "applied"
    assert store.entries("s1") == []
    assert t["memory"]["entries"] == 0


# 2 -------------------------------------------------------------------------
def test_state_transition_creates_memory_with_evidence_refs_only():
    store = ProgressMemoryStore()
    provider = ScriptedProvider(
        lambda p: {"ops": [op("CREATE", "database", "MongoDB", status="planned")]}
    )
    run(store, [item("m1", "user", "We decided to use MongoDB.")], provider)
    (e,) = store.entries("s1")
    assert (e.key, e.current, e.status, e.version) == (
        "database", "MongoDB", "planned", 1,
    )
    assert e.evidence == ["m1"]  # id reference, no raw text copy
    assert "decided" not in e.render()


# 3 -------------------------------------------------------------------------
def test_same_state_repeated_does_not_duplicate_or_bump_version():
    store = ProgressMemoryStore()
    provider = ScriptedProvider(
        lambda p: {"ops": [op("CREATE", "database", "MongoDB", ids=("m1", "m2"))]}
    )
    run(store, [item("m1", "user", "We decided to use MongoDB.")], provider)
    _, t = run(
        store,
        [item("m1", "user", "We decided to use MongoDB."),
         item("m2", "user", "Reminder: we decided on MongoDB.")],
        provider,
    )
    assert len(store.entries("s1")) == 1
    assert store.entries("s1")[0].version == 1
    assert t["analysis"]["ops"]["UNCHANGED"] == 1


# 4 + 5 ---------------------------------------------------------------------
def _mongo_then_supabase(store):
    first = ScriptedProvider(
        lambda p: {"ops": [op("CREATE", "database", "MongoDB", status="planned")]}
    )
    run(store, [item("m1", "user", "We decided to use MongoDB.", 1)], first)
    second = ScriptedProvider(
        lambda p: {
            "ops": [
                op(
                    "CREATE",  # analyzer re-"creates"; engine reconciles to UPDATE
                    "database",
                    "Supabase",
                    ids=("m20",),
                    previous="something the analyzer invented",
                    status="implemented",
                )
            ]
        }
    )
    return run(
        store,
        [item("m1", "user", "We decided to use MongoDB.", 1),
         item("m20", "user", "Switch the architecture to Supabase now.", 20)],
        second,
    )


def test_state_change_updates_existing_memory_not_a_second_one():
    store = ProgressMemoryStore()
    _mongo_then_supabase(store)
    (e,) = store.entries("s1")
    assert e.current == "Supabase"
    assert e.previous == "MongoDB"  # engine-owned, analyzer's claim ignored
    assert e.version == 2 and e.status == "implemented"
    assert "MongoDB" in e.transition and "Supabase" in e.transition
    assert e.evidence == ["m1", "m20"]


def test_create_without_previous_stores_current_only():
    store = ProgressMemoryStore()
    _, telemetry = run(
        store,
        [item("m1", "user", "We decided to use MongoDB.")],
        ScriptedProvider(lambda p: {"ops": [op("CREATE", "database", "MongoDB", status="planned")]}),
    )
    (entry,) = store.entries("s1")
    assert entry.current == "MongoDB"
    assert entry.previous is None
    assert telemetry["analysis"]["ops"]["CREATE"] == 1
    assert telemetry["analysis"]["rejected"] == 0


def test_update_omitting_previous_keeps_stored_mongodb():
    store = ProgressMemoryStore()
    run(
        store,
        [item("m1", "user", "We decided to use MongoDB.", 1)],
        ScriptedProvider(lambda p: {"ops": [op("CREATE", "database", "MongoDB", status="planned")]}),
    )
    _, telemetry = run(
        store,
        [
            item("m1", "user", "We decided to use MongoDB.", 1),
            item("m20", "user", "Switch the architecture to Supabase now.", 20),
        ],
        ScriptedProvider(
            lambda p: {"ops": [op("CREATE", "database", "Supabase", ids=("m20",), status="implemented")]}
        ),
    )
    (entry,) = store.entries("s1")
    assert entry.current == "Supabase"
    assert entry.previous == "MongoDB"
    assert telemetry["analysis"]["ops"]["UPDATE"] == 1


def test_first_create_stores_supplied_previous_and_current():
    store = ProgressMemoryStore()
    run(
        store,
        [item("m20", "user", "Switch the architecture to Supabase now.", 20)],
        ScriptedProvider(
            lambda p: {
                "ops": [
                    op(
                        "CREATE",
                        "database",
                        "Supabase",
                        ids=("m20",),
                        previous="MongoDB",
                        status="implemented",
                    )
                ]
            }
        ),
    )
    (entry,) = store.entries("s1")
    assert entry.version == 1
    assert entry.previous == "MongoDB"
    assert entry.current == "Supabase"


def test_operation_without_current_is_rejected_by_parser():
    store = ProgressMemoryStore()
    _, telemetry = run(
        store,
        [item("m1", "user", "We decided to use MongoDB.")],
        ScriptedProvider(
            lambda p: {"ops": [{"op": "CREATE", "key": "database", "evidence": ["m1"]}]}
        ),
    )
    assert store.entries("s1") == []
    assert telemetry["analysis"]["rejected"] == 1
    assert telemetry["analysis"]["ops"]["CREATE"] == 0


def test_first_create_of_supabase_without_previous_stays_accepted():
    """Intentional limitation: a first CREATE does not infer a replaced choice.

    Citing both source ids does not make the row incomplete, and no validation
    rule is added to detect that case.
    """
    store = ProgressMemoryStore()
    _, telemetry = run(
        store,
        [
            item("u-8", "user", "We initially chose MongoDB.", 8),
            item("u-30", "user", "We migrated to Supabase.", 30),
        ],
        ScriptedProvider(
            lambda p: {
                "ops": [
                    op(
                        "CREATE",
                        "database",
                        "Supabase",
                        ids=("u-8", "u-30"),
                        status="implemented",
                    )
                ]
            }
        ),
    )
    (entry,) = store.entries("s1")
    assert entry.current == "Supabase"
    assert entry.previous is None
    assert telemetry["analysis"]["rejected"] == 0
    assert telemetry["analysis"]["ops"]["CREATE"] == 1


def test_superseded_state_current_wins_in_retrieval():
    store = ProgressMemoryStore()
    _mongo_then_supabase(store)
    window = [item("m99", "user", "Which database are we using now?", 99)]
    out, t = run(
        store, window, ScriptedProvider(lambda p: {"ops": []}),
        prompt_items=window,
    )
    memory = out[0]
    assert memory.role == "system" and memory.id == "progress-memory"
    assert "database: Supabase (previously: MongoDB)" in memory.content
    assert "database: MongoDB" not in memory.content  # stale never "current"
    assert t["retrieval"]["injected_entries"] == 1


def test_invalidate_keeps_entry_but_stops_retrieval():
    store = ProgressMemoryStore()
    run(store, [item("m1", "user", "Use Redis for caching.")],
        ScriptedProvider(lambda p: {"ops": [op("CREATE", "caching", "Redis")]}))
    run(store, [item("m1", "user", "Use Redis for caching."),
                item("m2", "user", "We no longer use caching at all.")],
        ScriptedProvider(lambda p: {"ops": [op("INVALIDATE", "caching", ids=("m2",))]}))
    (e,) = store.entries("s1")
    assert e.status == "invalidated" and e.current == "Redis"  # evidence kept
    window = [item("m9", "user", "How is caching configured?")]
    out, _ = run(store, window, ScriptedProvider(lambda p: {"ops": []}))
    assert [i.id for i in out] == ["m9"]


# 6 + 7 ---------------------------------------------------------------------
def test_temporary_error_does_not_trigger_analyzer_or_memory():
    cfg = ProgressMemoryConfig(
        enabled=True, window_items=10, maintain_ratio=0.0,
        min_new_tokens=1, force_new_tokens=10_000,
    )
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: pytest.fail("analyzer must not run"))
    items = [item("m1", "tool", "Traceback: ConnectionResetError at line 4", kind="error")]
    _, t = run(store, items, provider, cfg=cfg)
    assert t["analysis"]["status"] == "skipped:no_signal"
    assert provider.prompts == [] and store.entries("s1") == []


def test_failed_approach_stored_only_as_lasting_constraint():
    store = ProgressMemoryStore()
    items = [item("m1", "assistant", "Tried SQLite; it deadlocks under load. Never use SQLite here.")]
    run(store, items, ScriptedProvider(lambda p: {"ops": []}))
    assert store.entries("s1") == []  # failed attempt alone: nothing stored
    store2 = ProgressMemoryStore()
    run(store2, items, ScriptedProvider(
        lambda p: {"ops": [op("CREATE", "constraint.sqlite", "SQLite must not be used (deadlocks)")]}))
    assert store2.entries("s1")[0].current.startswith("SQLite must not")


def test_ungrounded_or_malformed_ops_are_rejected():
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: {"ops": [
        op("CREATE", "database", "Postgres", ids=("not-in-batch",)),
        op("CREATE", "Bad Key!", "x"),
        {"op": "DROP", "key": "x", "evidence": ["m1"], "current": "y"},
        op("CREATE", "ok", "fine"),
    ]})
    _, t = run(store, [item("m1", "user", "We decided on things.")], provider)
    assert [e.key for e in store.entries("s1")] == ["ok"]
    assert t["analysis"]["rejected"] == 3


# 8 -------------------------------------------------------------------------
def test_long_irrelevant_sequence_keeps_memory_compact_and_calls_low():
    cfg = ProgressMemoryConfig(
        enabled=True, window_items=80, maintain_ratio=0.0,
        min_new_tokens=1, force_new_tokens=10_000,
    )
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: pytest.fail("noise must not call analyzer"))
    noise = [item(f"n{i}", "assistant" if i % 2 else "user",
                  f"Let me explain the list comprehension again, part {i}.", i)
             for i in range(120)]
    _, t = run(store, noise[:80], provider, cfg=cfg)
    assert t["analysis"]["attempted"] is False
    assert t["memory"] == {"entries": 0, "tokens": 0}


# 9 + 10 --------------------------------------------------------------------
def _two_entry_store():
    store = ProgressMemoryStore()
    run(store, [item("m1", "user", "Database is Supabase."),
                item("m2", "user", "Auth uses magic links.")],
        ScriptedProvider(lambda p: {"ops": [
            op("CREATE", "database", "Supabase", ids=("m1",), status="implemented"),
            op("CREATE", "auth", "Magic-link login", ids=("m2",), status="implemented"),
        ]}))
    return store


def test_relevant_memory_selected_and_irrelevant_not_injected():
    store = _two_entry_store()
    nothing = ScriptedProvider(lambda p: {"ops": []})
    window = [item("q", "user", "Which database are we using?")]
    out, t = run(store, window, nothing)
    assert t["retrieval"]["keys"] == ["database"]
    assert "Magic-link" not in out[0].content
    window = [item("q", "user", "Fix the CSS of the pricing button")]
    out, t = run(store, window, nothing)
    assert t["retrieval"]["injected_entries"] == 0
    assert [i.id for i in out] == ["q"]


def test_memory_with_evidence_still_visible_is_not_resent():
    store = _two_entry_store()
    window = [item("m1", "user", "Database is Supabase."),
              item("q", "user", "Which database are we using?")]
    out, t = run(store, window, ScriptedProvider(lambda p: {"ops": []}))
    assert t["retrieval"]["injected_entries"] == 0  # LLM already sees m1


def test_memory_is_session_scoped():
    store = _two_entry_store()
    window = [item("q", "user", "Which database are we using?")]
    _, t = run(store, window, ScriptedProvider(lambda p: {"ops": []}), sid="other")
    assert t["retrieval"]["candidates"] == 0


def test_session_events_do_not_hydrate_progress_memory_after_store_restart(monkeypatch):
    """Process-local contract: persisted session events are PM telemetry only."""
    from build_memora_context_management_system.backend.progress_memory import event_row
    from build_memora_context_management_system.backend.tests.test_storage import (
        FakeClient,
        configured_store,
    )

    client = FakeClient()
    session_store = configured_store(monkeypatch, client)
    created = session_store.create("pm-contract")
    sid, token = created["id"], created["session_token"]

    worker_a = ProgressMemoryStore()
    cfg = ProgressMemoryConfig(
        enabled=True,
        window_items=10,
        maintain_ratio=0.0,
        min_new_tokens=0,
        force_new_tokens=0,
    )
    items = [item("m1", "user", "We decided to use MongoDB.")]
    _, telemetry = run(
        worker_a,
        items,
        ScriptedProvider(
            lambda p: {"ops": [op("CREATE", "database", "MongoDB", ids=("m1",))]}
        ),
        cfg=cfg,
        sid=sid,
    )
    pm_event = event_row(telemetry, step=1)
    assert pm_event is not None
    session_store.add_event(sid, pm_event)
    assert worker_a.entries(sid)
    assert worker_a.session(sid).calls == 1
    assert pm._fingerprint(items[0]) in worker_a.session(sid).seen

    restarted_sessions = configured_store(monkeypatch, client)
    assert restarted_sessions.get(sid, token)["id"] == sid
    events = restarted_sessions.get_events(sid)
    assert any(e.get("type") == "progress_memory" for e in events)

    worker_b = ProgressMemoryStore()
    assert worker_b.entries(sid) == []
    assert not worker_b.session(sid).seen
    assert worker_b.session(sid).calls == 0


# 11 + 12 -------------------------------------------------------------------
def test_analyzer_failure_returns_prompt_unchanged_and_cools_down():
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: ProviderFailure("rate_limited"))
    items = [item("m1", "user", "We decided to switch to Supabase.")]
    out, t = run(store, items, provider, now=100.0)
    assert out is items
    assert t["analysis"]["status"] == "failed:rate_limited"
    _, t2 = run(store, items, provider, now=110.0)
    assert t2["analysis"]["status"] == "skipped:cooldown"
    assert len(provider.prompts) == 1
    _, t3 = run(store, items, ScriptedProvider(lambda p: {"ops": []}), now=200.0)
    assert t3["analysis"]["status"] == "applied"  # recovered after cool-down


def test_unavailable_or_crashing_analyzer_never_raises():
    items = [item("m1", "user", "We decided to switch to Supabase.")]

    def broken():
        raise RuntimeError("no key")

    out, t = run_progress_memory(
        store=ProgressMemoryStore(), session_id="s", items=items,
        prompt_items=items, current_tokens=10, cfg=CFG, analyzer_factory=broken,
    )
    assert out is items and t["analysis"]["status"] == "failed:analyzer_unavailable"

    class Crashes:
        def analyze(self, *a, **k):
            raise ZeroDivisionError

    out, t = run_progress_memory(
        store=ProgressMemoryStore(), session_id="s", items=items,
        prompt_items=items, current_tokens=10, cfg=CFG,
        analyzer_factory=lambda: Crashes(),
    )
    assert out is items and t["analysis"]["status"] == "failed:analyzer_unavailable"
    # a failure inside the engine itself is also swallowed
    out, t = run_progress_memory(
        store=None, session_id="s", items=items, prompt_items=items,  # type: ignore[arg-type]
        current_tokens=1, cfg=CFG, analyzer_factory=broken,
    )
    assert out is items and t["status"] == "error"


def test_invalid_analyzer_output_is_failure_with_usage_counted():
    store = ProgressMemoryStore()
    items = [item("m1", "user", "We decided to switch to Supabase.")]
    _, t = run(store, items, ScriptedProvider(lambda p: "not json"))
    assert t["analysis"]["status"] == "failed:invalid_analyzer_output"
    assert t["analysis"]["total_tokens"] > 0  # the call was billed


# 13 ------------------------------------------------------------------------
def test_analyzer_is_replaceable_behind_the_interface():
    ops = {"ops": [op("CREATE", "database", "Supabase")]}
    for provider in (ScriptedProvider(lambda p: ops), ScriptedProvider(lambda p: "```json\n" + json.dumps(ops) + "\n```")):
        store = ProgressMemoryStore()
        run(store, [item("m1", "user", "We decided on Supabase.")], provider)
        assert store.entries("s1")[0].current == "Supabase"

    class RuleAnalyzer:  # not LLM backed at all
        def analyze(self, existing, batch, api_key=None):
            return AnalysisOutcome(ops=[pm.MemoryOp(
                "CREATE", "database", "Supabase", None, None, "implemented", (batch[0].id,))])

    store = ProgressMemoryStore()
    items = [item("m1", "user", "We decided on Supabase.")]
    run_progress_memory(
        store=store, session_id="s", items=items, prompt_items=items,
        current_tokens=5, cfg=CFG, analyzer_factory=lambda: RuleAnalyzer(),
    )
    assert store.entries("s")[0].key == "database"


def test_core_engine_names_no_vendor():
    source = Path(pm.__file__).read_text(encoding="utf-8").lower()
    assert "gemini" not in source and "ollama" not in source
    assert 'provider ==' not in source


def test_gemini_adapter_wraps_the_vendor_neutral_analyzer():
    from build_memora_context_management_system.backend.progress_memory_gemini import (
        gemini_progress_analyzer,
    )
    analyzer = gemini_progress_analyzer(settings())
    assert isinstance(analyzer, LLMProgressAnalyzer)
    assert analyzer.provider.role == "analyzer" and analyzer.json_mode is True


# gate / pressure -----------------------------------------------------------
def test_gate_low_pressure_budget_and_volume_rules():
    cfg = ProgressMemoryConfig(
        enabled=True,
        compaction=True,
        window_items=80,
        maintain_ratio=0.5,
        min_new_tokens=5,
        force_new_tokens=500,
        max_calls_per_session=2,
    )
    sig = [item("a", "user", "We decided to migrate to Supabase for the whole project.")]
    quiet = [item("b", "assistant", "Here is a long neutral explanation " * 3)]
    assert pm.gate(sig, 0.1, 0, None, 0, cfg)[:2] == (False, "low_pressure")
    assert pm.gate(
        sig, 0.1, 0, None, 0, cfg, deadline_left=2, worth_analyzing=True
    )[:2] == (True, "deadline")
    # a signal alone waits for the eviction deadline so calls batch more items
    assert pm.gate(sig, 0.6, 0, None, 0, cfg)[:2] == (False, "awaiting_deadline")
    assert pm.gate(sig, 0.6, 0, None, 0, cfg, deadline_left=30)[:2] == (
        False, "awaiting_deadline")
    assert pm.gate(sig, 0.6, 0, None, 0, cfg, deadline_left=2)[:2] == (
        False,
        "uneconomical_deadline",
    )
    assert pm.gate(
        sig, 0.6, 0, None, 0, cfg, deadline_left=2, worth_analyzing=True
    )[:2] == (True, "deadline")
    assert pm.gate(quiet, 0.6, 0, None, 0, cfg)[:2] == (False, "no_signal")
    assert pm.gate(quiet * 40, 0.6, 0, None, 0, cfg)[:2] == (
        False,
        "uneconomical_volume",
    )
    assert pm.gate(
        quiet * 40, 0.6, 0, None, 0, cfg, worth_analyzing=True
    )[:2] == (True, "volume")
    assert pm.gate(sig, 0.6, 2, None, 0, cfg)[:2] == (False, "call_budget_exhausted")
    assert pm.gate([], 0.9, 0, None, 0, cfg)[:2] == (False, "no_new_items")
    # pressure uses the known item cap even when the token budget is unknown
    assert pm.context_pressure(50, 60, cfg) == 0.75
    cfg2 = ProgressMemoryConfig(context_budget_tokens=1000, window_items=80)
    assert pm.context_pressure(900, 10, cfg2) == 0.9


def test_batches_are_bounded_and_remainder_stays_unseen():
    cfg = ProgressMemoryConfig(enabled=True, window_items=10, maintain_ratio=0.0,
                               min_new_tokens=0, force_new_tokens=0, batch_max_items=3)
    store = ProgressMemoryStore()
    provider = ScriptedProvider(
        lambda p: {"ops": [op("CREATE", "choice", "option 0", ids=("m0",))]}
    )
    items = [item(f"m{i}", "user", f"We decided option {i}.") for i in range(7)]
    _, t = run(store, items, provider, cfg=cfg)
    assert t["analysis"]["batch_items"] == 3 and t["analysis"]["new_items"] == 7
    _, t = run(store, items, provider, cfg=cfg)
    assert t["analysis"]["new_items"] == 4  # first three were consumed


def test_valid_empty_does_not_mark_seen_and_source_is_reselected():
    cfg = ProgressMemoryConfig(
        enabled=True, window_items=10, maintain_ratio=0.0,
        min_new_tokens=0, force_new_tokens=0, cooldown_seconds=0,
    )
    store = ProgressMemoryStore()
    calls = {"n": 0}

    def script(_prompt):
        calls["n"] += 1
        if calls["n"] == 1:
            return {"ops": []}
        return {"ops": [op("CREATE", "database", "MongoDB", ids=("m1",))]}

    provider = ScriptedProvider(script)
    items = [item("m1", "user", "We decided to use MongoDB.")]
    _, first = run(store, items, provider, cfg=cfg)
    fp = pm._fingerprint(items[0])
    assert first["analysis"]["status"] == "applied"
    assert first["analysis"]["rejected"] == 0
    assert store.entries("s1") == []
    assert fp not in store.session("s1").seen
    _, second = run(store, items, provider, cfg=cfg)
    assert calls["n"] == 2
    assert "m1" in provider.prompts[1]
    assert store.entries("s1")[0].current == "MongoDB"
    assert fp in store.session("s1").seen
    assert second["analysis"]["ops"]["CREATE"] == 1


def test_valid_empty_retries_stop_at_session_call_budget():
    """Repeated {"ops": []} stays unseen, but the session budget still stops calls.

    Times are one second apart while cooldown_seconds stays at its default of 60,
    so a cooldown stop would surface as skipped:cooldown rather than the budget.
    """
    cfg = ProgressMemoryConfig(
        enabled=True,
        window_items=10,
        maintain_ratio=0.0,
        min_new_tokens=0,
        force_new_tokens=0,
        max_calls_per_session=2,
    )
    assert cfg.cooldown_seconds == 60
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda _prompt: {"ops": []})
    items = [item("m1", "user", "We decided to use MongoDB.")]
    _, first = run(store, items, provider, cfg=cfg, now=1_000.0)
    _, second = run(store, items, provider, cfg=cfg, now=1_001.0)
    _, third = run(store, items, provider, cfg=cfg, now=1_002.0)
    fp = pm._fingerprint(items[0])
    assert first["analysis"]["status"] == "applied"
    assert second["analysis"]["status"] == "applied"
    assert first["analysis"]["rejected"] == 0
    assert second["analysis"]["rejected"] == 0
    assert fp not in store.session("s1").seen
    assert len(provider.prompts) == 2
    assert "m1" in provider.prompts[0]
    assert "m1" in provider.prompts[1]
    assert store.session("s1").calls == 2
    assert third["analysis"]["status"] == "skipped:call_budget_exhausted"
    assert third["analysis"]["skip_reason"] == "call_budget_exhausted"
    assert len(provider.prompts) == 2


def test_rejected_rows_still_mark_batch_seen():
    cfg = ProgressMemoryConfig(
        enabled=True, window_items=10, maintain_ratio=0.0,
        min_new_tokens=0, force_new_tokens=0,
    )
    store = ProgressMemoryStore()
    items = [item("m1", "user", "We decided on things.")]
    _, t = run(
        store,
        items,
        ScriptedProvider(lambda p: {"ops": [
            op("CREATE", "database", "Postgres", ids=("not-in-batch",)),
        ]}),
        cfg=cfg,
    )
    assert t["analysis"]["status"] == "applied"
    assert t["analysis"]["rejected"] == 1
    assert store.entries("s1") == []
    assert pm._fingerprint(items[0]) in store.session("s1").seen


def test_failed_analysis_does_not_mark_batch_seen():
    cfg = ProgressMemoryConfig(
        enabled=True, window_items=10, maintain_ratio=0.0,
        min_new_tokens=0, force_new_tokens=0,
    )
    store = ProgressMemoryStore()
    items = [item("m1", "user", "We decided to switch to Supabase.")]
    _, t = run(store, items, ScriptedProvider(lambda p: "not json"), cfg=cfg)
    assert t["analysis"]["status"] == "failed:invalid_analyzer_output"
    assert pm._fingerprint(items[0]) not in store.session("s1").seen


def test_entry_capacity_is_enforced():
    cfg = ProgressMemoryConfig(enabled=True, window_items=10, maintain_ratio=0.0,
                               min_new_tokens=0, force_new_tokens=0, max_entries=2)
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: {"ops": [op("CREATE", f"k{i}", "v") for i in range(4)]})
    _, t = run(store, [item("m1", "user", "We decided many things.")], provider, cfg=cfg)
    assert len(store.entries("s1")) == 2 and t["analysis"]["ops"]["REJECTED"] == 2


# 14 -----------------------------------------------------------------------
def test_optimizer_behaviour_is_independent_of_progress_memory():
    items = [item("u", "user", "Explain binary search."),
             item("a", "tool", "The same stable lookup note."),
             item("b", "tool", "The same stable lookup note.")]
    before = optimize(items, settings(), AnalyzerBudget())
    store = ProgressMemoryStore()
    out, _ = run(store, items, ScriptedProvider(lambda p: {"ops": []}),
                 prompt_items=before.items)
    after = optimize(items, settings(), AnalyzerBudget())
    assert before.model_dump() == after.model_dump()
    assert [d.action for d in before.decisions] == ["KEEP", "KEEP", "DROP"]
    assert out == before.items  # nothing relevant -> prompt untouched


# 16 -----------------------------------------------------------------------
def test_memory_text_is_secret_scrubbed_and_sanitized():
    store = ProgressMemoryStore()
    secret = "sk-" + "a1b2c3d4e5f6g7h8i9j0"
    provider = ScriptedProvider(lambda p: {"ops": [op(
        "CREATE", "config", f"api_key={secret}\nline2  with\x00ctrl",
        transition="token: abcdefghijklmnopqrstuvwxyz0123456789ABCDEF")]})
    run(store, [item("m1", "user", "We decided the config.")], provider)
    (e,) = store.entries("s1")
    assert secret not in e.render() and "\n" not in e.render()
    assert "abcdefghijklmnopqrstuvwxyz0123456789" not in e.render()


def test_analyzer_prompt_never_contains_caller_key_or_secrets():
    store = ProgressMemoryStore()
    byok = "AIza" + "x" * 30
    provider = ScriptedProvider(lambda p: {"ops": []})
    items = [item("m1", "user", f"We decided to deploy, my key is {byok} ok")]
    run(store, items, provider, api_key=byok)
    assert provider.prompts and byok not in provider.prompts[0]


# ---- API integration (14, 15, 16: telemetry + security intact) -------------
def _api(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module

    for k, v in {"SUPABASE_URL": "", "SUPABASE_SECRET_KEY": "", "MAIN_LLM_PROVIDER": "ollama",
                 "MAIN_LLM_MODEL": "gpt-oss:20b", "OLLAMA_LLM_MODEL": "gpt-oss:20b"}.items():
        monkeypatch.setenv(k, v)
    monkeypatch.setattr(api_module, "store", SessionStore())
    monkeypatch.setattr(api_module, "progress_store", ProgressMemoryStore())
    prompts: list[str] = []

    def main(self, prompt, api_key=None, json_mode=False):
        prompts.append(prompt)
        return ProviderResult("ok", 80, 20, total_tokens=100)

    monkeypatch.setattr(OllamaProvider, "complete", main)
    return api_module, prompts


def _payload(sid, last="Which database are we using?"):
    return {"session_id": sid, "items": [
        {"id": "u-1", "role": "user", "content": "We decided to use Supabase for storage."},
        {"id": "a-1", "role": "assistant", "content": "Noted: Supabase it is."},
        {"id": "u-2", "role": "user", "content": last},
    ]}


def _chat(client, payload, headers):
    return client.post("/v1/chat/completions", json=payload, headers=headers)


def _session(client):
    created = client.post("/v1/sessions", json={}).json()
    return created, {"X-Session-Token": created["session_token"]}


def test_disabled_flag_leaves_response_and_prompt_exactly_as_before(monkeypatch):
    api_module, prompts = _api(monkeypatch)
    monkeypatch.delenv("PROGRESS_MEMORY_ENABLED", raising=False)
    monkeypatch.setattr(api_module, "progress_analyzer_factory",
                        lambda c: pytest.fail("must not be built when disabled"))
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, _payload(session["id"]), headers).json()
    assert "progress_memory" not in body
    assert all("PROJECT MEMORY" not in p for p in prompts)
    events = client.get(f"/v1/sessions/{session['id']}/events", headers=headers).json()["events"]
    assert not [e for e in events if e["type"] == "progress_memory"]


def test_enabled_flag_adds_telemetry_and_keeps_optimizer_and_savings(monkeypatch):
    api_module, prompts = _api(monkeypatch)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    off = _chat(client, _payload(session["id"]), headers).json()

    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    session2, headers2 = _session(client)
    ops = {"ops": [op("CREATE", "database", "Supabase", ids=("u-1",), status="implemented")]}
    monkeypatch.setattr(api_module, "progress_analyzer_factory",
                        lambda c: LLMProgressAnalyzer(ScriptedProvider(lambda p: ops)))
    on = _chat(client, _payload(session2["id"]), headers2).json()

    assert on["progress_memory"]["analysis"]["status"] == "applied"
    assert on["progress_memory"]["memory"]["entries"] == 1
    assert on["optimization"]["decisions"] == off["optimization"]["decisions"]
    for key in ("estimated_before_tokens", "estimated_after_tokens", "saved_tokens",
                "drop_count", "keep_count", "input_tokens_saved"):
        assert on["prompt_savings"][key] == off["prompt_savings"][key]
    events = client.get(f"/v1/sessions/{session2['id']}/events", headers=headers2).json()["events"]
    (audit,) = [e for e in events if e["type"] == "progress_memory"]
    assert audit["ops_create"] == 1 and audit["status"] == "applied"
    assert "Supabase" not in json.dumps(audit)  # memory text never persisted


def test_enabled_injects_memory_when_evidence_left_the_window(monkeypatch):
    api_module, prompts = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    ops = {"ops": [op("CREATE", "database", "Supabase", ids=("u-1",), status="implemented")]}
    monkeypatch.setattr(api_module, "progress_analyzer_factory",
                        lambda c: LLMProgressAnalyzer(ScriptedProvider(lambda p: ops)))
    client = TestClient(api_module.api)
    session, headers = _session(client)
    _chat(client, _payload(session["id"]), headers)
    window = {"session_id": session["id"], "items": [
        {"id": "u-9", "role": "user", "content": "Which database are we using?"}]}
    body = _chat(client, window, headers).json()
    assert body["progress_memory"]["retrieval"]["injected_entries"] == 1
    assert "database: Supabase" in prompts[-1] and "PROJECT MEMORY" in prompts[-1]
    # BYOK-style token accounting: memory tokens are part of the real prompt
    assert body["progress_memory"]["retrieval"]["injected_tokens"] > 0


def test_analyzer_failure_or_missing_analyzer_does_not_break_chat(monkeypatch):
    api_module, prompts = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.setenv("PROGRESS_MEMORY_MAINTAIN_RATIO", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_MIN_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_FORCE_NEW_TOKENS", "0")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    client = TestClient(api_module.api)

    monkeypatch.setattr(api_module, "progress_analyzer_factory",
                        lambda c: LLMProgressAnalyzer(ScriptedProvider(
                            lambda p: ProviderFailure("quota_exhausted"))))
    session, headers = _session(client)
    res = _chat(client, _payload(session["id"]), headers)
    assert res.status_code == 200 and res.json()["answer"] == "ok"
    assert res.json()["progress_memory"]["analysis"]["status"] == "failed:quota_exhausted"

    def unavailable(config):
        raise RuntimeError("no analyzer key")

    monkeypatch.setattr(api_module, "progress_analyzer_factory", unavailable)
    session, headers = _session(client)
    res = _chat(client, _payload(session["id"]), headers)
    assert res.status_code == 200 and res.json()["answer"] == "ok"
    assert res.json()["progress_memory"]["analysis"]["status"] == "failed:analyzer_unavailable"


def test_security_boundaries_unchanged_with_flag_on(monkeypatch):
    api_module, _ = _api(monkeypatch)
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    client = TestClient(api_module.api)
    # session auth still enforced before any memory work
    session, _ = _session(client)
    res = client.post("/v1/chat/completions", json=_payload(session["id"]),
                      headers={"X-Session-Token": "wrong"})
    assert res.status_code == 404
    # malformed session id still rejected by validation
    bad = _payload("not-a-uuid")
    assert client.post("/v1/chat/completions", json=bad).status_code == 422
    assert not re.search(r"progress.memory", json.dumps(client.get("/v1/health").json()))


# ---- evaluation guard: the headline numbers must stay reproducible ----------
def test_eval_harness_guards_claims_with_perfect_analyzer():
    import build_memora_context_management_system.backend.progress_memory_eval as ev

    cfg = ProgressMemoryConfig(enabled=True)
    good = ev.simulate(cfg, LLMProgressAnalyzer(ev.OracleProvider()))
    dead = ev.simulate(cfg, LLMProgressAnalyzer(ev.OracleProvider(fail_rate=1.0)))

    def recall(res, arm):
        return sum(r["arms"][arm]["recall"] for r in res["probes"])

    assert recall(good, "D") > recall(good, "B")  # memory recovers evicted facts
    assert recall(good, "A_full") == len(ev.PROBES)
    assert not any(r["arms"][a]["stale_only"] for r in good["probes"] for a in ("C", "D"))
    cum = good["cumulative_main_input_tokens"]
    # memory must not cost more than 10% on top of the optimizer-only arm
    assert cum["D"] + good["analyzer_tokens"] <= cum["B"] * 1.10
    # a dead analyzer degrades to exactly the optimizer-only prompt
    assert dead["cumulative_main_input_tokens"]["D"] == dead["cumulative_main_input_tokens"]["B"]
    assert recall(dead, "D") == recall(dead, "B")
