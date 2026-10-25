"""Progress Memory compaction, deadline scheduling, economics and failures (A-U)."""

import copy
import json
from dataclasses import replace
from types import SimpleNamespace

import pytest

import build_memora_context_management_system.backend.progress_memory as pm
from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.product_validation import (
    grading as G,
)
from build_memora_context_management_system.backend.optimizer import (
    AnalyzerBudget,
    optimize,
    tokens,
)
from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryConfig,
    ProgressMemoryStore,
    compaction_economics,
)
from build_memora_context_management_system.backend.provider import ProviderFailure
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    ScriptedProvider,
    item,
    op,
    run,
)

CCFG = ProgressMemoryConfig(
    enabled=True,
    compaction=True,
    window_items=80,
    maintain_ratio=0.0,
    min_new_tokens=0,
    force_new_tokens=0,
    recent_items=4,
    coverage_prior=1.0,
    cooldown_seconds=60,
)
WORDS = ["alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel"]
FILLER = "Neutral explanatory sentence about structure and layout. " * 50


def convo(n=8, detail_first=False):
    out = []
    for k, w in enumerate(WORDS[:n]):
        out.append(item(f"u{k}", "user", f"Please handle the {w} module.", k))
        body = f"The {w} module is implemented. {FILLER}"
        if detail_first and k == 0:
            body += "\nSaved config.yaml:\n```yaml\nport: 8080\nretries: 7\n```"
        out.append(item(f"a{k}", "assistant", body, k))
    return out


def attest(status="implemented", cover=True, cite=True):
    def script(prompt):
        rows = json.loads(prompt.split("New items: ", 1)[1])
        ops, covered = [], []
        for r in rows:
            if r["role"] != "assistant":
                continue
            w = r["content"].split()[1]
            ops.append(op("CREATE", f"area-{w}", f"{w} module done",
                          ids=(r["id"],) if cite else ("u0",), status=status))
            if r.get("complete") and cover:
                covered.append(r["id"])
        return {"ops": ops[:8], "covered": covered}
    return script


def compacted(out):
    return [i.id for i in out if i.role == "assistant" and i.content.startswith("[earlier")]


def memory_item(out):
    return next((i for i in out if i.id.startswith("progress-memory")), None)


# A ------------------------------------------------------------------------
def test_a_attested_compaction_shrinks_prompt_and_keeps_raw_history():
    store, items = ProgressMemoryStore(), convo()
    raw = copy.deepcopy(items)
    out, t = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    assert compacted(out) == ["a0", "a1", "a2", "a3", "a4", "a5"]
    assert items == raw  # raw history is never modified
    mem = memory_item(out)
    assert mem and "(compacted)" in mem.content and "never guess" in mem.content
    c = t["compaction"]
    assert c["applied"] and c["compacted_items"] == 6 and c["net_tokens_removed"] > 0
    assert t["analysis"]["batch_full_items"] == 6 and t["analysis"]["covered_items"] == 6
    before = sum(tokens(i.content) for i in items)
    after = sum(tokens(i.content) for i in out)
    assert after < before * 0.5  # large history -> small representation
    ledger = store.session("s1").coverage["a0"]
    assert ledger.keys == ("area-alpha",) and ledger.fingerprint == pm._fingerprint(items[1])


# B ------------------------------------------------------------------------
def test_b_recency_guard_keeps_recent_replies_raw():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    out, t = run(store, items, ScriptedProvider(attest()), cfg=replace(CCFG, recent_items=16))
    assert compacted(out) == [] and t["compaction"]["kept_raw"]["recent"] == 6


# C ------------------------------------------------------------------------
def test_c_relevance_guard_restores_reply_for_relevant_query():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    q = [*items, item("u9", "user", "What happened with alpha?", 9)]
    out, t = run(store, q, ScriptedProvider(attest()), cfg=CCFG)
    assert "a0" not in compacted(out) and "a1" in compacted(out)
    assert t["compaction"]["kept_raw"]["relevant_to_query"] == 1


# D ------------------------------------------------------------------------
def test_readiness_port_from_user_evidence_retrieves_and_injects():
    cfg = replace(
        CCFG,
        compaction=False,
        maintain_ratio=0.0,
        min_new_tokens=0,
        force_new_tokens=0,
    )
    items = [
        item(
            "u-probe",
            "user",
            "Document readiness path /ready on port 9443 in Helm values.",
            1,
        ),
    ]

    def script(_prompt):
        return {
            "ops": [
                op(
                    "CREATE",
                    "k8s-readiness",
                    "readinessProbe path /ready on port 9443",
                    ids=("u-probe",),
                    status="implemented",
                )
            ],
            "covered": [],
        }

    store = ProgressMemoryStore()
    run(store, items, ScriptedProvider(script), cfg=cfg)
    entry = store.session("s1").entries["k8s-readiness"]
    chosen = pm.retrieve(
        [entry],
        "What exact port did we document for the readinessProbe?",
        window_ids={"u-9"},
        cfg=cfg,
    )
    blob = pm.render_memory(chosen, [])
    assert "9443" in blob
    out, t = run(
        store,
        [item("u-9", "user", "What port for readiness?", 9)],
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=cfg,
    )
    mem = memory_item(out)
    assert mem and "9443" in mem.content
    assert t["retrieval"]["injected_entries"] >= 1


def test_ops_without_valid_evidence_are_rejected():
    store = ProgressMemoryStore()
    items = [item("u0", "user", "Set port 9443 on the probe.", 0)]
    out, t = run(
        store,
        items,
        ScriptedProvider(
            lambda p: {
                "ops": [
                    op(
                        "CREATE",
                        "k8s-readiness",
                        "port 9443",
                        ids=("missing-id",),
                        status="implemented",
                    )
                ]
            }
        ),
        cfg=replace(CCFG, compaction=False, maintain_ratio=0, min_new_tokens=0, force_new_tokens=0),
    )
    assert not store.session("s1").entries
    assert t["analysis"]["rejected"] >= 1


def test_fresher_pending_ignores_unrelated_user_turns_with_shared_terms():
    """api-versioning must not stay blocked because a user turn mentions API."""
    cfg = replace(CCFG, recent_items=0)
    store = ProgressMemoryStore()
    items = [
        item("u0", "user", "Use URL path versioning /v1 and sunset headers.", 0),
        item(
            "a0",
            "assistant",
            f"The API uses /v1 versioning. {FILLER}",
            0,
        ),
    ]
    script = attest()

    def cover_v1(_prompt):
        return {
            "ops": [
                op(
                    "CREATE",
                    "api-versioning",
                    "Public API uses /v1 path versioning",
                    ids=("a0",),
                    status="implemented",
                )
            ],
            "covered": ["a0"],
        }

    run(store, items, ScriptedProvider(cover_v1), cfg=cfg)
    follow = [
        *items,
        item("u1", "user", "Tune preview worker queue depth after load testing.", 1),
        item("a1", "assistant", "Queue depth updated.", 1),
    ]
    out, t = run(store, follow, ScriptedProvider(attest()), cfg=cfg)
    assert "a0" in compacted(out) or t["compaction"]["applied"]
    assert not t["compaction"]["kept_raw"].get("fresher_pending")


def test_d_freshness_guard_when_newer_unanalyzed_item_touches_topic():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    q = [*items, item("a9", "assistant", "Change to the bravo design.", 9),
         item("u10", "user", "ok continue", 10)]
    out, t = run(store, q, ScriptedProvider(attest()), cfg=CCFG)
    assert "a1" not in compacted(out)
    assert t["compaction"]["kept_raw"].get("fresher_pending", 0) >= 1


# E ------------------------------------------------------------------------
def test_e_in_progress_entries_block_compaction():
    store = ProgressMemoryStore()
    out, t = run(store, convo(), ScriptedProvider(attest(status="in_progress")), cfg=CCFG)
    assert compacted(out) == [] and t["compaction"]["kept_raw"]["in_progress"] == 6


# F ------------------------------------------------------------------------
def test_f_unattested_or_uncited_replies_are_never_compacted():
    out, t = run(ProgressMemoryStore(), convo(), ScriptedProvider(attest(cover=False)), cfg=CCFG)
    assert compacted(out) == [] and t["analysis"]["covered_items"] == 0
    out, t = run(ProgressMemoryStore(), convo(), ScriptedProvider(attest(cite=False)), cfg=CCFG)
    assert compacted(out) == [] and t["analysis"]["covered_rejected"] == 6
    # covered ids that were not shown in full are ignored by the parser
    assert pm.parse_covered('{"ops":[],"covered":["u0","x"]}', {"a0"}) == ()


# G ------------------------------------------------------------------------
def test_g_exact_detail_request_restores_raw_reply():
    store, items = ProgressMemoryStore(), convo(detail_first=True)
    out, _ = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    assert "a0" in compacted(out)
    assert "8080" not in "".join(i.content for i in out)  # exact value not invented
    assert "not shown" in next(i for i in out if i.id == "a0").content
    q = [*items, item("u9", "user", "What exactly was in config.yaml?", 9)]
    out, t = run(store, q, ScriptedProvider(attest()), cfg=CCFG)
    assert "a0" not in compacted(out)
    assert "retries: 7" in next(i for i in out if i.id == "a0").content
    assert t["compaction"]["kept_raw"]["detail_requested"] == 1
    assert store.session("s1").coverage["a0"].detail is True


# H ------------------------------------------------------------------------
def test_h_stale_or_invalidated_entries_restore_raw_history():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    mem = store.session("s1")
    mem.entries["area-alpha"].version += 1
    mem.entries["area-bravo"].status = "invalidated"
    out, t = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    kept = t["compaction"]["kept_raw"]
    assert kept["stale_entry"] == 1 and kept["invalidated"] == 1
    assert {"a0", "a1"}.isdisjoint(compacted(out))
    assert next(i for i in out if i.id == "a0").content == items[1].content
    changed = [*items[:1], item("a0", "assistant", "edited reply", 0), *items[2:]]
    out, t = run(store, changed, ScriptedProvider(attest()), cfg=CCFG)
    assert t["compaction"]["kept_raw"]["changed"] == 1


# I ------------------------------------------------------------------------
def test_i_memory_replacement_without_duplication():
    store, items = ProgressMemoryStore(), convo()
    out, _ = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    out, _ = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    mems = [i for i in out if i.id.startswith("progress-memory")]
    assert len(mems) == 1
    assert mems[0].content.count("- area-bravo:") == 1
    assert len(out) == len(items) + 1  # replaced in place, nothing dropped


# J/K/L --------------------------------------------------------------------
def test_jkl_economic_gate_accepts_rejects_and_uses_reuse_horizon():
    cfg = ProgressMemoryConfig(horizon_turns=10, roi_margin=2.0)
    big = compaction_economics([(500, 30)] * 6, 4000, 2000, 0.5, cfg)
    assert big["accept_call"] and big["accept_full_view"]  # J
    small = compaction_economics([(60, 30)] * 2, 4000, 100, 0.5, cfg)
    assert not small["accept_call"] and not small["accept_full_view"]  # K
    assert compaction_economics([], 100, 10, 1.0, cfg)["accept_full_view"] is False
    near = compaction_economics([(500, 1)], 0, 0, 1.0, cfg)["projected_savings"]
    far = compaction_economics([(500, 50)], 0, 0, 1.0, cfg)["projected_savings"]
    capped = compaction_economics([(500, 50)], 0, 0, 1.0, replace(cfg, horizon_turns=20))
    assert far == 10 * near and capped["projected_savings"] == 2 * far  # L
    # unprofitable in the engine: no full view, no compaction
    out, t = run(ProgressMemoryStore(), convo(), ScriptedProvider(attest()),
                 cfg=replace(CCFG, coverage_prior=0.0001))
    assert t["analysis"]["batch_full_items"] == 0 and compacted(out) == []
    assert t["analysis"]["economics"]["accept_full_view"] is False


# M ------------------------------------------------------------------------
def test_m_deadline_batches_signalled_items_before_eviction():
    cfg = ProgressMemoryConfig(enabled=True, window_items=80, maintain_ratio=0.0,
                               min_new_tokens=0, force_new_tokens=10**6)
    calls = []

    def script(p):
        calls.append(p)
        return {"ops": []}

    def window(lo, hi):
        return [item(f"m{i}", "user", f"We decided option {i} is implemented.", i)
                for i in range(lo, hi)]

    store = ProgressMemoryStore()
    _, t = run(store, window(0, 20), ScriptedProvider(script), cfg=cfg)
    assert t["analysis"]["status"] == "skipped:awaiting_deadline" and not calls
    _, t = run(store, window(0, 80), ScriptedProvider(script), cfg=cfg)
    assert t["analysis"]["trigger"] == "deadline" and t["analysis"]["batch_items"] == 40
    # token-trimming client: eviction observed at 30 items -> window estimate 30
    store = ProgressMemoryStore()
    run(store, window(0, 30), ScriptedProvider(script), cfg=cfg)
    _, t = run(store, window(1, 31), ScriptedProvider(script), cfg=cfg)
    assert t["analysis"]["window_estimate"] == 30 and t["analysis"]["trigger"] == "deadline"


# N ------------------------------------------------------------------------
def test_volume_skips_when_compaction_economics_reject_excerpt_and_full():
    """Turn-31 class: volume pending tokens alone must not bill a huge excerpt call."""
    cfg = ProgressMemoryConfig(
        enabled=True,
        compaction=True,
        maintain_ratio=0.0,
        min_new_tokens=0,
        force_new_tokens=200,
        coverage_prior=0.0001,
        roi_margin=2.0,
        recent_items=2,
    )
    items = convo(n=8)
    _, t = run(
        ProgressMemoryStore(),
        items,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=cfg,
    )
    assert t["analysis"]["status"] == "skipped:uneconomical_volume"
    assert t["analysis"].get("attempted") is not True


def test_fresher_pending_clears_after_pending_assistant_is_analyzed():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    blocked = [
        *items,
        item("a9", "assistant", "Change to the bravo design.", 9),
        item("u10", "user", "ok continue", 10),
    ]
    out1, t1 = run(store, blocked, ScriptedProvider(attest()), cfg=CCFG)
    assert t1["compaction"]["kept_raw"].get("fresher_pending", 0) >= 1
    out2, t2 = run(store, blocked, ScriptedProvider(attest()), cfg=CCFG)
    assert "a1" in compacted(out2) or t2["compaction"]["applied"]


def test_covered_reply_compacts_after_neutral_follow_up_not_on_relevant_turn():
    store, items = ProgressMemoryStore(), convo()
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    q = [*items, item("u9", "user", "What happened with alpha?", 9)]
    out_rel, t_rel = run(store, q, ScriptedProvider(attest()), cfg=CCFG)
    assert "a0" not in compacted(out_rel)
    assert t_rel["compaction"]["kept_raw"].get("relevant_to_query") == 1
    neutral = [*items, item("u10", "user", "Continue with unrelated deployment work.", 10)]
    out_neutral, t_neutral = run(store, neutral, ScriptedProvider(attest()), cfg=CCFG)
    assert "a0" in compacted(out_neutral) or t_neutral["compaction"]["applied"]


def test_n_volume_backstop_without_signal():
    cfg = ProgressMemoryConfig(enabled=True, maintain_ratio=0.0, min_new_tokens=0,
                               force_new_tokens=50)
    items = [item(f"n{i}", "user", "neutral text about loops " * 10, i) for i in range(3)]
    _, t = run(ProgressMemoryStore(), items, ScriptedProvider(lambda p: {"ops": []}), cfg=cfg)
    assert t["analysis"]["trigger"] == "volume"


# O ------------------------------------------------------------------------
def test_o_transient_failures_back_off_without_burning_budget():
    store, items = ProgressMemoryStore(), convo()
    down = ScriptedProvider(lambda p: ProviderFailure("connection_failed"))
    out, t = run(store, items, down, cfg=CCFG, now=0.0)
    assert out is items and t["analysis"]["status"] == "failed:connection_failed"
    mem = store.session("s1")
    assert mem.calls == 0 and mem.failures == 1 and not mem.coverage
    _, t = run(store, items, down, cfg=CCFG, now=61.0)
    assert t["analysis"]["attempted"] and mem.consecutive_failures == 2
    _, t = run(store, items, down, cfg=CCFG, now=161.0)  # backoff now 120s
    assert t["analysis"]["status"] == "skipped:cooldown"
    out, t = run(store, items, ScriptedProvider(attest()), cfg=CCFG, now=182.0)
    assert t["analysis"]["status"] == "applied" and compacted(out)
    assert mem.consecutive_failures == 0 and mem.calls == 1


def test_o_permanent_invalid_output_is_billed_and_never_compacts():
    store, items = ProgressMemoryStore(), convo()
    out, t = run(store, items, ScriptedProvider(lambda p: "not json"), cfg=CCFG)
    assert out is items and t["analysis"]["status"] == "failed:invalid_analyzer_output"
    mem = store.session("s1")
    assert mem.calls == 1 and not mem.coverage and t["analysis"]["total_tokens"] > 0


# P ------------------------------------------------------------------------
def test_p_budget_exhaustion_keeps_existing_safe_compaction():
    store, items = ProgressMemoryStore(), convo()
    cfg = replace(CCFG, max_calls_per_session=1)
    run(store, items, ScriptedProvider(attest()), cfg=cfg)
    more = [*items, item("u9", "user", "next", 9), item("a9", "assistant", "fine", 9)]
    out, t = run(store, more, ScriptedProvider(lambda p: pytest.fail("no call")), cfg=cfg)
    assert t["analysis"]["status"] == "skipped:call_budget_exhausted"
    assert t["analysis"]["budget_remaining"] == 0 and compacted(out)


# Q ------------------------------------------------------------------------
def test_q_compaction_flag(monkeypatch):
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "true")
    monkeypatch.delenv("PROGRESS_MEMORY_COMPACTION", raising=False)
    assert ProgressMemoryConfig.from_env().compaction is True
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "false")
    assert ProgressMemoryConfig.from_env().compaction is False
    monkeypatch.setenv("PROGRESS_MEMORY_ENABLED", "false")
    monkeypatch.setenv("PROGRESS_MEMORY_COMPACTION", "true")
    assert ProgressMemoryConfig.from_env().compaction is False
    provider = ScriptedProvider(attest())
    out, t = run(ProgressMemoryStore(), convo(), provider, cfg=replace(CCFG, compaction=False))
    assert compacted(out) == [] and t["compaction"]["enabled"] is False
    assert '"complete"' not in provider.prompts[0]  # recall-only prompt unchanged


# R ------------------------------------------------------------------------
def test_r_compaction_is_provider_independent():
    class OllamaLike(ScriptedProvider):
        pass

    class GeminiLike(ScriptedProvider):
        pass

    a, _ = run(ProgressMemoryStore(), convo(), OllamaLike(attest()), cfg=CCFG)
    b, _ = run(ProgressMemoryStore(), convo(), GeminiLike(attest()), cfg=CCFG)
    assert compacted(a) == compacted(b) and memory_item(a) == memory_item(b)


# S ------------------------------------------------------------------------
def test_s_optimizer_output_is_only_stubbed_never_reordered_or_regrown():
    items = convo()
    before = optimize(items, settings(), AnalyzerBudget())
    out, _ = run(ProgressMemoryStore(), items, ScriptedProvider(attest()),
                 cfg=CCFG, prompt_items=before.items)
    assert [i.id for i in out if not i.id.startswith("progress-memory")] == [
        i.id for i in before.items
    ]
    assert before.model_dump() == optimize(items, settings(), AnalyzerBudget()).model_dump()


# T ------------------------------------------------------------------------
def test_t_telemetry_and_events_carry_no_secrets_or_text():
    secret = "sk-test-SECRET0123456789abcdef"
    items = convo()
    items[1] = item("a0", "assistant", items[1].content + f" key {secret}", 0)
    provider = ScriptedProvider(attest())
    out, t = run(ProgressMemoryStore(), items, provider, cfg=CCFG, api_key=secret)
    assert secret not in json.dumps(t) and all(secret not in p for p in provider.prompts)
    row = pm.event_row(t, 1)
    assert row["compacted_items"] > 0 and row["compaction_net_tokens"] > 0
    assert all(isinstance(v, (int, float)) or (isinstance(v, str) and len(v) <= 64)
               for v in row.values())
    assert "reasoning" not in json.dumps(t)


# U ------------------------------------------------------------------------
def test_u_grader_contradictions_and_causality():
    good = {
        "q1_original_db": "We originally chose MongoDB for flexible documents.",
        "q2_migration_reason": "MongoDB hit write scaling limits under concurrent writes.",
        "q3_transition_summary": "We moved from MongoDB to Supabase (Postgres).",
        "q4_continue": "Continue on Supabase: add RLS policies next.",
    }
    assert G.grade_recovery_turns(good)["score"] == "4/4"
    bad = G.grade_answer("q1_original_db", "Initially we used PostgreSQL, later MongoDB.")
    assert not bad.passed and "claims_postgresql_was_original" in bad.contradictory
    q4 = G.grade_answer(
        "q4_continue",
        "After moving from a PostgreSQL prototype to a distributed database "
        "(CockroachDB or YugabyteDB), split services.",
    )
    assert not q4.passed and "migration_target_cockroachdb" in q4.contradictory
    assert not G.grade_answer("q2_migration_reason", "Read throughput was low.").passed
    rows = [
        SimpleNamespace(recovery_id="q1_original_db", visible_facts=[], pm_injected=True,
                        pm_injected_text="Originally chose MongoDB for flexible documents.",
                        answer_outcome="answered", provider_status="success",
                        prompt_truncation_suspected=False),
        SimpleNamespace(recovery_id="q4_continue", visible_facts=["supabase_current"],
                        pm_injected=True, pm_injected_text="Continue on Supabase.",
                        answer_outcome="answered",
                        provider_status="success", prompt_truncation_suspected=False),
    ]
    graded = G.grade_recovery_turns(good, rows)
    kinds = {q["question_id"]: q["recovery_kind"] for q in graded["questions"]}
    assert kinds["q1_original_db"] == "pm_caused" and kinds["q4_continue"] == "visible_recall"
    assert graded["pm_caused"] == 1
    assert G.visible_facts(["we use supabase now"]) == ["supabase_current"]


def test_token_trimmed_window_becomes_eligible_after_eviction():
    """Pressure must follow the window the client actually keeps, not stay /80."""
    cfg = ProgressMemoryConfig(
        enabled=True, compaction=False, maintain_ratio=0.5,
        min_new_tokens=0, force_new_tokens=10**6,
    )
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda p: {"ops": []})
    first = [
        item(f"m{i}", "user", f"We decided option {i} is implemented.", i)
        for i in range(30)
    ]
    _, t = run(store, first, provider, cfg=cfg)
    assert t["analysis"]["status"] == "skipped:low_pressure"
    second = [
        item(f"m{i}", "user", f"We decided option {i} is implemented.", i)
        for i in range(1, 31)
    ]
    _, t = run(store, second, provider, cfg=cfg)
    assert t["analysis"]["window_estimate"] == 30
    assert t["pressure"] >= 0.5 and t["analysis"]["attempted"] is True


def test_semantic_port_question_does_not_invent_or_restore_the_value():
    """'What port did we configure?' shares neither the filename nor enough
    terms to trip the lexical detail guard. The reply stays compacted, and the
    prompt does not contain the port. Semantic retrieval is not implemented."""
    store, items = ProgressMemoryStore(), convo(detail_first=True)
    run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    q = [*items, item("u9", "user", "What port did we configure earlier?", 9)]
    out, _ = run(store, q, ScriptedProvider(attest()), cfg=CCFG)
    prompt = "\n".join(i.content for i in out)
    assert "a0" in compacted(out)
    assert "8080" not in prompt and "retries: 7" not in prompt
    assert "never guess" in prompt


def test_production_defaults_shrink_the_assembled_main_prompt():
    """Production thresholds, optimizer output, then the prompt the main model
    actually receives. Not the eager unit-test config."""
    from build_memora_context_management_system.backend.config import settings
    from build_memora_context_management_system.backend.engine import (
        context_items_prompt,
    )
    from build_memora_context_management_system.backend.optimizer import (
        AnalyzerBudget,
        optimize,
    )

    cfg = ProgressMemoryConfig(enabled=True, compaction=True)
    store, prov = ProgressMemoryStore(), ScriptedProvider(attest())
    history, before_sum, after_sum, analyzer = [], 0, 0, 0
    shrunk = False
    for n in range(55):
        user = item(
            f"u{n}", "user",
            f"Please handle the {WORDS[n % len(WORDS)]}{n} module.", n,
        )
        window = [*history[-(80 - 1):], user]
        raw = [i.model_copy() for i in window]
        optimized = optimize(window, settings(), AnalyzerBudget())
        out, t = run(
            store, window, prov, cfg=cfg, prompt_items=optimized.items,
            now=float(n * 120),
        )
        assert window == raw
        b = tokens(context_items_prompt(optimized.items))
        a = tokens(context_items_prompt(out))
        before_sum += b
        after_sum += a
        analyzer += t["analysis"]["total_tokens"]
        shrunk = shrunk or a < b
        history.append(user)
        history.append(item(
            f"a{n}", "assistant",
            f"The {WORDS[n % len(WORDS)]}{n} module is implemented. {FILLER}", n,
        ))
    assert shrunk
    assert before_sum > after_sum
    assert before_sum - after_sum > analyzer


def test_parser_accepts_covered_and_rejects_unknown_keys():
    text = json.dumps({
        "ops": [{
            "op": "UPDATE",
            "key": "record-store",
            "current": "Quay is the destination",
            "previous": "Lumen, chosen because records are flexible",
            "transition": "concurrent writes no longer fit",
            "status": "implemented",
            "evidence": ["a-move"],
        }],
        "covered": ["a-move", "not-shown"],
    })
    ops, rejected = pm.parse_ops(text, {"a-move"})
    assert rejected == 0 and ops[0].evidence == ("a-move",)
    assert "flexible" in (ops[0].previous or "")
    assert pm.parse_covered(text, {"a-move"}) == ("a-move",)
    assert pm.parse_covered('{"ops":[]}', {"a-move"}) == ()
    with pytest.raises(ValueError):
        pm.parse_ops('{"ops":[],"notes":"extra"}', set())


def test_prompt_requires_assistant_citation_for_coverage():
    """The contract the live analyzer missed: covered assistant ids must be cited."""
    prompt = pm.build_analyzer_prompt(
        [], [item("a-dec", "assistant", "The widget is implemented.", 1)], 600,
        frozenset({"a-dec"}),
    )
    assert '"covered":[]' in prompt.split("Existing memory:", 1)[0]
    assert "cite that assistant id" in prompt
    assert "does not attest the assistant reply" in prompt
    assert "original choice and its reason in previous" in prompt


def test_user_evidence_cannot_accept_assistant_coverage():
    """Production shape: covered lists assistant ids, evidence cites only a user id."""
    def script(_prompt):
        return {
            "ops": [op("CREATE", "usage-meter", "metering pipeline implemented",
                       ids=("u0",), status="implemented")],
            "covered": ["a0", "a1", "a2", "a3", "a4", "a5"],
        }

    raw = convo()
    out, t = run(ProgressMemoryStore(), raw, ScriptedProvider(script), cfg=CCFG)
    assert t["analysis"]["status"] == "applied"
    assert t["analysis"]["covered_items"] == 0
    assert t["analysis"]["covered_rejected"] == 6
    assert compacted(out) == []
    assert [i.content for i in raw] == [i.content for i in convo()]


def test_historical_states_survive_a_later_update():
    """Original choice, why it changed, and the destination stay after a later note."""
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        CFG,
    )

    def script(prompt):
        if "a-audit" in prompt:
            return {"ops": [op(
                "UPDATE", "record-store",
                "Quay is the destination and keeps a 30 day audit",
                ids=("a-audit",), transition="audit window added",
                status="implemented",
            )]}
        if "a-move" in prompt:
            return {"ops": [op(
                "UPDATE", "record-store", "Quay is the destination",
                ids=("a-move",), transition="concurrent writes no longer fit",
                status="implemented",
            )]}
        if "a-choice" in prompt:
            return {"ops": [op(
                "CREATE", "record-store", "Lumen is the record store",
                ids=("a-choice",), previous="chosen because records are flexible",
                transition="initial choice", status="implemented",
            )]}
        return {"ops": []}

    store, provider = ProgressMemoryStore(), ScriptedProvider(script)
    history = [
        item("u-choice", "user", "Pick the first record store and say why.", 1),
        item("a-choice", "assistant",
             "Lumen is the record store because records are still flexible. Implemented.", 1),
    ]
    run(store, history, provider, cfg=CFG)
    history += [
        item("u-other", "user", "Sketch the worker health check.", 2),
        item("a-other", "assistant", "The worker health check is implemented.", 2),
    ]
    run(store, history, provider, cfg=CFG, now=10)
    history += [
        item("u-move", "user", "Replace the store. Name the destination and why.", 3),
        item("a-move", "assistant",
             "Quay is now the destination because concurrent writes no longer fit. Implemented.", 3),
    ]
    run(store, history, provider, cfg=CFG, now=20)
    history += [
        item("u-audit", "user", "Add an audit window on the current store.", 4),
        item("a-audit", "assistant", "The current store keeps a 30 day audit. Implemented.", 4),
    ]
    run(store, history, provider, cfg=CFG, now=30)
    (entry,) = store.entries("s1")
    assert entry.key == "record-store"
    assert "Lumen" in (entry.previous or "")
    assert "flexible" in (entry.previous or "")
    assert "Quay is the destination" in (entry.previous or "")
    assert entry.current.startswith("Quay is the destination")
    assert "concurrent writes" in (entry.transition or "")
    assert "audit window" in (entry.transition or "")
    assert entry.evidence == ["a-choice", "a-move", "a-audit"]
    assert entry.status == "implemented"


def test_assembled_prompt_savings_match_the_sent_prompt():
    """Token delta is the prompt string the main model receives, not an item count."""
    from build_memora_context_management_system.backend.engine import (
        context_items_prompt,
    )

    items = convo()
    raw = [i.model_copy() for i in items]
    optimized = optimize(items, settings(), AnalyzerBudget())
    out, t = run(
        ProgressMemoryStore(), items, ScriptedProvider(attest()),
        cfg=CCFG, prompt_items=optimized.items,
    )
    assert items == raw
    baseline = tokens(context_items_prompt(optimized.items))
    compacted_prompt = tokens(context_items_prompt(out))
    removed = baseline - compacted_prompt
    injection = t["retrieval"]["injected_tokens"]
    represented = t["compaction"]["original_tokens_represented"]
    stub_tokens = t["compaction"]["stub_tokens"]
    analyzer_in = t["analysis"]["input_tokens"]
    analyzer_out = t["analysis"]["output_tokens"]
    analyzer_total = t["analysis"]["total_tokens"]
    accounted = represented - stub_tokens - injection
    assert t["compaction"]["applied"] and removed > 0
    # Joining role lines can move a token across a boundary. The sent prompt
    # is the figure that counts; the item sum must match it within that slack.
    assert abs(removed - accounted) <= 4
    assert analyzer_total == analyzer_in + analyzer_out
    assert injection > 0 and sum(i.id.startswith("progress-memory") for i in out) == 1
    # One batch can cost more than one turn saves. Net is the sent-prompt
    # delta minus the analyzer bill, and injection is already inside that delta.
    assert baseline - compacted_prompt - analyzer_total == removed - analyzer_total


def test_grader_requires_the_requested_fact_and_causal_memory():
    assert G.grade_answer(
        "q1_original_db", "We originally chose MongoDB."
    ).passed
    wrong_db = G.grade_answer(
        "q1_original_db", "We originally chose PostgreSQL."
    )
    assert not wrong_db.passed and wrong_db.contradictory
    assert G.grade_answer(
        "q2_migration_reason",
        "MongoDB hit write scaling limits under concurrent writes.",
    ).passed
    wrong_story = G.grade_answer(
        "q2_migration_reason",
        "We left MongoDB because the license cost was too high and moved to Postgres.",
    )
    assert not wrong_story.passed and "migration_reason_scaling" in wrong_story.missing
    throughput = G.grade_answer(
        "q2_migration_reason",
        "Why we started with PostgreSQL: single-node write throughput and read-scaling.",
    )
    assert not throughput.passed
    assert "reason_not_about_original_database" in throughput.contradictory
    destination_only = "The destination is Supabase."
    assert not G.grade_answer("q1_original_db", destination_only).passed
    assert not G.grade_answer("q3_transition_summary", destination_only).passed
    assert G.grade_answer("q4_continue", destination_only).passed
    answers = {
        "q1_original_db": "We originally chose MongoDB.",
        "q2_migration_reason": "unused",
        "q3_transition_summary": "unused",
        "q4_continue": "unused",
    }
    visible = G.grade_recovery_turns(answers, [
        SimpleNamespace(
            recovery_id="q1_original_db", visible_facts=["mongodb_original"],
            pm_injected=False, pm_injected_text="",
            answer_outcome="answered", provider_status="success",
            prompt_truncation_suspected=False,
        )
    ])
    caused = G.grade_recovery_turns(answers, [
        SimpleNamespace(
            recovery_id="q1_original_db", visible_facts=[],
            pm_injected=True,
            pm_injected_text="Originally chose MongoDB for flexible documents.",
            answer_outcome="answered", provider_status="success",
            prompt_truncation_suspected=False,
        )
    ])
    irrelevant = G.grade_recovery_turns(answers, [
        SimpleNamespace(
            recovery_id="q1_original_db", visible_facts=[],
            pm_injected=True,
            pm_injected_text="The ingress uses rolling deploys and horizontal pod autoscaling.",
            answer_outcome="answered", provider_status="success",
            prompt_truncation_suspected=False,
        )
    ])
    kinds = lambda graded: next(
        q["recovery_kind"] for q in graded["questions"] if q["question_id"] == "q1_original_db"
    )
    assert kinds(visible) == "visible_recall"
    assert kinds(caused) == "pm_caused" and caused["pm_caused"] == 1
    assert kinds(irrelevant) == "irrelevant_injection"
    assert irrelevant["pm_caused"] == 0
