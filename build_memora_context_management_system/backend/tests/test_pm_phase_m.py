"""Phase M: exact-fact retention, signal-aware batching, compaction validation."""

import json
from dataclasses import replace

import build_memora_context_management_system.backend.progress_memory as pm
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    _item,
    build_items,
)
from build_memora_context_management_system.backend.eval.product_validation.run_short_live import (
    _injected_memory_text,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    USER_TURNS,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryConfig,
    ProgressMemoryStore,
    build_analyzer_prompt,
)
from build_memora_context_management_system.backend.tests.test_pm_compaction import (
    CCFG,
    FILLER,
    attest,
    compacted,
    convo,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    CFG,
    ScriptedProvider,
    item,
    op,
    run,
)

EXTRACT_CFG = replace(
    CFG,
    compaction=False,
    window_items=6,
    maintain_ratio=0.0,
    min_new_tokens=0,
    force_new_tokens=0,
    recent_items=0,
)


def _scripted_facts(script_map):
    """Return provider script keyed by source id substring in prompt."""

    def script(prompt):
        for key, payload in script_map.items():
            if key in prompt:
                return payload
        return {"ops": [], "covered": []}

    return script


def test_exact_fact_database_choice_persisted_retrieved_injected():
    source = (
        "For persistence we initially chose MongoDB because the application "
        "required flexible document storage for heterogeneous payloads."
    )
    items = [
        item("u-old", "user", "Neutral layout work.", 0),
        item("a-old", "assistant", "Acknowledged.", 0),
        item("u-db", "user", source, 1),
        item("a-db", "assistant", "Acknowledged.", 1),
    ]
    for n in range(2, 8):
        items.append(item(f"u{n}", "user", f"Neutral filler {n}.", n))
        items.append(item(f"a{n}", "assistant", f"Acknowledged {n}.", n))

    script = _scripted_facts(
        {
            "u-db": {
                "ops": [
                    op(
                        "CREATE",
                        "database-storage",
                        "MongoDB for flexible document storage",
                        ids=("u-db",),
                        status="implemented",
                    )
                ],
                "covered": [],
            }
        }
    )
    store = ProgressMemoryStore()
    run(store, items, ScriptedProvider(script), cfg=EXTRACT_CFG)
    entry = store.session("s1").entries["database-storage"]
    assert "MongoDB" in entry.current
    assert entry.evidence == ["u-db"]

    query = [item("u-q", "user", "What database did we originally choose?", 9)]
    out, t = run(
        store,
        items + query,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=EXTRACT_CFG,
        prompt_items=query,
    )
    assert "MongoDB" in t["retrieval"]["injected_text"]
    assert "MongoDB" in _injected_memory_text({"progress_memory": t})
    sys = next(i for i in out if i.role == "system")
    assert sys.content == t["retrieval"]["injected_text"]


def test_exact_fact_migration_reason_in_prompt_when_signal_batching():
    history = []
    for n in range(1, 39):
        t = USER_TURNS[n - 1]
        history.append(_item(f"u-{n}", "user", t.content, n))
        history.append(_item(f"a-{n}", "assistant", f"Acknowledged turn {n}.", n))
    payload = build_items(history, _item("u-39", "user", "probe", 39))
    items = [ContextItem.model_validate(i) for i in payload[:-1]]
    new = [(f"fp-{i.id}", i) for i in items]
    cfg = ProgressMemoryConfig(enabled=True, batch_max_items=40, batch_max_tokens=6000)
    batch = pm._select_batch(new, cfg, None)
    ids = {i.id for _, i in batch}
    assert "u-8" in ids
    assert "u-30" in ids
    migration = next(i for i in items if i.id == "u-30")
    prompt = build_analyzer_prompt([], [i for _, i in batch], cfg.item_chars)
    assert "migrated from MongoDB" in prompt or migration.content[:40] in prompt


def test_exact_fact_port_value_chain():
    port_source = (
        "For the API deployment readinessProbe, document path /ready on port 9443 "
        "in the Helm values."
    )
    items = [
        item("u0", "user", "Neutral work.", 0),
        item("u-port", "user", port_source, 1),
    ]
    script = _scripted_facts(
        {
            "u-port": {
                "ops": [
                    op(
                        "CREATE",
                        "readiness-probe",
                        "readinessProbe path /ready on port 9443",
                        ids=("u-port",),
                        status="implemented",
                    )
                ],
                "covered": [],
            }
        }
    )
    store = ProgressMemoryStore()
    run(store, items, ScriptedProvider(script), cfg=EXTRACT_CFG)
    entry = store.session("s1").entries["readiness-probe"]
    assert "9443" in entry.current

    for n in range(2, 10):
        items.append(item(f"u{n}", "user", f"Filler {n}.", n))
        items.append(item(f"a{n}", "assistant", "Ack.", n))
    q = [item("uq", "user", "What port for the readiness probe?", 10)]
    out, t = run(
        store,
        items + q,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=EXTRACT_CFG,
        prompt_items=q,
    )
    assert "9443" in t["retrieval"]["injected_text"]


def test_invalid_evidence_still_rejected():
    store = ProgressMemoryStore()
    _, t = run(
        store,
        [item("u1", "user", "We decided to use MongoDB.", 1)],
        ScriptedProvider(
            lambda p: {
                "ops": [
                    op("CREATE", "database-storage", "MongoDB", ids=("missing",))
                ]
            }
        ),
        cfg=EXTRACT_CFG,
    )
    assert not store.session("s1").entries
    assert t["analysis"]["rejected"] >= 1


def test_compaction_positive_path_with_realistic_assistant_content():
    store, items = ProgressMemoryStore(), convo()
    out, t = run(store, items, ScriptedProvider(attest()), cfg=CCFG)
    assert compacted(out)
    assert t["analysis"]["covered_items"] > 0
    assert t["compaction"]["applied"]
    assert t["compaction"]["decision"] == "compaction_applied"


def test_compaction_assistant_covered_without_matching_evidence_rejected():
    store = ProgressMemoryStore()
    items = convo(n=6)
    script = lambda p: {
        "ops": [
            op("CREATE", "area-alpha", "alpha done", ids=("u0",), status="implemented")
        ],
        "covered": ["a0"],
    }
    _, t = run(store, items, ScriptedProvider(script), cfg=CCFG)
    assert t["analysis"]["covered_items"] == 0
    assert t["analysis"]["covered_rejected"] >= 1


def test_compaction_excerpt_only_empty_covered_no_ledger():
    cfg = replace(CCFG, recent_items=0)
    store = ProgressMemoryStore()
    items = convo(n=3)
    _, t = run(
        store,
        items,
        ScriptedProvider(lambda p: {"ops": [], "covered": []}),
        cfg=cfg,
    )
    assert not store.session("s1").coverage
    assert not t["compaction"]["applied"]


def test_batch_telemetry_reports_signal_users():
    store = ProgressMemoryStore()
    items = [
        item("u1", "user", "We decided to migrate to a new store.", 1),
        item("u2", "user", "Neutral filler " + FILLER[:100], 2),
    ]
    _, t = run(
        store,
        items,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=replace(CFG, force_new_tokens=0, min_new_tokens=0),
    )
    assert t["analysis"]["batch_order"] == "signal_user_priority"
    assert "u1" in t["analysis"]["batch_signal_users"]
