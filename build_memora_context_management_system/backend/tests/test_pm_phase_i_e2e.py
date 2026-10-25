"""Phase I deterministic end-to-end: extraction, ledger, compaction, recovery."""

from dataclasses import replace

from build_memora_context_management_system.backend.eval.product_validation.grading import (
    visible_facts,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryStore,
    marginal_full_view_ids,
    _compact,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    ScriptedProvider,
    item,
    op,
    run,
)
from build_memora_context_management_system.backend.tests.test_pm_compaction import (
    CCFG,
    attest,
    compacted,
    convo,
    memory_item,
)

EXTRACT_CFG = replace(
    CCFG,
    compaction=False,
    window_items=4,
    maintain_ratio=0.0,
    min_new_tokens=0,
    force_new_tokens=10_000_000,
    deadline_turns=3,
    recent_items=0,
)


def test_phase_i_e2e_user_port_extraction_retrieval_and_injection():
    store = ProgressMemoryStore()
    items = [
        item("u0", "user", "Neutral layout work.", 0),
        item("a0", "assistant", "Acknowledged.", 0),
        item("u1", "user", "More neutral layout work.", 1),
        item("a1", "assistant", "Acknowledged.", 1),
        item(
            "u-probe",
            "user",
            "Document the deployed readiness path /ready on port 9443 in Helm values.",
            2,
        ),
    ]

    def extract(_prompt):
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

    run(store, items, ScriptedProvider(extract), cfg=EXTRACT_CFG)
    entry = store.session("s1").entries["k8s-readiness"]
    assert "9443" in entry.current
    assert entry.evidence == ["u-probe"]

    for n in range(1, 8):
        items.append(item(f"u{n}", "user", f"Neutral layout work item {n}.", n))
        items.append(item(f"a{n}", "assistant", f"Acknowledged {n}.", n))

    out, _ = run(
        store,
        items,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=EXTRACT_CFG,
    )
    items.append(
        item(
            "u-rec",
            "user",
            "What exact port did we document for the readinessProbe?",
            9,
        )
    )
    visible_prompt = [i for i in out if i.id != "u-probe"]
    assert "u-probe" not in {i.id for i in visible_prompt}
    out2, t2 = run(
        store,
        items,
        ScriptedProvider(lambda p: {"ops": []}),
        cfg=EXTRACT_CFG,
        prompt_items=visible_prompt,
    )
    mem = memory_item(out2)
    assert mem and "9443" in mem.content
    window_text = "\n".join(i.content for i in out2 if not i.id.startswith("progress"))
    assert "9443" not in window_text
    assert "readiness_port" not in visible_facts([window_text])


def test_phase_i_e2e_ledger_compaction_with_candidate_audit():
    store, items = ProgressMemoryStore(), convo(n=4)
    out, t = run(store, items, ScriptedProvider(attest()), cfg=replace(CCFG, recent_items=0))
    assert compacted(out)
    audit = t["compaction"].get("candidate_audit") or []
    assert audit and audit[0].get("reason") != "empty_ledger"


def test_marginal_full_view_selects_economical_assistant_ids():
    cfg = replace(CCFG, roi_margin=2.0, horizon_turns=10)
    big = item("a0", "assistant", "x" * 3000, 0)
    by_id = {big.id: big}
    sent = frozenset({big.id})
    left = {big.id: 20.0}
    chosen = marginal_full_view_ids(by_id, sent, left, 0.5, cfg)
    assert big.id in chosen


def test_empty_ledger_emits_candidate_audit_reason():
    plan = _compact({}, {}, [], [], [], "neutral", CCFG)
    assert plan["candidate_audit"] == [{"reason": "empty_ledger"}]
