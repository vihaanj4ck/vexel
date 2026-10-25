"""Phase J: scheduler must analyze unseen user facts despite recency/compaction ROI."""

from dataclasses import replace

from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryStore,
    pending_memory_economics,
)
from build_memora_context_management_system.backend.tests.test_pm_compaction import (
    CCFG,
    FILLER,
    item,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    ScriptedProvider,
    op,
    run,
)

CFG = replace(
    CCFG,
    window_items=12,
    maintain_ratio=0.0,
    min_new_tokens=50,
    force_new_tokens=10_000_000,
    recent_items=12,
)


def test_unseen_user_fact_not_blocked_by_recency_guard_for_analysis():
    store = ProgressMemoryStore()
    items = [
        item(
            "u-mongo",
            "user",
            "We initially chose MongoDB because we needed flexible document storage.",
            0,
        ),
        item("a-mongo", "assistant", "Acknowledged turn 0.", 0),
    ]
    for n in range(1, 14):
        items.append(item(f"u{n}", "user", f"Neutral filler {n}. " + FILLER[:200], n))
        items.append(item(f"a{n}", "assistant", f"Acknowledged turn {n}.", n))

    def script(_prompt):
        if "u-mongo" in _prompt or "MongoDB" in _prompt:
            return {
                "ops": [
                    op(
                        "CREATE",
                        "database-persistence",
                        "Originally MongoDB for flexible documents",
                        ids=("u-mongo",),
                        status="implemented",
                    )
                ],
                "covered": [],
            }
        return {"ops": []}

    _, t = run(store, items, ScriptedProvider(script), cfg=CFG)
    assert t["analysis"]["status"] == "applied"
    assert store.session("s1").entries


def test_pending_memory_economics_allows_extraction_without_compaction_savings():
    cfg = replace(CCFG, roi_margin=2.0, coverage_prior=0.25, horizon_turns=10)
    new = [
        (
            "fp",
            item(
                "u1",
                "user",
                "We migrated to Supabase because write scaling failed.",
                1,
            ),
        )
    ]
    excerpt_pending = 400
    cost = 500
    assert pending_memory_economics(new, cost, excerpt_pending, cfg)
