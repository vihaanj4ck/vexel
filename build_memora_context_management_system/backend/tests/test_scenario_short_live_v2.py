"""Deterministic checks for short-live v2 eval scenario (no LLM)."""

from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    EXACT_PORT_TURN,
    RECOVERY_TURN_NUMBERS,
    USER_TURNS,
    recovery_facts_outside_window,
    recovery_visible_leakage,
)


def test_v2_recovery_turns_leave_mongodb_and_migration_sources_outside_window():
    assert len(USER_TURNS) == 76
    first_recovery = min(RECOVERY_TURN_NUMBERS.values())
    outside = recovery_facts_outside_window(first_recovery)
    assert outside["mongodb_decision"]
    assert outside["migration_decision"], (
        "migration user turn must leave the 80-item window before recovery"
    )


def test_v2_exact_port_turn_leaves_readiness_source_outside_window():
    outside = recovery_facts_outside_window(EXACT_PORT_TURN)
    assert outside["readiness_port_source"]


def test_v2_stub_window_has_no_recovery_fact_leakage_before_questions():
    first_recovery = min(RECOVERY_TURN_NUMBERS.values())
    leak = recovery_visible_leakage(first_recovery)
    assert not leak["mongodb_original"]
    assert not leak["migration_reason"]
    assert not leak["supabase_current"]
    leak_port = recovery_visible_leakage(EXACT_PORT_TURN)
    assert not leak_port["readiness_port"]


def test_leakage_audit_detects_intentional_restatement():
    from build_memora_context_management_system.backend.eval.product_validation.grading import (
        visible_facts,
    )

    bad = ["We migrated from MongoDB to Supabase because of write scaling."]
    assert "mongodb_original" in visible_facts(bad)
    assert "migration_reason" in visible_facts(bad)
