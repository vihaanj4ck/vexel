"""The 100-turn scenario must put durable facts outside the live 80-item window."""

import re

from build_memora_context_management_system.backend.eval.product_validation.harness import (
    USER_TURNS as HARNESS_TURNS,
)
from build_memora_context_management_system.backend.eval.product_validation.replay import (
    MAX_ITEMS,
    build_items,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    SCENARIO_ID,
    SCENARIO_VERSION,
    USER_TURNS,
    recovery_turn_numbers,
)
from build_memora_context_management_system.backend.progress_memory import (
    MemoryEntry,
    ProgressMemoryConfig,
    retrieve,
)

_DB = re.compile(r"mongo|supabase|postgres", re.I)
MONGO_TURN = 9
MIGRATION_TURN = 29


def _visible_ids(turn: int) -> set[str]:
    """Ids ``replay_conversation`` would send at ``turn`` when every earlier
    turn stored a non-empty assistant reply (the path that grows history)."""
    history = []
    for n in range(1, turn):
        history.append({"id": f"u-{n}"})
        history.append({"id": f"a-{n}"})
    return {item["id"] for item in build_items(history, {"id": f"u-{turn}"})}


def test_scenario_shape():
    assert MAX_ITEMS == 80
    assert SCENARIO_ID == "pv_backend_migration_v2"
    assert SCENARIO_VERSION == "2"
    assert len(USER_TURNS) == 100
    assert HARNESS_TURNS is USER_TURNS
    assert "MongoDB" in USER_TURNS[MONGO_TURN - 1].content
    assert "Supabase" in USER_TURNS[MIGRATION_TURN - 1].content
    assert "write scaling" in USER_TURNS[MIGRATION_TURN - 1].content
    assert recovery_turn_numbers() == {
        "q1_original_db": 97,
        "q2_migration_reason": 98,
        "q3_transition_summary": 99,
        "q4_continue": 100,
    }
    for turn in USER_TURNS[29:96]:
        assert turn.recovery_id is None
        assert not _DB.search(turn.content)


def test_durable_facts_leave_the_active_window_before_recovery():
    while_visible = _visible_ids(40)
    assert "u-9" in while_visible and "u-29" in while_visible
    at_recovery = _visible_ids(97)
    assert len(at_recovery) == MAX_ITEMS
    for turn in (MONGO_TURN, MIGRATION_TURN):
        assert f"u-{turn}" not in at_recovery
        assert f"a-{turn}" not in at_recovery


def test_pm_retrieval_waits_until_evidence_leaves_the_window():
    entry = MemoryEntry(
        key="database",
        current="Supabase",
        previous="MongoDB",
        transition="migrated because of write scaling and concurrent write limits",
        evidence=["u-9", "u-29"],
    )
    question = USER_TURNS[96].content
    cfg = ProgressMemoryConfig()
    assert retrieve([entry], question, _visible_ids(40), cfg) == []
    chosen = retrieve([entry], question, _visible_ids(97), cfg)
    assert [e.key for e in chosen] == ["database"]
