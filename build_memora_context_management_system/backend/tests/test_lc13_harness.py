"""Tests for LC13 evaluation harness (isolated from production defaults)."""

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval.lc13_arms import build_arm_prompts
from build_memora_context_management_system.backend.eval.lc13_scenarios import (
    all_replay_scenarios,
    scenario_task_tracker,
)
from build_memora_context_management_system.backend.eval.lc13_scoring import (
    QuestionSpec,
    RubricCheck,
    grade_answer,
)
from build_memora_context_management_system.backend.eval.lc13_harness import (
    ScenarioOracle,
    pm_config_for_eval,
    replay_to_turn,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.progress_memory import (
    ProgressMemoryStore,
)


def test_grader_catches_stale_database():
    q = QuestionSpec(
        "t",
        "db?",
        [RubricCheck("c", must_match=(r"supabase",), must_not_match=(r"\bmongodb\b"))],
    )
    g = grade_answer(q, "We still use MongoDB as the primary database.")
    assert g.score == 0
    assert g.stale_hits or g.failed


def test_arm_b_differs_from_a_on_duplicate_tools():
    sc = scenario_task_tracker()
    system = ContextItem(id="sys-1", role="system", content=sc.system)
    items = [
        ContextItem(id="u-1", role="user", content="Explain search.", step=1),
        ContextItem(id="t-1", role="tool", content="same note", step=1),
        ContextItem(id="t-2", role="tool", content="same note", step=1),
    ]
    a = build_arm_prompts(
        arm="A",
        system=system,
        history=[],
        fresh=items,
        question="?",
        settings=settings(),
        token_budget=0,
        pm_store=None,
        pm_cfg=None,
        session_id="x",
        analyzer_factory=None,
        clock=1.0,
    )
    b = build_arm_prompts(
        arm="B",
        system=system,
        history=[],
        fresh=items,
        question="?",
        settings=settings(),
        token_budget=0,
        pm_store=None,
        pm_cfg=None,
        session_id="x",
        analyzer_factory=None,
        clock=1.0,
    )
    assert b.input_tokens <= a.input_tokens


def test_replay_builds_memory_for_task_tracker():
    sc = scenario_task_tracker()
    cfg = pm_config_for_eval()
    history, store_c, _ = replay_to_turn(sc, 65, settings(), cfg, "oracle")
    assert len(history) > 50
    entries = store_c.entries(sc.id)
    keys = {e.key for e in entries}
    assert "database" in keys


def test_manifest_has_thirteen_labelled_replays():
    assert len(all_replay_scenarios()) == 13
    assert all(s.source == "labelled_replay" for s in all_replay_scenarios())


def test_oracle_analyzer_parses_scenario_ops():
    sc = scenario_task_tracker()
    batch = [ContextItem(id="u-18", role="user", content="migrate", step=18)]
    out = ScenarioOracle(sc).analyze([], batch)
    assert any(o.key == "database" for o in out.ops)
