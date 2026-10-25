"""LC13 harness fairness: rubrics, evidence absence, PM recovery, checkpoints."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval import lc13_harness as H
from build_memora_context_management_system.backend.eval.lc13_arms import build_arm_prompts, window_items
from build_memora_context_management_system.backend.eval.lc13_checkpoints import (
    PM_RECOVERY_CHECKPOINT,
    harness_extra_checkpoints,
)
from build_memora_context_management_system.backend.eval.lc13_evidence import (
    context_text_for_evidence,
    evidence_absent_from_items,
    evidence_present_in_text,
    fact_requirements_for_question,
    pm_contains_required_facts,
)
from build_memora_context_management_system.backend.eval.lc13_gen_questions import questions_for_checkpoint
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    GENERATED_ROOT,
    scenario_from_generated_dir,
)
from build_memora_context_management_system.backend.eval.lc13_scoring import grade_answer
from build_memora_context_management_system.backend.models import ContextItem

GEN = GENERATED_ROOT / "gen_backend_migration"


@pytest.fixture(scope="session", autouse=True)
def _ensure_gen_backend_migration_fixture():
    if (GEN / "ground_truth.json").is_file():
        return
    from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
        blueprint_by_id,
    )
    from build_memora_context_management_system.backend.eval.lc13_generator import (
        generate_session,
        save_session_bundle,
    )

    bp = blueprint_by_id("gen_backend_migration")
    GENERATED_ROOT.mkdir(parents=True, exist_ok=True)
    save_session_bundle(generate_session(bp, 70, None, dry_run=True), GENERATED_ROOT)


def _ledger() -> GroundTruthLedger:
    return GroundTruthLedger.from_dict(
        json.loads((GEN / "ground_truth.json").read_text(encoding="utf-8"))
    )


def test_scaling_rubric_requires_mongodb_and_scaling_stem():
    ledger = _ledger()
    q = next(x for x in questions_for_checkpoint(ledger, 65) if x.id == "scaling_problem")
    assert grade_answer(q, "PostgreSQL had write load issues.").score == 0.0
    assert grade_answer(q, "MongoDB hit write hotspots under load.").score == 1.0
    assert grade_answer(q, "write load scaling").score == 0.0


def test_evidence_absent_only_when_facts_missing_from_context():
    ledger = _ledger()
    q = next(x for x in questions_for_checkpoint(ledger, 65) if x.id == "db_previous")
    reqs = fact_requirements_for_question(q, ledger, 65)
    assert reqs
    present = [ContextItem(id="u-1", role="user", content="We still run MongoDB in prod.", step=40)]
    absent = [ContextItem(id="u-2", role="user", content="Supabase migration merged.", step=50)]
    assert evidence_absent_from_items(present, reqs) is False
    assert evidence_absent_from_items(absent, reqs) is True


def test_turn_age_alone_does_not_mark_absent_if_text_present():
    ledger = _ledger()
    q = next(x for x in questions_for_checkpoint(ledger, 65) if x.id == "db_previous")
    text = context_text_for_evidence(
        [ContextItem(id="a-1", role="assistant", content="Earlier we used MongoDB.", step=50)]
    )
    reqs = fact_requirements_for_question(q, ledger, 65)
    assert evidence_present_in_text(text, reqs)


def test_pm_fact_tracking_uses_ledger_keys_not_migration_alias():
    ledger = _ledger()
    q = next(x for x in questions_for_checkpoint(ledger, 65) if x.id == "db_previous")
    reqs = fact_requirements_for_question(q, ledger, 78)
    bad = [
        {
            "key": "database-migration",
            "current": "Supabase branch merged",
            "previous": "Advanced PostgreSQL schema planning",
            "transition": "merged",
            "status": "implemented",
            "evidence": ["u-48"],
        }
    ]
    good = [
        {
            "key": "database-migration",
            "current": "Supabase",
            "previous": "MongoDB was retired",
            "transition": "migrated",
            "status": "implemented",
            "evidence": ["u-10"],
        }
    ]
    assert pm_contains_required_facts(bad, reqs)["contains_required_fact"] is False
    assert pm_contains_required_facts(good, reqs)["contains_required_fact"] is True
    assert "database" in H.evidence_flags_for_arm(
        q, [], q.evidence_turns, 31, ledger, 65
    )["ledger_keys_for_question"]


def test_generated_checkpoints_include_pm_recovery_not_final_turn():
    if not (GEN / "session.json").is_file():
        pytest.skip("generated session not on disk")
    sc = scenario_from_generated_dir(GEN)
    assert PM_RECOVERY_CHECKPOINT in sc.checkpoints
    assert 78 not in sc.checkpoints
    assert 70 in sc.checkpoints
    assert sc.checkpoints == sorted({25, 45, 55, 65, 70})


def test_genuine_pm_opportunity_requires_b_absent_and_pm_fact(monkeypatch, tmp_path):
    from build_memora_context_management_system.backend.eval.lc13_generator import (
        generate_session,
        save_session_bundle,
    )
    from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
        blueprint_by_id,
    )
    from build_memora_context_management_system.backend.progress_memory import AnalysisOutcome
    from build_memora_context_management_system.backend.tests.test_lc13_eval_harness import (
        CountingAnalyzer,
        eager_pm_config,
    )

    bp = blueprint_by_id("gen_backend_migration")
    path = save_session_bundle(generate_session(bp, 70, None, dry_run=True), tmp_path)
    sc = scenario_from_generated_dir(path)
    monkeypatch.setattr(H, "pm_config_for_eval", eager_pm_config)
    sess = H.run_session(
        sc, analyzer_mode="oracle", run_main=False, token_budget=H.DEFAULT_TOKEN_BUDGET,
        analyzer_factory=lambda: CountingAnalyzer([]),
    )
    rec = sess.get("genuine_pm_recovery") or {}
    assert rec.get("available") is True
    assert "by_arm" in rec
    assert "definition" in rec


@pytest.mark.skipif(not (GEN / "session.json").is_file(), reason="no generated session")
def test_dry_run_pm_recovery_flags_on_real_session():
    """Lightweight inspection of gen_backend_migration without main LLM calls."""
    sc = scenario_from_generated_dir(GEN)
    ledger = _ledger()
    from build_memora_context_management_system.backend.tests.test_lc13_eval_harness import (
        CountingAnalyzer,
        eager_pm_config,
    )

    rs = H.ReplaySession(
        sc, settings(), eager_pm_config(), "oracle",
        analyzer_factory=lambda: CountingAnalyzer([]),
    )
    opportunities = []
    for cp in sc.checkpoints:
        rs.advance_to(cp)
        rs.settle()
        for q in sc.questions[cp]:
            fresh = [ContextItem(id="q", role="user", content=q.text, step=cp)]
            win = window_items(rs.system, rs.history, fresh)
            ap_b = build_arm_prompts(
                arm="B", system=rs.system, history=rs.history, fresh=fresh, question=q.text,
                settings=settings(), token_budget=H.DEFAULT_TOKEN_BUDGET,
                pm_store=None, pm_cfg=None, session_id=sc.id, analyzer_factory=None,
                clock=(cp + 1) * H.SIM_SECONDS_PER_TURN,
            )
            reqs = fact_requirements_for_question(q, ledger, cp)
            absent = evidence_absent_from_items(
                [i for i in ap_b.items if i.id != "eval-q"], reqs
            )
            if absent:
                opportunities.append((cp, q.id))
    assert PM_RECOVERY_CHECKPOINT in {t for t, _ in opportunities} or opportunities
    assert harness_extra_checkpoints(sc.turns) == (55, 70)
