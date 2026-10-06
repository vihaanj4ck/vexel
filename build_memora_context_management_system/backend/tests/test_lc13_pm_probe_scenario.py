"""PM recovery probe scenario (eval-only) must yield genuine_pm_opportunities > 0."""

from __future__ import annotations

from pathlib import Path

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.eval import lc13_harness as H
from build_memora_context_management_system.backend.eval.lc13_arms import build_arm_prompts
from build_memora_context_management_system.backend.eval.lc13_evidence import (
    evidence_absent_from_items,
    fact_requirements_for_question,
    pm_contains_required_facts,
)
from build_memora_context_management_system.backend.eval.lc13_gen_questions import (
    questions_for_checkpoint,
)
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    load_ledger,
    scenario_from_generated_dir,
)
from build_memora_context_management_system.backend.eval.lc13_pm_probe_scenario import (
    PROBE_CHECKPOINT,
    SESSION_ID,
    build_pm_recovery_probe_session,
    ensure_pm_recovery_probe_bundle,
)
from build_memora_context_management_system.backend.eval.lc13_scoring import grade_answer
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.tests.test_lc13_eval_harness import (
    eager_pm_config,
)


def test_probe_transcript_filler_has_no_database_vocabulary():
    data = build_pm_recovery_probe_session()
    for row in data["transcript"]:
        if row["turn"] < 23:
            continue
        blob = " ".join(i["content"] for i in row["items"]).lower()
        assert "mongodb" not in blob
        assert "supabase" not in blob
        assert "postgres" not in blob
        assert "migration" not in blob
        assert "scaling" not in blob


def test_probe_arm_b_lacks_required_facts_at_checkpoint(tmp_path):
    path = ensure_pm_recovery_probe_bundle(tmp_path)
    sc = scenario_from_generated_dir(path)
    ledger = load_ledger(path)
    q = next(
        x
        for x in questions_for_checkpoint(ledger, PROBE_CHECKPOINT, session_id=SESSION_ID)
        if x.id == "pm_db_transition"
    )
    reqs = fact_requirements_for_question(q, ledger, PROBE_CHECKPOINT)
    rs = H.ReplaySession(sc, settings(), eager_pm_config(), "oracle")
    rs.advance_to(PROBE_CHECKPOINT)
    rs.settle()
    fresh = [ContextItem(id="q", role="user", content=q.text, step=PROBE_CHECKPOINT)]
    ap_b = build_arm_prompts(
        arm="B",
        system=rs.system,
        history=rs.history,
        fresh=fresh,
        question=q.text,
        settings=settings(),
        token_budget=H.DEFAULT_TOKEN_BUDGET,
        pm_store=None,
        pm_cfg=None,
        session_id=sc.id,
        analyzer_factory=None,
        clock=(PROBE_CHECKPOINT + 1) * H.SIM_SECONDS_PER_TURN,
    )
    assert evidence_absent_from_items(
        [i for i in ap_b.items if i.id != "eval-q"], reqs
    ) is True


def test_probe_oracle_pm_memory_contains_required_facts(tmp_path):
    path = ensure_pm_recovery_probe_bundle(tmp_path)
    sc = scenario_from_generated_dir(path)
    ledger = load_ledger(path)
    q = next(
        x
        for x in questions_for_checkpoint(ledger, PROBE_CHECKPOINT, session_id=SESSION_ID)
        if x.id == "pm_db_transition"
    )
    reqs = fact_requirements_for_question(q, ledger, PROBE_CHECKPOINT)
    rs = H.ReplaySession(sc, settings(), eager_pm_config(), "oracle")
    rs.advance_to(PROBE_CHECKPOINT)
    rs.settle()
    mem = H.memory_snapshot(list(rs.stores["C"].session(sc.id).entries.values()))
    assert pm_contains_required_facts(mem, reqs)["contains_required_fact"] is True


def test_probe_rubric_requires_mongodb_and_scaling_reason(tmp_path):
    path = ensure_pm_recovery_probe_bundle(tmp_path)
    ledger = load_ledger(path)
    q = next(
        x
        for x in questions_for_checkpoint(ledger, PROBE_CHECKPOINT, session_id=SESSION_ID)
        if x.id == "pm_db_transition"
    )
    bad = grade_answer(q, "Supabase replaced the old store due to latency.")
    assert bad.score < bad.max_score
    good = grade_answer(
        q,
        "We originally used MongoDB; write hotspots under load forced the move to Supabase.",
    )
    assert good.score >= good.max_score - 1e-9


def test_probe_harness_reports_genuine_pm_opportunity(tmp_path):
    path = ensure_pm_recovery_probe_bundle(tmp_path)
    sc = scenario_from_generated_dir(path)
    sess = H.run_session(
        sc,
        analyzer_mode="oracle",
        run_main=False,
        token_budget=H.DEFAULT_TOKEN_BUDGET,
    )
    rec = sess["genuine_pm_recovery"]
    assert rec["available"] is True
    assert rec["by_arm"]["C"]["genuine_pm_opportunities"] >= 1
    assert rec["by_arm"]["D"]["genuine_pm_opportunities"] >= 1
    slot = next(
        s
        for s in rec["by_arm"]["C"]["slots"]
        if s["question_id"] == "pm_db_transition"
    )
    assert slot["genuine_pm_opportunity"] is True
    assert slot["evidence_absent_from_context_b"] is True
    assert slot["pm_contains_required_fact"] is True
