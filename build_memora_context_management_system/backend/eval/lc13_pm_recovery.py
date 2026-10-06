"""Genuine Progress Memory recovery metrics (LC13 eval-only)."""

from __future__ import annotations

from build_memora_context_management_system.backend.eval.lc13_evidence import (
    fact_requirements_for_question,
    ledger_keys_for_question,
    pm_contains_required_facts,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_scoring import QuestionSpec


def _row_passed(row: dict) -> bool:
    g = row.get("grade")
    return bool(g) and g["score"] >= g["max_score"] - 1e-9


def classify_pm_opportunity(
    *,
    turn: int,
    spec: QuestionSpec,
    ledger: GroundTruthLedger,
    row_b: dict,
    row_cd: dict,
    memory_entries: list[dict],
) -> dict:
    """One C/D question slot; ``row_cd`` is C or D row."""
    reqs = fact_requirements_for_question(spec, ledger, turn)
    absent_b = row_b.get("evidence_absent_from_context")
    injected = bool(row_cd.get("memory_injected_keys"))
    pm_fact = row_cd.get("pm_required_fact") or pm_contains_required_facts(
        memory_entries, reqs
    )
    contains = pm_fact.get("contains_required_fact")
    opportunity = (
        absent_b is True
        and injected
        and contains is True
        and bool(reqs)
    )
    return {
        "turn": turn,
        "question_id": spec.id,
        "ledger_keys": list(ledger_keys_for_question(spec.id)),
        "evidence_absent_from_context_b": absent_b,
        "memory_injected_keys": list(row_cd.get("memory_injected_keys") or []),
        "pm_contains_required_fact": pm_fact.get("contains_required_fact"),
        "pm_matching_keys": pm_fact.get("matching_keys"),
        "genuine_pm_opportunity": opportunity,
        "graded_passed": _row_passed(row_cd) if row_cd.get("graded") else None,
    }


def aggregate_genuine_pm_recovery(session: dict, ledger: GroundTruthLedger | None) -> dict:
    """Session-level PM recovery diagnostic (does not change grades)."""
    if ledger is None:
        return {"available": False}

    arms = ("C", "D")
    out = {
        "available": True,
        "definition": (
            "genuine_pm_opportunity: required rubric facts are absent from arm B's "
            "active context, PM was injected for C/D, and the PM snapshot contains "
            "those facts. B already having the fact in context disqualifies the slot."
        ),
        "by_arm": {},
    }
    for arm in arms:
        opportunities: list[dict] = []
        success = fail_despite_pm = 0
        for cp in session.get("checkpoints", []):
            turn = cp["turn"]
            mem = cp.get(f"memory_entries_{arm}") or []
            specs = {r["question_id"]: r for r in cp["arms"]["B"]["detail"]}
            for qrow in cp["arms"][arm]["detail"]:
                qid = qrow["question_id"]
                b_row = next(
                    r for r in cp["arms"]["B"]["detail"] if r["question_id"] == qid
                )
                # Rebuild minimal spec for requirements
                from build_memora_context_management_system.backend.eval.lc13_gen_questions import (
                    questions_for_checkpoint,
                )

                spec = next(
                    q
                    for q in questions_for_checkpoint(
                        ledger, turn, session_id=session.get("session_id")
                    )
                    if q.id == qid
                )
                slot = classify_pm_opportunity(
                    turn=turn,
                    spec=spec,
                    ledger=ledger,
                    row_b=b_row,
                    row_cd=qrow,
                    memory_entries=mem,
                )
                slot["arm"] = arm
                if slot["genuine_pm_opportunity"]:
                    opportunities.append(slot)
                    if slot["graded_passed"]:
                        success += 1
                    elif slot["graded_passed"] is False:
                        fail_despite_pm += 1
        n = len(opportunities)
        out["by_arm"][arm] = {
            "genuine_pm_opportunities": n,
            "successes_with_correct_pm": success,
            "failures_despite_correct_pm": fail_despite_pm,
            "success_rate": round(success / n, 4) if n else None,
            "slots": opportunities,
        }
    return out
