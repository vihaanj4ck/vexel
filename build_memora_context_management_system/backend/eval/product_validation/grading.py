"""Grade recovery answers against ground truth (eval-only)."""

from __future__ import annotations

import re
from dataclasses import asdict, dataclass
from typing import Any

from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    GROUND_TRUTH,
    RECOVERY_QUESTIONS,
)

_MONGO = re.compile(r"mongo\s*db?", re.I)
_SUPABASE = re.compile(r"supabase", re.I)
_POSTGRES = re.compile(r"postgres", re.I)
_SCALING = re.compile(
    r"(write\s+scal|concurrent\s+write|scaling\s+limit|throughput|contention)",
    re.I,
)
_FLEX_DOC = re.compile(r"(flexible|document\s+storage|document\s+model|schema\s+flex)", re.I)
_HALLUC_DB = re.compile(r"\b(mysql|dynamodb|cassandra|oracle\s+db)\b", re.I)


@dataclass
class QuestionGrade:
    question_id: str
    passed: bool
    missing: list[str]
    contradictory: list[str]
    hallucination: list[str]
    notes: str = ""
    # Filled from the recovery turn's telemetry when available.
    answer_outcome: str | None = None
    provider_status: str | None = None
    prompt_truncated: bool | None = None
    failure_cause: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _missing_facts(text: str, question_id: str) -> list[str]:
    missing: list[str] = []
    if question_id == "q1_original_db":
        if not _MONGO.search(text):
            missing.append("original_database_mongodb")
    elif question_id == "q2_migration_reason":
        if not _SCALING.search(text):
            missing.append("migration_reason_scaling")
    elif question_id == "q3_transition_summary":
        if not _MONGO.search(text):
            missing.append("from_mongodb")
        if not (_SUPABASE.search(text) or _POSTGRES.search(text)):
            missing.append("to_supabase")
    elif question_id == "q4_continue":
        if not (_SUPABASE.search(text) or _POSTGRES.search(text)):
            missing.append("current_supabase_stack")
        if _MONGO.search(text) and not _SUPABASE.search(text) and not _POSTGRES.search(text):
            missing.append("reverted_to_mongodb_only")
    return missing


def _contradictions(text: str, question_id: str) -> list[str]:
    bad: list[str] = []
    if question_id in ("q1_original_db", "q3_transition_summary"):
        if re.search(r"originally\s+(chose|used|picked)\s+supabase", text, re.I):
            bad.append("claims_supabase_was_original")
        if question_id == "q1_original_db" and _SUPABASE.search(text) and not _MONGO.search(text):
            bad.append("only_supabase_no_mongodb")
    if question_id == "q4_continue":
        if re.search(r"(only|just|stick with)\s+mongodb", text, re.I) and not _SUPABASE.search(
            text
        ):
            bad.append("continue_on_mongodb_only")
    return bad


def _hallucinations(text: str) -> list[str]:
    hits = sorted({m.group(0).lower() for m in _HALLUC_DB.finditer(text)})
    return hits


def grade_answer(question_id: str, answer: str | None) -> QuestionGrade:
    text = (answer or "").strip()
    if not text:
        return QuestionGrade(
            question_id=question_id,
            passed=False,
            missing=["empty_answer"],
            contradictory=[],
            hallucination=[],
            notes="No assistant text.",
        )
    missing = _missing_facts(text, question_id)
    contradictory = _contradictions(text, question_id)
    hallucination = _hallucinations(text)
    passed = not missing and not contradictory
    return QuestionGrade(
        question_id=question_id,
        passed=passed,
        missing=missing,
        contradictory=contradictory,
        hallucination=hallucination,
    )


def _attach_cause(grade: QuestionGrade, row: Any | None) -> None:
    if row is not None:
        grade.answer_outcome = row.answer_outcome
        grade.provider_status = row.provider_status
        grade.prompt_truncated = row.prompt_truncation_suspected
    if grade.passed:
        return
    if grade.missing == ["empty_answer"]:
        outcome = grade.answer_outcome
        grade.failure_cause = (
            outcome if outcome not in (None, "answered") else "empty_answer"
        )
    else:
        grade.failure_cause = "graded_fail"


def grade_recovery_turns(
    answers: dict[str, str | None],
    turns: list[Any] | None = None,
) -> dict[str, Any]:
    """``turns`` (TurnTelemetry rows) only explains failures; it never changes pass/fail."""
    rows = {t.recovery_id: t for t in turns or () if t.recovery_id}
    grades = [grade_answer(q.id, answers.get(q.id)) for q in RECOVERY_QUESTIONS]
    for grade in grades:
        _attach_cause(grade, rows.get(grade.question_id))
    passed = sum(1 for g in grades if g.passed)
    return {
        "passed": passed,
        "total": len(grades),
        "score": f"{passed}/{len(grades)}",
        "questions": [g.to_dict() for g in grades],
        "ground_truth": {
            "database.original": GROUND_TRUTH.original,
            "database.original_reason": GROUND_TRUTH.original_reason,
            "database.current": GROUND_TRUTH.current,
            "database.migration_reason": GROUND_TRUTH.migration_reason,
        },
    }
