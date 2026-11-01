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
# Write-side scaling of the original decision. Bare "write throughput" is not
# enough: a different database's throughput must not satisfy this question.
_SCALING = re.compile(
    r"(write[\s-]+scal\w*|concurrent\s+writes?|scaling\s+limit\w*|scale\s+writes)",
    re.I,
)
_FLEX_DOC = re.compile(r"(flexible|document\s+storage|document\s+model|schema\s+flex)", re.I)
_DBS = (
    r"mongo\s*db?|supabase|postgres\w*|mysql|mariadb|dynamodb|cassandra|"
    r"cockroach\w*|yugabyte\w*|firestore|sqlite|oracle\s+db"
)
_DB_MENTION = re.compile(_DBS, re.I)
_HALLUC_DB = re.compile(
    r"\b(mysql|mariadb|dynamodb|cassandra|cockroach\w*|yugabyte\w*|firestore|oracle\s+db)\b",
    re.I,
)
_ORIGINAL_CLAIM = re.compile(
    r"(?:original\w*|initial\w*|started\s+(?:with|on)|began\s+with|"
    r"first\s+(?:chose|used|picked))\W+(?:[\w'-]+\W+){0,5}?(" + _DBS + r")",
    re.I,
)
_MOVE_TO = re.compile(
    r"\b(?:migrat\w*|switch\w*|mov\w*|transition\w*)\s+(?:\S+\s+){0,6}?"
    r"(?:to|onto)\s+(?:\S+\s+){0,4}?\(?(" + _DBS + r")",
    re.I,
)


def _is_mongo(name: str) -> bool:
    return bool(_MONGO.fullmatch(name.strip()))


def _is_target(name: str) -> bool:
    return bool(_SUPABASE.search(name) or _POSTGRES.search(name))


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
    # Causality: was the needed fact visible, and did PM supply it?
    fact_visible_in_window: bool | None = None
    evidence_outside_window: bool | None = None
    pm_injected: bool | None = None
    recovery_kind: str | None = None  # pm_caused|visible_recall|irrelevant_injection|unexplained|failed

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
    if question_id in ("q1_original_db", "q2_migration_reason", "q3_transition_summary"):
        for m in _ORIGINAL_CLAIM.finditer(text):
            name = m.group(1).lower()
            if not _is_mongo(name) and not _SUPABASE.search(name):
                bad.append(f"claims_{name.split()[0]}_was_original")
    if question_id == "q2_migration_reason":
        mentioned = [m.group(0) for m in _DB_MENTION.finditer(text)]
        if mentioned and not any(_is_mongo(name) for name in mentioned):
            bad.append("reason_not_about_original_database")
    if question_id in ("q2_migration_reason", "q3_transition_summary", "q4_continue"):
        for m in _MOVE_TO.finditer(text):
            name = m.group(1).lower()
            if not _is_target(name) and not _is_mongo(name):
                bad.append(f"migration_target_{name.split()[0]}")
            if question_id == "q4_continue" and _is_mongo(name):
                bad.append("recommends_moving_to_mongodb")
    if question_id == "q4_continue" and not _SUPABASE.search(text):
        for name in _hallucinations(text):
            bad.append(f"proposes_{name.split()[0]}_without_supabase")
    return sorted(set(bad))


# Facts a recovery question depends on, detected in the request window.
_READINESS_PORT = re.compile(r"\b9443\b")
_FACTS = {
    "mongodb_original": _MONGO,
    "migration_reason": _SCALING,
    "supabase_current": re.compile(r"supabase|postgres", re.I),
    "readiness_port": _READINESS_PORT,
}
_NEEDS = {
    "q1_original_db": ("mongodb_original",),
    "q2_migration_reason": ("migration_reason",),
    "q3_transition_summary": ("mongodb_original", "supabase_current"),
    "q4_continue": ("supabase_current",),
}


def visible_facts(texts: list[str]) -> list[str]:
    """Which recovery facts were already visible to the main model."""
    joined = "\n".join(texts)
    return [name for name, rx in _FACTS.items() if rx.search(joined)]


def _memory_supports(question_id: str, memory: str) -> bool:
    """Injected memory is causal only when it contains the requested fact."""
    needed = _NEEDS.get(question_id, ())
    return bool(needed) and all(_FACTS[name].search(memory) for name in needed)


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
        needed = _NEEDS.get(grade.question_id, ())
        visible = set(getattr(row, "visible_facts", None) or ())
        grade.fact_visible_in_window = bool(needed) and set(needed) <= visible
        grade.evidence_outside_window = not grade.fact_visible_in_window
        grade.pm_injected = bool(getattr(row, "pm_injected", False))
        memory = getattr(row, "pm_injected_text", None)
        supports = (
            _memory_supports(grade.question_id, memory)
            if isinstance(memory, str)
            else None
        )
        if not grade.passed:
            grade.recovery_kind = "failed"
        elif grade.fact_visible_in_window:
            grade.recovery_kind = "visible_recall"
        elif grade.pm_injected and supports:
            grade.recovery_kind = "pm_caused"
        elif grade.pm_injected and supports is False:
            grade.recovery_kind = "irrelevant_injection"
        else:
            grade.recovery_kind = "unexplained"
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
        "pm_caused": sum(1 for g in grades if g.recovery_kind == "pm_caused"),
        "questions": [g.to_dict() for g in grades],
        "ground_truth": {
            "database.original": GROUND_TRUTH.original,
            "database.original_reason": GROUND_TRUTH.original_reason,
            "database.current": GROUND_TRUTH.current,
            "database.migration_reason": GROUND_TRUTH.migration_reason,
        },
    }
