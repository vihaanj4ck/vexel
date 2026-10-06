"""Deterministic answer grading for long-conversation evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, field


@dataclass
class RubricCheck:
    """Evidence-backed expectations derived from the scenario script, not invented."""

    id: str
    must_match: tuple[str, ...] = ()  # regex; case-insensitive
    must_not_match: tuple[str, ...] = ()
    any_of: tuple[str, ...] = ()  # at least one must match if non-empty
    weight: float = 1.0


@dataclass
class QuestionSpec:
    id: str
    text: str
    checks: list[RubricCheck]
    kind: str = "fact"  # fact | continuation | failure_probe
    # Turns whose events carry the facts this question needs. Used only to mark
    # whether that evidence has left the active window; never sent to a model.
    evidence_turns: tuple[int, ...] = ()


@dataclass
class Grade:
    question_id: str
    score: float
    max_score: float
    passed: list[str] = field(default_factory=list)
    failed: list[str] = field(default_factory=list)
    stale_hits: list[str] = field(default_factory=list)
    hallucination_flags: list[str] = field(default_factory=list)


def _find(pattern: str, text: str) -> bool:
    try:
        return re.search(pattern, text, re.I) is not None
    except re.error:
        return pattern.lower() in text.lower()


def grade_answer(spec: QuestionSpec, answer: str | None) -> Grade:
    text = (answer or "").strip()
    if not text:
        return Grade(spec.id, 0.0, sum(c.weight for c in spec.checks), failed=["empty_answer"])
    passed: list[str] = []
    failed: list[str] = []
    stale: list[str] = []
    halluc: list[str] = []
    earned = 0.0
    total = 0.0
    for check in spec.checks:
        total += check.weight
        ok = True
        for pat in check.must_match:
            if not _find(pat, text):
                ok = False
                failed.append(f"{check.id}:missing:{pat}")
        if check.any_of and not any(_find(p, text) for p in check.any_of):
            ok = False
            failed.append(f"{check.id}:missing_any")
        for pat in check.must_not_match:
            if _find(pat, text):
                ok = False
                stale.append(f"{check.id}:forbidden:{pat}")
                if "stale" in check.id or "superseded" in pat.lower():
                    halluc.append(pat)
        if ok:
            earned += check.weight
            passed.append(check.id)
    return Grade(
        spec.id,
        round(earned, 4),
        round(total, 4),
        passed=passed,
        failed=failed,
        stale_hits=stale,
        hallucination_flags=halluc,
    )


def aggregate_grades(grades: list[Grade], *, n_failed: int = 0) -> dict:
    """Aggregate GRADED answers only.

    ``n_failed`` counts questions whose main-model call failed or was skipped;
    they are reported but never averaged in as wrong answers. With no graded
    answers the means are ``None`` (not 0.0) so a failed arm cannot masquerade
    as a low-scoring one.
    """
    base = {
        "n": len(grades),
        "n_failed": n_failed,
        "stale_count": sum(1 for g in grades if g.stale_hits),
        "hallucination_count": sum(1 for g in grades if g.hallucination_flags),
        "empty": sum(1 for g in grades if "empty_answer" in g.failed),
        "score_sum": round(sum(g.score for g in grades), 4),
        "max_sum": round(sum(g.max_score for g in grades), 4),
    }
    if not grades:
        return {**base, "mean_score": None, "mean_pct": None}
    pct = [g.score / g.max_score if g.max_score else 0.0 for g in grades]
    return {
        **base,
        "mean_score": round(sum(g.score for g in grades) / len(grades), 4),
        "mean_pct": round(sum(pct) / len(pct), 4),
    }
