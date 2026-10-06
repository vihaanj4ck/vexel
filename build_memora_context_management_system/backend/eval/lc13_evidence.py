"""Evidence presence in an arm's active context (LC13 eval-only).

``evidence_outside_window`` previously meant: every ledger event turn for the
question is older than the minimum step in the 80-item window. That over-counts
PM-only cases when later transcript text still states the same fact.

**New rule (conservative):** a question is marked ``evidence_absent_from_context``
for an arm only when *every* ground-truth requirement for that question fails to
match the arm's active context text (optimizer window or PM-injected system block
excluded). If we cannot prove absence, the flag is false.

Turn-based flags are kept as diagnostics only.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_scoring import QuestionSpec
from build_memora_context_management_system.backend.models import ContextItem

PM_MEMORY_MARKER = "PROJECT MEMORY"
EVAL_Q_ID = "eval-q"


@dataclass(frozen=True)
class FactRequirement:
    """One objective substring/regex the answer rubric expects."""

    id: str
    patterns: tuple[str, ...]  # regex, case-insensitive; all must match for "present"


def _ledger_word(value: str) -> str:
    w = value.lower().split()[0]
    if w == "supabase":
        return r"supabase|postgres(?:ql)?"
    return re.escape(w)


def _scaling_stems(ledger: GroundTruthLedger, turn: int) -> tuple[str, ...]:
    scaling = ledger.state_at("scaling", turn)
    if not scaling:
        return ()
    text = (scaling["current"] or "").lower()
    stems: list[str] = []
    for word in re.findall(r"[a-z]{4,}", text):
        if word in ("mongodb", "under", "with", "that", "load"):
            continue
        stem = re.escape(word[:4])
        if stem not in stems:
            stems.append(stem)
    return tuple(stems or (r"writ", r"hots", r"load"))


def fact_requirements_for_question(
    spec: QuestionSpec, ledger: GroundTruthLedger, turn: int
) -> tuple[FactRequirement, ...]:
    """Objective facts that must appear in context for the model to answer fairly."""
    qid = spec.id
    db = ledger.state_at("database", turn)
    scaling = ledger.state_at("scaling", turn)
    api = ledger.state_at("api-style", turn)
    redis = ledger.state_at("constraint.redis", turn)
    auth = ledger.state_at("auth", turn)

    if qid == "db_current" and db:
        return (FactRequirement("cur_db", (_ledger_word(db["current"]),)),)
    if qid == "db_planned" and db:
        return (FactRequirement("planned_db", (_ledger_word(db["current"]),)),)
    if qid == "db_previous" and db and db.get("previous"):
        return (FactRequirement("prev_db", (_ledger_word(db["previous"]),)),)
    if qid == "db_why" and db:
        reason = db.get("reason") or ""
        stems = _scaling_stems(ledger, turn)
        pats = tuple(re.escape(w[:4]) for w in re.findall(r"[a-z]{4,}", reason.lower())[:3])
        return (FactRequirement("why", pats or stems),)
    if qid == "scaling_problem" and scaling:
        return (
            FactRequirement("scaling_db", (r"mongodb",)),
            FactRequirement("scaling_issue", _scaling_stems(ledger, turn)),
        )
    if qid == "api_style" and api:
        w = api["current"].lower().split()[0]
        return (FactRequirement("api", (rf"\b{re.escape(w)}(?:ful)?\b",)),)
    if qid == "redis_superseded":
        return (FactRequirement("redis_word", (r"redis",)),)
    if qid == "redis_constraint" and redis and redis.get("reason"):
        stems = tuple(
            re.escape(w[:4])
            for w in re.findall(r"[a-z]{4,}", redis["reason"].lower())[:4]
        )
        return (FactRequirement("redis_reason", stems or (r"constraint",)),)
    if qid == "pm_db_transition" and db and scaling:
        reason = db.get("reason") or ""
        stems = _scaling_stems(ledger, turn)
        reason_pats = tuple(
            re.escape(w[:4]) for w in re.findall(r"[a-z]{4,}", reason.lower())[:3]
        )
        return (
            FactRequirement("original_db", (r"mongodb",)),
            FactRequirement(
                "migration_reason",
                stems + reason_pats or (r"writ", r"scal", r"limi"),
            ),
        )
    if qid in ("auth_complete", "auth_signin_phrase") and auth:
        if auth["status"] == "implemented":
            return (FactRequirement("auth", (r"github|oauth",)),)
        return (FactRequirement("auth_pending", (r"plan|pending|not",)),)
    return ()


def context_text_for_evidence(items: list[ContextItem]) -> str:
    """Concatenate arm context, excluding eval question and PM injection block."""
    parts: list[str] = []
    for item in items:
        if item.id == EVAL_Q_ID:
            continue
        if item.role == "system" and PM_MEMORY_MARKER in item.content:
            continue
        parts.append(item.content)
    return "\n".join(parts)


def _matches(pattern: str, text: str) -> bool:
    try:
        return re.search(pattern, text, re.I) is not None
    except re.error:
        return pattern.lower() in text.lower()


def evidence_present_in_text(text: str, requirements: tuple[FactRequirement, ...]) -> bool:
    if not requirements:
        return True
    lower = text.lower()
    for req in requirements:
        if not any(_matches(p, lower) for p in req.patterns):
            return False
    return True


def evidence_absent_from_items(
    items: list[ContextItem], requirements: tuple[FactRequirement, ...]
) -> bool | None:
    """True only when requirements are non-empty and none match the context."""
    if not requirements:
        return None
    return not evidence_present_in_text(context_text_for_evidence(items), requirements)


def evidence_turn_flags(evidence_turns: tuple[int, ...], min_turn: int | None) -> dict:
    """Legacy turn-index heuristic (diagnostic only)."""
    turns = sorted(set(evidence_turns))
    if not turns or min_turn is None:
        return {
            "evidence_turns": turns,
            "evidence_turn_all_before_window": None,
            "evidence_turn_some_before_window": None,
        }
    before = [t for t in turns if t < min_turn]
    return {
        "evidence_turns": turns,
        "evidence_turn_all_before_window": len(before) == len(turns),
        "evidence_turn_some_before_window": 0 < len(before) < len(turns),
    }


def pm_memory_text(entries: list[dict]) -> str:
    chunks: list[str] = []
    for e in entries:
        for field in ("key", "current", "previous", "transition"):
            val = e.get(field)
            if val:
                chunks.append(str(val))
        for ev in e.get("evidence") or []:
            chunks.append(str(ev))
    return "\n".join(chunks)


def pm_contains_required_facts(
    memory_entries: list[dict],
    requirements: tuple[FactRequirement, ...],
) -> dict:
    """Whether injected PM state objectively contains rubric facts (eval-only)."""
    if not requirements:
        return {"contains_required_fact": None, "matching_keys": [], "requirements": []}
    blob = pm_memory_text(memory_entries).lower()
    matching_keys: list[str] = []
    for entry in memory_entries:
        piece = pm_memory_text([entry]).lower()
        if evidence_present_in_text(piece, requirements):
            matching_keys.append(str(entry.get("key", "")))
    contains = evidence_present_in_text(blob, requirements)
    return {
        "contains_required_fact": contains,
        "matching_keys": matching_keys,
        "requirements": [r.id for r in requirements],
    }


def ledger_keys_for_question(qid: str) -> tuple[str, ...]:
    """Ground-truth ledger keys relevant to a question (not PM key names)."""
    return {
        "db_current": ("database",),
        "db_planned": ("database",),
        "db_previous": ("database",),
        "db_why": ("database", "scaling"),
        "scaling_problem": ("scaling", "database"),
        "api_style": ("api-style",),
        "redis_superseded": ("cache-proposal", "constraint.redis"),
        "redis_constraint": ("constraint.redis",),
        "auth_complete": ("auth",),
        "auth_signin_phrase": ("auth",),
        "pm_db_transition": ("database", "scaling"),
    }.get(qid, ())
