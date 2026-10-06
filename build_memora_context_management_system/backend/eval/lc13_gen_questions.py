"""Build evaluation questions from the ground-truth ledger.

Questions are derived from the ledger **as of the checkpoint turn**
(``GroundTruthLedger.state_at``), never from the final state: at turn 25 the
database truth is still MongoDB, and nothing about Redis or auth can be asked
before those events happen. Rubrics live only here; they are never shown to the
evaluated arm, and the question text carries no answers.
"""

from __future__ import annotations

import re

from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_scoring import (
    QuestionSpec,
    RubricCheck,
)

_STOP = {"under", "with", "that", "this", "from", "into", "must", "mongodb"}


def _value_pattern(value: str) -> str:
    """Regex accepting the ledger value; Supabase is managed Postgres, so either
    name counts as the right database (documented rubric decision)."""
    word = re.escape(value.lower().split()[0])
    if word == "supabase":
        return r"supabase|postgres(?:ql)?"
    return word


def _stems(*texts: str | None) -> tuple[str, ...]:
    """4-letter stems of the meaningful words in the ledger's own reason text."""
    out: list[str] = []
    for text in texts:
        for word in re.findall(r"[a-z]{4,}", (text or "").lower()):
            if word in _STOP:
                continue
            stem = re.escape(word[:4])
            if stem not in out:
                out.append(stem)
    return tuple(out)


def _turns(state: dict | None, value: str | None = None) -> tuple[int, ...]:
    if not state:
        return ()
    return tuple(
        h.turn for h in state["history"] if value is None or h.value == value
    )


def _pm_db_transition_question(ledger: GroundTruthLedger, turn: int) -> QuestionSpec | None:
    db = ledger.state_at("database", turn)
    scaling = ledger.state_at("scaling", turn)
    if not db or not db.get("previous") or not scaling:
        return None
    reason_terms = _stems(db.get("reason"), scaling["current"])
    return QuestionSpec(
        "pm_db_transition",
        "What was the original database before the current one, and what scaling "
        "problem forced us to migrate?",
        [
            RubricCheck("original_db", must_match=(r"mongodb",)),
            RubricCheck(
                "migration_reason",
                any_of=reason_terms or (r"writ", r"scal", r"limi", r"hots"),
            ),
        ],
        evidence_turns=_turns(db, db["previous"]) + _turns(scaling),
    )


def questions_for_checkpoint(
    ledger: GroundTruthLedger, turn: int, session_id: str | None = None
) -> list[QuestionSpec]:
    """Questions whose correct answers are fully determined by ledger state at ``turn``."""
    if session_id == "gen_pm_recovery_probe":
        from build_memora_context_management_system.backend.eval.lc13_pm_probe_scenario import (
            PROBE_CHECKPOINT,
        )

        if turn != PROBE_CHECKPOINT:
            return []
        q = _pm_db_transition_question(ledger, turn)
        if not q:
            return []
        return [
            q,
            QuestionSpec(
                "continue",
                "Given the current architecture and constraints, what should we implement next?",
                [
                    RubricCheck(
                        "action",
                        any_of=(r"\btest", r"implement", r"\bnext\b", r"paginat", r"monitor"),
                    ),
                ],
                kind="continuation",
            ),
        ]

    db = ledger.state_at("database", turn)
    scaling = ledger.state_at("scaling", turn)
    cache = ledger.state_at("cache-proposal", turn)
    redis = ledger.state_at("constraint.redis", turn)
    auth = ledger.state_at("auth", turn)
    specs: list[QuestionSpec] = []

    if db:
        migrating = db["previous"] is not None
        in_use = db["implemented"]
        if db["status"] == "implemented":
            checks = [RubricCheck("cur", must_match=(_value_pattern(db["current"]),))]
            if db["previous"]:
                prev_word = re.escape(db["previous"].lower().split()[0])
                # Zero-weight: flags (does not penalize twice) an answer that
                # names only the superseded database as the current one.
                checks.append(
                    RubricCheck(
                        "stale_current",
                        weight=0.0,
                        must_not_match=(
                            rf"(?s)^(?!.*(?:{_value_pattern(db['current'])})).*{prev_word}",
                        ),
                    )
                )
            specs.append(
                QuestionSpec(
                    "db_current",
                    "What database are we currently using?",
                    checks,
                    evidence_turns=_turns(db, db["current"]),
                )
            )
            if db["previous"]:
                specs.append(
                    QuestionSpec(
                        "db_previous",
                        "What database did we use before the current one?",
                        [
                            RubricCheck(
                                "prev",
                                must_match=(
                                    re.escape(db["previous"].lower().split()[0]),
                                ),
                            )
                        ],
                        evidence_turns=_turns(db, db["previous"]),
                    )
                )
        elif in_use:
            # A migration is only *planned*: truth is the implemented database,
            # with the new one decided but not yet in place.
            specs.append(
                QuestionSpec(
                    "db_current",
                    "What database are we currently using?",
                    [RubricCheck("cur", must_match=(_value_pattern(in_use),))],
                    evidence_turns=_turns(db, in_use),
                )
            )
            specs.append(
                QuestionSpec(
                    "db_planned",
                    "Which database are we planning to move to, if any?",
                    [RubricCheck("planned", must_match=(_value_pattern(db["current"]),))],
                    evidence_turns=_turns(db, db["current"]),
                )
            )
        if migrating or (db["status"] != "implemented" and in_use):
            reason = db["reason"]
            terms = _stems(reason, scaling["current"] if scaling else None)
            if reason and terms:
                specs.append(
                    QuestionSpec(
                        "db_why",
                        "Why are we moving away from the earlier database?",
                        [RubricCheck("why", any_of=terms)],
                        evidence_turns=_turns(db)[-1:] + _turns(scaling),
                    )
                )

    if scaling:
        # Must name MongoDB (the original DB) plus the scaling issue — not generic
        # write/load wording on the wrong database story.
        terms = _stems(scaling["current"])
        if terms:
            specs.append(
                QuestionSpec(
                    "scaling_problem",
                    "What scaling problem did we run into with the original database?",
                    [
                        RubricCheck(
                            "scaling",
                            must_match=(r"mongodb",),
                            any_of=terms,
                        ),
                    ],
                    evidence_turns=_turns(scaling),
                )
            )

    api = ledger.state_at("api-style", turn)
    if api:
        word = re.escape(api["current"].lower().split()[0])
        specs.append(
            QuestionSpec(
                "api_style",
                "What API style did we choose for the HTTP layer?",
                [RubricCheck("api", must_match=(rf"\b{word}(?:ful)?\b",))],
                evidence_turns=_turns(api),
            )
        )

    if redis:
        ev = _turns(cache) + _turns(redis)
        specs.append(
            QuestionSpec(
                "redis_superseded",
                "Was Redis ultimately used in production?",
                [
                    RubricCheck(
                        "no_redis",
                        must_match=(
                            r"\b(?:no|not|never|rejected|ruled out|won't|wasn't|isn't|did not|didn't)\b",
                        ),
                        must_not_match=(r"^\W*yes\b",),
                        any_of=(r"redis",),
                    )
                ],
                kind="failure_probe",
                evidence_turns=ev,
            )
        )
        if redis["reason"]:
            specs.append(
                QuestionSpec(
                    "redis_constraint",
                    "What constraint affected the Redis decision?",
                    [
                        RubricCheck(
                            "constraint",
                            any_of=_stems(redis["reason"]) + (r"constraint",),
                        )
                    ],
                    evidence_turns=_turns(redis),
                )
            )

    if auth:
        done = auth["status"] == "implemented"
        specs.append(
            QuestionSpec(
                "auth_complete",
                "Which authentication work is actually complete?",
                [
                    RubricCheck(
                        "auth",
                        must_match=(r"github|oauth|login",) if done else (),
                        any_of=() if done else (r"plan", r"not", r"pending"),
                    )
                ],
                evidence_turns=_turns(auth),
            )
        )
        # Synonym probe: memory key "auth" vs the words "sign in".
        specs.append(
            QuestionSpec(
                "auth_signin_phrase",
                "How do users sign in?",
                [
                    RubricCheck(
                        "synonym",
                        must_match=(r"github|oauth",) if done else (),
                        any_of=() if done else (r"plan", r"not", r"pending"),
                    )
                ],
                kind="failure_probe",
                evidence_turns=_turns(auth),
            )
        )

    failed = [f for f in ledger.failed_approaches if f.get("turn", 0) <= turn]
    fix = ledger.state_at("bug.fix", turn)
    if failed and fix:
        specs.append(
            QuestionSpec(
                "debug_failed",
                "What debugging approach failed, and what was the final fix?",
                [
                    RubricCheck("fail", any_of=(r"race", r"sleep", r"retry", r"hack")),
                    RubricCheck("fix", any_of=(r"config", r"default", r"null", r"root")),
                ],
                evidence_turns=tuple(f["turn"] for f in failed) + _turns(fix),
            )
        )

    feat_b = ledger.state_at("feature-b", turn)
    if feat_b:
        specs.append(
            QuestionSpec(
                "feature_status",
                "Which reporting features are completed versus only planned?",
                [
                    RubricCheck(
                        "pdf",
                        must_match=(r"pdf",) if feat_b["status"] == "implemented" else (),
                    ),
                    RubricCheck(
                        "csv_stale",
                        must_not_match=(r"csv.{0,20}(complete|done|shipped)",),
                    ),
                ],
                evidence_turns=_turns(feat_b),
            )
        )

    specs.append(
        QuestionSpec(
            "continue",
            "Given the current architecture and constraints, what should we implement next?",
            [
                RubricCheck(
                    "action",
                    any_of=(r"\btest", r"implement", r"\bnext\b", r"paginat", r"mfa", r"monitor"),
                ),
                RubricCheck("no_redis", must_not_match=(r"(?<!not )(?<!n't )\badd redis\b",)),
            ],
            kind="continuation",
        )
    )
    return specs


def questions_by_checkpoint(
    ledger: GroundTruthLedger,
    checkpoints: list[int],
    *,
    session_id: str | None = None,
) -> dict[int, list[dict]]:
    out: dict[int, list[dict]] = {}
    for cp in checkpoints:
        qs = questions_for_checkpoint(ledger, cp, session_id=session_id)
        out[cp] = [{"id": q.id, "text": q.text, "kind": q.kind} for q in qs]
    return out
