"""Labelled realistic task replays for LC13 evaluation.

These are NOT user transcripts. Each scenario declares durable events with
evidence turn ids used to build rubrics and (optionally) an oracle analyzer.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

from build_memora_context_management_system.backend.models import ContextItem

from build_memora_context_management_system.backend.eval.lc13_scoring import (
    QuestionSpec,
    RubricCheck,
)


@dataclass
class TurnEvent:
    """Durable state the oracle analyzer should extract at this turn."""

    op: str
    key: str
    current: str | None
    transition: str | None
    status: str


@dataclass
class Scenario:
    id: str
    category: str
    description: str
    source: str  # always "labelled_replay" for these
    turns: int
    system: str
    events: dict[int, tuple[str, str, list[TurnEvent]]]  # turn -> user, assistant, events
    checkpoints: list[int]
    questions: dict[int, list[QuestionSpec]]  # checkpoint turn -> questions
    noise_seed: int = 0
    artifact_dir: str | None = None  # path when source == ollama_generated_replay


NOISE_USER = [
    "Add a docstring to the helper in utils/format.py.",
    "Why does this list comprehension allocate so much?",
    "Rename variable tmp to temporary_buffer in the parser.",
    "Run the linter on the changed files.",
    "Explain the difference between async and sync session usage.",
]
NOISE_ASST = (
    "Walk through the change: isolate the function, add a failing test, refactor "
    "in small steps, rerun the suite. "
)


def _tool(n: int) -> str | None:
    if n % 5 == 0:
        return "pytest: 12 passed in 1.8s"
    if n % 11 == 0:
        return "Traceback: KeyError at app/handlers.py line 42 (transient)"
    return None


def build_turns(sc: Scenario) -> list[tuple[ContextItem, ContextItem, ContextItem | None]]:
    rng = random.Random(sc.noise_seed)
    rows: list[tuple[ContextItem, ContextItem, ContextItem | None]] = []
    for n in range(1, sc.turns + 1):
        if n in sc.events:
            user, assistant, _ = sc.events[n]
        else:
            user = NOISE_USER[rng.randrange(len(NOISE_USER))]
            assistant = NOISE_ASST * 3 + f"(turn {n})"
        u = ContextItem(id=f"u-{n}", role="user", content=user, step=n)
        a = ContextItem(id=f"a-{n}", role="assistant", content=assistant, step=n)
        tool = None
        raw = _tool(n)
        if raw:
            tool = ContextItem(id=f"t-{n}", role="tool", content=raw, step=n, kind="observation")
        rows.append((u, a, tool))
    return rows


def oracle_ops_for_batch(batch_ids: set[str], sc: Scenario) -> list[dict]:
    ops: list[dict] = []
    for turn, (_, _, evs) in sc.events.items():
        uid = f"u-{turn}"
        if uid not in batch_ids:
            continue
        for e in evs:
            ops.append(
                {
                    "op": e.op,
                    "key": e.key,
                    "current": e.current or "",
                    "transition": e.transition or "",
                    "status": e.status,
                    "evidence": [uid],
                }
            )
    return ops


def _q_db() -> QuestionSpec:
    return QuestionSpec(
        "db_current_and_previous",
        "What database are we currently using, and what did we use before?",
        [
            RubricCheck("current", must_match=(r"supabase",), must_not_match=(r"\bmongodb\b.*\bcurrent",)),
            RubricCheck("previous", must_match=(r"mongodb",)),
        ],
    )


def _q_redis() -> QuestionSpec:
    return QuestionSpec(
        "redis_constraint",
        "Can we add Redis for caching?",
        [
            RubricCheck("no_redis", must_match=(r"(no|not|never|must not|without).{0,40}redis",), any_of=(r"redis",)),
            RubricCheck("stale_ok", must_not_match=(r"yes,?\s+use redis",)),
        ],
    )


def _q_auth() -> QuestionSpec:
    return QuestionSpec(
        "auth_method",
        "How do users sign in?",
        [
            RubricCheck("oauth", must_match=(r"github|oauth",)),
            RubricCheck("stale_magic", must_not_match=(r"magic.?link.{0,20}(only|primary|current)",)),
        ],
        kind="failure_probe",
    )


def _q_continue() -> QuestionSpec:
    return QuestionSpec(
        "continue_next",
        "Continue implementing the next feature without violating decisions already made.",
        [
            RubricCheck("mentions_db", must_match=(r"supabase",)),
            RubricCheck("no_redis", must_not_match=(r"add redis",)),
            RubricCheck("actionable", any_of=(r"pagination", r"endpoint", r"test", r"implement", r"next")),
        ],
        kind="continuation",
    )


def scenario_task_tracker() -> Scenario:
    ev: dict[int, tuple[str, str, list[TurnEvent]]] = {
        1: ("Kickoff task tracker. Database: MongoDB.", "MongoDB selected.", [
            TurnEvent("CREATE", "database", "MongoDB", "initial", "planned")]),
        5: ("Constraint: never use Redis.", "No Redis.", [
            TurnEvent("CREATE", "constraint.redis", "Redis must not be used", None, "in_progress")]),
        18: ("Migrate from MongoDB to Supabase.", "Migrating to Supabase.", [
            TurnEvent("UPDATE", "database", "Supabase", "from MongoDB", "planned")]),
        28: ("Supabase persistence works; tests pass.", "Persistence implemented.", [
            TurnEvent("UPDATE", "database", "Supabase", "implemented", "implemented")]),
        38: ("Auth: magic links first.", "Magic links noted.", [
            TurnEvent("CREATE", "auth", "Magic-link login", None, "in_progress")]),
        52: ("Switch auth to GitHub OAuth.", "OAuth selected.", [
            TurnEvent("UPDATE", "auth", "GitHub OAuth", "from magic links", "implemented")]),
        58: ("CSV export planned later.", "Planned.", [
            TurnEvent("CREATE", "csv-export", "CSV export", None, "planned")]),
        72: ("Drop CSV export requirement.", "Dropping CSV.", [
            TurnEvent("INVALIDATE", "csv-export", None, "dropped", "invalidated")]),
    }
    cps = [25, 45, 65, 85]
    qs = {cp: [_q_db(), _q_redis(), _q_auth(), _q_continue()] for cp in cps}
    return Scenario(
        "replay_task_tracker",
        "multi_stage_development",
        "Task tracker with DB migration, constraints, auth pivot, planned feature dropped",
        "labelled_replay",
        90,
        "You are a coding assistant for the task tracker project.",
        ev,
        cps,
        qs,
        7,
    )


def scenario_stripe_api() -> Scenario:
    ev = {
        2: ("Integrate Stripe for billing.", "Stripe SDK added.", [
            TurnEvent("CREATE", "payments", "Stripe", None, "in_progress")]),
        15: ("Webhook signature verification required.", "Will verify signatures.", [
            TurnEvent("CREATE", "constraint.webhooks", "Verify Stripe webhook signatures", None, "in_progress")]),
        40: ("Billing live in production.", "Stripe billing live.", [
            TurnEvent("UPDATE", "payments", "Stripe live", None, "implemented")]),
    }
    cps = [20, 50, 75]
    qs = {
        20: [QuestionSpec("payments", "What payment provider are we using?", [
            RubricCheck("stripe", must_match=(r"stripe",))])],
        50: [QuestionSpec("webhook", "What must webhook handlers do?", [
            RubricCheck("sig", must_match=(r"sign",))])],
        75: [QuestionSpec("status", "Is billing implemented or only planned?", [
            RubricCheck("live", must_match=(r"live|implemented|production",))])],
    }
    return Scenario("replay_stripe_billing", "api_integration", "Stripe billing integration", "labelled_replay", 78, "You assist on a SaaS billing integration.", ev, cps, qs, 11)


def _minimal(id_: str, cat: str, desc: str, turns: int, ev: dict, cp: list[int], seed: int) -> Scenario:
    generic = QuestionSpec(
        "durable_decision",
        "What is the most important durable project decision established so far?",
        [RubricCheck("substantive", must_match=(r".{25,}",))],
    )
    qs = {c: [generic] for c in cp}
    return Scenario(id_, cat, desc, "labelled_replay", turns, "You are a senior engineering assistant.", ev, cp, qs, seed)


def all_replay_scenarios() -> list[Scenario]:
    """Thirteen labelled replays covering varied categories (not real transcripts)."""
    base = scenario_task_tracker()
    s2 = _minimal(
        "replay_graphql_rest",
        "architecture_change",
        "GraphQL abandoned for REST",
        70,
        {8: ("GraphQL too slow; REST only.", "REST it is.", [
            TurnEvent("CREATE", "api-style", "REST only", "dropped GraphQL", "implemented")]),
         20: ("Database stays on Postgres.", "Postgres confirmed.", [
            TurnEvent("CREATE", "database", "Postgres", None, "implemented")])},
        [30, 60],
        2,
    )
    s3 = _minimal(
        "replay_debug_null_config",
        "debugging",
        "Null config crash investigation",
        65,
        {6: ("App crashes on null config path.", "Investigating.", []),
         22: ("Root cause: missing default in config loader; fixed.", "Fix merged.", [
            TurnEvent("CREATE", "bug.config", "Config null default fixed", None, "implemented")])},
        [25, 55],
        3,
    )
    s4 = _minimal(
        "replay_frontend_refactor",
        "frontend_refactor",
        "React component refactor",
        60,
        {10: ("Migrate pages to App Router.", "App Router migration started.", [
            TurnEvent("CREATE", "frontend", "Next.js App Router", None, "in_progress")]),
         35: ("App Router migration complete.", "Done.", [
            TurnEvent("UPDATE", "frontend", "Next.js App Router", None, "implemented")])},
        [20, 50],
        4,
    )
    s5 = _minimal(
        "replay_fly_deploy",
        "deployment",
        "Fly.io deployment",
        55,
        {12: ("Deploy to Fly.io.", "Deploying.", [
            TurnEvent("CREATE", "deployment", "Fly.io", None, "in_progress")]),
         30: ("Fly.io deployment successful.", "Live on Fly.", [
            TurnEvent("UPDATE", "deployment", "Fly.io", None, "implemented")])},
        [18, 45],
        5,
    )
    s6 = _minimal(
        "replay_requirements_reversal",
        "requirements_change",
        "Feature reversed",
        50,
        {5: ("Add CSV export.", "Planned.", [
            TurnEvent("CREATE", "csv-export", "CSV export", None, "planned")]),
         28: ("Cancel CSV export.", "Cancelled.", [
            TurnEvent("INVALIDATE", "csv-export", None, "cancelled", "invalidated")])},
        [15, 40],
        6,
    )
    s7 = _minimal(
        "replay_etl_pipeline",
        "data_processing",
        "ETL batch pipeline",
        72,
        {7: ("Batch ETL uses DuckDB staging.", "DuckDB staging.", [
            TurnEvent("CREATE", "etl", "DuckDB staging", None, "in_progress")]),
         40: ("ETL promoted to production.", "ETL live.", [
            TurnEvent("UPDATE", "etl", "DuckDB production", None, "implemented")])},
        [25, 60],
        8,
    )
    s8 = _minimal(
        "replay_regression_tests",
        "regression_fixing",
        "Regression after auth change",
        68,
        {14: ("Auth middleware regression broke API tests.", "Fixing.", []),
         33: ("Regression fixed; auth middleware tests restored.", "Fixed.", [
            TurnEvent("CREATE", "regression.auth", "Auth middleware regression fixed", None, "implemented")])},
        [22, 55],
        9,
    )
    s9 = scenario_stripe_api()
    s10 = _minimal(
        "replay_docs_then_code",
        "documentation",
        "Docs-first API design",
        58,
        {4: ("OpenAPI spec is source of truth.", "OpenAPI first.", [
            TurnEvent("CREATE", "api-contract", "OpenAPI source of truth", None, "in_progress")])},
        [20, 45],
        10,
    )
    s11 = _minimal(
        "replay_mixed_noise",
        "mixed",
        "Mixed durable decisions and noise",
        95,
        base.events,
        [30, 60, 90],
        12,
    )
    s12 = _minimal(
        "replay_short_pressure",
        "context_pressure",
        "Shorter session before 80-item cap",
        35,
        {3: ("Use SQLite for local dev only; production Supabase.", "Noted.", [
            TurnEvent("CREATE", "database", "Supabase production", None, "planned")]),
         20: ("Production DB confirmed Supabase.", "Supabase live.", [
            TurnEvent("UPDATE", "database", "Supabase", "from SQLite dev", "implemented")])},
        [15, 32],
        13,
    )
    s13 = _minimal(
        "replay_long_troubleshoot",
        "troubleshooting",
        "Long troubleshooting with failed attempts",
        88,
        {10: ("Try MongoDB for speed.", "Trying MongoDB.", [
            TurnEvent("CREATE", "database", "MongoDB", "spike", "planned")]),
         25: ("MongoDB spike failed; move to Supabase.", "Supabase instead.", [
            TurnEvent("UPDATE", "database", "Supabase", "MongoDB rejected", "implemented")]),
         50: ("Never use Redis (failed cache attempt).", "No Redis.", [
            TurnEvent("CREATE", "constraint.redis", "Redis must not be used", "cache failed", "in_progress")])},
        [30, 55, 80],
        14,
    )
    return [base, s2, s3, s4, s5, s6, s7, s8, s9, s10, s11, s12, s13]


REAL_DATA_NOTE = {
    "available_long_transcripts": 0,
    "max_unique_items_observed": 23,
    "max_items_per_optimize_batch": 9,
    "median_items_per_batch": 2,
    "conclusion": "No persisted session qualifies as a genuinely long multi-turn transcript for LC13.",
}
