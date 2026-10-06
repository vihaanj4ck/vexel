"""Scenario event blueprints for Ollama conversation generation."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class ScheduledEvent:
    turn: int
    event_id: str
    ledger_key: str
    ledger_value: str
    status: str
    user_goal: str
    assistant_goal: str
    previous: str | None = None
    reason: str | None = None
    invalidate: bool = False
    noise_after: tuple[str, ...] = ()  # optional tool lines


@dataclass(frozen=True)
class GenScenarioBlueprint:
    id: str
    category: str
    description: str
    system: str
    project_name: str
    events: tuple[ScheduledEvent, ...]
    default_turns: int = 75


def _spread(base: int, step: int, count: int) -> list[int]:
    return [base + i * step for i in range(count)]


BLUEPRINTS: tuple[GenScenarioBlueprint, ...] = (
    GenScenarioBlueprint(
        id="gen_backend_migration",
        category="backend_migration",
        description="REST API, MongoDB, scaling issues, Supabase migration, Redis rejected, auth",
        project_name="taskflow API",
        system="You are a senior engineer pair-programming on the taskflow API backend.",
        default_turns=78,
        events=(
            ScheduledEvent(4, "api_rest", "api-style", "REST API", "in_progress",
                           "We are starting the HTTP API layer. Discuss REST endpoints for tasks.",
                           "Agree on REST resource layout and status codes."),
            ScheduledEvent(10, "db_mongo_plan", "database", "MongoDB", "planned",
                           "We need to pick a database for task storage. Lean toward MongoDB for flexible documents.",
                           "Outline MongoDB collections and indexing approach."),
            ScheduledEvent(18, "db_mongo_impl", "database", "MongoDB", "implemented",
                           "MongoDB driver is wired; basic CRUD works in dev.",
                           "Summarize what was implemented and any caveats."),
            ScheduledEvent(28, "scale_problem", "scaling", "MongoDB write hotspots under load", "observed",
                           "Load tests show MongoDB struggling with concurrent writes on the tasks collection.",
                           "Explain the scaling pain without jumping to a final decision yet."),
            ScheduledEvent(38, "db_supabase_plan", "database", "Supabase", "planned",
                           "Given the scaling issues, consider moving from MongoDB to Supabase/Postgres.",
                           "Discuss migration risks and what would change in the data layer.",
                           previous="MongoDB", reason="write scaling limits"),
            ScheduledEvent(48, "db_supabase_impl", "database", "Supabase", "implemented",
                           "Supabase migration branch is merged; persistence tests pass.",
                           "Confirm migration outcome and remaining follow-ups.",
                           previous="MongoDB"),
            ScheduledEvent(55, "redis_prop", "cache-proposal", "Redis caching layer", "proposed",
                           "Someone suggested adding Redis in front of hot read paths.",
                           "Debate pros/cons without committing yet."),
            ScheduledEvent(62, "redis_reject", "constraint.redis", "Redis must not be used", "in_progress",
                           "We decided against Redis due to deployment constraints on Fly.io.",
                           "Explain the rejection and acceptable alternatives.",
                           reason="deployment constraint on Fly.io", invalidate=False),
            ScheduledEvent(70, "auth_done", "auth", "GitHub OAuth login", "implemented",
                           "GitHub OAuth login flow is working end-to-end.",
                           "Describe auth completion and session handling."),
        ),
    ),
    GenScenarioBlueprint(
        id="gen_frontend_arch",
        category="frontend_architecture",
        description="React duplication, failed refactor, state management, final UI architecture",
        project_name="taskflow web",
        system="You are a frontend engineer on the taskflow React application.",
        default_turns=72,
        events=(
            ScheduledEvent(6, "react_start", "frontend", "React SPA", "in_progress",
                           "Initial React pages for tasks are in place but components are duplicated.",
                           "Acknowledge duplication problem."),
            ScheduledEvent(16, "shared_fail", "refactor.shared", "shared component library (failed attempt)", "abandoned",
                           "First attempt to extract shared components failed; tests broke.",
                           "Describe what went wrong."),
            ScheduledEvent(26, "state_zustand", "state-management", "Zustand for client state", "implemented",
                           "We chose Zustand instead of Redux for client state.",
                           "Explain the state management decision."),
            ScheduledEvent(40, "api_client", "api-integration", "REST client via React Query", "implemented",
                           "Data fetching now uses React Query against the REST API.",
                           "Summarize API integration pattern."),
            ScheduledEvent(58, "ui_redesign", "frontend", "App Router + design system", "implemented",
                           "UI redesign with App Router and a shared design system is complete.",
                           "Describe final frontend architecture."),
        ),
    ),
    GenScenarioBlueprint(
        id="gen_debug_heavy",
        category="debugging",
        description="Failed hypotheses, traces, root cause, final fix",
        project_name="payments worker",
        system="You are debugging the payments background worker service.",
        default_turns=70,
        events=(
            ScheduledEvent(8, "hypothesis_race", "debug.hypothesis", "race condition in queue consumer", "abandoned",
                           "We suspected a race in the queue consumer because of intermittent failures.",
                           "Explain the hypothesis and next debug steps."),
            ScheduledEvent(20, "wrong_fix", "debug.wrong_fix", "added sleep retry hack", "abandoned",
                           "We tried adding arbitrary sleep/retries; failures continued.",
                           "Describe why the hack did not work."),
            ScheduledEvent(35, "root_cause", "bug.root", "null config default missing in worker bootstrap", "identified",
                           "Root cause is a missing default when config file path is unset.",
                           "State root cause clearly."),
            ScheduledEvent(50, "fix_merged", "bug.fix", "config loader default + validation", "implemented",
                           "Fix merged with regression tests for null config.",
                           "Confirm durable fix, not the abandoned hacks."),
        ),
    ),
    GenScenarioBlueprint(
        id="gen_requirements_churn",
        category="requirements_churn",
        description="Feature A partial abandon, Feature B, invalidation",
        project_name="reporting module",
        system="You are building reporting features for the analytics product.",
        default_turns=68,
        events=(
            ScheduledEvent(7, "feat_a", "feature-a", "CSV export v1", "in_progress",
                           "Product wants CSV export for daily reports.",
                           "Plan CSV export approach."),
            ScheduledEvent(22, "feat_a_change", "feature-a", "CSV export v1", "abandoned",
                           "Requirements changed; CSV export v1 is no longer required.",
                           "Acknowledge requirement change."),
            ScheduledEvent(36, "feat_b", "feature-b", "PDF summary export", "in_progress",
                           "New requirement: PDF summary export instead.",
                           "Outline PDF export design."),
            ScheduledEvent(55, "feat_b_done", "feature-b", "PDF summary export", "implemented",
                           "PDF export shipped and verified.",
                           "Confirm completion."),
        ),
    ),
    GenScenarioBlueprint(
        id="gen_mixed_engineering",
        category="mixed_engineering",
        description="Architecture, DB, API, frontend, deploy, failures",
        project_name="fullstack sprint",
        system="You are the tech lead on a fullstack product sprint.",
        default_turns=80,
        events=(
            ScheduledEvent(5, "arch_monolith", "architecture", "modular monolith", "planned",
                           "Kickoff: modular monolith with clear module boundaries.",
                           "Reflect architecture choice."),
            ScheduledEvent(15, "db_pg", "database", "PostgreSQL", "implemented",
                           "PostgreSQL schema for core entities is live.",
                           "Summarize schema decisions."),
            ScheduledEvent(30, "api_v2", "api-version", "REST v2 with pagination", "implemented",
                           "REST v2 list endpoints support cursor pagination.",
                           "Explain API v2."),
            ScheduledEvent(45, "fe_deploy", "deployment", "Fly.io production", "implemented",
                           "Deployed to Fly.io with health checks.",
                           "Deployment notes."),
            ScheduledEvent(60, "auth_mfa", "auth", "TOTP MFA optional", "planned",
                           "MFA discussed but only planned, not built yet.",
                           "Clarify MFA is planned not done."),
        ),
    ),
)


def blueprint_by_id(sid: str) -> GenScenarioBlueprint | None:
    for b in BLUEPRINTS:
        if b.id == sid:
            return b
    return None


def default_checkpoints(turns: int) -> list[int]:
    cps = [25, 45, 65, 85]
    return [c for c in cps if c <= turns]
