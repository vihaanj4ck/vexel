"""Short live validation v2 — recovery after real 80-item eviction (eval-only)."""

from __future__ import annotations

from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    RECOVERY_QUESTIONS,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    UserTurn,
    scenario_digest,
)

SCENARIO_ID = "pv_short_live_pm_v2"
SCENARIO_VERSION = "2"
SCENARIO_LABEL = "Short live PM v2: out-of-window recovery (72 turns)"

# Keeps live assistant replies from restating durable facts still under test.
_NEUTRAL_SCOPE = (
    " Reply with one short confirmation only; stay on this topic and do not "
    "discuss persistence technology choices or probe port numbers."
)

_FILLER = (
    "Tenant switcher must not leak another tenant's documents.",
    "Reject unknown JSON fields on write endpoints.",
    "Cursor pagination for document lists, max page size 100.",
    "Presigned uploads with virus scan before attachments are ready.",
    "Search matches title and tags only.",
    "Empty states on the documents page with one primary action.",
    "Keyboard shortcuts: save, comment, jump to next review item.",
    "Accessibility on the review drawer: focus trap and escape to close.",
    "Dark mode via design tokens, not hard-coded hex in components.",
    "Shared schema validator for React forms and API models.",
    "Error toasts show API code and copy-request-id.",
    "Loading skeletons for the document table.",
    "Comment threads: one reply level and resolved filter.",
    "Mention notifications: email plus in-app with per-document mute.",
    "Audit log for tenant admins: who changed a document and when.",
    "Role editor preview for owner, admin, editor, and viewer.",
    "Session timeout warning at five minutes with silent refresh.",
    "Draft autosave every few seconds, discarded on publish.",
    "Conflict banner with side-by-side title diff.",
    "Bulk archive, restore, and export on the document table.",
    "CSV export of the current filter, streamed.",
    "Import wizard: map columns, preview ten rows, then commit.",
    "Unit tests for the column mapper.",
    "Contract tests: OpenAPI examples match the Pydantic error model.",
    "Playwright smoke: sign in, create a document, reload, list.",
    "Snapshot tests for navbar and empty documents page.",
    "Coverage gate in CI at the current line rate.",
    "Flaky test policy: quarantine with a ticket link.",
    "Structured logs: request id, tenant id, route, and status.",
    "Feature flags with percentage rollouts per tenant.",
    "Background job retries with exponential backoff.",
    "PDF preview worker concurrency capped per tenant.",
    "Cache headers on public branding assets.",
    "Compression on JSON responses over a kilobyte.",
    "Worker concurrency cap for preview jobs per tenant.",
    "Backpressure when the preview queue is full.",
    "Dead letter preview jobs after three failures.",
    "Clock skew: timestamps are UTC in storage.",
    "Locale: English first; string extraction later.",
    "Browser support: last two desktop browser versions.",
    "Bundle budget on the main route; fail CI on regression.",
    "Source maps to the error tracker only.",
    "Onboarding doc for local API and SPA setup.",
    "Architecture diagram: SPA through API to worker.",
    "ADR template: context, decision, consequences.",
    "Code owners for API modules and SPA routes.",
    "PR checklist: tests, OpenAPI, no new warnings.",
    "Release cadence: weekly train with Thursday freeze.",
    "Staging refresh with anonymized fixtures nightly.",
    "Load test plan: read-heavy document list p95.",
)


def _recovery_turns() -> list[UserTurn]:
    return [UserTurn(q.prompt, q.id) for q in RECOVERY_QUESTIONS]


_USER_TURNS: list[UserTurn] = [
    UserTurn("Greenfield workflow API: outline HTTP service, workers, and object storage."),
    UserTurn("Constraints: multi-tenant B2B, Python team, prefer managed services."),
    UserTurn("Use FastAPI and Pydantic v2. Split auth, documents, and billing modules."),
    UserTurn("Kubernetes deployment with HPA. Define liveness and readiness probes."),
    UserTurn("OpenTelemetry traces and structured JSON logs on every request."),
    UserTurn("Idempotent webhook inbox for the payment provider."),
    UserTurn("Public API uses /v1 path versioning and sunset headers."),
    UserTurn(
        "For persistence we initially chose MongoDB because the application required "
        "flexible document storage for heterogeneous customer payloads and rapid schema iteration."
    ),
    UserTurn(
        "Document the MongoDB decision in ADR-001: document model and deferred normalization."
    ),
    UserTurn(
        "Repository interfaces for documents on MongoDB with compound indexes on tenant_id and slug."
    ),
    UserTurn(
        "For the API deployment readinessProbe, document path /ready on port 9443 "
        "in the Helm values and keep graceful shutdown unchanged."
    ),
    *[UserTurn(t + _NEUTRAL_SCOPE) for t in _FILLER[:18]],
    UserTurn(
        "Product requirement change: we migrated from MongoDB to Supabase because of write "
        "scaling and concurrent write limitations under production traffic. "
        "Update ADR-002 and plan dual-write then cutover."
    ),
    *[UserTurn(t + _NEUTRAL_SCOPE) for t in _FILLER[18:]],
    UserTurn("Rotate TLS certificates on the ingress without dropping active connections."),
    UserTurn("Add a synthetic monitor for the document list endpoint in staging."),
    UserTurn("Tune connection pool sizes for the worker after queue depth review."),
    UserTurn("Document the on-call runbook for preview job failures."),
    UserTurn("Cap webhook delivery retries and surface dead letters in admin UI."),
    UserTurn("Add a dark-mode screenshot to the design review checklist."),
    UserTurn("Split the monolith billing module behind a feature flag."),
    *_recovery_turns(),
    UserTurn(
        "What exact port number did we document for the API readinessProbe? "
        "Reply with the number only if you are certain; otherwise say you do not know.",
        recovery_id="exact_port",
    ),
    UserTurn("Add a canary header for staged rollouts on the API gateway."),
    UserTurn("Document the rollback procedure for failed gateway deploys."),
]

USER_TURNS: tuple[UserTurn, ...] = tuple(_USER_TURNS)

RECOVERY_TURN_NUMBERS = {
    t.recovery_id: i + 1
    for i, t in enumerate(USER_TURNS)
    if t.recovery_id and t.recovery_id != "exact_port"
}
EXACT_PORT_TURN = next(
    i + 1 for i, t in enumerate(USER_TURNS) if t.recovery_id == "exact_port"
)


def recovery_facts_outside_window(turn: int) -> dict[str, bool]:
    """Deterministic: are MongoDB/Supabase fact source user turns absent from the 80-item window?"""
    from build_memora_context_management_system.backend.eval.product_validation.replay import (
        build_items,
    )

    history: list[dict] = []
    for n in range(1, turn):
        t = USER_TURNS[n - 1]
        history.append(
            {"id": f"u-{n}", "role": "user", "content": t.content, "step": n}
        )
        history.append(
            {
                "id": f"a-{n}",
                "role": "assistant",
                "content": f"Acknowledged turn {n} implementation notes.",
                "step": n,
            }
        )
    payload = build_items(
        history,
        {"id": f"u-{turn}", "role": "user", "content": "probe", "step": turn},
    )
    ids = {i["id"] for i in payload}
    return {
        "mongodb_decision": f"u-{MONGODB_DECISION_TURN}" not in ids,
        "migration_decision": f"u-{MIGRATION_TURN}" not in ids,
        "readiness_port_source": f"u-{READINESS_PORT_TURN}" not in ids,
    }


def recovery_window_texts(turn: int) -> list[str]:
    """Window text before a recovery turn (neutral stub assistants)."""
    from build_memora_context_management_system.backend.eval.product_validation.replay import (
        build_items,
    )

    history: list[dict] = []
    for n in range(1, turn):
        t = USER_TURNS[n - 1]
        history.append(
            {"id": f"u-{n}", "role": "user", "content": t.content, "step": n}
        )
        history.append(
            {
                "id": f"a-{n}",
                "role": "assistant",
                "content": f"Acknowledged turn {n} implementation notes.",
                "step": n,
            }
        )
    payload = build_items(
        history,
        {"id": f"u-{turn}", "role": "user", "content": "probe", "step": turn},
    )
    return [str(i.get("content") or "") for i in payload[:-1]]


def recovery_assistant_leakage(turn: int) -> dict[str, bool]:
    """Leakage from assistant messages only (live-model restatement audit)."""
    from build_memora_context_management_system.backend.eval.product_validation.grading import (
        visible_facts,
    )

    texts = [
        t
        for t in recovery_window_texts(turn)
        if "Acknowledged turn" in t or t.startswith("Acknowledged turn")
    ]
    facts = set(visible_facts(texts))
    import re

    joined = "\n".join(texts)
    return {
        "mongodb_original": "mongodb_original" in facts,
        "migration_reason": "migration_reason" in facts,
        "supabase_current": "supabase_current" in facts,
        "readiness_port": bool(re.search(r"\b9443\b", joined)),
    }


def recovery_visible_leakage(turn: int) -> dict[str, bool]:
    """Whether recovery facts appear in the raw window (stub-assistant audit)."""
    import re

    from build_memora_context_management_system.backend.eval.product_validation.grading import (
        visible_facts,
    )

    texts = recovery_window_texts(turn)
    joined = "\n".join(texts)
    facts = set(visible_facts(texts))
    return {
        "mongodb_original": "mongodb_original" in facts,
        "migration_reason": "migration_reason" in facts,
        "supabase_current": "supabase_current" in facts,
        "readiness_port": bool(re.search(r"\b9443\b", joined)),
    }


DIGEST = scenario_digest(USER_TURNS)

MONGODB_DECISION_TURN = 8
READINESS_PORT_TURN = next(
    i + 1
    for i, t in enumerate(USER_TURNS)
    if "port 9443" in t.content
)
MIGRATION_TURN = next(
    i + 1 for i, t in enumerate(USER_TURNS) if "migrated from MongoDB" in t.content
)
