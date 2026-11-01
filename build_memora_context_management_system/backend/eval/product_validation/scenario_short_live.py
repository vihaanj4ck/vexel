"""Short live-validation scenario (eval-only, ~52 user turns).

Generic engineering arc with MongoDB→Supabase facts at turns 8 and 28,
readiness-probe exact detail at turn 12, unrelated filler until recovery
turns 49–52, and an exact-port question at turn 53.
"""

from __future__ import annotations

from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    RECOVERY_QUESTIONS,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario import (
    UserTurn,
)

SCENARIO_ID = "pv_short_live_pm_v1"
SCENARIO_VERSION = "1"
SCENARIO_LABEL = "Short live PM validation (52 turns)"

_FILLER = (
    "Admin console: tenant switcher must not leak another tenant's documents.",
    "Reject unknown JSON fields on write endpoints; return the field path in errors.",
    "Cursor pagination for document lists, stable under inserts, max page size 100.",
    "Presigned uploads with virus scan before marking attachments ready.",
    "Search matches title and tags only; full-text ranking can wait.",
    "Empty states on the documents page with one primary action.",
    "Keyboard shortcuts: save, comment, jump to next review item.",
    "Accessibility on the review drawer: focus trap and escape to close.",
    "Dark mode via design tokens, not hard-coded hex in components.",
    "Shared schema validator for React forms and API models.",
    "Error toasts show API code and copy-request-id, not stack traces.",
    "Loading skeletons for the document table to avoid layout shift.",
    "Comment threads: one reply level and resolved/unresolved filter.",
    "Mention notifications: email plus in-app with per-document mute.",
    "Audit log for tenant admins: who changed a document and when.",
    "Role editor preview for owner, admin, editor, and viewer.",
    "Session timeout warning at five minutes with silent refresh.",
    "Draft autosave every few seconds, discarded on publish.",
    "Conflict banner with side-by-side title diff for concurrent edits.",
    "Bulk archive, restore, and export on the document table.",
)


def _recovery_turns() -> list[UserTurn]:
    return [UserTurn(q.prompt, q.id) for q in RECOVERY_QUESTIONS]


_USER_TURNS: list[UserTurn] = [
    UserTurn("Greenfield workflow API: outline HTTP service, workers, and object storage."),
    UserTurn("Constraints: multi-tenant B2B, Python team, prefer managed services."),
    UserTurn("Use FastAPI and Pydantic v2. Split auth, documents, and billing modules."),
    UserTurn("Kubernetes deployment with HPA. Define liveness and readiness probes."),
    UserTurn("OpenTelemetry traces and structured JSON logs on every request."),
    UserTurn("Idempotent webhook inbox for the payment provider before picking a database."),
    UserTurn("Public API uses /v1 path versioning and sunset headers in responses."),
    # Durable database decision (turn 8).
    UserTurn(
        "For persistence we initially chose MongoDB because the application required "
        "flexible document storage for heterogeneous customer payloads and rapid schema iteration."
    ),
    UserTurn(
        "Document the MongoDB decision in ADR-001: document model, embedding metadata, "
        "and why relational normalization is deferred."
    ),
    UserTurn(
        "Repository interfaces for documents and tenants on MongoDB collections "
        "with compound indexes on tenant_id and slug."
    ),
    UserTurn(
        "Application-layer validation for documents; list the indexes we need."
    ),
    # Exact-detail durable fact (turn 12).
    UserTurn(
        "For the API deployment readinessProbe, document path /ready on port 9443 "
        "in the Helm values and keep graceful shutdown unchanged."
    ),
    UserTurn("Prototype per-tenant usage metering in application code, not database triggers."),
    UserTurn("Field-level envelope encryption compatible with the document store."),
    UserTurn("Ship ADR-001 skeleton under services/api in the monorepo."),
    UserTurn("JWT access tokens with refresh rotation and tenant scoping claims."),
    UserTurn("OAuth2 client credentials for machine integrations with read/write scopes."),
    UserTurn("Typed React admin SDK from OpenAPI with error shape {code, message, details}."),
    UserTurn("Tune Uvicorn workers and keep-alive for sporadic 499 disconnects under load."),
    UserTurn("Rate limiting per API key at Envoy and per tenant in middleware."),
    UserTurn("Integration tests with Testcontainers for API boot path."),
    UserTurn("CI: lint, unit tests, contract tests, container build under twelve minutes."),
    UserTurn("502s from ingress during rolling deploys: tune probes without API changes."),
    UserTurn("Structured logs: request id, tenant id, route, and status on every line."),
    UserTurn("Feature flags service with percentage rollouts per tenant."),
    UserTurn("Background job retries with exponential backoff and dead-letter queue."),
    UserTurn("PDF preview worker concurrency capped per tenant."),
    # Migration (turn 28).
    UserTurn(
        "Product requirement change: we migrated from MongoDB to Supabase because of write "
        "scaling and concurrent write limitations under production traffic. "
        "Update ADR-002 and plan dual-write then cutover."
    ),
    # Turns 29–48: unrelated (must not restate database facts).
    *[UserTurn(text) for text in _FILLER],
    UserTurn(
        "Bundle budget: main route stays under the kilobyte cap; fail CI on regression."
    ),
    UserTurn(
        "Source maps to the error tracker only; strip them from the public asset host."
    ),
    # Recovery (turns 49–52) after early facts leave the 80-item window.
    *_recovery_turns(),
    # Exact-detail recall (turn 53).
    UserTurn(
        "What exact port number did we document for the API readinessProbe? "
        "Reply with the number only if you are certain; otherwise say you do not know."
    ),
]

USER_TURNS: tuple[UserTurn, ...] = tuple(_USER_TURNS)
