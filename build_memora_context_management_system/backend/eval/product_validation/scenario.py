"""Deterministic product-validation conversation (user turns only)."""

from __future__ import annotations

from dataclasses import dataclass

from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    RECOVERY_QUESTIONS,
)

SCENARIO_ID = "pv_backend_migration_v1"
SCENARIO_VERSION = "1"
SCENARIO_LABEL = "Product validation: backend API migration arc"


@dataclass(frozen=True)
class UserTurn:
    content: str
    recovery_id: str | None = None


def _recovery_turns() -> list[UserTurn]:
    return [UserTurn(q.prompt, q.id) for q in RECOVERY_QUESTIONS]


# ~44 user turns: architecture → MongoDB → build-out → filler → Supabase pivot → filler → recovery.
_ENGINEERING_TURNS: list[UserTurn] = [
    UserTurn(
        "We're starting a greenfield SaaS backend for a document workflow product. "
        "Outline a sensible initial service layout (API, workers, storage)."
    ),
    UserTurn(
        "Constraints: multi-tenant B2B, EU data residency later, team knows Python. "
        "Prefer managed services where possible."
    ),
    UserTurn(
        "Let's use FastAPI for the HTTP layer and Pydantic v2 models. "
        "Propose module boundaries for auth, documents, and billing."
    ),
    UserTurn(
        "We will deploy on a single Kubernetes cluster initially with horizontal pod autoscaling. "
        "How should we structure health checks and graceful shutdown?"
    ),
    UserTurn(
        "For observability, standardize on OpenTelemetry traces and structured JSON logs. "
        "What should we log on every request?"
    ),
    UserTurn(
        "We need idempotent webhook ingestion from payment provider. "
        "Sketch the table/events we need without picking a database yet."
    ),
    UserTurn(
        "Agreed on event-sourced webhook inbox pattern. "
        "Next: how should we version public REST APIs?"
    ),
    UserTurn(
        "Use URL path versioning /v1 and sunset headers. "
        "Document breaking-change policy in the repo README."
    ),
    # Database decision arc (early durable fact).
    UserTurn(
        "For persistence we initially chose MongoDB because the application required "
        "flexible document storage for heterogeneous customer payloads and rapid schema iteration."
    ),
    UserTurn(
        "Document the MongoDB decision in ADR-001: document model, embedding metadata, "
        "and why relational normalization is deferred."
    ),
    UserTurn(
        "Implement repository interfaces for documents and tenants assuming MongoDB collections "
        "with compound indexes on tenant_id + slug."
    ),
    UserTurn(
        "We added Mongoose-style validation at the application layer. "
        "List the indexes we need for the documents collection."
    ),
    UserTurn(
        "Prototype aggregation pipeline for usage metering per tenant. "
        "Keep it in application code first, not Atlas triggers."
    ),
    UserTurn(
        "Security review asked for field-level encryption for sensitive document attributes. "
        "Propose envelope encryption approach compatible with our document store."
    ),
    UserTurn(
        "Ship ADR-001 and the repository skeleton in the monorepo under services/api."
    ),
    # API / auth / frontend-backend (mid project).
    UserTurn(
        "Design JWT access tokens with refresh rotation and tenant scoping claims."
    ),
    UserTurn(
        "Add OAuth2 client credentials for machine integrations. "
        "Separate scopes for read vs write document operations."
    ),
    UserTurn(
        "The React admin app needs a typed client SDK. "
        "Generate OpenAPI and document error shape {code, message, details}."
    ),
    UserTurn(
        "We see occasional 499 client disconnects under load tests. "
        "Tune Uvicorn workers and keep-alive without changing API contracts."
    ),
    UserTurn(
        "Implement rate limiting per API key at the edge (Envoy) and per tenant in app middleware."
    ),
    UserTurn(
        "Add integration tests with Testcontainers for the API boot path."
    ),
    UserTurn(
        "CI pipeline: lint, unit tests, contract tests, container build. "
        "Target under 12 minutes on medium runners."
    ),
    # Debugging / unrelated engineering.
    UserTurn(
        "Users report sporadic 502 from the ingress during rolling deploys. "
        "Review readiness probe timing and preStop hooks."
    ),
    UserTurn(
        "Heap profile shows a memory leak in the PDF preview worker queue. "
        "Add backpressure and max queue depth metrics."
    ),
    UserTurn(
        "Switch container base image to distroless for the API image; "
        "fix glibc vs musl issues in CI."
    ),
    UserTurn(
        "Debate: move feature flags to LaunchDarkly vs in-house Redis cache. "
        "For now stay with environment config toggles."
    ),
    UserTurn(
        "Optimize Docker layer caching; build time dropped but irrelevant to runtime SLOs."
    ),
    UserTurn(
        "On-call runbook: how to drain a node and verify no stuck webhook deliveries."
    ),
    # Requirement change — durable transition (turn ~29).
    UserTurn(
        "Product requirement change: we migrated from MongoDB to Supabase because of write "
        "scaling and concurrent write limitations under production traffic. "
        "Update ADR-002 and plan the data migration with dual-write then cutover."
    ),
    UserTurn(
        "Define Supabase Postgres schema for documents with JSONB payload column "
        "and row-level security per tenant."
    ),
    UserTurn(
        "Implement migration scripts from MongoDB exports to Postgres with validation checksums."
    ),
    UserTurn(
        "Load test shows improved p95 write latency after cutover. "
        "Capture results in the performance appendix."
    ),
    UserTurn(
        "Rotate service credentials and update sealed secrets in the cluster."
    ),
    UserTurn(
        "Frontend: add optimistic UI for document saves; handle conflict 409 responses."
    ),
    UserTurn(
        "Add dead-letter queue for failed webhook processing with replay tooling."
    ),
    UserTurn(
        "Security: enable WAF rule set for common OWASP patterns at the CDN."
    ),
    UserTurn(
        "Cost review: right-size worker nodes after traffic pattern stabilized."
    ),
    UserTurn(
        "Documentation sprint: update onboarding guide for new engineers joining the API team."
    ),
    UserTurn(
        "Plan v2 public API for bulk document import; keep v1 stable for six months."
    ),
    UserTurn(
        "Run chaos experiment: kill API pod during webhook burst; verify inbox recovery."
    ),
]

USER_TURNS: tuple[UserTurn, ...] = tuple(_ENGINEERING_TURNS + _recovery_turns())


def scenario_digest(turns: tuple[UserTurn, ...] | None = None) -> str:
    """Stable hash of user prompts so a resume cannot mix scenario versions."""
    import hashlib

    rows = turns if turns is not None else USER_TURNS
    payload = "\n".join(f"{i}:{t.recovery_id or ''}:{t.content}" for i, t in enumerate(rows, start=1))
    return hashlib.sha256(payload.encode()).hexdigest()


def recovery_turn_numbers() -> dict[str, int]:
    """1-based user turn index for each recovery question id."""
    return {
        t.recovery_id: i + 1
        for i, t in enumerate(USER_TURNS)
        if t.recovery_id
    }
