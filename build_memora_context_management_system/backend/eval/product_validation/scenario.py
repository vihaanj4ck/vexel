"""Deterministic product-validation conversation (user turns only)."""

from __future__ import annotations

from dataclasses import dataclass

from build_memora_context_management_system.backend.eval.product_validation.ground_truth import (
    RECOVERY_QUESTIONS,
)

SCENARIO_ID = "pv_backend_migration_v2"
SCENARIO_VERSION = "2"
SCENARIO_LABEL = "Product validation: backend API migration arc (100 turns)"


@dataclass(frozen=True)
class UserTurn:
    content: str
    recovery_id: str | None = None


def _recovery_turns() -> list[UserTurn]:
    return [UserTurn(q.prompt, q.id) for q in RECOVERY_QUESTIONS]


# 100 user turns. Durable database facts stay at turns 9 and 29. Turns 30–96
# are unrelated engineering work (they must not restate those facts, or the
# recovery questions would be answerable from the live 80-item window).
# Recovery questions are turns 97–100, after both facts have left that window.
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
    # Turns 30–96: unrelated engineering. These prompts must not restate the
    # database decision, or recovery would be answerable from the live window.
    *[
        UserTurn(text)
        for text in (
            "Admin console: add a tenant switcher and make sure the client cache cannot show another tenant's documents.",
            "Request validation: reject unknown JSON fields on write endpoints and return the field path in the error details.",
            "Pagination: cursor tokens for the document list, stable under inserts, with a documented max page size of 100.",
            "File uploads: presigned URLs for attachments, virus scan before the document is marked ready.",
            "Search box on the document list should match title and tags only; full-text ranking can wait.",
            "Empty states: the documents page needs a first-run illustration and a single primary action.",
            "Keyboard shortcuts in the editor: save, comment, and jump to next review item.",
            "Accessibility pass on the review drawer: focus trap, escape to close, labels on icon buttons.",
            "Dark mode tokens: map our existing palette instead of hard-coding hex values in components.",
            "Form library: standardize on one schema validator shared by the React forms and the API models.",
            "Client error toast should surface the API code, not the raw stack, and offer a copy-request-id action.",
            "Loading skeletons for the document table so layout does not jump when the list returns.",
            "Comment threads: support one level of replies and an resolved/unresolved filter.",
            "Mention notifications: email plus in-app, with a per-user mute on a document.",
            "Audit log page for tenant admins: who changed a document, when, and the previous title.",
            "Role editor UI: owner, admin, editor, viewer, with a preview of which buttons each role sees.",
            "Session timeout warning in the SPA at five minutes remaining, refresh without losing the draft.",
            "Draft autosave every few seconds, stored per user, discarded on successful publish.",
            "Conflict banner when two editors save the same document; show a side-by-side title diff.",
            "Bulk select on the document table: archive, restore, and export selected rows.",
            "CSV export of the current filter, streamed, with a progress toast and a cancel action.",
            "Import wizard: map columns, preview ten rows, then commit. Reject the file if headers are missing.",
            "Unit tests for the column mapper, including duplicate headers and blank rows.",
            "Contract tests: the OpenAPI example responses must match the Pydantic error model.",
            "Playwright smoke: sign in, create a document, reload, and see it in the list.",
            "Snapshot tests for the navbar and the empty documents page, light and dark.",
            "Coverage gate in CI at the current line rate; do not fail the build on untested UI glue.",
            "Flaky test policy: quarantine with a ticket link, remove within two sprints.",
            "Structured logs: request id, tenant id, route, and status on every access log line.",
            "Log redaction: strip authorization headers and cookie values before the JSON sink.",
            "Trace sampling: 100 percent on 5xx, one percent on successful reads.",
            "Dashboard: p95 latency by route, error rate, and saturation of the worker pool.",
            "Alert when the 5xx rate stays above one percent for five minutes.",
            "Runbook: how to roll back the API image and how to confirm the previous tag is serving.",
            "Readiness probe must not call downstream vendors; liveness stays a local check.",
            "Graceful shutdown: stop accepting traffic, drain in-flight requests for twenty seconds, then exit.",
            "Resource requests: set CPU and memory on the API deployment from last week's peak, plus headroom.",
            "Horizontal pod autoscaler on CPU, min two replicas, so one node drain does not drop the service.",
            "Pod disruption budget: at least one API replica available during voluntary disruptions.",
            "Network policy: the API may egress to the worker queue and the object store, nothing else.",
            "Secrets: mount the signing key from the cluster secret store; never bake it into the image.",
            "Image scanning in CI: fail the pipeline on critical OS findings.",
            "Dependency review: pin the HTTP client and justify any new direct dependency in the PR.",
            "Timeouts: client calls to the worker use a five-second budget and a single retry on connection reset.",
            "Idempotency keys on document create, stored for one day, so a retried POST does not duplicate.",
            "Error model: map validation failures to 422, missing documents to 404, and conflicts to 409.",
            "Unhandled exceptions become a generic 500 with the request id; the traceback stays in logs.",
            "Feature flag cleanup: remove the old editor flag now that the new editor is the default.",
            "Changelog entry for the cursor pagination change, including the deprecation date of offset paging.",
            "Onboarding doc: how to run the API and the SPA locally, including the seed command.",
            "Architecture diagram: request path from the SPA through the API to the worker. Keep it one page.",
            "ADR template: context, decision, consequences. New decisions get a number and a status.",
            "Code owners for the API modules and the SPA routes, so reviews hit the right people.",
            "PR checklist: tests, OpenAPI updated, no new warnings, screenshot for UI changes.",
            "Release cadence: weekly train, freeze on Thursday, hotfix path documented for Fridays.",
            "Staging environment: refresh anonymized fixtures nightly; never copy production payloads.",
            "Load test plan: read-heavy mix, target the document list, record p95 against the SLO.",
            "Cache headers on the public branding assets; the API itself stays uncached.",
            "Compression on JSON responses over a kilobyte; measure CPU before enabling it everywhere.",
            "Worker concurrency: cap the PDF preview jobs per tenant so one customer cannot fill the queue.",
            "Backpressure: when the preview queue is full, return 429 with a retry-after hint.",
            "Dead letter the preview job after three failures and surface it on the admin queue page.",
            "Clock skew: document timestamps are UTC; the UI formats them in the viewer's zone.",
            "Locale: the SPA ships English first; string extraction can land after the editor work.",
            "Browser support: last two versions of the major desktop browsers; no IE.",
            "Bundle budget: the main route stays under the current kilobyte cap; fail CI if it regresses.",
            "Source maps uploaded to the error tracker, stripped from the public asset host.",
        )
    ],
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
