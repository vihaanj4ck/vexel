# Security model

Memora is a FastAPI backend (`build_memora_context_management_system/backend`) and a Next.js frontend (`frontend/`). It has **no user accounts**: access to a session is controlled by an unguessable per-session token. It is hardened for a single-instance deployment behind HTTPS. It is **not** a multi-tenant public SaaS, and nothing here is a certification or audit.

## Environments

`MEMORA_ENV` is `development` (default) or `production`; any other value stops startup.

| | development | production |
|---|---|---|
| `/docs`, `/redoc`, `/openapi.json` | on | off (404) |
| `MEMORA_CORS_ORIGINS` | localhost default | **required**, exact `https://` origins (no `*`, no paths) |
| `/v1/demo/run`, `/v1/benchmarks/run` | on | **off** unless `MEMORA_ENABLE_DEMO` / `MEMORA_ENABLE_BENCHMARKS=true` |
| Demo / benchmark caps (steps, repeats) | model maxima (10) | 3 (configurable, never above 10) |
| Rate limiting | on (can be disabled) | on (cannot be disabled) |
| Gemini main request without `api_key` | falls back to server key (local convenience) | rejected (`api_key_required`) |
| `Strict-Transport-Security` | not sent | sent |

Startup fails fast on invalid production settings rather than silently running open.

## Keys and who pays

- **Server `GEMINI_API_KEY` / `GOOGLE_API_KEY`** never leave the backend. They are never returned, logged, stored in events, or placed in any `NEXT_PUBLIC_*` variable.
- **Demo / Ollama requests:** the main model is local Ollama. The server Gemini key may be used by the ROI-gated **analyzer only**; the existing ROI gate and `MEMORA_MAX_ANALYZER_CALLS` limit still apply.
- **BYOK (Gemini):** the caller's `api_key` is used for **both** the main Gemini request and the Memora analyzer. The server key is not used. In production a Gemini request without `api_key` is refused, so callers cannot spend the server key on a main model.
- A BYOK key travels in the request body over HTTPS, lives in server memory for the request, is excluded from response serialization, and is redacted from stored events, metrics and logs. Keep it out of URLs and browser storage (the Memora UI keeps it in component state only).
- **Model allowlists.** `main_model` is checked against an allowlist before any provider is contacted. Gemini default: `gemini-3.8-flash`, `gemini-3-flash-preview` (Flash-Lite is refused as a main model). Ollama default: the configured `OLLAMA_LLM_MODEL`. Extend with `MEMORA_GEMINI_ALLOWED_MODELS` / `MEMORA_OLLAMA_ALLOWED_MODELS` (comma separated). A disallowed model returns `422 model_not_allowed` with no provider call.
- The application **cannot enforce a Google billing cap**. Set a budget/quota on the Google Cloud project that owns the server key.

## Sessions

`POST /v1/sessions` returns a server-generated UUID and a 256-bit `session_token`; only its SHA-256 hash is stored and compared in constant time. `X-Session-Token` is required for session, event, metric, restore and chat endpoints. Unknown and wrong-token sessions return the same 404. Session ids are validated as UUIDs **before** any storage lookup, so malformed ids cannot reach (or degrade) persistence. Never publish a token. `POST /v1/sessions` itself is unauthenticated but rate limited and capped (`MEMORA_MAX_SESSIONS`).

## Abuse and resource protection (in-process)

All limits are env-configured (see `.env.example`) and apply per process:

- **Request size:** bodies over 256 KiB (`MEMORA_MAX_REQUEST_BYTES`) get `413`, by `Content-Length` and by counting streamed/chunked bytes without buffering the whole body.
- **Rate limits** per client IP, separate buckets, `429` with `Retry-After`: chat 30/60 s, sessions 20/60 s, demo 3/300 s, benchmark 2/600 s, health 120/60 s, other reads 120/60 s.
- **Heavy runs:** demo/benchmark runs are serialized by `MEMORA_MAX_CONCURRENT_HEAVY_RUNS` (default 1); an extra concurrent run gets `429 busy`.
- **Memory:** `MEMORA_MAX_SESSIONS` (500), idle `MEMORA_SESSION_TTL_SECONDS` (6 h), `MEMORA_MAX_EVENTS_PER_SESSION` (5000), `MEMORA_MAX_METRICS_PER_SESSION` (1000). Persisted sessions evicted from memory reload from Supabase on next authenticated access; non-persisted ones are lost, as on restart.
- **Client IP:** Memora does **not** parse `X-Forwarded-For` itself. Behind a reverse proxy, run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy IP>` so the client address is only trusted from your proxy. Without that, every request appears to come from the proxy and shares one bucket.
- **Limits of in-process control:** state is per process and resets on restart; it is not shared between instances and is not DDoS protection. For internet exposure put a reverse proxy or API gateway in front enforcing TLS, request size, connection and rate limits (see [DEPLOYMENT.md](DEPLOYMENT.md)).

## Response hardening

API responses carry `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, a restrictive `Permissions-Policy`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` and `Cache-Control: no-store` (on `/v1/*`); production adds `Strict-Transport-Security`. The Next.js app sets its own CSP, nosniff, referrer, permissions headers (and HSTS in production builds) from `frontend/next.config.ts`. Its script policy needs `'unsafe-inline'` because Next.js inline bootstrap scripts are not nonce-protected here. HSTS is meaningless without real HTTPS and is ignored by browsers over plain HTTP. Run uvicorn with `--no-server-header`.

Errors are generic JSON (`{"error": ...}`): no tracebacks, keys, paths, environment values or database details. Validation errors do not echo submitted values.

CORS is an allowlist for browsers, not authentication. Credentials are never allowed (`allow_credentials=False`), methods are `GET`/`POST`, headers are `Content-Type` and `X-Session-Token`. The API uses no cookies, so cookie-CSRF protections do not apply.

## Content, logging and failure behavior

Inputs bound item ids/content/count. The optimizer preserves protected roles, constraints, errors and paths and redacts recognized secret patterns (including `AIza…`, `AQ.…`, `sk-…`, `sb_secret_…`, bearer tokens and `KEY=value` assignments). An eligible analyzer receives truncated redacted candidates; its decisions must cover every id exactly once and KEEP protected items; invalid decisions or provider errors cause redacted keep-all. These are regex/validation defenses, **not complete DLP or prompt-injection protection**.

By default the final context goes to local Ollama and stays on the machine. For BYOK Gemini, and whenever the ROI policy invokes the analyzer, redacted context is sent to Google; do not send material that must not leave your trust boundary. Gemini calls can incur charges.

Decision events contain sanitized original items, hashed references, action/reason, token counts and timestamps. `GET /v1/sessions/{id}/events/{event_id}/restore` is token-checked and returns only the sanitized original item for COMPRESS/DROP events. The logging filter redacts recognized credentials and suppresses exception traces; request bodies are never logged. Sanitization is best effort: inspect proxy, SDK and host logs separately and restrict access to them.

Provider failures are categorized (missing key, empty response, timeout, model not found, authentication, rate limit, unavailable) and never become fabricated answers. Chat can return HTTP 200 with `answer: null` and `provider_status: failed:*`; callers must inspect the status. Local reasoning models such as `gpt-oss` on Ollama can return an empty visible answer; Memora reports that as `empty_response` rather than inventing text.

## Supabase

`SUPABASE_URL` and `SUPABASE_SECRET_KEY` are **server-side only**. The secret key is a service-role credential that bypasses RLS; it must never reach the browser, `NEXT_PUBLIC_*`, logs or events. The migration (`supabase/migrations/20260301000000_memora_initial.sql.txt`) enables RLS on all six tables with no `anon`/`authenticated` policies and grants access only to `service_role`. Verify the live grants and policies in your own project after applying it. A read-only check of the project used during development (2026-10-04) found RLS enabled on all six tables, zero policies, and privileges granted only to `service_role` (none to `anon`, `authenticated` or `PUBLIC`); Supabase's advisor reports only the expected INFO "RLS enabled, no policy". That is a point-in-time observation of one project, not a guarantee for yours.

Persistence status is process-wide. A database rejecting one row's data does not disable persistence; a real outage does, is reported by `/v1/health`, and is re-checked automatically every `MEMORA_PERSISTENCE_RETRY_SECONDS`.

## Repository hygiene

`.env` and `.env.*` are git-ignored (except `.env.example`); generated E2E reports/console logs are ignored because they can contain local session tokens. If this folder is turned into a git repository, scan history for previously committed secrets before publishing, and rotate any key that may ever have been shared. Rotate keys immediately if one is exposed.

## Before exposing to the internet

HTTPS termination, a reverse proxy/gateway with its own limits, `MEMORA_ENV=production` with explicit CORS, a provider-side spending cap, restricted log access, a verified Supabase RLS state and a restart/persistence test. Accounts and per-user authorization are intentionally absent; add them before offering Memora as a multi-user service. No completed production deployment is claimed.
