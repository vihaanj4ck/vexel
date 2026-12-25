# Security model

Vexel is a FastAPI backend (`backend`) and a Next.js frontend (`frontend/`). It has **no user accounts**: access to a session is controlled by an unguessable per-session token. It is hardened for a single-instance deployment behind HTTPS. It is **not** a multi-tenant public SaaS, and nothing here is a certification or audit.

## Environments

`VEXEL_ENV` is `development` (default) or `production`; any other value stops startup.

| | development | production |
|---|---|---|
| `/docs`, `/redoc`, `/openapi.json` | on | off (404) |
| `VEXEL_CORS_ORIGINS` | localhost default | **required**, exact `https://` origins (no `*`, no paths) |
| `/v1/demo/run`, `/v1/benchmarks/run` | on | **off** unless `VEXEL_ENABLE_DEMO` / `VEXEL_ENABLE_BENCHMARKS=true` |
| Demo / benchmark caps (steps, repeats) | model maxima (10) | 3 (configurable, never above 10) |
| Rate limiting | on (can be disabled) | on (cannot be disabled) |
| Gemini main request without `api_key` | falls back to server key (local convenience) | rejected (`api_key_required`) |
| `Strict-Transport-Security` | not sent | sent |

Startup fails fast on invalid production settings rather than silently running open.

## Keys and who pays

- **Server `GEMINI_API_KEY` / `GOOGLE_API_KEY`** never leave the backend. They are never returned, logged, stored in events, or placed in any `NEXT_PUBLIC_*` variable.
- **Demo / Ollama requests:** the main model is local Ollama. The server Gemini key may be used by the ROI-gated **analyzer only**; the existing ROI gate and `VEXEL_MAX_ANALYZER_CALLS` limit still apply.
- **BYOK (Gemini):** the caller's `api_key` is used for **both** the main Gemini request and the Vexel analyzer. The server key is not used. In production a Gemini request without `api_key` is refused, so callers cannot spend the server key on a main model.
- A BYOK key travels in the request body over HTTPS, lives in server memory for the request, is excluded from response serialization, and is redacted from stored events, metrics and logs. Keep it out of URLs and browser storage (the Vexel UI keeps it in component state only).
- **Model allowlists.** `main_model` is checked against an allowlist before any provider is contacted. Gemini default: `gemini-3.5-flash-lite`, `gemini-3.6-flash`, `gemini-3.8-flash`, `gemini-4-hydrogen`, `gemini-4-neon`, `gemini-4-carbon` (BYOK default is the first). Request bodies are capped at 2 MB (`VEXEL_MAX_REQUEST_BYTES`). Ollama default: the configured `OLLAMA_LLM_MODEL`. Extend with `VEXEL_GEMINI_ALLOWED_MODELS` / `VEXEL_OLLAMA_ALLOWED_MODELS` (comma separated). A disallowed model returns `422 model_not_allowed` with no provider call.
- The application **cannot enforce a Google billing cap**. Set a budget/quota on the Google Cloud project that owns the server key.

## Sessions

`POST /v1/sessions` returns a server-generated UUID and a 256-bit `session_token`; only its SHA-256 hash is stored and compared in constant time. `X-Session-Token` is required for session, event, metric, restore and chat endpoints. Unknown and wrong-token sessions return the same 404. Session ids are validated as UUIDs **before** any storage lookup, so malformed ids cannot reach (or degrade) persistence. Never publish a token. `POST /v1/sessions` itself is unauthenticated but rate limited and capped (`VEXEL_MAX_SESSIONS`).

## Abuse and resource protection (in-process)

All limits are env-configured (see `.env.example`) and apply per process:

- **Request size:** bodies over 2 MB (2,097,152 bytes, `VEXEL_MAX_REQUEST_BYTES`) get `413`, by `Content-Length` and by counting streamed/chunked bytes without buffering the whole body. `/v1/prune` also refuses (`422`) more than 1,000,000 bytes of item text in total, whatever that variable is set to; its processing time grows linearly with the text.
- **Rate limits** per client IP, separate buckets, `429` with `Retry-After`: chat 30/60 s, sessions 20/60 s, demo 3/300 s, benchmark 2/600 s, prune 30/60 s (`POST /v1/prune`, `VEXEL_RATE_LIMIT_PRUNE`: it needs no key and no session, so this and the text cap are what bounds it), key detection 20/60 s, health 120/60 s, other reads 120/60 s.
- **Heavy runs:** demo/benchmark runs are serialized by `VEXEL_MAX_CONCURRENT_HEAVY_RUNS` (default 1); an extra concurrent run gets `429 busy`.
- **Memory:** `VEXEL_MAX_SESSIONS` (500), idle `VEXEL_SESSION_TTL_SECONDS` (6 h), `VEXEL_MAX_EVENTS_PER_SESSION` (5000), `VEXEL_MAX_METRICS_PER_SESSION` (1000). Persisted sessions evicted from memory reload from Supabase on next authenticated access; non-persisted ones are lost, as on restart.
- **Client IP:** Vexel does **not** parse `X-Forwarded-For` itself. Behind a reverse proxy, run uvicorn with `--proxy-headers --forwarded-allow-ips=<proxy IP or private CIDRs>` so the client address is only trusted from your proxy (the exact commands for a same-host proxy and for Render are in [DEPLOYMENT.md](DEPLOYMENT.md)). Never use `'*'`: uvicorn then trusts the left-most, client-written `X-Forwarded-For` entry. Without proxy headers, every request appears to come from the proxy and shares one bucket.
- **Limiter memory:** the limiter tracks at most 10,000 client keys in LRU order. Each request does constant work: idle keys are swept a couple at a time from the cold end and the least recently used key is evicted past the cap, so a flood of spoofed or distinct addresses cannot grow memory or make each request slower.
- **Outbound calls:** provider, key-probe and custom-endpoint requests run on their own thread pool (`VEXEL_OUTBOUND_WORKERS`, default 8), so a slow upstream cannot starve storage reads or `/v1/health`. Each call has a wall-clock deadline covering all retries and the body download (`VEXEL_UPSTREAM_DEADLINE_MS`, default 120 s) and a response size cap (`VEXEL_UPSTREAM_MAX_BYTES`, default 8 MiB; key probes 4 MiB and 10 s). A server dripping headers one byte at a time is still bounded only by the per-operation timeout.
- **Limits of in-process control:** state is per process and resets on restart; it is not shared between instances and is not DDoS protection. For internet exposure put a reverse proxy or API gateway in front enforcing TLS, request size, connection and rate limits (see [DEPLOYMENT.md](DEPLOYMENT.md)).

## Response hardening

API responses carry `X-Content-Type-Options: nosniff`, `Referrer-Policy: no-referrer`, a restrictive `Permissions-Policy`, `Content-Security-Policy: default-src 'none'; frame-ancestors 'none'` and `Cache-Control: no-store` (on `/v1/*`); production adds `Strict-Transport-Security`. The Next.js app sets its own CSP, nosniff, referrer, permissions headers (and HSTS in production builds) from `frontend/next.config.ts`. Its script policy needs `'unsafe-inline'` because Next.js inline bootstrap scripts are not nonce-protected here. HSTS is meaningless without real HTTPS and is ignored by browsers over plain HTTP. Run uvicorn with `--no-server-header`.

Errors are generic JSON (`{"error": ...}`): no tracebacks, keys, paths, environment values or database details. Validation errors do not echo submitted values.

CORS is an allowlist for browsers, not authentication. Credentials are never allowed (`allow_credentials=False`), methods are `GET`/`POST`, headers are `Content-Type` and `X-Session-Token`. The API uses no cookies, so cookie-CSRF protections do not apply.

## Content, logging and failure behavior

Inputs bound item ids/content/count. The optimizer preserves protected roles, constraints, errors and paths and redacts recognized secret patterns (including `AIza…`, `AQ.…`, `sk-…`, `sb_secret_…`, bearer tokens and `KEY=value` assignments). An eligible analyzer receives truncated redacted candidates; its decisions must cover every id exactly once and KEEP protected items; invalid decisions or provider errors cause redacted keep-all. These are regex/validation defenses, **not complete DLP or prompt-injection protection**.

By default the final context goes to local Ollama and stays on the machine. For BYOK Gemini, and whenever the ROI policy invokes the analyzer, redacted context is sent to Google; do not send material that must not leave your trust boundary. Gemini calls can incur charges.

Decision events contain sanitized original items, hashed references, action/reason, token counts and timestamps. `GET /v1/sessions/{id}/events/{event_id}/restore` is token-checked and returns only the sanitized original item for COMPRESS/DROP events. The logging filter redacts recognized credentials and suppresses exception traces; request bodies are never logged. Sanitization is best effort: inspect proxy, SDK and host logs separately and restrict access to them.

Provider failures are categorized (missing key, empty response, timeout, model not found, authentication, rate limit, unavailable) and never become fabricated answers. Chat can return HTTP 200 with `answer: null` and `provider_status: failed:*`; callers must inspect the status. Local reasoning models such as `gpt-oss` on Ollama can return an empty visible answer; Vexel reports that as `empty_response` rather than inventing text.

## Supabase

`SUPABASE_URL` and `SUPABASE_SECRET_KEY` are **server-side only**. The secret key is a service-role credential that bypasses RLS; it must never reach the browser, `NEXT_PUBLIC_*`, logs or events. The migration (`supabase/migrations/20260301000000_vexel_initial.sql.txt`) enables RLS on all six tables with no `anon`/`authenticated` policies and grants access only to `service_role`. Verify the live grants and policies in your own project after applying it. A read-only check of the project used during development (2026-10-04) found RLS enabled on all six tables, zero policies, and privileges granted only to `service_role` (none to `anon`, `authenticated` or `PUBLIC`); Supabase's advisor reports only the expected INFO "RLS enabled, no policy". That is a point-in-time observation of one project, not a guarantee for yours.

Persistence status is process-wide. A database rejecting one row's data does not disable persistence; a real outage does, is reported by `/v1/health`, and is re-checked automatically every `VEXEL_PERSISTENCE_RETRY_SECONDS`.

## Custom OpenAI-compatible endpoint (SSRF)

`provider: "custom"` lets a caller name their own endpoint (`base_url` + key + model), so the backend makes an outbound request to a caller-chosen URL. Controls (`backend/security.py`): `https://` only on port 443; no credentials, query or fragment; integer/hex/octal IP spellings rejected; the host is resolved and **every** returned address must be globally routable (loopback, link-local such as `169.254.169.254`, RFC1918, ULA, CGNAT, multicast and IPv4 wrapped in IPv6 are refused, as are the whole IPv4-compatible `::/96`, IPv4-mapped `::ffff:0:0/96`, IPv4-translated `::ffff:0:0:0/96`, local-use NAT64 `64:ff9b:1::/48` and deprecated site-local `fec0::/10` ranges, which Python's `is_global` reports as global); the connection is then pinned to a freshly re-verified address with the real hostname as Host/SNI (an IPv6 literal goes in brackets in `Host` and bare in SNI), so a DNS answer that changes between check and connect (DNS rebinding) cannot reach an internal address; redirects are never followed. Error messages never include the resolved address. The key is sent only as the `Authorization` header of that request and is never logged or stored. Model names for `custom` are shape-checked only, there is no server-side allowlist. Responses are capped in size and time like every outbound call (see the limiter and outbound bullets above).

## BYOK key detection

`POST /v1/providers/detect` sends a key to a vendor only when the format belongs to that vendor alone: a distinct prefix such as `AIza`, `AQ.`, `sk-ant-`, `sk-proj-`, `gsk_`, `sk-or-` or `xai-`. Shapes several vendors share (`sk-` + 32 hex, the legacy 48-character `sk-`, 64-character hex, UUIDs, bare 32- or 40-character alphanumerics) are never probed against a guessed vendor. The endpoint returns the candidate list and curated models with `valid: null`, and validates the key only after the user picks a vendor (`provider_override`). Probes do not follow redirects and are limited to 10 s and 4 MiB.

Chat comparison (`comparison_enabled`, an extra unoptimized baseline call that doubles provider spend) is off unless the request asks for it.

## Repository hygiene

`.env` and `.env.*` are git-ignored (except `.env.example`); generated E2E reports/console logs are ignored because they can contain local session tokens. Scan the git history of a fork or copy for committed secrets before publishing it. Rotate keys immediately if one is exposed.

## Before exposing to the internet

HTTPS termination, a reverse proxy/gateway with its own limits, `VEXEL_ENV=production` with explicit CORS, a provider-side spending cap, restricted log access, a verified Supabase RLS state and a restart/persistence test. Accounts and per-user authorization are intentionally absent; add them before offering Vexel as a multi-user service. No completed production deployment is claimed.
