# Memora — current implementation

Memora is a safety-first context optimization layer for LLM chat. It consists of a **FastAPI backend** (`build_memora_context_management_system/backend`) and a **Next.js frontend** (`frontend/`, at the repository root) that talks to the backend over HTTP. Session data is persisted to **Supabase/Postgres** when configured, with a per-process memory fallback.

## Try it locally

From the repository root:

1. Backend: `python -m pip install -r build_memora_context_management_system/backend/requirements.txt`, then `uvicorn build_memora_context_management_system.backend.api:api`. The API exposes `/docs` (development only) and `/v1/health`.
2. Ollama (default main LLM): pull `gpt-oss:20b` and start Ollama with a large context window, e.g. `OLLAMA_CONTEXT_LENGTH=32768`. The 4096-token default silently truncates longer conversations (see [DEPLOYMENT.md](DEPLOYMENT.md)).
3. Frontend: `cd frontend && npm install && npm run dev` (http://localhost:3000; `NEXT_PUBLIC_MEMORA_API_URL` defaults to `http://127.0.0.1:8000`).
4. Tests: install `build_memora_context_management_system/backend/requirements-test.txt` and run `pytest build_memora_context_management_system/backend/tests`. The suite uses fakes and never connects to the configured Supabase project.

| Frontend route | Functionality |
| --- | --- |
| `/` | Product overview. |
| `/demo` | Chat on the server's default main LLM (local Ollama by default, no user key), with the optimizer, savings panels and an optional provider baseline comparison. |
| `/byok` | Chat with your own key: Gemini (key required) or local Ollama (no key). The key is kept only in page state and sent in the request body. |
| `/try` | Redirects to `/`. |

## Request flow (`POST /v1/chat/completions`)

1. Session token and provider/model validation (model allowlist; Groq and other providers are rejected).
2. Optional baseline: the unoptimized items are sent to the main LLM for a provider-reported comparison.
3. **Optimizer**: KEEP/COMPRESS/DROP with protected roles and patterns; the Gemini analyzer runs only when the ROI gate allows it.
4. **Progress Memory** (experimental, internal flag `PROGRESS_MEMORY_ENABLED`, default **off**; no user-facing toggle): a gated analyzer maintains durable project state and may inject a short `PROJECT MEMORY` system item. Failures never block the request.
5. **Main LLM** call: Ollama (`gpt-oss:20b`) by default; Gemini (`gemini-3.8-flash`) when selected. In production, Gemini main requests require the caller's own key.
6. Telemetry: main usage, optimizer savings and analyzer usage, and Progress Memory analyzer usage are reported separately; injected memory tokens are never counted as optimizer savings.

Deterministic counts are local `tiktoken` estimates, **not** provider usage. Prices are never inferred: USD estimates require explicitly configured prices for each role. No benchmark result is hardcoded.

## Persistence

The connected Supabase project has the six Memora tables (`profiles`, `sessions`, `session_events`, `session_metrics`, `benchmark_runs`, `benchmark_tasks`) with RLS enabled and no anon/authenticated policies, so only the server's service-role key can access them. The schema source is `build_memora_context_management_system/supabase/migrations/20260301000000_memora_initial.sql.txt`. Progress Memory state is in-process only and is not persisted. `/v1/health` reports persistence status separately from `status: ok`.

## Legacy

The root `requirements.txt`, `rxconfig.py`, `reflex.lock/` and the package's `components/`, `states/` and `build_memora_context_management_system.py` belong to an earlier Reflex prototype. They are not used by the FastAPI backend or the Next.js frontend and are not part of the release.

Read [SETUP.md](SETUP.md) for environment variables, [DEPLOYMENT.md](DEPLOYMENT.md) for deployment, [ARCHITECTURE.md](ARCHITECTURE.md) for behavior, [SECURITY.md](SECURITY.md) for trust boundaries, [BENCHMARKING.md](BENCHMARKING.md) for measurement definitions, [LIVE_BENCHMARK.md](LIVE_BENCHMARK.md) for historical live attempts, and [backend/README.md](backend/README.md) for API details.
