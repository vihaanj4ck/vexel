# Deployment guide

**This is guidance, not a record of a completed production deployment.** Memora is a FastAPI backend plus a Next.js frontend, built for a single backend instance behind HTTPS. See [SECURITY.md](SECURITY.md) for the security model.

## Local development

```sh
# backend (repo root)
pip install -r build_memora_context_management_system/backend/requirements.txt \
    -c build_memora_context_management_system/backend/constraints.txt
uvicorn build_memora_context_management_system.backend.api:api --host 127.0.0.1 --port 8000
# frontend
cd frontend && npm install && npm run dev      # http://localhost:3000
```

Defaults need no extra settings: `MEMORA_ENV=development`, Ollama (`gpt-oss:20b`) as main model, Gemini analyzer if `GEMINI_API_KEY` is set, localhost CORS, `/docs` enabled. Copy `.env.example` to `.env` for local secrets. The frontend reads `NEXT_PUBLIC_MEMORA_API_URL` (default `http://127.0.0.1:8000`); that value is public, so it must never hold a secret.

**Ollama context window.** Ollama defaults to a 4096-token context, and its OpenAI-compatible `/v1` endpoint (which Memora uses) cannot raise it per request. Longer conversations are then silently truncated by Ollama: usage reports far fewer prompt tokens than Memora sent, and `gpt-oss` frequently spends all 512 output tokens on hidden reasoning, giving `empty_response`. Start the Ollama server with a larger window, e.g. `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` (on Windows set it as a user environment variable and restart the Ollama app).

## Production checklist

1. **Backend env (server-side only)**

   ```
   MEMORA_ENV=production
   MEMORA_CORS_ORIGINS=https://app.example.com      # exact frontend origin(s)
   SUPABASE_URL=...  SUPABASE_SECRET_KEY=...        # service-role key, backend only
   GEMINI_API_KEY=...                               # analyzer for demo/Ollama only
   ```

   Startup fails if CORS is missing/invalid or if rate limiting is disabled in production. Demo and benchmark endpoints are off; enable deliberately with `MEMORA_ENABLE_DEMO=true` / `MEMORA_ENABLE_BENCHMARKS=true` (strict caps then apply: see `.env.example`). Gemini chat requests must carry the caller's own `api_key`.
2. **Run a single worker** behind the proxy (see below). Rate limits, session bounds and heavy-run serialization are per process; multiple workers or instances multiply them and do not share session memory (persisted sessions reload from Supabase).

   ```sh
   uvicorn build_memora_context_management_system.backend.api:api \
     --host 127.0.0.1 --port 8000 --workers 1 \
     --proxy-headers --forwarded-allow-ips=127.0.0.1 --no-server-header
   ```

3. **Frontend:** `NEXT_PUBLIC_MEMORA_API_URL=https://api.example.com npm run build && npm run start`. The URL is baked in at build time and also added to the CSP `connect-src`.
4. **Reverse proxy / gateway (strongly recommended).** Terminate TLS, redirect HTTP to HTTPS, and enforce request size, connection and rate limits in front of both apps. Set `X-Forwarded-For` from the real client address and trust only your proxy via `--forwarded-allow-ips`. Without trusted proxy headers all clients share the proxy's IP bucket. The in-app limiter is a backstop, not a substitute.
5. **HTTPS is required.** BYOK keys and session tokens travel in requests. The app sends HSTS in production but cannot provide TLS itself; local development stays on plain HTTP and never sends HSTS.
6. **Provider spend.** Memora limits calls (ROI gate, analyzer call cap, rate limits, caps on demo/benchmark) but cannot cap your Google bill. Set a budget and quota on the Google Cloud project.
7. **Logs:** the app redacts known credential formats and never logs request bodies, but the proxy and host may. Restrict access to them.

## Settings reference

Allowlists, rate limits, resource bounds and demo/benchmark caps are all documented in `.env.example`. In summary: `MEMORA_GEMINI_ALLOWED_MODELS`, `MEMORA_OLLAMA_ALLOWED_MODELS`, `MEMORA_RATE_LIMIT_{CHAT,SESSIONS,DEMO,BENCHMARK,HEALTH,READ}` (`requests/seconds`), `MEMORA_MAX_REQUEST_BYTES`, `MEMORA_MAX_SESSIONS`, `MEMORA_SESSION_TTL_SECONDS`, `MEMORA_MAX_EVENTS_PER_SESSION`, `MEMORA_MAX_METRICS_PER_SESSION`, `MEMORA_ENABLE_DEMO`, `MEMORA_ENABLE_BENCHMARKS`, `MEMORA_DEMO_MAX_STEPS`, `MEMORA_BENCHMARK_MAX_REPEATS`, `MEMORA_BENCHMARK_MAX_STEPS`, `MEMORA_MAX_CONCURRENT_HEAVY_RUNS`.

## Supabase schema and durability

The six-table migration is `build_memora_context_management_system/supabase/migrations/20260301000000_memora_initial.sql.txt` (rename to `.sql` for the Supabase CLI, or paste into the SQL Editor). It enables RLS with no client policies and grants only `service_role`. After applying it to your project: check `GET /v1/health` (`persistence` must be `available`; `status: ok` alone does not prove it), then create a session, write events/metrics, restart the backend and read them back with the original token. Confirm table RLS and grants in the Supabase dashboard. The repository cannot verify your live project's state.

Without Supabase the backend runs with process-local memory only: data is lost on restart and not shared between instances.
