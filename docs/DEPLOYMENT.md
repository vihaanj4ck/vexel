# Deployment guide

**This is guidance, not a record of a completed production deployment.** Vexel is a FastAPI backend plus a Next.js frontend, built for a single backend instance behind HTTPS. See [SECURITY.md](SECURITY.md) for the security model.

## Local development

```sh
# backend (repo root)
pip install -r backend/requirements.txt \
    -c backend/constraints.txt
uvicorn backend.api:api --host 127.0.0.1 --port 8000
# frontend
cd frontend && npm install && npm run dev      # http://localhost:3000
```

Defaults need no extra settings: `VEXEL_ENV=development`, Ollama (`gpt-oss:20b`) as main model, Gemini analyzer if `GEMINI_API_KEY` is set, localhost CORS, `/docs` enabled. Copy `.env.example` to `.env` for local secrets. The frontend reads `NEXT_PUBLIC_VEXEL_API_URL` (default `http://127.0.0.1:8000`); that value is public, so it must never hold a secret.

**Ollama context window.** Ollama defaults to a 4096-token context, and its OpenAI-compatible `/v1` endpoint (which Vexel uses) cannot raise it per request. Longer conversations are then silently truncated by Ollama: usage reports far fewer prompt tokens than Vexel sent, and `gpt-oss` frequently spends all 512 output tokens on hidden reasoning, giving `empty_response`. Start the Ollama server with a larger window, e.g. `OLLAMA_CONTEXT_LENGTH=32768 ollama serve` (on Windows set it as a user environment variable and restart the Ollama app).

## Production checklist

1. **Backend env (server-side only)**

   ```
   VEXEL_ENV=production
   VEXEL_CORS_ORIGINS=https://app.example.com      # exact frontend origin(s)
   SUPABASE_URL=...  SUPABASE_SECRET_KEY=...        # service-role key, backend only
   GEMINI_API_KEY=...                               # analyzer for demo/Ollama only
   ```

   Startup fails if CORS is missing/invalid or if rate limiting is disabled in production. Demo and benchmark endpoints are off; enable deliberately with `VEXEL_ENABLE_DEMO=true` / `VEXEL_ENABLE_BENCHMARKS=true` (strict caps then apply: see `.env.example`). Gemini chat requests must carry the caller's own `api_key`.
2. **Run a single worker** behind the proxy (see below). Rate limits, session bounds and heavy-run serialization are per process; multiple workers or instances multiply them and do not share session memory (persisted sessions reload from Supabase).

   Your own reverse proxy on the same host:

   ```sh
   uvicorn backend.api:api \
     --host 127.0.0.1 --port 8000 --workers 1 \
     --proxy-headers --forwarded-allow-ips=127.0.0.1 --no-server-header
   ```

   Render (or a similar platform whose load balancer reaches the app over a private network and sets `X-Forwarded-For`):

   ```sh
   uvicorn backend.api:api \
     --host 0.0.0.0 --port $PORT --workers 1 \
     --proxy-headers --forwarded-allow-ips='10.0.0.0/8,172.16.0.0/12,192.168.0.0/16' \
     --no-server-header
   ```

   With a list of trusted networks, uvicorn walks `X-Forwarded-For` from the right and uses the first address that is not trusted: the client as seen by the platform's proxy. Entries a client puts in the header itself sit further left and are ignored. **Never use `--forwarded-allow-ips='*'`:** uvicorn then takes the left-most entry, which the client controls, so any caller can pick a fresh rate-limit bucket per request. Confirm the proxy's peer address in your platform's logs and narrow the list if you can. This is the one production command; [SETUP.md](SETUP.md) points here.

3. **Frontend:** `NEXT_PUBLIC_VEXEL_API_URL=https://api.example.com npm run build && npm run start`. The URL is baked in at build time and also added to the CSP `connect-src`.
4. **Reverse proxy / gateway (strongly recommended).** Terminate TLS, redirect HTTP to HTTPS, and enforce request size, connection and rate limits in front of both apps. Set `X-Forwarded-For` from the real client address and trust only your proxy via `--forwarded-allow-ips`. Without trusted proxy headers all clients share the proxy's IP bucket. The in-app limiter is a backstop, not a substitute.
5. **HTTPS is required.** BYOK keys and session tokens travel in requests. The app sends HSTS in production but cannot provide TLS itself; local development stays on plain HTTP and never sends HSTS.
6. **Provider spend.** Vexel limits calls (ROI gate, analyzer call cap, rate limits, caps on demo/benchmark) but cannot cap your Google bill. Set a budget and quota on the Google Cloud project.
7. **Logs:** the app redacts known credential formats and never logs request bodies, but the proxy and host may. Restrict access to them.

## Settings reference

Allowlists, rate limits, resource bounds and demo/benchmark caps are all documented in `.env.example`. In summary: `VEXEL_GEMINI_ALLOWED_MODELS`, `VEXEL_OLLAMA_ALLOWED_MODELS`, `VEXEL_RATE_LIMIT_{CHAT,SESSIONS,DEMO,BENCHMARK,HEALTH,DETECT,PRUNE,READ}` (`requests/seconds`; `PRUNE` is for the keyless `POST /v1/prune`, default `30/60`), `VEXEL_MAX_REQUEST_BYTES`, `VEXEL_MAX_SESSIONS`, `VEXEL_SESSION_TTL_SECONDS`, `VEXEL_MAX_EVENTS_PER_SESSION`, `VEXEL_MAX_METRICS_PER_SESSION`, `VEXEL_ENABLE_DEMO`, `VEXEL_ENABLE_BENCHMARKS`, `VEXEL_DEMO_MAX_STEPS`, `VEXEL_BENCHMARK_MAX_REPEATS`, `VEXEL_BENCHMARK_MAX_STEPS`, `VEXEL_MAX_CONCURRENT_HEAVY_RUNS`, and for outbound provider/probe/custom-endpoint calls `VEXEL_OUTBOUND_WORKERS` (own thread pool, default 8), `VEXEL_UPSTREAM_DEADLINE_MS` (wall-clock cap per call including retries, default 120000) and `VEXEL_UPSTREAM_MAX_BYTES` (response body cap, default 8 MiB).

## Supabase schema and durability

The six-table migration is `supabase/migrations/20260301000000_vexel_initial.sql.txt` (rename to `.sql` for the Supabase CLI, or paste into the SQL Editor). It enables RLS with no client policies and grants only `service_role`. After applying it to your project: check `GET /v1/health` (`persistence` must be `available`; `status: ok` alone does not prove it), then create a session, write events/metrics, restart the backend and read them back with the original token. Confirm table RLS and grants in the Supabase dashboard. The repository cannot verify your live project's state.

Without Supabase the backend runs with process-local memory only: data is lost on restart and not shared between instances.
