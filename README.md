
# Vexel

**Cache-Aware LLM Context Optimization Engine & Local Proxy**

Vexel reduces token bloat, latency, and API spend in extended LLM coding and agent workflows without breaking provider prefix caches or dropping critical error context.

- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app)
- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.2.0`)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## Why Vexel?

Long multi-turn coding sessions accumulate duplicate stack traces, verbose build logs, and redundant file reads. Naive context truncation breaks provider-side KV/prefix caching—forcing full-price re-prefill on every turn—or collapses distinct stack traces that differ by a single line number.

Vexel solves this with a deterministic, sub-millisecond triage pipeline (`Keep` / `Compress` / `Drop`) built around three core invariants:

1. **Immutable Prefix Partitioning:** Leading `system` / `developer` prompts and pinned constraints are never mutated or dropped, keeping provider prefix caches intact byte-for-byte.
2. **Cache-Aware Epoch Gating:** Compaction boundaries advance only when the mutable conversation tail crosses a configurable token epoch (`VEXEL_EPOCH_TOKEN_THRESHOLD`, defaulting to `500` in `vexel proxy`), avoiding per-turn cache invalidation.
3. **Structural-Anchor Signature Deduplication:** Extracts and hashes unmasked `file:line` frames, exception types/messages, and code bodies while bypassing fuzzy matching on short turns (`< 40` tokens)—collapsing noisy retries while preserving distinct failure traces.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         Developer / Agent Loop                       │
│         (Cursor, Claude Code, OpenAI SDK, Terminal Pipes)            │
└───────────────────┬──────────────────────────────┬───────────────────┘
                    │                              │
          OpenAI-Compatible HTTP             Direct CLI Pipe
                    ▼                              ▼
┌───────────────────────────────────┐  ┌───────────────────────────────┐
│   vexel proxy (127.0.0.1:4000)    │  │   vexel prune / vexel wrap    │
│  • Starlette + Uvicorn + httpx    │  │  • Zero-dependency argparse   │
│  • Strict header allowlist        │  │  • Local offline execution    │
│  • OpenAI tool_calls stubbing     │  │  • 0.02–0.10 ms warm prune    │
└───────────────────┬───────────────┘  └───────────────────────────────┘
                    │
                    ▼
┌──────────────────────────────────────────────────────────────────────┐
│                   Deterministic Pruning Engine                       │
│  1. Immutable Prefix Zone (system / developer / constraints)         │
│  2. Epoch-Gated Mutable Tail (epoch_token_threshold)                 │
│  3. Structural-Anchor Signature Deduplication + Short-Turn Bypass    │
└───────────────────┬──────────────────────────────────────────────────┘
                    │
      ┌─────────────┴─────────────┐
      ▼                           ▼
┌───────────┐             ┌────────────────────────────────────────────┐
│ Upstream  │             │        Full-Stack Web Workspace            │
│ LLM API   │             │  • Next.js / TypeScript UI (Vercel)        │
│ (OpenAI,  │             │  • Non-blocking FastAPI Backend (Render)   │
│ OpenRouter│             │  • /demo Live Prune + stateless /byok      │
│ Ollama)   │             │  • Optional Supabase telemetry persistence  │
└───────────┘             └────────────────────────────────────────────┘

```

---

## Benchmarks

Evaluated across 10 multi-turn coding and debugging traces (`benchmarks/traces/`) replayed as an agent loop (200 requests total), simulating provider prefix caching where longest unchanged prefixes are billed at 25%:

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 74,647 Vexel (**41.0%** reduction) |
| **Constraint retention** | **100%** (30 / 30 pinned constraints retained) |
| **Estimated input cost** | 416,058 → 318,941 token-equivalents (**23.3%** net savings) |
| **Prune latency (200 requests)** | Median **0.27 ms**, p95 **1.26 ms** |

*Note: Metrics are measured offline on synthetic multi-turn traces using an approximate token counter applied identically to both baselines.*

### Reproduce Locally

```bash
python benchmarks/run_benchmark.py

```

---

## Quick Start (`vexel-cli`)

### 1. Install

Install the zero-dependency CLI, or include the `[proxy]` extra for the local OpenAI-compatible proxy:

```bash
# With uv (recommended)
uv tool install "vexel-cli[proxy]"

# Or with pip
pip install "vexel-cli[proxy]"

```

### 2. Run the Local OpenAI-Compatible Proxy

Start `vexel proxy` on `127.0.0.1:4000` pointing to OpenAI, OpenRouter, Groq, or a local Ollama server:

```bash
vexel proxy --port 4000 --target [https://api.openai.com/v1](https://api.openai.com/v1)

```

Point any OpenAI-compatible client or IDE to `http://127.0.0.1:4000/v1`:

```bash
export OPENAI_BASE_URL="[http://127.0.0.1:4000/v1](http://127.0.0.1:4000/v1)"

```

Each request logs a single clean telemetry line without ever logging or persisting API keys:

```text
vexel  3,655 -> 315 tok (91.4% saved, -3,340)  prune 0.07 ms  cache_safe=yes  stream -> 200

```

### 3. CLI Commands

| Command | Description |
| --- | --- |
| `vexel proxy` | Start local OpenAI-compatible pruning proxy (`--port`, `--target`, `--epoch-threshold`, `--recency-tail`) |
| `vexel prune` | Prune raw text, JSON message arrays, or chat payloads offline (`--mode`, `--epoch-threshold`, `--recency-tail`) |
| `vexel wrap` | Wrap a command and prune verbose stdout/stderr before passing to an LLM |
| `vexel install` | Install Vexel context hooks into Cursor or Claude Code (`--global` or project-local) |

```bash
# Prune a JSON chat payload or log file offline
cat conversation.json | vexel prune --epoch-threshold 500

```

---

## Self-Hosting (Backend & Frontend)

### Backend (`build_memora_context_management_system/backend`)

```bash
pip install -r build_memora_context_management_system/backend/requirements.txt
uvicorn build_memora_context_management_system.backend.api:api --host 0.0.0.0 --port 8000

```

**Key Environment Variables:**

| Variable | Description | Default |
| --- | --- | --- |
| `VEXEL_EPOCH_TOKEN_THRESHOLD` | Token growth boundary before compacting mutable tail (`0` = every turn) | `0` |
| `VEXEL_CORS_ORIGINS` | Comma-separated allowed frontend origins | `*` |
| `SUPABASE_URL` | Optional Supabase project URL for session telemetry | Unset |
| `SUPABASE_SECRET_KEY` | Optional Supabase service role key | Unset |

**Core Endpoints:**

* `GET /v1/health` — Fast health check with bounded persistence probe (`<= 1s`)
* `POST /v1/prune` — Stateless, keyless deterministic pruning endpoint for live inspection
* `POST /v1/chat/completions` — Full context-managed chat completion with BYOK header forwarding (keys are used in-memory for a single request and never logged or stored)

### Frontend (`frontend`)

```bash
cd frontend
npm ci
npm run dev

```

Set `NEXT_PUBLIC_VEXEL_API_URL` to your FastAPI backend URL (e.g., `http://localhost:8000`).

---

## Testing & CI

All 539 backend and CLI tests, offline benchmarks, and the Next.js production build run automatically on every push and pull request to `main` via `.github/workflows/ci.yml`:

```bash
# Run backend and CLI test suites
python -m pytest build_memora_context_management_system/backend/tests cli/tests -q

# Run offline benchmark suite
python benchmarks/run_benchmark.py

# Build frontend
cd frontend && npm run build

```

---

## License

MIT

```

```
