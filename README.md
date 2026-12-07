
# Vexel

**Cache-Aware LLM Context Optimization Engine & Local Proxy**

Vexel reduces token bloat, latency, and API spend in extended LLM coding and agent workflows without breaking provider prefix caches or dropping critical error context.

- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app)
- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.3.0`)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## Why Vexel?

Long multi-turn coding sessions accumulate duplicate stack traces, verbose build logs, and redundant file reads. Naive context truncation breaks provider-side KV/prefix caching—forcing full-price re-prefill on every turn—or collapses distinct stack traces that differ by a single line number.

Vexel solves this with a deterministic, sub-millisecond triage pipeline (`KEEP` / `COMPRESS` / `DROP`) built around three core invariants:

1. **Immutable Prefix Partitioning:** Leading `system` / `developer` prompts and pinned constraints are never mutated or dropped, keeping provider prefix caches intact byte-for-byte.
2. **Cache-Aware Epoch Gating:** Compaction boundaries advance only when the mutable conversation tail crosses a configurable token epoch (`VEXEL_EPOCH_TOKEN_THRESHOLD`, defaulting to `500` in `vexel proxy`), avoiding per-turn cache invalidation.
3. **Structural-Anchor Signature Deduplication:** Extracts and hashes unmasked `file:line` frames, exception types/messages, and code bodies while bypassing fuzzy matching on short turns (`< 40` tokens)—collapsing noisy retries while preserving distinct failure traces.

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                         Developer / Agent Loop                       │
│         (Cursor, OpenAI SDK, Compatible IDEs, Terminal Pipes)        │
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

Evaluated across 10 synthetic multi-turn coding and debugging traces (`benchmarks/traces/`) replayed as an agent loop (200 requests total), simulating provider prefix caching where longest unchanged prefixes are billed at 25%:

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 74,647 Vexel (**41.0%** reduction) |
| **Constraint retention** | **100%** (30 / 30 pinned constraints retained) |
| **Estimated input cost** | 416,058 → 318,941 token-equivalents (**23.3%** net savings) |
| **Prune latency (200 requests)** | Median **0.27 ms**, p95 **1.26 ms** |

*Methodology note: Offline benchmark using synthetic traces and an approximate token counter applied identically to both baselines. Actual production savings vary with provider caching policies and workload structure.*

### Reproduce Locally

```bash
python benchmarks/run_benchmark.py
```

### Multi-Turn Coding Agent Benchmark

`benchmarks/run_agent_bench.py` replays 6 scripted coding tasks (a traceback, multi-file navigation, noisy pytest and build logs, repeated file reads, a regression hunt) as multi-turn agent loops in four arms: **Baseline** (unpruned), **vexel-chat** (the `/v1/chat/completions` route), **vexel-messages** (the Claude Code `/v1/messages` route with tail-only prefix tracking), and, in dry-run only, **stateless-messages** (the same traffic with tracking off, as in v0.2). Offline dry-run results (offloading on; same approximate token counter on every arm; cache-weighted cost bills the part of each request identical to the previous one at 0.1× and the rest at 1.25×, as Anthropic does with a breakpoint on the newest message):

| Arm | Input tokens (37 requests) | Reduction | Cache-weighted cost | Prefix rewrites | Evidence retained |
| --- | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124,240 | — | 50,426 | 0 | 6 / 6 |
| vexel-chat | 115,399 | 7.1% | 49,954 (−0.9%) | 2 | 6 / 6 |
| **vexel-messages** | **60,750** | **51.1%** | **22,735 (−54.9%)** | **0** | **6 / 6** |
| stateless-messages (v0.2) | 124,240 | 0.0% | 50,426 | 0 | 6 / 6 |

*Offload pointers embed the local offload path, so Vexel counts can differ by a few tokens on another machine. "Evidence retained" means every fact the graded answer needs is still in the final context, or recoverable byte-exact behind an offload pointer.*

```bash
# offline, deterministic, CI-safe: token savings + cache-prefix stability + offload pointer checks
python benchmarks/run_agent_bench.py --mode dry-run

# real completions on local Ollama (default http://localhost:11434/v1, model qwen2.5:7b)
ollama pull qwen2.5:7b
python benchmarks/run_agent_bench.py --mode live
python benchmarks/run_agent_bench.py --mode live --model gpt-oss:20b --final-only   # only the final question hits the model

# any OpenAI-compatible endpoint
python benchmarks/run_agent_bench.py --mode live --base-url https://api.openai.com/v1 --api-key "$OPENAI_API_KEY" --model gpt-4o-mini
```

Live mode grades each final answer with exact regexes and reports task pass rate, total input tokens (server-reported when available), token reduction, median prune latency and offload recoveries (the model asking for an offloaded original with `VEXEL_READ <path>`). Both modes print Markdown tables and write `benchmarks/results/latest.json`.

---

## Quick Start (`vexel-cli`)

### 1. Install

```bash
# CLI + local proxy (OpenAI-compatible and native Anthropic)
uv tool install vexel-cli

# Or with pip
pip install vexel-cli

```

### 2. Run the Local OpenAI-Compatible Proxy

Start `vexel proxy` on `127.0.0.1:4000` pointing to any OpenAI-compatible upstream (OpenAI, OpenRouter, Groq, Together, DeepSeek, Ollama, vLLM, or LM Studio):

```bash
vexel proxy --port 4000 --target https://api.openai.com/v1
```

Point your client or IDE to `http://127.0.0.1:4000/v1`:

```bash
# macOS / Linux
export OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
export OPENAI_API_KEY="your-provider-api-key"
```

```powershell
# Windows PowerShell
$env:OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
$env:OPENAI_API_KEY="your-provider-api-key"
```

Each request logs a single telemetry line without logging or persisting API keys:

```text
vexel  3,655 -> 315 tok (91.4% saved, -3,340)  prune 0.07 ms  cache_safe=yes  stream -> 200

```

### 3. Use It with Claude Code

```bash
# terminal 1: the proxy (forwards /v1/messages to https://api.anthropic.com)
vexel proxy --offload-dir .vexel/offload

# terminal 2: Claude Code, pointed at the proxy
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

```powershell
# Windows PowerShell, terminal 2
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"; claude
```

**Tail-only prefix memoization (v0.3.0).** Claude Code re-sends the whole conversation each turn with a `cache_control` breakpoint on the newest message (or top-level automatic caching). Anthropic bills the prefix that matches an earlier request as a cache read at 10% of the input price, and anything that differs as a full-price cache write. Rewriting old messages would break that prefix, so a stateless pruner has to leave the whole history alone. `vexel proxy` now remembers, in a bounded in-memory LRU (128 conversations, 1 h TTL), exactly what it sent for each conversation. On the next turn it replays that prefix with identical content, so the 90% cache-read discount survives, and prunes only the newly appended tail: repeated tool results become stubs, and large logs are log-pruned (and, with `--offload-dir`, trimmed with the original saved behind a pointer). The pruned tail is what Anthropic then caches, so cache writes shrink now and later cache reads get cheaper. `tools`, `system`, `tool_use`, `thinking`, images, error results and every `cache_control` marker pass through untouched. Each request logs `prefix kept=N msg (byte-identical)  tail M msg X -> Y tok` next to Anthropic's reported `cache_read` / `cache_write`. Disable with `--prefix-cache 0`.

### 4. Provider & IDE Compatibility

* **OpenAI-Compatible IDEs & Agents:** Works directly with Cursor, Cline, Roo Code, Continue, Windsurf, Aider, and custom OpenAI SDK apps by overriding the OpenAI Base URL.
* **Claude Code / Native Anthropic API:** `vexel proxy` also serves Anthropic's native `/v1/messages` (streaming included), forwarding to `https://api.anthropic.com` or `--upstream`, with tail-only prefix tracking as described above, and logs Anthropic's real `cache_read_input_tokens` / `cache_creation_input_tokens`. You can still install context hooks via `vexel install`.
* **Reversible offloading (CLI only, opt-in):** `--offload-dir <path>` (or `VEXEL_OFFLOAD_DIR`) on `vexel proxy` / `vexel prune` saves large pruned blocks to `<path>/<sha256[:12]>.txt` and leaves a one-line pointer, so agents can read the original back. The hosted web API is stateless and never writes payloads to disk.

### 5. CLI Commands

| Command | Description |
| --- | --- |
| `vexel proxy` | Start local pruning proxy for OpenAI-compatible and Anthropic `/v1/messages` (`--port`, `--target`, `--upstream`, `--epoch-threshold`, `--offload-dir`, `--prefix-cache`, `--prefix-ttl`) |
| `vexel prune` | Prune raw text, JSON message arrays, or chat/Anthropic payloads offline (`--mode`, `--epoch-threshold`, `--recency-tail`, `--offload-dir`) |
| `vexel wrap` | Wrap a command and prune verbose stdout/stderr before passing to an LLM |
| `vexel install` | Install Vexel context hooks into Cursor or Claude Code (`--global` or project-local) |

```bash
# Prune a JSON chat payload or log file offline
cat conversation.json | vexel prune --epoch-threshold 500

```

---

## Self-Hosting (Backend & Frontend)

### Backend (`backend/`)

```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.api:api --host 0.0.0.0 --port 8000

```

**Environment Variables:**

| Variable | Description | Default |
| --- | --- | --- |
| `VEXEL_EPOCH_TOKEN_THRESHOLD` | Token growth boundary before compacting mutable tail (`0` = every turn) | `0` |
| `VEXEL_CORS_ORIGINS` | Comma-separated allowed frontend origins | `*` |
| `SUPABASE_URL` | Optional Supabase project URL for session telemetry | Unset |
| `SUPABASE_SECRET_KEY` | Optional Supabase service-role key | Unset |

**Core Endpoints:**

* `GET /v1/health` — Fast health check with bounded persistence probe (`<= 1s`)
* `POST /v1/prune` — Stateless, keyless deterministic pruning endpoint for live inspection
* `POST /v1/chat/completions` — Context-managed chat completion with BYOK header forwarding (keys are used in-memory for a single request and never logged or stored; verifiable in `backend/api.py`)

### Frontend (`frontend/`)

```bash
cd frontend
npm ci
npm run dev

```

Set `NEXT_PUBLIC_VEXEL_API_URL` to your FastAPI backend URL (e.g., `http://localhost:8000`).

---

## Testing & CI

All 718 backend and CLI tests, offline benchmarks (including the agent benchmark's dry-run checks), and the Next.js production build run automatically on every push and pull request to `main` via `.github/workflows/ci.yml`:

```bash
# Run backend and CLI test suites (isolated from local .env and Ollama)
python -m pytest backend/tests cli/tests -q

# Run offline benchmark suites
python benchmarks/run_benchmark.py
python benchmarks/run_agent_bench.py --mode dry-run

# Build frontend
cd frontend && npm run build
```

---

## License

MIT
