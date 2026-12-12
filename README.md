# Vexel

**Stop paying your AI to re-read the same 400-line build log twelve times — without breaking its memory.**

*Cache-Aware LLM Context Optimization Engine & Local Proxy*

- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app)
- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.3.1`)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## What Vexel Actually Does (In Plain English)

Imagine hiring a brilliant consultant who charges you **by the word** — not just for what they say, but for every word you hand them.

Now imagine that before every single question, you hand them the **entire conversation so far**, including the exact same 40-page printer log you already showed them four times. That is how AI coding agents work.

It gets funnier (and more expensive): the consultant actually gives you a **90% discount** if the old pages match what you handed them last time word-for-word (in AI terms, *prompt caching*). Change even **one comma** on page 3, and they squint at you, throw away the discount, and bill you full price for all 300 pages again.

**Vexel is the quiet, slightly obsessive bouncer sitting between your AI agent and the API:**

- **Never touches the old pages.** Everything already sent goes through byte-for-byte identical, so your 90% cache discount stays alive.
- **Trims only the brand-new noise.** If your agent just pasted the exact same file or a 2,000-line test dump onto the end of the stack, Vexel swaps the duplicate for a one-line receipt (`[vexel: duplicate of earlier tool_result ...]`) and files the giant log on your hard drive with a sticky note telling the AI where to find it if it actually cares.
- **Never throws away bad news.** Error messages and stack traces are sacred. Vexel will happily trim 500 lines of `PASSED ... PASSED ... PASSED`, but it will never delete the one line explaining why your app is on fire.
- **No AI calling AI.** Vexel makes zero LLM calls of its own, runs in under a millisecond, has only 3 third-party dependencies (`httpx`, `starlette`, `uvicorn`), and never logs or stores your API keys.

### Before / After

**Without Vexel:** Your agent runs `pytest -vv`, reads the same config file three times, prints 800 lines of passing logs, and mails the entire novel to Anthropic on every single turn for the next two hours.

**With Vexel:** Your agent still does all of that, except Vexel quietly intercepts the repeat reads and noisy logs at `127.0.0.1:4000`, leaves the cached history untouched (98.5% cache hit rate in our overnight Claude Code test), and keeps every error and Turn-1 instruction intact. Same finished code. Smaller bill. Zero drama.

---

## Why Vexel? (The Technical Version)

Long multi-turn coding sessions pile up duplicate stack traces, verbose build logs and repeated file reads. Naive truncation breaks provider-side prefix caching, so every turn pays full price to re-prefill, and fuzzy deduplication can merge two traces that differ by one line number.

Vexel runs a deterministic, sub-millisecond triage pass (`KEEP` / `COMPRESS` / `DROP`) built around four invariants:

1. **Immutable prefix.** Leading `system` / `developer` prompts and pinned constraints are never changed or dropped, so the provider's prefix cache stays byte-identical.
2. **Epoch gating.** On the stateless `/v1/chat/completions` route, compaction boundaries advance only when the mutable tail grows past a token epoch (`--epoch-threshold`, default `500` in `vexel proxy`), not on every turn.
3. **Exact-byte deduplication, explicit elision.** A tool result or assistant message becomes a stub only if it is byte-for-byte identical to an earlier one, and the stub names its source (`[vexel: duplicate of earlier tool_result toolu_…]`). Nothing is merged on similarity. Everything removed is marked: repeated lines become `[×N]`, skipped spans `[... N lines omitted ...]`, cut text `[truncated]`. Pruned content is left as is; secrets in it are not rewritten.
4. **Prefix-pure tail pruning for Claude Code.** On `/v1/messages`, history the proxy already sent is replayed byte-identical and only the newly appended tail is pruned (see [Use It with Claude Code](#3-use-it-with-claude-code)).

---

## Architecture

```text
┌──────────────────────────────────────────────────────────────────────┐
│                        Developer / Agent Loop                        │
│  Claude Code              Cursor, Cline, Aider, SDKs   Terminal      │
└────────┬────────────────────────┬──────────────────────────┬─────────┘
         │ ANTHROPIC_BASE_URL     │ OPENAI_BASE_URL          │ pipe
         ▼                        ▼                          ▼
┌──────────────────────────────────────────────────┐ ┌─────────────────┐
│ vexel proxy (127.0.0.1:4000)                     │ │ vexel prune/wrap│
│ POST /v1/messages        POST /v1/chat/...       │ │ offline         │
│ PrefixTracker replays    stateless: system       │ │ exact-byte dedup│
│ the sent prefix byte-    prefix kept, tail       │ │ [×N] markers    │
│ identical, prunes only   may be rewritten        │ │ [... N lines    │
│ the new tail; prefix-    (cache_safe=            │ │  omitted ...]   │
│ pure on a miss           prefix-only)            │ │ --offload-dir   │
│ header allowlist; unchanged bodies as raw bytes  │ │                 │
└────────┬────────────────────────┬────────────────┘ └─────────────────┘
         ▼                        ▼
  api.anthropic.com         OpenAI-compatible upstream (--target)
  (or --upstream)           OpenAI, OpenRouter, Groq, Ollama, vLLM

┌──────────────────────────────────────────────────────────────────────┐
│                Web workspace (separate deployment)                   │
│  Next.js UI (Vercel) -> FastAPI backend (Render), own optimizer      │
│  /v1/prune (stateless), /v1/chat/completions (BYOK, session          │
│  events + restore), /v1/providers/detect; optional Supabase          │
│  SSRF-pinned custom endpoints, upstream deadline + size cap,         │
│  own outbound thread pool, bounded LRU rate limiter                  │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Benchmarks

### Live Overnight Endurance Test (Claude Code / Anthropic API)

To validate `vexel proxy` (`--prefix-ttl 36000 --offload-dir .vexel/offload`) on real production traffic, Claude Code (Sonnet) was run unattended across **10 sequential phases** inside one continuous `--continue` session to build **PulseQueue** from scratch — a local distributed task queue and DAG workflow engine (FastAPI, SQLite WAL, CLI, and React/TypeScript dashboard; **43 source files, 9,532 LOC, 426 `pytest` tests passing**, clean `ruff`, `mypy`, and Vite build). Eight strict architectural invariants were given in Phase 1 and audited blindly from memory in Phase 10.

| Metric | Live Result (Anthropic `/v1/messages`) |
| --- | ---: |
| **Proxied Requests** | **212 HTTP 200** / **1** upstream `429` (early 1-token ping) |
| **Anthropic Cache Read / Write** | **35,590,889** read / **530,122** write (**98.5% hit rate**, 67× ratio) |
| **Peak Cached Context** | **366,397 tokens** (`323` consecutive messages kept byte-identical) |
| **Cumulative Message Tokens** | 5,358,060 → 4,847,000 (**−9.54%**, **−511,060 tokens**) |
| **New-Tail Reduction** | 94,087 → 78,002 (**−17.1%**, **−16,085 tokens**) |
| **Disk Offloads** | **7 files** (`61.5 KB` saved to `.vexel/offload`) |
| **Phase-1 Invariant Recall** | **8 / 8 (100%)** recalled and verified in Phase 10 |

*Notes:* Vexel's `5.36M → 4.85M` counter measures only the conversation `messages` array it inspects and prunes, whereas Anthropic's `35.59M` `cache_read` also includes Claude Code's static system prompt and tool schemas sent on every turn. Because most of this build was greenfield code generation rather than a repetitive debugging loop, `−9.54%` cumulative / `−17.1%` tail is the honest real-world figure — achieved with zero broken invariants and 98.5% prompt-cache preservation.

### Multi-turn coding agent benchmark (Claude Code traffic)

`benchmarks/run_agent_bench.py` replays 6 scripted coding tasks as multi-turn agent loops: a traceback, multi-file navigation, noisy pytest and build logs, repeated file reads, and a regression hunt. It runs four arms:

- **Baseline:** the unpruned history.
- **vexel-chat:** the `/v1/chat/completions` route.
- **vexel-messages:** the Claude Code `/v1/messages` route, with tail-only prefix tracking.
- **stateless-messages** (dry-run only): the same traffic with tracking off, as in v0.2.

The results below are offline dry-run results with offloading on, over 37 requests. Every arm uses the same approximate token counter. "Cache-weighted cost" bills the part of each request identical to the previous one at 0.1× and the rest at 1.25×, as Anthropic does with a breakpoint on the newest message.

**Conversation tail only** (what Vexel can prune):

| Arm | Input tokens | Reduction | Cache-weighted cost | Prefix rewrites | Facts visible | Facts via pointer only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124,240 | — | 50,426 | 0 | 10 / 10 | 0 |
| vexel-chat | 115,399 | 7.1% | 49,954 (−0.9%) | 2 | 10 / 10 | 0 |
| **vexel-messages** | **60,606** | **51.2%** | **22,688 (−55.0%)** | **0** | **10 / 10** | **0** |
| stateless-messages (v0.2) | 124,240 | 0.0% | 50,426 (±0%) | 0 | 10 / 10 | 0 |

**What a real Claude Code session nets.** The table counts only the conversation. Claude Code also sends a fixed system prompt plus tool definitions of roughly 15,000 tokens on every request. Vexel never prunes that prefix, and Anthropic caches it after the first request. The benchmark adds it to every arm as a computed projection (`FIXED_PREFIX_TOKENS`), not a measurement: one cache write on each task's first request, a cache read on each later one.

| Arm | Tail reduction | Tail cost | **Net with 15k prefix: tokens** | **Net with 15k prefix: cost** |
| --- | ---: | ---: | ---: | ---: |
| vexel-chat | 7.1% | −0.9% | 1.3% | −0.2% |
| **vexel-messages** | 51.2% | −55.0% | **9.4%** | **−13.2%** |

These are short sessions of 5–7 requests, so the fixed prefix is most of every request. Net savings grow with session length: the prefix costs the same small cache read each turn, while the conversation tail, and Vexel's share of it, keeps growing.

**Visible vs. pointer-recoverable evidence.** The dry-run checks that each of the 10 facts a task's answer needs survives. A fact is **visible** if it is still in the final context the model reads. It is **via pointer only** if it was elided and comes back byte-exact only when the model follows an offload pointer (`[Vexel offloaded N tokens -> PATH]`). In this run all 10 facts stay visible in every arm, and none depends on a pointer. A pointer-only fact is weaker evidence, because the model has to choose to read it back; live mode counts those reads as offload recoveries. Offload pointers embed the local offload path, so Vexel token counts can differ by a few tokens on another machine.

```bash
# offline, deterministic, CI-safe: token savings, net projection, cache-prefix stability, pointer checks
python benchmarks/run_agent_bench.py --mode dry-run

# real completions on local Ollama (default http://localhost:11434/v1, model qwen2.5:7b)
ollama pull qwen2.5:7b
python benchmarks/run_agent_bench.py --mode live
python benchmarks/run_agent_bench.py --mode live --model gpt-oss:20b --final-only   # only the final question hits the model

# any OpenAI-compatible endpoint
python benchmarks/run_agent_bench.py --mode live --base-url [https://api.openai.com/v1](https://api.openai.com/v1) --api-key "$OPENAI_API_KEY" --model gpt-4o-mini
```

Live mode grades each final answer with exact regexes. It reports:

- task pass rate;
- total input tokens, server-reported when available;
- token reduction;
- median prune latency;
- offload recoveries, where the model asks for an offloaded original with `VEXEL_READ <path>`.

Both modes print Markdown tables and write `benchmarks/results/latest.json`.

### Live Endurance & Prefix-Cache Soak Test (Local Ollama)

`scripts/soak_test_ollama.py` stress-tests `vexel proxy` (`--epoch-threshold 0`) in front of local Ollama (`qwen2.5:7b`, 32k context) across **10 consecutive 40-turn coding-agent sessions (400 live turns)** plus a **500-turn single-session dry run**. Every turn sends full raw history (no sliding window or eviction) with tool outputs, repeated pytest failures, source dumps, and periodic constraint-recall audits.

| Metric | 400-Turn Live Run (`qwen2.5:7b`) | 500-Turn Dry Run (Single Session) |
| --- | ---: | ---: |
| **Turns / HTTP Errors** | 400 / 0 (`200 OK` on all) | 500 / 0 |
| **Input Tokens (Original → Pruned)** | 3,497,999 → 2,670,478 | 60,712,756 → 45,962,001 |
| **Pure Pruner Savings** | **23.7%** (827,521 tokens saved) | **24.3%** (14.75M tokens saved) |
| **Constraint Recall** | **200 / 200 (100%)** across 40 live checks | **100 / 100** retained in context |
| **System-Prefix Rewrites** | **0** | **0** |
| **Proxy Prune Latency** | **0.03–0.49 ms** warmed | **2.62 ms** avg (up to 1,800 msgs) |
| **Negative-Savings Turns** | **0** | **0** |
| **KV Cache Reuse (Ollama)** | **94%–99.8%** on normal turns | — |

Because Vexel protects user messages, errors/tracebacks, and file paths, it trades aggressive sliding-window cuts for 100% constraint retention. Tail-only `COMPRESS` turns invalidated ~2,774 cached tokens per session vs. ~82,732 tokens saved (~30:1 net win), and Ollama reported zero context truncation (`loaded ctx 32,768`).

```bash
# Terminal 1: start Ollama with 32k context
OLLAMA_CONTEXT_LENGTH=32768 ollama serve

# Terminal 2: start Vexel proxy pointing at Ollama
vexel proxy --target http://localhost:11434/v1 --epoch-threshold 0

# Terminal 3: run a 40-turn live soak test (or add --dry-pruner-only --turns 500 for offline)
python scripts/soak_test_ollama.py --mode proxy --model qwen2.5:7b --turns 40 --recall-every 10 --epoch-threshold 0
```

### Synthetic debugging traces (`/v1/chat/completions` pruning)

`benchmarks/run_benchmark.py` replays 10 synthetic debugging traces (`benchmarks/traces/`) as an agent loop of 200 requests. The cost model bills the longest unchanged prefix at 25%.

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 120,971 Vexel (**4.4%** reduction) |
| **Constraint retention** | **100%** (30 / 30 pinned constraints retained) |
| **Estimated input cost** | 416,058 → 408,893 token-equivalents (**1.7%** net savings) |
| **Prune latency (200 requests)** | Median **0.20 ms**, p95 **0.61 ms** (machine-dependent) |

The traces repeat failures with small differences: line numbers, timestamps, retry counters. v0.3.0 reported 41.0% / 23.3% here because it merged those near-duplicates. That fuzzy deduplication could also merge two failures that genuinely differ, so v0.3.1 removed it. Vexel now collapses only byte-identical output. The low number is the honest result of that trade-off.

*Offline benchmarks use synthetic or scripted inputs and apply an approximate token counter identically to every arm; live tests run against the real Anthropic `/v1/messages` API via Claude Code and local Ollama (`qwen2.5:7b`). Production savings depend on your workload and your provider's caching.*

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
vexel proxy --port 4000 --target [https://api.openai.com/v1](https://api.openai.com/v1)
```

Point your client or IDE to `http://127.0.0.1:4000/v1`:

```bash
# macOS / Linux
export OPENAI_BASE_URL="[http://127.0.0.1:4000/v1](http://127.0.0.1:4000/v1)"
export OPENAI_API_KEY="your-provider-api-key"
```

```powershell
# Windows PowerShell
$env:OPENAI_BASE_URL="[http://127.0.0.1:4000/v1](http://127.0.0.1:4000/v1)"
$env:OPENAI_API_KEY="your-provider-api-key"
```

Each request logs one telemetry line and never logs or stores API keys. For example:

```text
vexel  12,480 -> 7,912 tok (36.6% saved, -4,568)  prune 0.21 ms  cache_safe=prefix-only  stream -> 200
```

`cache_safe` takes one of three values:

- `yes`: nothing after the system prefix changed.
- `prefix-only`: the system prefix is intact, but history sent earlier was rewritten, so the provider re-prefills from that point. This is typical for the stateless chat route.
- `no`: the prefix itself changed.

The chat route never drops assistant messages. Query strings are forwarded. A request Vexel does not change is forwarded as the client's exact bytes.

### 3. Use It with Claude Code

```bash
# terminal 1: the proxy (forwards /v1/messages to [https://api.anthropic.com](https://api.anthropic.com))
vexel proxy --offload-dir .vexel/offload

# terminal 2: Claude Code, pointed at the proxy
ANTHROPIC_BASE_URL=[http://127.0.0.1:4000](http://127.0.0.1:4000) claude
```

```powershell
# Windows PowerShell, terminal 2
$env:ANTHROPIC_BASE_URL = "[http://127.0.0.1:4000](http://127.0.0.1:4000)"; claude
```

**Tail-only prefix memoization.** Claude Code re-sends the whole conversation each turn, with a `cache_control` breakpoint on the newest message (or top-level automatic caching).

- **Why history can't simply be pruned.** Anthropic bills the part that matches an earlier request as a cache read at 10% of the input price, and anything that differs as a full-price cache write. Rewriting old messages would break that match, so a stateless pruner has to leave the whole history alone.
- **What the proxy does.** `vexel proxy` remembers exactly what it sent for each conversation, in a bounded in-memory LRU (128 conversations, 1 h TTL). On the next turn it replays that prefix byte-identical, so the 90% cache-read discount survives, and prunes only the newly appended tail.
- **How the tail is pruned.** Byte-identical repeated tool results become stubs that name their source. Large logs are log-pruned, and with `--offload-dir` they are trimmed, with the original saved behind a pointer. The pruned tail is what Anthropic then caches, so cache writes shrink now and later cache reads get cheaper.
- **What passes through untouched.** `tools`, `system`, `tool_use`, `thinking`, images, error results and every `cache_control` marker. The `anthropic-*`, `user-agent` and `x-app` headers are forwarded.
- **When the proxy loses track.** After a restart, TTL expiry, eviction, or a change to `tools`/`system`, tail pruning restarts from an empty memory. Because it is prefix-pure, it rebuilds the same pruned history it sent before. Losing the memory costs prune time, not cache hits, and the session is never re-inflated to raw.
- **Logging and control.** Each request logs `prefix kept=N msg (byte-identical)  tail M msg X -> Y tok` next to Anthropic's reported `cache_read` / `cache_write`. Disable with `--prefix-cache 0`.

### 4. Provider & IDE Compatibility

- **OpenAI-compatible IDEs and agents:** works with Cursor, Cline, Roo Code, Continue, Windsurf, Aider and custom OpenAI SDK apps by overriding the OpenAI base URL. Azure's `api-key` header is forwarded.
- **Claude Code / native Anthropic API:** `vexel proxy` also serves Anthropic's native `/v1/messages`, streaming included. It forwards to `https://api.anthropic.com` or `--upstream`, uses tail-only prefix tracking as described above, and logs Anthropic's real `cache_read_input_tokens` / `cache_creation_input_tokens`.
- **No tool-output hooks:** v0.3.0's `vexel hook-post-tool` PostToolUse hook was removed. Such a hook cannot replace a built-in tool's output, so it saved nothing. `vexel hook-post-tool` is now a silent no-op, so hooks left over from v0.3.0 never error, and `vexel install` removes them.
- **Reversible offloading (CLI only, opt-in):** `--offload-dir <path>` (or `VEXEL_OFFLOAD_DIR`) on `vexel proxy` / `vexel prune` saves large pruned blocks to `<path>/<sha256[:12]>.txt` and leaves a one-line pointer, so agents can read the original back.
  - Lines are trimmed only after the original was written successfully.
  - The directory gets a `.gitignore`.
  - Files are written atomically and safely around symlinks.

### 5. CLI Commands

| Command | Description |
| --- | --- |
| `vexel proxy` | Start the local pruning proxy for OpenAI-compatible routes and Anthropic `/v1/messages` (`--port`, `--target`, `--upstream`, `--epoch-threshold`, `--offload-dir`, `--prefix-cache`, `--prefix-ttl`) |
| `vexel prune` | Prune raw text, JSON message arrays, or chat/Anthropic payloads offline (`--mode`, `--epoch-threshold`, `--recency-tail`, `--offload-dir`) |
| `vexel wrap` | Wrap a command and prune verbose stdout/stderr before passing it to an LLM (UTF-8 safe on Windows) |
| `vexel install` | Install Vexel rules/skills for Cursor and Claude Code (`--global` or project-local) and remove v0.3.0 hooks |

```bash
# Prune a JSON chat payload or log file offline
cat conversation.json | vexel prune --epoch-threshold 500
```

---

## Self-Hosting (Backend & Frontend)

### Backend (`backend/`)

```bash
pip install -r backend/requirements.txt
python -m uvicorn backend.api:api --host 127.0.0.1 --port 8000
```

For production, including the proxy-header flags that rate limiting needs behind Render or your own reverse proxy, see [docs/DEPLOYMENT.md](docs/DEPLOYMENT.md). Never use `--forwarded-allow-ips='*'`.

**Environment Variables** (full list in `.env.example`):

| Variable | Description | Default |
| --- | --- | --- |
| `VEXEL_EPOCH_TOKEN_THRESHOLD` | Token growth before the mutable tail is compacted (`0` = every turn) | `0` |
| `VEXEL_CORS_ORIGINS` | Comma-separated allowed frontend origins | localhost dev origins |
| `SUPABASE_URL` | Optional Supabase project URL for session persistence | Unset |
| `SUPABASE_SECRET_KEY` | Optional Supabase service-role key (server only) | Unset |
| `VEXEL_OUTBOUND_WORKERS` | Thread pool reserved for provider, key-probe and custom-endpoint calls | `8` |
| `VEXEL_UPSTREAM_DEADLINE_MS` | Wall-clock cap per upstream call, retries and body download included | `120000` |
| `VEXEL_UPSTREAM_MAX_BYTES` | Largest upstream response body accepted | `8388608` (8 MiB) |

**Core Endpoints:**

- `GET /v1/health`: fast health check with a bounded persistence probe (`<= 1s`).
- `POST /v1/prune`: stateless, keyless, deterministic pruning for live inspection. Nothing is stored.
- `POST /v1/chat/completions`: context-managed chat with BYOK.
  - The key travels in the request body (`api_key`), is used in memory for that request only, and is never logged or stored (verifiable in `backend/api.py`).
  - This route is **not** stateless. For each `COMPRESS` / `DROP` decision it records a session event that includes the secret-scrubbed original item, so `GET /v1/sessions/{id}/events/{event_id}/restore` can return it. Events live in process memory, and in Supabase when persistence is configured.
  - The extra unoptimized baseline call (`comparison_enabled`) is off unless requested.
- `POST /v1/providers/detect`: identifies a BYOK key's provider. It sends the key to a vendor only for an unambiguous vendor prefix (`AIza`, `sk-ant-`, `sk-proj-`, `gsk_`, …). Shared formats (`sk-` + hex, UUIDs, bare alphanumerics) are never probed until the user picks the provider.

**Hardening (v0.3.1):**

- Custom OpenAI-compatible endpoints are SSRF-checked and pinned to a re-verified address. IPv4-compatible/mapped/translated IPv6, local-use NAT64 and site-local ranges are now refused, and IPv6 literals get a bracketed `Host`.
- Outbound calls run on their own thread pool, with an overall deadline and a response size cap.
- The per-IP rate limiter does constant work per request and tracks at most 10,000 clients in LRU order.
- The backend optimizer recognizes CamelCase exception names (`KeyError`, `AssertionError`, …) as errors, matching the CLI.

See [docs/SECURITY.md](docs/SECURITY.md).

### Frontend (`frontend/`)

```bash
cd frontend
npm ci
npm run dev
```

Set `NEXT_PUBLIC_VEXEL_API_URL` to your FastAPI backend URL (e.g., `http://localhost:8000`).

---

## Testing & CI

`.github/workflows/ci.yml` runs on every push and pull request to `main`:

- all 798 backend and CLI tests;
- the offline benchmarks, including the agent benchmark's dry-run checks;
- the Next.js production build.

The CLI suite runs on Linux and Windows with Python 3.10 through 3.13. Publishing to PyPI first re-runs the CLI tests and checks that the release tag matches the package version.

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
