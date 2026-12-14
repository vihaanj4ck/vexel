# Vexel

**Stop paying your AI to re-read the same 400-line build log twelve times, without breaking its prompt cache.**

*Cache-aware context pruning for LLM coding agents: a local proxy and CLI*

- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.3.2`)
- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app) (a separate demo of the backend optimizer)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## What Vexel Does (In Plain English)

Imagine a consultant who bills **by the word**: not only for what they say, but for every page you hand them. Before every question you hand over the **entire conversation so far**, including the same 40-page log you have already shown them four times. That is how AI coding agents work.

The consultant gives you a big discount on pages that match last time's stack word for word (*prompt caching*). Change one comma on page 3 and the discount is gone for everything after it.

`vexel proxy` sits between your agent and the API on `127.0.0.1`:

- **On Claude Code's `/v1/messages` route, it replays what it already sent byte for byte.** Its `PrefixTracker` records what it sent for each conversation (on disk, so this survives a proxy restart), so pages the provider has cached stay identical and keep their discount.
- **It trims only the brand-new pages, conservatively.** A tool result that repeats an earlier one byte for byte becomes a one-line receipt (`[vexel: duplicate of earlier tool_result ...]`). A large tool result can be saved to `.vexel/offload/` in your project and trimmed, with a pointer the agent can follow back to the original.
- **It leaves bad news alone.** Tool results marked `is_error` are never touched, and when output is trimmed, distinct error and traceback lines are kept.
- **No AI calling AI.** `vexel-cli` and `vexel proxy` make no LLM calls of their own. They have three runtime dependencies (`httpx`, `starlette`, `uvicorn`) and never log or store your API keys. (The separate web backend has an optional LLM analyzer; see [Self-Hosting](#self-hosting-backend--frontend).)

Expect modest savings. On a real overnight Claude Code session that was mostly greenfield code generation, Vexel saved about **1%** of the bill (see [the overnight test](#live-overnight-test-claude-code--anthropic-api)). It helps most when an agent re-reads the same files or re-runs noisy, *non-failing* commands.

---

## Quick Start

### 1. Install

```bash
uv tool install vexel-cli    # or: pip install vexel-cli
```

### 2. Use it with Claude Code (the primary, tested path)

```bash
# terminal 1, in your project directory: the proxy (forwards /v1/messages to https://api.anthropic.com)
vexel proxy

# terminal 2: Claude Code, pointed at the proxy
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

```powershell
# Windows PowerShell, terminal 2
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"; claude
```

By default, large trimmed tool results are saved to `<cwd>/.vexel/offload` (a directory Vexel creates gets its own `.gitignore`), inside the workspace so the agent can read a pointer back without an out-of-workspace permission prompt. Use `--no-offload` (or `--offload-dir ""`) to turn offloading off; tail pruning is then near-lossless. Prefix records go to `~/.vexel/sessions` (`--prefix-state-dir`; `''` keeps them in memory only).

### 3. Use it with an OpenAI-compatible SDK or Ollama

```bash
vexel proxy --target https://api.openai.com/v1      # or http://localhost:11434/v1 for Ollama
```

```bash
# macOS / Linux
export OPENAI_BASE_URL="http://127.0.0.1:4000/v1"
export OPENAI_API_KEY="your-provider-api-key"
```

```powershell
# Windows PowerShell
$env:OPENAI_BASE_URL = "http://127.0.0.1:4000/v1"
$env:OPENAI_API_KEY = "your-provider-api-key"
```

Each request prints one line. API keys are never logged or stored:

```text
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
```

---

## How It Works

Vexel runs a deterministic triage pass (`KEEP` / `COMPRESS` / `DROP`): no model calls and no similarity matching. Pruning takes well under a millisecond for ordinary requests and roughly 5–20 ms for a 1+ MB Claude Code request (measured on 1.3–1.6 MB bodies from the overnight session: about 10 ms prune plus 5–7 ms compare/encode).

1. **Immutable system prefix.** `tools`, `system`, leading `system` / `developer` messages and pinned constraints are never changed or dropped.
2. **Exact-byte deduplication only.** A tool result or assistant message becomes a stub only if it is byte-for-byte identical to an earlier one, at least 40 tokens long, and the stub is shorter. The stub names its source. Two traces that differ by one line number are never merged.
3. **Explicit, recoverable elision.** Repeated lines become `[×N]` and skipped spans become `[... N lines omitted ...]`. Lossy trimming happens only after the original was written to the offload directory (the pointer is appended). If that write fails, the block is sent untrimmed. Content is never redacted or summarized.
4. **Errors are protected.** `is_error` tool results, user messages, `tool_use`, `thinking` / `redacted_thinking`, images and every `cache_control` marker pass through untouched. When text is trimmed without an offload, distinct error and traceback lines are kept past the line budget.

### Prefix-pure tail pruning on `/v1/messages` (Claude Code)

Claude Code re-sends the whole conversation every turn with a `cache_control` breakpoint on the newest message. Anthropic bills the part that matches an earlier request as a cache read (0.05× the input price on Sonnet 5.5 and Opus 5.5) and the rest as a cache write (1.25× for the 5-minute TTL, 2× for 1 hour). Rewriting old messages would turn cheap reads into writes, and on current models it would also detach `thinking` blocks from the history they were produced in.

The `PrefixTracker` handles this:

- **Replays what it sent.** For each conversation (keyed by its first message) it records exactly what it sent. On the next turn it replays that prefix byte-identical and prunes only the newly appended messages, once. The pruned tail is what Anthropic then caches, so later reads are smaller too.
- **Survives restarts.** Records are written atomically to `~/.vexel/sessions` (private files, kept 7 days, at most 512). A restarted proxy reloads them and replays the same bytes it sent before. Each record stores the pruner version and offload settings it was made with, so upgrading Vexel or changing `--offload-dir` never rewrites history that was already sent.
- **Never rewrites mid-session.** If the proxy sees a conversation it has no record of that already has history (started before the proxy, `--prefix-state-dir ''` plus a restart, or an expired record), it passes that history through **untouched** and records it raw. It logs `prefix join: N msg of untracked history passed through untouched` and prunes only later turns.
- **Tracking off.** `--prefix-cache 0` turns tracking off. Requests that set no `cache_control` at all are pruned statelessly.

### `/v1/chat/completions` (OpenAI-compatible)

There is no prefix tracking on this route. The system prefix is kept byte-identical. Older tail messages may be stubbed (exact duplicates) or offloaded once the tail grows past an epoch (`--epoch-threshold`, default 500 tokens), and the log line marks this `cache_safe=prefix-only`. Assistant messages and `tool_calls` turns are never removed. A request Vexel does not change is forwarded as the client's exact bytes. Other routes (`/v1/responses`, `/v1/embeddings`, …) are streamed through unpruned.

```text
┌──────────────────────────────────────────────────────────────────────┐
│                        Developer / Agent Loop                        │
│  Claude Code              OpenAI SDKs, Ollama          Terminal      │
└────────┬────────────────────────┬──────────────────────────┬─────────┘
         │ ANTHROPIC_BASE_URL     │ OPENAI_BASE_URL          │ pipe
         ▼                        ▼                          ▼
┌──────────────────────────────────────────────────┐ ┌─────────────────┐
│ vexel proxy (127.0.0.1:4000)                     │ │ vexel prune/wrap│
│ POST /v1/messages        POST /v1/chat/...       │ │ offline         │
│ PrefixTracker (disk-     stateless: system       │ │ exact-byte dedup│
│ backed) replays the      prefix kept, older      │ │ [×N] markers    │
│ sent prefix byte-        tail may be stubbed     │ │ errors kept     │
│ identical, prunes only   (cache_safe=            │ │ --offload-dir   │
│ the new tail             prefix-only)            │ │                 │
│ other routes: streamed through unpruned          │ │                 │
└────────┬────────────────────────┬────────────────┘ └─────────────────┘
         ▼                        ▼
  api.anthropic.com         OpenAI-compatible upstream (--target)
  (or --upstream)

┌──────────────────────────────────────────────────────────────────────┐
│                Web workspace (separate deployment)                   │
│  Next.js UI (Vercel) -> FastAPI backend (Render), own optimizer      │
└──────────────────────────────────────────────────────────────────────┘
```

---

## Benchmarks

### Live Overnight Test (Claude Code / Anthropic API)

Claude Code (Sonnet) ran unattended through `vexel proxy` (v0.3.1, `--prefix-ttl 36000 --offload-dir .vexel/offload`) across **10 sequential phases** of one `--continue` session to build **PulseQueue** from scratch: a local task queue and DAG workflow engine (FastAPI, SQLite WAL, CLI, React/TypeScript dashboard; 43 source files, 9,532 LOC, 426 passing `pytest` tests, clean `ruff`, `mypy` and Vite build).

| Metric | Result |
| --- | ---: |
| **Session cost (Claude Code's own total)** | **$8.92**: output $3.51, cache reads $3.54, cache writes $1.87, uncached input < $0.01 |
| **Estimated saving from Vexel** | **~$0.09–$0.11 (≈ 1.0–1.3%)**; **0%** without offload |
| **Proxied requests** | 212 × HTTP 200, 1 × upstream 429 (an early 1-token ping) |
| **Cache reads / writes (Anthropic usage, logged by the proxy)** | 35,590,889 / 530,122 (98.5% hit rate) |
| **Peak cached context** | 366,397 tokens; 323 consecutive messages replayed byte-identical |
| **Auto-compactions** | 1 (Claude Code compacted 402,507 → 18,731 tokens) |
| **Disk offloads** | 7 files (61.5 KB in `.vexel/offload`) |
| **Phase-1 invariant recall** | 8 / 8 in Phase 10 (see note) |

**How to read this:**

- **The 98.5% cache hit rate is Claude Code's.** Claude Code places the cache breakpoints. Vexel's contribution is that it preserved that rate without breaking it: no already-sent message was rewritten.
- **Why the saving is about 1%.**
  - The build was greenfield. About 78% of the conversation's tokens were `tool_use` inputs (code Claude wrote), which Vexel never touches.
  - The session had no byte-identical repeated tool outputs (zero exact duplicates of 40 tokens or more), so deduplication had nothing to do.
  - The 8 failing command results were `is_error` blocks, which Vexel skips by design.
  - Everything saved came from offloading and trimming 7 large passing outputs. With offload off, the same replay saves nothing.
  - The range comes from two estimates. The low end ($0.093) replays the transcript through the v0.3.2 pruner. The high end ($0.114) prices the token counts the v0.3.1 proxy logged. Both price removed tail tokens as one 1-hour cache write plus a cache read on each later request.
- **The token gap.** The v0.3.1 proxy logged 5.36M cumulative conversation tokens (−9.54%), while Anthropic reported 35.6M cache-read tokens. Claude Code's system prompt and tool schemas explain part of the gap. The rest is that v0.3.1's counter left out `tool_use` inputs and `thinking` blocks, which made its percentages look larger than they were. v0.3.2 counts both, as unprunable tokens.
- **Invariant recall is not a Vexel result.** The 8 Phase-1 invariants lived in user messages, which Vexel never edits, and they crossed one Claude Code auto-compaction. The recall shows that Vexel did not get in the way. It does not show that Vexel's pruning preserved anything.

### Multi-turn coding agent benchmark (offline, scripted)

`benchmarks/run_agent_bench.py` replays 6 scripted coding tasks as multi-turn agent loops over 37 requests: a traceback, multi-file navigation, noisy pytest and build logs, repeated file reads, and a regression hunt. It runs four arms:

- **Baseline:** the unpruned history.
- **vexel-chat:** the `/v1/chat/completions` route.
- **vexel-messages:** the Claude Code `/v1/messages` route, with tail-only prefix tracking.
- **stateless-messages:** the same traffic with tracking off.

Offloading is on, failing commands are sent with `is_error: true` (as Claude Code does), and every arm uses the same approximate token counter. "Cache-weighted cost" bills the part of each request identical to the previous one at 0.05× and the rest as a cache write at 1.25× (5-minute TTL) or 2× (1-hour TTL).

**Conversation tail only** (what Vexel can prune):

| Arm | Input tokens | Reduction | Cost, 5-min writes | Cost, 1-hour writes | Prefix rewrites | Facts visible | Facts via pointer only |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124,240 | — | 45,866 | 70,649 | 0 | 10 / 10 | 0 |
| vexel-chat | 115,399 | 7.1% | 45,854 (±0%) | 70,905 (+0.4%) | 2 | 10 / 10 | 0 |
| **vexel-messages** | **109,464** | **11.9%** | **41,423 (−9.7%)** | **63,890 (−9.6%)** | **0** | **10 / 10** | **0** |
| stateless-messages | 124,240 | 0.0% | 45,866 (±0%) | 70,649 (±0%) | 0 | 10 / 10 | 0 |

The savings are uneven. On `vexel-messages`, repeated file reads save 35.0% of tokens (−44.7% cost) and multi-file navigation 34.6% (−30.6%). The traceback task saves 1.1%. The pytest-noise, build-log and regression-hunt tasks save 0%, because their large outputs are failures (`is_error`) that Vexel leaves alone. v0.3.1 reported 51.2% here: its benchmark sent failing output without `is_error`, and its chat route also cut older tool output to the first sentence. v0.3.2 removed that cut.

**With Claude Code's fixed prefix.** Claude Code also sends roughly 15,000 tokens of system prompt and tool definitions on every request. Vexel never prunes them, and Anthropic caches them. The benchmark adds them to every arm as a computed projection, not a measurement.

| Arm | Net tokens | Net cost | Sonnet 5.5, 5-min / 1-hour writes | Opus 5.5, 5-min / 1-hour writes |
| --- | ---: | ---: | ---: | ---: |
| Baseline | — | — | $0.3662 / $0.5508 | $0.7324 / $1.1015 |
| vexel-chat | 1.3% | ±0% | $0.3662 (±0%) / $0.5513 (+0.1%) | $0.7323 (±0%) / $1.1025 (+0.1%) |
| **vexel-messages** | **2.2%** | **−2.4%** | **$0.3573 (−2.4%) / $0.5372 (−2.5%)** | **$0.7146 (−2.4%) / $1.0745 (−2.5%)** |

Dollars include output tokens at list prices (Sonnet 5.5 $2 / $10, Opus 5.5 $4 / $20 per MTok in / out). These are short sessions of 5–7 requests. Over a longer session the fixed prefix stays a small cache read each turn while the prunable tail keeps growing.

**Visible vs. pointer-recoverable evidence.** The dry-run checks that each of the 10 facts a task's answer needs survives. A fact is **visible** if it is still in the final context the model reads. It is **via pointer only** if it comes back only when the model follows an offload pointer (`[Vexel offloaded N tokens -> PATH]`). Here all 10 stay visible in every arm. Median prune time is about 0.2 ms per request.

```bash
# offline, deterministic, CI-safe
python benchmarks/run_agent_bench.py --mode dry-run

# real completions on local Ollama (default http://localhost:11434/v1, model qwen2.5:7b)
ollama pull qwen2.5:7b
python benchmarks/run_agent_bench.py --mode live
```

### Robustness & Stress Tests

These exercise correctness under load (no errors, no prefix rewrites, constraints kept). They are not billing measurements.

**Ollama soak test** (`scripts/soak_test_ollama.py`, the `/v1/chat/completions` route in front of local Ollama). Every turn sends the full raw history, with no window or eviction.

| Metric | 400-turn live run (v0.3.1, `qwen2.5:7b`, 10 × 40 turns) | 500-turn offline proxy run (v0.3.2, one session) |
| --- | ---: | ---: |
| **Turns / errors** | 400 / 0 | 500 / 0 |
| **Request tokens (original → pruned)** | 3,497,999 → 2,670,478 (23.7%) | 60,712,756 → 53,167,911 (12.4%) |
| **Constraint recall** | 200 / 200 | 100 / 100 retained in context |
| **Prefix rewrites** | 0 system-prefix rewrites | 0 of 499 turns |
| **Prune latency** | 0.03–0.49 ms warmed | 2.43 ms avg, 34.7 ms max (up to 1,800 messages) |
| **Negative-savings turns** | 0 | 0 |

The live column predates v0.3.2, whose chat route no longer cuts older tool output to its first sentence. Expect lower savings on 0.3.2, as the offline column shows.

**Synthetic debugging traces** (`benchmarks/run_benchmark.py`): 10 traces replayed as 200 chat-route requests, epoch threshold 500, no offload.

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 120,971 Vexel (**4.4%**) |
| **Constraint retention** | **100%** (30 / 30) |
| **Cache-weighted input cost** | 216,032 → 214,674 token-equivalents (**0.6%**) |
| **Prune latency (200 requests)** | median 0.125 ms, p95 0.515 ms (machine-dependent) |

The traces repeat failures with small differences (line numbers, timestamps, retry counters). Vexel collapses only byte-identical output, so it leaves them alone.

---

## Compatibility

Tested:

- **Claude Code** through `/v1/messages` (`ANTHROPIC_BASE_URL`), streaming included. The `anthropic-*`, `user-agent` and `x-app` headers are forwarded. The proxy logs Anthropic's real `cache_read_input_tokens` / `cache_creation_input_tokens`.
- **OpenAI-compatible SDK clients and Ollama** through `/v1/chat/completions` (`OPENAI_BASE_URL`), streaming included. Azure's `api-key` header is forwarded.

Other OpenAI-compatible tools may work by overriding their base URL, but they are not tested. Editors whose model calls go through the vendor's own servers cannot reach a proxy on `127.0.0.1`.

`vexel install` adds an on-demand Claude Code / Cursor skill that suggests `vexel wrap` for long command output. It installs no hooks and no always-on rules, and it replaces stale files it wrote earlier (`--force` replaces any file).

## CLI Commands

| Command | Description |
| --- | --- |
| `vexel proxy` | Local pruning proxy for Anthropic `/v1/messages` and OpenAI-compatible routes (`--upstream`, `--target`, `--port`, `--offload-dir`, `--no-offload`, `--prefix-state-dir`, `--prefix-cache`, `--prefix-ttl`, `--epoch-threshold`) |
| `vexel prune` | Prune text, a message array or a chat / Anthropic request body offline (`--mode`, `--max-lines`, `--offload-dir`, `--epoch-threshold`, `--recency-tail`) |
| `vexel wrap -- <cmd>` | Run a command and prune its output, keeping error lines (`--max-lines`, `--offload-dir`) |
| `vexel install` | Install the Vexel skill for Claude Code and/or Cursor (`--target`, `--global`, `--force`) |

See [`cli/README.md`](cli/README.md) for details.

---

## Self-Hosting (Backend & Frontend)

The web workspace is a separate deployment with its own optimizer. It is not needed to use `vexel-cli`.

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

Custom OpenAI-compatible endpoints are SSRF-checked and pinned to a re-verified address. Outbound calls run on their own thread pool with an overall deadline and a response size cap. The per-IP rate limiter tracks at most 10,000 clients. See [docs/SECURITY.md](docs/SECURITY.md).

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

- **CLI tests** (`cli/tests`, Linux and Windows, Python 3.10–3.13): 165 passed, 1 skipped in the v0.3.2 release run;
- **backend tests** (`backend/tests`): 675 passed, 5 skipped;
- the offline benchmarks, including the agent benchmark's dry-run checks;
- the Next.js production build.

Publishing to PyPI first re-runs the CLI tests and checks that the release tag matches the package version.

```bash
python -m pytest cli/tests -q
python -m pytest backend/tests -q        # isolated from local .env and Ollama

python benchmarks/run_agent_bench.py --mode dry-run
python benchmarks/run_benchmark.py

cd frontend && npm run build
```

---

## License

MIT
