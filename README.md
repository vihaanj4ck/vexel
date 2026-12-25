# Vexel

**See what your Claude Code session really costs, catch the moment its prompt cache breaks (and why), and trim noisy tool output without breaking that cache.**

*Local Claude Code cost & cache-break forensics, plus safe, error-aware tail trimming. MIT licensed. No account, no cloud gateway: one local proxy on `127.0.0.1`.*

- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.4.1`)
- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app) (a separate demo of the backend optimizer)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## What Vexel Does (In Plain English)

Imagine a consultant who bills **by the word**: not only for what they say, but for every page you hand them. Before every question you hand over the **entire conversation so far**, including the same 40-page log you have already shown them four times. That is how AI coding agents work.

The consultant gives you a big discount on pages that match last time's stack word for word (*prompt caching*). Change one comma on page 3 and the discount is gone for everything after it. Nobody tells you when that happened.

`vexel claude` starts Claude Code behind a local proxy and does three things:

- **It shows the bill as it happens.** Every request is priced from Anthropic's own reported usage (input, output, cache reads, 5-minute and 1-hour cache writes) at list prices. A status line shows the running total, and a receipt prints when Claude Code exits.
- **It catches cache breaks and names the cause.** When a turn rewrites tokens that the previous turn had cached, Vexel logs what changed (`tools_changed`, `system_changed`, `message_edited_at_N`, or a 5-minute TTL expiry / upstream eviction) and what it cost: `CACHE BREAK: -$0.42 | cause=tools_changed | 105.0k tokens rewritten`.
- **It trims only brand-new tool output, and never breaks the cache doing it.** Its `PrefixTracker` replays what it already sent byte for byte (on disk, so this survives a restart). Only newly appended tool results are trimmed: exact repeats become a one-line receipt, and large output is saved to `.vexel/offload/` first, then cut down with a pointer the agent can follow back. Command-specific filters for pytest, jest/vitest, cargo, tsc and npm/vite builds drop passing tests and progress chatter, but keep **every** error line, stack frame, assertion diff and `file:line` pointer.
- **No AI calling AI.** `vexel-cli` makes no LLM calls of its own. It has three runtime dependencies (`httpx`, `starlette`, `uvicorn`) and never logs or stores your API keys. (The separate web backend has an optional LLM analyzer; see [Self-Hosting](#self-hosting-backend--frontend).)

Expect the trimming savings to be modest on real work. On a real overnight Claude Code session that was mostly greenfield code generation, v0.3 saved about **1%** of the bill (see [the overnight test](#live-overnight-test-claude-code--anthropic-api)). Trimming helps most when an agent re-reads the same files or re-runs noisy test and build commands. The cost and cache-break accounting is useful whatever the savings.

---

## Quick Start

### 1. Install

```bash
uv tool install vexel-cli    # or: pip install vexel-cli
```

### 2. Run Claude Code through Vexel (one command)

```bash
vexel claude                 # any claude arguments work: vexel claude --continue, vexel claude -p "fix the tests"
```

`vexel claude` starts the proxy in-process on a free local port, waits until it answers `/health`, and runs Claude Code with `ANTHROPIC_BASE_URL` (and `VEXEL_PROXY_URL`) pointing at it. Everything after the Vexel options goes to `claude` verbatim. The proxy's request log goes to `~/.vexel/logs/`, never to Claude Code's screen. When Claude Code exits, the proxy stops (no orphan process), its exit status is passed through, and a receipt prints on stderr:

```text
-- Vexel Session Receipt -----------------------------------------
  Requests   41  |  claude-sonnet-5-5  |  20m00s
  Cost       $1.00 API-equivalent  =  output $0.29  + cache reads $0.27
             + cache writes $0.44  + uncached input $0.0002
  Cache      93.8% hit rate  |  1 break, $0.19 wasted
               tools_changed x1  -$0.19  (77.5k tok rewritten, tools)
  Vexel      19.2k tail tokens trimmed  |  8 offloaded  |  ~$0.11 saved (API-equivalent, est.)
  Log        ~/.vexel/logs/claude-20261214-101500-4242.log
------------------------------------------------------------------
```

*(An illustrative session. Costs are API-equivalent list prices. On a Claude subscription you are not billed per token, but the numbers still show what your usage weighs and where the cache broke.)*

Vexel options go before Claude Code's: `--no-offload`, `--port N` (default: a free port), `--upstream URL`, `--offload-dir DIR`, `--prefix-state-dir DIR`, `--log-file PATH`, `--claude-bin PATH` and `--quiet-receipt`. Use `--` to pass an argument with the same name to Claude Code. `vexel claude --vexel-help` lists them. Claude Code is found on `PATH` (`claude`, `claude.cmd` or `claude.exe`) or through `$VEXEL_CLAUDE_BIN`. If an `ANTHROPIC_BASE_URL` gateway is already set, Vexel forwards to it.

### 3. Add the live status line (optional)

```bash
vexel statusline --snippet     # prints the settings.json snippet; Vexel never edits your settings
```

```json
{ "statusLine": { "type": "command", "command": "vexel statusline", "padding": 0 } }
```

Claude Code then shows, for the current session:

```text
vexel | $1.42 | 98.4% cache | 0 breaks | -18.4k tok
vexel | $2.89 | 94.1% cache | 1 break ($0.42: tools) | -18.4k tok
```

`vexel statusline` asks the proxy's `GET /vexel/stats` with a 150 ms timeout. Outside `vexel claude` it prints `vexel | not proxied` or `vexel | proxy offline` and exits 0. If you already have a statusLine, `--snippet` says so and leaves it alone.

### 4. Or run the proxy yourself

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

The proxy logs a `CACHE BREAK` line when one happens, serves the same numbers as `vexel claude` at `http://127.0.0.1:4000/vexel/stats`, and adds its session to `vexel stats` when it stops.

By default, large trimmed tool results are saved to `<cwd>/.vexel/offload` (a directory Vexel creates gets its own `.gitignore`), inside the workspace so the agent can read a pointer back without an out-of-workspace permission prompt. Use `--no-offload` (or `--offload-dir ""`) to turn offloading off. Tail pruning is then near-lossless, and error results are never touched. Prefix records go to `~/.vexel/sessions` (`--prefix-state-dir`; `''` keeps them in memory only).

### 5. Use it with an OpenAI-compatible SDK or Ollama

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

Each request prints one line (with its API-equivalent cost on Anthropic routes). API keys are never logged or stored:

```text
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  cost $0.0039  json -> 200
CACHE BREAK: -$0.19 | cause=tools_changed | 77.5k tokens rewritten | idle 30s
```

---

## How It Works

Vexel runs a deterministic triage pass (`KEEP` / `COMPRESS` / `DROP`): no model calls and no similarity matching. Pruning takes well under a millisecond for ordinary requests and roughly 5–20 ms for a 1+ MB Claude Code request (measured on 1.3–1.6 MB bodies from the overnight session: about 10 ms prune plus 5–7 ms compare/encode).

1. **Immutable system prefix.** `tools`, `system`, leading `system` / `developer` messages and pinned constraints are never changed or dropped.
2. **Exact-byte deduplication only.** A tool result or assistant message becomes a stub only if it is byte-for-byte identical to an earlier one, at least 40 tokens long, and the stub is shorter. The stub names its source. Two traces that differ by one line number are never merged.
3. **Explicit, recoverable elision.** Repeated lines become `[×N]` and skipped spans become `[... N lines omitted ...]`. Lossy trimming happens only after the original was written to the offload directory (the pointer is appended). If that write fails, the block is sent untrimmed. Content is never redacted or summarized.
4. **Errors are kept, noise is not.** User messages, `tool_use`, `thinking` / `redacted_thinking`, images and every `cache_control` marker pass through untouched. A new tool result, including an `is_error` one, is trimmed only if all of these hold: offload is on, the verbatim original was written to disk first, and the trim saves at least 15% and 120 tokens. A failing (`is_error`) pytest or jest / vitest run must save at least **4,000** tokens: below that it is sent verbatim, so the agent sees the full execution order without an extra turn to read the offloaded original back (see [the failing-test floor](#the-failing-test-floor-v041)). Every error line, stack frame, assertion diff and `file:line` pointer stays in place. Command-specific filters recognize pytest, jest / vitest, cargo, tsc and npm / vite / webpack output and drop only what they know is noise: passing tests, progress bars, download chatter and repeated warnings (`[×N]`). Each drop is marked, e.g. `[vexel: 118 passing/skipped/progress lines omitted]`. Without offload, an `is_error` result is never changed.

### Cost and cache-break forensics

Every Anthropic response's `usage` (streamed or not) is priced at list prices by model ID: Fable 5.2, Opus 5.5, Sonnet 5.5 and Haiku 5.5, and the earlier 5.x / 4.x models. Each model's own cache-read rate applies (0.025× on Fable 5.2, 0.05× on the 5.5 models, 0.1× on 4.x). Cache writes are 1.25× for the 5-minute TTL and 2× for 1 hour. Unknown model IDs are counted but not priced.

A **cache break** is a turn that reads at least 1,024 fewer tokens from cache than the previous turn of the same conversation had cached. Vexel compares the two requests and names the first thing that changed: `tools_changed`, `system_changed` or `message_edited_at_N`. If nothing changed, the cause is `ttl_or_upstream_eviction`, and the log line notes when the gap was longer than the 5-minute TTL. The penalty is what was paid to rewrite (or send uncached) those tokens, minus what reading them from cache would have cost. Rewinds, model switches and side requests (a different conversation) are not breaks.

`GET /vexel/stats` returns the totals as JSON: requests, cost by component, cache hit rate, breaks by cause, and Vexel's trimming. `?session=<Claude Code session id>` returns one session's bucket. `vexel stats` shows the proxy sessions it has seen, stored in `~/.vexel/stats.json`.

### Prefix-pure tail pruning on `/v1/messages` (Claude Code)

Claude Code re-sends the whole conversation every turn with a `cache_control` breakpoint on the newest message. Anthropic bills the part that matches an earlier request as a cache read (0.05× the input price on Sonnet 5.5 and Opus 5.5) and the rest as a cache write (1.25× for the 5-minute TTL, 2× for 1 hour). Rewriting old messages would turn cheap reads into writes, and on current models it would also detach `thinking` blocks from the history they were produced in.

The `PrefixTracker` handles this:

- **Replays what it sent.** For each conversation (keyed by its first message) it records exactly what it sent. On the next turn it replays that prefix byte-identical and prunes only the newly appended messages, once. The pruned tail is what Anthropic then caches, so later reads are smaller too.
- **Survives restarts.** Records are written atomically to `~/.vexel/sessions` (private files, kept 30 days, at most 4096). A restarted proxy reloads them and replays the same bytes it sent before. Each record stores the pruner version and offload settings it was made with, so upgrading Vexel or changing `--offload-dir` never rewrites history that was already sent.
- **Never rewrites mid-session.** If the proxy sees a conversation it has no record of that already has history (started before the proxy, `--prefix-state-dir ''` plus a restart, or an expired record), it passes that history through **untouched** and records it raw. It logs `prefix join: N msg of untracked history passed through untouched` and prunes only later turns.
- **Tracking off.** `--prefix-cache 0` turns tracking off. Requests that set no `cache_control` at all are pruned statelessly.

### `/v1/chat/completions` (OpenAI-compatible)

Since v0.4.0 this route uses the same tail-only `PrefixTracker`. Messages sent before are replayed byte-identical, which keeps the upstream's automatic prefix cache (or a local model's KV cache) hitting. Only new `tool` messages are deduplicated or trimmed behind an offload. History that arrives untracked passes through untouched (`prefix join`). `vexel proxy --stateless-chat` restores v0.3's stateless behavior: older tail messages are stubbed or offloaded once the tail grows past `--epoch-threshold`, marked `cache_safe=prefix-only`. Assistant messages and `tool_calls` turns are never removed. A request Vexel does not change is forwarded as the client's exact bytes. Other routes (`/v1/responses`, `/v1/embeddings`, …) are streamed through unpruned.

```text
┌──────────────────────────────────────────────────────────────────────┐
│                        Developer / Agent Loop                        │
│  vexel claude -> Claude Code   OpenAI SDKs, Ollama     Terminal      │
└────────┬────────────────────────┬──────────────────────────┬─────────┘
         │ ANTHROPIC_BASE_URL     │ OPENAI_BASE_URL          │ pipe
         ▼                        ▼                          ▼
┌──────────────────────────────────────────────────┐ ┌─────────────────┐
│ vexel proxy (127.0.0.1, in-process or :4000)     │ │ vexel prune/wrap│
│ POST /v1/messages        POST /v1/chat/...       │ │ offline         │
│ PrefixTracker (disk-backed) replays the sent     │ │ exact-byte dedup│
│ prefix byte-identical; only the new tail is      │ │ [×N] markers    │
│ deduped / filtered / trimmed behind an offload   │ │ errors kept     │
│ usage -> pricing -> cache-break forensics        │ │ --offload-dir   │
│ GET /vexel/stats <- vexel statusline, receipt    │ │                 │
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

*Measured with v0.3.1 / v0.3.2. It has not been re-run with v0.4.x (see the last bullet below).*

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
  - The 8 failing command results were `is_error` blocks, which v0.3 skipped by design.
  - Everything saved came from offloading and trimming 7 large passing outputs. With offload off, the same replay saves nothing.
  - v0.4.x also trims large `is_error` output behind an offload (failing test runs only above the 4,000-token floor), and its filters drop more passing-test noise, so it would save somewhat more on this session. The session was dominated by code Claude wrote, so expect a small single-digit percentage at most. This has not been measured.
  - The range comes from two estimates. The low end ($0.093) replays the transcript through the v0.3.2 pruner. The high end ($0.114) prices the token counts the v0.3.1 proxy logged. Both price removed tail tokens as one 1-hour cache write plus a cache read on each later request.
- **The token gap.** The v0.3.1 proxy logged 5.36M cumulative conversation tokens (−9.54%), while Anthropic reported 35.6M cache-read tokens. Claude Code's system prompt and tool schemas explain part of the gap. The rest is that v0.3.1's counter left out `tool_use` inputs and `thinking` blocks, which made its percentages look larger than they were. v0.3.2 counts both, as unprunable tokens.
- **Invariant recall is not a Vexel result.** The 8 Phase-1 invariants lived in user messages, which Vexel never edits, and they crossed one Claude Code auto-compaction. The recall shows that Vexel did not get in the way. It does not show that Vexel's pruning preserved anything.

### Multi-turn coding agent benchmark (offline, scripted)

`benchmarks/run_agent_bench.py` replays 6 scripted coding tasks as multi-turn agent loops over 37 requests: a traceback, multi-file navigation, noisy pytest and build logs, repeated file reads, and a regression hunt. It runs four arms:

- **Baseline:** the unpruned history.
- **vexel-chat:** the `/v1/chat/completions` route (tail-only prefix tracking since v0.4.0).
- **vexel-messages:** the Claude Code `/v1/messages` route, with tail-only prefix tracking.
- **stateless-messages:** the same traffic with tracking off.

Offloading is on, failing commands are sent with `is_error: true` (as Claude Code does), and every arm uses the same approximate token counter. "Cache-weighted cost" bills the part of each request identical to the previous one at 0.05× and the rest as a cache write at 1.25× (5-minute TTL) or 2× (1-hour TTL). The dry-run fails if any arm rewrites an already-sent prefix, loses one of the 10 facts, or leaves an offload pointer that does not read back the original.

**Conversation tail only** (what Vexel can prune), v0.4.1:

| Arm | Input tokens | Reduction | Cost, 5-min writes | Cost, 1-hour writes | Prefix rewrites | Facts visible | Pointers verified |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124,240 | — | 45,866 | 70,649 | 0 | 10 / 10 | — |
| vexel-chat | 72,146 | 41.9% | 25,712 (−43.9%) | 39,526 (−44.1%) | **0** (v0.3.2: 2) | 10 / 10 | 8 / 8 |
| **vexel-messages** | **76,228** | **38.6%** | **28,366 (−38.2%)** | **43,710 (−38.1%)** | **0** | **10 / 10** | **8 / 8** |
| stateless-messages | 124,240 | 0.0% | 45,866 (±0%) | 70,649 (±0%) | 0 | 10 / 10 | — |

Per task on `vexel-messages`, tokens / cost:

| Task | v0.3.2 | v0.4.1 |
| --- | ---: | ---: |
| build-log | 0% / 0% | 86.7% / −87.7% |
| traceback-keyerror | 1.1% | 48.5% / −49.1% |
| repeated-file-reads | 35.0% / −44.7% | 35.0% / −44.7% |
| multi-file-navigation | 34.6% / −30.6% | 34.6% / −30.6% |
| pytest-noise | 0% / 0% | 0% / 0% (v0.4.0: 78.0% / −78.5%) |
| regression-hunt | 0% / 0% | 0% / 0% |

**Why v0.4.x is higher than v0.3.2 here, and why that is not a real-world number:**

- **Almost all of the gain is failing output.** The build-log and traceback tasks are dominated by large `is_error` results: an npm/vite build with hundreds of progress and download lines, a traceback re-run several times. v0.3.2 never touched them. v0.4.x writes each one to the offload directory first, then keeps every error line, frame, assertion and `file:line` and drops the noise. Tasks without such output (file reads, navigation, regression hunt) are unchanged.
- **pytest-noise is back to 0% on purpose.** Its failing runs (100+ `PASSED` lines around one failure) save less than 4,000 tokens each, so v0.4.1 sends them verbatim. v0.4.0 trimmed them (78.0% here, −14.2% net cost below), but in live runs that cost more than it saved: see [the failing-test floor](#the-failing-test-floor-v041).
- **The tasks are scripted to be noisy.** They show what the filters do to that kind of output. They do not show how much of a real session is that kind of output. In the overnight session above it was a small share.
- **Regression-hunt still saves 0%.** Its outputs are small and distinct, and nothing is trimmed below the 15% / 120-token minimum.
- **`vexel-chat` now has 0 prefix rewrites**, down from 2 in v0.3.2. It also dedups one repeated error that `/v1/messages` keeps, so its traceback row differs (59.7%).
- v0.3.1 reported 51.2% for a different reason: its benchmark sent failing output without `is_error`, and its chat route cut older tool output to the first sentence. v0.3.2 removed both.

**With Claude Code's fixed prefix.** Claude Code also sends roughly 15,000 tokens of system prompt and tool definitions on every request. Vexel never prunes them, and Anthropic caches them. The benchmark adds them to every arm as a computed projection, not a measurement.

| Arm | Net tokens | Net cost | Sonnet 5.5, 5-min / 1-hour writes | Opus 5.5, 5-min / 1-hour writes |
| --- | ---: | ---: | ---: | ---: |
| Baseline | — | — | $0.3662 / $0.5508 | $0.7324 / $1.1015 |
| vexel-chat | 7.7% | −11.1% | $0.3259 (−11.0%) / $0.4885 (−11.3%) | $0.6518 (−11.0%) / $0.9770 (−11.3%) |
| **vexel-messages** | **7.1%** | **−9.6%** | **$0.3312 (−9.6%) / $0.4969 (−9.8%)** | **$0.6624 (−9.6%) / $0.9938 (−9.8%)** |

(vexel-messages was 2.2% / −2.4% in v0.3.2, and 9.8% / −14.2% in v0.4.0 before the failing-test floor.) Dollars include output tokens at list prices (Sonnet 5.5 $2 / $10, Opus 5.5 $4 / $20 per MTok in / out). These are short sessions of 5–7 requests. Over a longer session the fixed prefix stays a small cache read each turn while the prunable tail keeps growing.

**Visible vs. pointer-recoverable evidence.** The dry-run checks that each of the 10 facts a task's answer needs survives. A fact is **visible** if it is still in the final context the model reads. It is **via pointer only** if it comes back only when the model follows an offload pointer (`[Vexel offloaded N tokens -> PATH]`). Here all 10 stay visible in every arm, and all 8 offload pointers read back their originals. Median prune time is about 0.18 ms per request (`/v1/messages`).

#### The failing-test floor (v0.4.1)

A failing pytest or jest / vitest run flagged `is_error` is trimmed only if that saves at least 4,000 tokens. Smaller failing runs are sent verbatim, with every `PASSED` line in place.

The order in which tests ran is what diagnoses order-dependent failures: shared state, fixture leaks, one test polluting the next. When v0.4.0 dropped the passing lines of a small failing suite, the agent often followed the offload pointer to read that order back. Each such recovery is an extra tool call and an extra turn, and on a small suite it costs more than the trim saved. Above 4,000 tokens the trim still pays, and the trimmed text says so above the pointer: `[vexel: failing test run trimmed; the full execution order (every test, in run order) is in the offloaded file below - search it with Grep]`. Passing test runs, and failing tsc / cargo / npm / vite build logs, keep the 120-token floor.

**Live A/B verification.** The suite had 193 pytest tests. Six of them leaked state, forming 3 decoy pairs that all fail with the same assertion (`115 == 100`). A deterministic SHA-256 shuffle in `conftest.py` meant neither grep nor file names could reveal the order the tests ran in. Each pair was one run of plain `claude` and one of `vexel claude`, both on `claude-opus-5-5`. Both arms solved every run with the exact root cause, and neither had a cache break.

| Version | Pairs | Baseline | Vexel | `.vexel/offload/` read |
| --- | ---: | ---: | ---: | ---: |
| v0.4.0 | 4 | $0.4444 | $0.4752 (+6.9%; 22.3 vs 15.3 avg turns) | 4/4 Vexel runs |
| v0.4.1 | 3 | $0.4639 | $0.4604 (−0.7%; Vexel won 2/3 pairs) | 0/3 Vexel runs |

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

**Synthetic debugging traces** (`benchmarks/run_benchmark.py`): 10 traces replayed as 200 requests through the stateless chat pruner (`vexel prune`, `vexel proxy --stateless-chat`), epoch threshold 500, no offload. That path is unchanged in v0.4.x.

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 120,971 Vexel (**4.4%**) |
| **Constraint retention** | **100%** (30 / 30) |
| **Cache-weighted input cost** | 216,032 → 214,674 token-equivalents (**0.6%**) |
| **Prune latency (200 requests)** | median 0.135 ms, p95 0.52 ms (machine-dependent) |

The traces repeat failures with small differences (line numbers, timestamps, retry counters). Vexel collapses only byte-identical output, so it leaves them alone.

---

## Compatibility

Tested:

- **Claude Code** through `/v1/messages` (`ANTHROPIC_BASE_URL`), streaming included. The `anthropic-*`, `user-agent` and `x-app` headers are forwarded. The proxy logs and prices Anthropic's real `cache_read_input_tokens` / `cache_creation_input_tokens` (with the 5-minute / 1-hour split).
- **`vexel claude`** on Windows (PowerShell and cmd; `claude.cmd` npm shims and `claude.exe`) and on Linux / macOS. Ctrl+C goes to Claude Code, and the proxy stops when Claude Code exits.
- **OpenAI-compatible SDK clients and Ollama** through `/v1/chat/completions` (`OPENAI_BASE_URL`), streaming included. Azure's `api-key` header is forwarded.

Other OpenAI-compatible tools may work by overriding their base URL, but they are not tested. Editors whose model calls go through the vendor's own servers cannot reach a proxy on `127.0.0.1`.

`vexel install` adds an on-demand Claude Code / Cursor skill that suggests `vexel wrap` for long command output. It installs no hooks and no always-on rules, and it replaces stale files it wrote earlier (`--force` replaces any file).

## CLI Commands

| Command | Description |
| --- | --- |
| `vexel claude [args]` | Run Claude Code behind an in-process proxy on a free port and print a cost / cache receipt on exit (`--no-offload`, `--port`, `--upstream`, `--quiet-receipt`, `--log-file`, `--claude-bin`; everything else goes to `claude`) |
| `vexel statusline` | One status line for Claude Code: cost, cache hit rate, breaks, tokens trimmed (`--snippet` prints the settings.json entry, `--url`) |
| `vexel proxy` | Local proxy for Anthropic `/v1/messages` and OpenAI-compatible routes, with `GET /health` and `GET /vexel/stats` (`--upstream`, `--target`, `--port`, `--offload-dir`, `--no-offload`, `--prefix-state-dir`, `--prefix-cache`, `--prefix-ttl`, `--epoch-threshold`, `--stateless-chat`) |
| `vexel stats` | Cumulative savings from `prune` / `wrap`, plus the proxy sessions' cost, cache hit rate and breaks |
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

- **CLI tests** (`cli/tests`, Linux and Windows, Python 3.10–3.13): 279 passed, 1 skipped locally for v0.4.1 (Windows, Python 3.11; v0.3.2: 165 passed, 1 skipped);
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
