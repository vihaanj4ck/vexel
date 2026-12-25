# Vexel

**See exactly which tokens your Claude Code session uses, catch the moment its prompt cache breaks (and why), and trim noisy shell output without breaking that cache.**

*Local Claude Code token & cache-break forensics, plus safe, error-aware tail trimming. MIT licensed. No account, no cloud gateway: one local proxy on `127.0.0.1`.*

- **PyPI Package:** [`vexel-cli`](https://pypi.org/project/vexel-cli/) (`v0.5.1`)
- **Live Web App:** [vexel-psi.vercel.app](https://vexel-psi.vercel.app) (a separate demo of the backend optimizer)
- **Repository:** [github.com/vihaanj4ck/vexel](https://github.com/vihaanj4ck/vexel)

---

## What Vexel Does (In Plain English)

Imagine a consultant who bills **by the word**: not only for what they say, but for every page you hand them. Before every question you hand over the **entire conversation so far**, including the same 40-page log you have already shown them four times. That is how AI coding agents work.

The consultant gives you a big discount on pages that match last time's stack word for word (*prompt caching*). Change one comma on page 3 and the discount is gone for everything after it. Nobody tells you when that happened.

`vexel claude` starts Claude Code behind a local proxy and does three things:

- **It shows the tokens as they are used.** Every number comes from the API's own `usage`: cache reads, cache writes, uncached input and output. A status line shows them live, and a receipt prints when Claude Code exits. There are [no dollar figures](#why-there-are-no-dollar-figures), on purpose.
- **It catches cache breaks and names the cause.** When a turn has to rewrite tokens that were already cached, Vexel logs what changed (tools, system prompt, model, effort, an edited message, an expired TTL, ...) and how many tokens were written again: `CACHE BREAK: 35.9k wasted cache-write tokens | cause=tools_changed`.
- **It trims only brand-new shell output, and never breaks the cache doing it.** Its `PrefixTracker` replays what it already sent byte for byte (on disk, so this survives a restart). Large output of shell tools (`Bash`, `PowerShell`, ...) is saved to `.vexel/offload/` first, then cut down with a pointer the agent can follow back. Command-specific filters drop passing tests and progress chatter; recognized error and diagnostic lines are kept (with the full original always saved to `.vexel/offload/`). What `Read`, `Grep`, `Glob`, `WebFetch` and MCP tools return is what the model asked for, so it is never trimmed, and neither is a shell command that only shows files or a diff (`cat`, `sed -n`, `git diff`). An exact repeat of an earlier result becomes a one-line reference to it.
- **No AI calling AI.** `vexel-cli` makes no LLM calls of its own. It has three runtime dependencies (`httpx`, `starlette`, `uvicorn`) and never logs or stores your API keys. (The separate web backend has an optional LLM analyzer; see [Self-Hosting](#self-hosting-backend--frontend).)

Expect the trimming savings to be modest on real work. On a real overnight Claude Code session that was mostly greenfield code generation, v0.3 saved about **1%** of the bill (see [the overnight test](#live-overnight-test-claude-code--anthropic-api)). Trimming helps most when an agent re-reads the same files or re-runs noisy test and build commands. The token and cache-break accounting is useful whatever the savings.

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
  Requests   41  |  claude-opus-5-6  |  19m20s
  Usage      1.31M cache read  |  83.9k cache write  |  410 out  |  82 uncached
  Cache      94.0% hit rate  |  1 break (35.9k wasted cache-write tok)
               tools_changed x1  35.9k rewritten
  Agents     main (18 req: 820k read, 45k write, 94.8% hit)
             3 subagents (23 req: 490k read, 38.9k write, 92.6% hit)
  Compactions  1 (auto)
  Saved      ~20.4k cache-write  +  ~243.8k cache-read  (est.)
  Offloads   5 files  |  1 read back (~2.8k tok)
  Log        ~/.vexel/logs/claude-20261214-101500-4242.log
------------------------------------------------------------------
```

*(An illustrative 41-request session: one MCP server connected halfway, three subagents ran, and the context was compacted once.)* How to read it:

- **Usage** and **Cache** are the API's own numbers, summed over the session.
- **Agents** splits the same numbers between the main thread and the subagents. The line appears only if there were subagents; `GET /vexel/stats` lists each of them.
- **Compactions** counts how often the conversation was compacted, by trigger (`auto`, `manual`, `reactive`), if it was. One counts when the compacted history is first used, so a compaction you cancel is not counted.
- **Requests** lists failed requests, and separately message threads that had expired: the client then sends the whole conversation again, so nothing failed.
- **Saved** is what Vexel kept out of the prompts that were actually sent. A block trimmed on one turn is still missing from every later prompt, so it counts once as cache write when it is new and once as cache read for each later request that carries it. After a cache break it counts as cache write again. Nothing is extrapolated to prompts that were never sent. Block sizes come from Vexel's approximate counter, hence `~`.
- **Offloads** is how many originals were saved to disk, and how often the agent went back to read one, with about how many tokens that returned. Read-backs cost an extra turn, so many of them, or read-back tokens close to what was saved, mean trimming is hurting more than it helps: use `--no-offload`.

**Always resume a Vexel session through Vexel:** `vexel claude --resume` (or `--continue`). Vexel then replays the history byte for byte as it was sent before. Plain `claude --resume` sends the untrimmed originals instead. If Vexel had trimmed anything in that session, this has two consequences:

- Everything from the first trimmed block on no longer matches the cache and is written to it again.
- **On Claude Opus 5.6 and Sonnet 5.6 the API can refuse the request with HTTP 400.** These models sign each `thinking` block over the system prompt, the tools and all messages before it, so the history must be exactly what was sent before. Start a new session if that happens.

The same applies if Vexel's own record of the session is lost: `~/.vexel/sessions` was deleted, could not be written, or is older than 30 days, or `--prefix-state-dir ''` was used and the proxy restarted. Vexel then cannot know what it trimmed. It logs a warning and forwards the history as it receives it. With `--prefix-cache 0` nothing is ever trimmed, so a session can move freely between `claude` and `vexel claude`.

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
vexel | 94.7% cache | 0 breaks | 636.2k read, 35.9k write | ~81.2k saved
vexel | 94.0% cache | 1 break (35.9k wasted: tools) | 1.31M read, 83.9k write | ~264.2k saved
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

Set `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` for Claude Code as well: only then does it tell a gateway about compactions. `vexel claude` does that for you.

The proxy answers only requests addressed to `127.0.0.1`, `localhost` or `[::1]`, and refuses web pages from anywhere else (403), so no site you visit can reach your upstream or your stats through it. `--allow-host NAME` adds a name, e.g. `host.docker.internal`.

The proxy logs a `CACHE BREAK` line when one happens, serves the same numbers as `vexel claude` at `http://127.0.0.1:4000/vexel/stats`, and adds its session to `vexel stats` when it stops.

By default, large trimmed tool results are saved to `<cwd>/.vexel/offload` (a directory Vexel creates gets its own `.gitignore`), inside the workspace so the agent can read a pointer back without an out-of-workspace permission prompt. Use `--no-offload` (or `--offload-dir ""`) to turn offloading off. Tail pruning is then near-lossless, and error results are never touched. Prefix records go to `~/.vexel/sessions` (`--prefix-state-dir`; `''` keeps them in memory only, so a session with trimmed output may not survive a proxy restart: see [above](#2-run-claude-code-through-vexel-one-command)).

Offloaded originals do not pile up: when a proxy starts, it deletes those in `.vexel/offload` that have not been used for 30 days and that no recent conversation points to (`VEXEL_OFFLOAD_TTL_DAYS`; `0` turns this off). To clean up yourself, run `vexel clean` in the project directory. It removes the ones older than 14 days that no recent conversation points to (`--all`: every one); `vexel clean --dry-run` only says what would go.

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

Each request prints one line. API keys are never logged or stored:

```text
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
CACHE BREAK: 35.9k wasted cache-write tokens | cause=tools_changed | idle 29s
```

---

## How It Works

Vexel runs a deterministic triage pass (`KEEP` / `COMPRESS` / `DROP`): no model calls and no similarity matching. Pruning takes well under a millisecond for ordinary requests. A 1.3 MB Claude Code request costs about 23 ms in the proxy (median, v0.5.1, Windows, Python 3.11): about 15 ms to parse, prune, compare and encode it before it is sent, and about 8 ms for the token statistics (telemetry) once the upstream has answered.

1. **Immutable system prefix.** `tools`, `system`, leading `system` / `developer` messages and pinned constraints are never changed or dropped.
2. **Exact-byte deduplication only.** A tool result or assistant message becomes a stub only if it is byte-for-byte identical to an earlier one, at least 40 tokens long, and the stub is shorter. The stub names its source: `[vexel: duplicate of earlier tool_result toolu_01 (Read src/app.py)]`. Two traces that differ by one line number are never merged, and reading an offloaded original back is never turned into a stub.
3. **Explicit, recoverable elision.** Repeated lines become `[×N]` and skipped spans become `[... N lines omitted ...]`. Lossy trimming happens only after the original was written to the offload directory (the pointer is appended). If that write fails, the block is sent untrimmed. Content is never redacted or summarized.
4. **Only shell output is trimmed.** User messages, `tool_use`, `thinking` / `redacted_thinking`, images and every `cache_control` marker pass through untouched, and so do the results of `Read`, `Grep`, `Glob`, `WebFetch`, MCP tools and any tool Vexel does not recognize as a shell. Since v0.5.1 a shell command that only shows files or a diff (`cat`, `head`, `tail`, `sed -n`, `git diff`, `git show`, also behind a `cd` or piped into each other) counts as a read too.
5. **Errors are kept, noise is not.** A new shell result, including an `is_error` one, is trimmed only if all of these hold: offload is on, the verbatim original was written to disk first, and the trim saves at least 15% and 120 tokens. A failing test run must save at least **4,000** tokens: below that it is sent verbatim, so the agent sees the full execution order (see [the failing-test floor](#the-failing-test-floor)). Recognized error and diagnostic lines are kept (with the full original always saved to `.vexel/offload/`): error messages, stack frames, assertion diffs, linter findings and `file:line` pointers, with or without terminal colors. Recognition is by pattern, so an error in unusual words can be cut; then only the saved original has it. In a log that is not an error result and that no filter recognizes, at most 200 error lines are kept past the 80-line budget. Command-specific filters recognize pytest, jest / vitest, go test, unittest, cargo, tsc and npm / vite / webpack output and drop only what they know is noise: passing tests, progress bars, download chatter and repeated warnings (`[×N]`). Each drop is marked, e.g. `[vexel: 118 passing/skipped/progress lines omitted]`. Without offload, an `is_error` result is never changed. Lines over 4,000 characters (minified bundles, base64) are matched on their first and last 2,000 characters.

### Token and cache-break forensics

A **cache break** is a turn that reads at least 1,024 fewer tokens from the cache than an earlier turn left there for the part of the conversation both share. Vexel compares the two requests and names the cause:

| Cause | Meaning |
| --- | --- |
| `model_changed`, `tools_changed`, `system_changed`, `speed_changed`, `tool_choice_changed`, `thinking_changed`, `effort_changed`, `params_changed` | that part of the request is different |
| `message_edited_at_N` | message N was changed in place while later history was kept (0: the first message) |
| `ttl_expired` | the cached entry was idle for longer than its own TTL (5 minutes or 1 hour) |
| `cache_ttl_changed`, `beta_header_changed` | nothing else differs |
| `upstream_eviction` | everything matches and the TTL had not passed: the entry was dropped on Anthropic's side |

A conversation is tracked as a tree (the 32 most recent branches), so forks, subagents, side questions, a rewind and a rewind followed by a new prompt are not breaks. Neither is a compaction (`/compact` or automatic): it replaces the history on purpose, so what the old one had cached is no longer expected to be read. The impact is reported in tokens: how many were written to the cache again, plus any that were re-sent uncached.

`GET /vexel/stats` returns the totals as JSON: requests, tokens by bucket, cache hit rate, breaks by cause, the same buckets per agent and per user prompt, compactions, and Vexel's trimming and savings. `?session=<Claude Code session id>` returns one session's bucket. `vexel stats` shows the proxy sessions it has seen, stored in `~/.vexel/stats.json`. That file is locked while it is updated, so several sessions can end at once, and a damaged file is kept as `stats.json.corrupt-<time>`, never reset silently.

### Why there are no dollar figures

v0.4.0 and v0.4.1 printed API-equivalent dollars from a built-in price list. v0.4.2 removes them. Prices, long-context tiers and surcharges change more often than a local tool is upgraded, a model released after your version has no price in it, and on a Claude subscription you are not billed per token at all. The token buckets are exact, work for every model, and stay true. To get a dollar figure, multiply the four buckets by the current rates on [Anthropic's pricing page](https://platform.claude.com/docs/en/about-claude/pricing).

### Prefix-pure tail pruning on `/v1/messages` (Claude Code)

Claude Code re-sends the whole conversation every turn with a `cache_control` breakpoint on the newest message. Anthropic bills the part that matches an earlier request as a cache read (0.05× the input price on Sonnet 5.5 and Opus 5.5) and the rest as a cache write (1.25× for the 5-minute TTL, 2× for 1 hour). Rewriting old messages would turn cheap reads into writes. On Claude Opus 5.6 and Sonnet 5.6 it would also make the API refuse the request (HTTP 400), because each `thinking` block is signed over everything before it. So Vexel never changes a message the API has answered, whether or not the client uses prompt caching.

The `PrefixTracker` handles this:

- **Replays what it sent.** For each conversation (keyed by its first message) it records exactly what it sent. On the next turn it replays that prefix byte-identical and prunes only the newly appended messages, once. The pruned tail is what Anthropic then caches, so later reads are smaller too.
- **Survives restarts.** Records are written atomically to `~/.vexel/sessions` (private files, kept 30 days, at most 4096). A restarted proxy reloads them and replays the same bytes it sent before. Each record stores the pruner version and offload settings it was made with, so upgrading Vexel or changing `--offload-dir` never rewrites history that was already sent.
- **Never rewrites mid-session.** If the proxy sees a conversation it has no record of that already has history (started before the proxy, resumed after more than 30 days, or `--prefix-state-dir ''` plus a restart), it passes that history through **untouched** and records it raw. It logs a warning and `prefix join: N msg of untracked history passed through untouched`, and prunes only later turns.
- **Leaves turns it did not send alone.** Every message up to the last reply has been sent by someone. If some of them are not on record (a few turns with plain `claude --continue`), they go out as received, and only what follows the last reply is pruned.
- **Counts what it sends.** `/v1/messages/count_tokens` gets the history as `/v1/messages` sent it. New messages in it are not trimmed, and nothing is recorded.
- **Follows Message Threads.** With Anthropic's [Message Threads](https://platform.claude.com/docs/en/build-with-claude/message-threads) beta a request carries only the new messages and the API holds the rest. Vexel remembers what each thread holds, so shell output is still trimmed, `Read` results are still sent whole, and earlier trims still count as saved. If the thread expires and the client sends the full conversation again, it goes out exactly as the thread had it. A thread that began before the proxy did is passed through untouched.
- **Follows Resumable Messages.** A request that only enables them (`resumption: {"type": "enabled"}`, [beta](https://platform.claude.com/docs/en/build-with-claude/resumption)) is trimmed and replayed like any other. One that resumes a paused response (it carries a `token`) must repeat the paused request, so Vexel sends the earlier messages as it sent them then and trims nothing new. A resumed turn is never reported as a cache break.
- **Tracking off.** `--prefix-cache 0` turns tracking off: `/v1/messages` requests are then forwarded unchanged. Requests that set no `cache_control` are tracked like any other. (Until v0.5.1 both were pruned statelessly, which could rewrite history that had already been sent.)

### `/v1/chat/completions` (OpenAI-compatible)

Since v0.4.0 this route uses the same tail-only `PrefixTracker`. Messages sent before are replayed byte-identical, which keeps the upstream's automatic prefix cache (or a local model's KV cache) hitting. Only new `tool` messages are deduplicated, or trimmed behind an offload if a shell tool produced them. History that arrives untracked passes through untouched (`prefix join`). `vexel proxy --stateless-chat` restores v0.3's stateless behavior: older tail messages are stubbed or offloaded once the tail grows past `--epoch-threshold`, marked `cache_safe=prefix-only`. Assistant messages and `tool_calls` turns are never removed. A request Vexel does not change is forwarded as the client's exact bytes. Other routes (`/v1/responses`, `/v1/embeddings`, …) are streamed through unpruned.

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
│ API usage -> cache-break forensics, savings      │ │ --offload-dir   │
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

*Measured with v0.3.1 / v0.3.2. It has not been re-run with v0.4.x.*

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
  - v0.4.x also trims large `is_error` shell output behind an offload, but since v0.4.2 leaves everything that is not shell output alone. The session was dominated by code Claude wrote, so expect a small single-digit percentage at most. This has not been measured.
  - The range comes from two estimates. The low end ($0.093) replays the transcript through the v0.3.2 pruner. The high end ($0.114) prices the token counts the v0.3.1 proxy logged. Both price removed tail tokens as one 1-hour cache write plus a cache read on each later request.
- **The token gap.** The v0.3.1 proxy logged 5.36M cumulative conversation tokens (−9.54%), while Anthropic reported 35.6M cache-read tokens. Claude Code's system prompt and tool schemas explain part of the gap. The rest is that v0.3.1's counter left out `tool_use` inputs and `thinking` blocks, which made its percentages look larger than they were. v0.3.2 counts both, as unprunable tokens.
- **Invariant recall is not a Vexel result.** The 8 Phase-1 invariants lived in user messages, which Vexel never edits, and they crossed one Claude Code auto-compaction. The recall shows that Vexel did not get in the way. It does not show that Vexel's pruning preserved anything.

### Multi-turn coding agent benchmark (offline, scripted)

`benchmarks/run_agent_bench.py` replays 6 scripted coding tasks as multi-turn agent loops over 37 requests: a traceback, multi-file navigation, noisy pytest and build logs, repeated file reads, and a regression hunt. It runs four arms:

- **Baseline:** the unpruned history.
- **vexel-chat:** the `/v1/chat/completions` route (tail-only prefix tracking since v0.4.0).
- **vexel-messages:** the Claude Code `/v1/messages` route, with tail-only prefix tracking.
- **stateless-messages:** the same traffic with tracking off (`--prefix-cache 0`), which forwards it unchanged.

Offloading is on, failing commands are sent with `is_error: true` (as Claude Code does), and every arm uses the same approximate token counter. "Cache-weighted cost" bills the part of each request identical to the previous one at 0.05× and the rest as a cache write at 1.25× (5-minute TTL) or 2× (1-hour TTL), in base-input-token equivalents. The dry-run fails if any arm rewrites an already-sent prefix, loses one of the 10 facts, or leaves an offload pointer that does not read back the original.

**Conversation tail only** (what Vexel can prune), v0.4.2 (v0.5.0 gives the same numbers):

| Arm | Input tokens | Reduction | Cache write | Cache read | Weighted cost, 5-min writes | 1-hour writes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Baseline | 124,240 | — | 33,045 | 91,195 | 45,866 | 70,649 |
| vexel-chat | 83,330 | 32.9% | 20,318 (−38.5%) | 63,012 (−30.9%) | 28,549 (−37.8%) | 43,785 (−38.0%) |
| **vexel-messages** | **87,368** | **29.7%** | **22,337 (−32.4%)** | **65,031 (−28.7%)** | **31,173 (−32.0%)** | **47,924 (−32.2%)** |
| stateless-messages | 124,240 | 0.0% | 33,045 (±0%) | 91,195 (±0%) | 45,866 (±0%) | 70,649 (±0%) |

Every arm keeps all 10 facts visible with **0 prefix rewrites**, and every offload pointer (3 on vexel-chat, 4 on vexel-messages) reads back its original.

Per task on `vexel-messages`, tokens / weighted cost:

| Task | v0.4.1 | v0.4.2 |
| --- | ---: | ---: |
| build-log | 86.7% / −87.7% | 86.7% / −87.7% |
| traceback-keyerror | 48.5% / −49.1% | 47.5% / −48.1% |
| repeated-file-reads | 35.0% / −44.7% | 35.8% / −45.7% |
| multi-file-navigation | 34.6% / −30.6% | **0% / 0%** |
| pytest-noise | 0% / 0% | 0% / 0% |
| regression-hunt | 0% / 0% | 0% / 0% |
| **All 6** | **38.6% / −38.2%** | **29.7% / −32.0%** |

**Why v0.4.2 saves less than v0.4.1, and why none of this is a real-world number:**

- **v0.4.2 no longer trims `Read`, `Grep`, `Glob`, `WebFetch` or MCP results.** multi-file-navigation drops to 0% for that reason: v0.4.1 cut file contents the model had asked for, which invites a second read. repeated-file-reads still saves, because a byte-identical second read is replaced by a reference to the first.
- **Almost all of the gain is noisy shell output**: an npm/vite build with hundreds of progress and download lines, and a traceback re-run several times.
- **pytest-noise is 0% on purpose.** Its failing runs save less than 4,000 tokens each, so they are sent verbatim: see [the failing-test floor](#the-failing-test-floor).
- **Regression-hunt saves 0%.** Its outputs are small and distinct, and nothing is trimmed below the 15% / 120-token minimum.
- **The tasks are scripted to be noisy.** They show what the filters do to that kind of output, not how much of a real session is that kind of output. In the overnight session above it was a small share.

**With Claude Code's fixed prefix.** Claude Code also sends roughly 15,000 tokens of system prompt and tool definitions on every request. Vexel never prunes them, and Anthropic caches them. The benchmark adds them to every arm as a computed projection, not a measurement.

| Arm | Cache write | Cache read | Net tokens | Weighted cost, 5-min / 1-hour writes |
| --- | ---: | ---: | ---: | ---: |
| Baseline | 123,045 | 556,195 | — | — |
| vexel-chat | 110,318 (−10.3%) | 528,012 (−5.1%) | −6.0% | −9.5% / −9.8% |
| **vexel-messages** | **112,337 (−8.7%)** | **530,031 (−4.7%)** | **−5.4%** | **−8.1% / −8.3%** |

(v0.4.1: −7.1% tokens, −9.6% weighted cost.) These are short sessions of 5–7 requests. Over a longer session the fixed prefix stays a small cache read each turn while the prunable tail keeps growing. Median prune time is about 0.3 ms per request.

#### The failing-test floor

A failing test run (pytest, jest / vitest, go test, unittest or cargo test) is trimmed only if that saves at least 4,000 tokens. Smaller failing runs are sent verbatim, with every `PASSED` line in place. A run counts as failing if its text reports a failure, not only if it is flagged `is_error`: `pytest | tail` exits 0.

The order in which tests ran is what diagnoses order-dependent failures: shared state, fixture leaks, one test polluting the next. When v0.4.0 dropped the passing lines of a small failing suite, the agent often followed the offload pointer to read that order back. Each such recovery is an extra turn, and on a small suite it costs more than the trim saved. Above 4,000 tokens the trim still pays, and the trimmed text says so above the pointer: `[vexel: failing test run trimmed; the full execution order (every test, in run order) is in the offloaded file below - search it with Grep]`. Passing test runs and failing build logs keep the 120-token floor.

**Live A/B verification** ([`benchmarks/run_hard_order_ab.py`](benchmarks/run_hard_order_ab.py)). 193 pytest tests in a shuffled order, six of which leak state, so that neither grep nor file names reveal which two caused the failure. Each pair was one run of plain `claude` and one of `vexel claude` on `claude-opus-5-5`; cost is Claude Code's own session total. Both arms found the root cause in every run, with no cache breaks.

| Version | Pairs | Vexel vs. plain `claude` | Runs that read `.vexel/offload/` back |
| --- | ---: | ---: | ---: |
| v0.4.0 (no floor) | 4 | +6.9% | 4 / 4 |
| v0.4.1 (4,000-token floor) | 3 | −0.7% | 0 / 3 |

That is a handful of runs: it shows that the floor removed the read-backs, not that Vexel saves money on such a task. It has not been repeated with v0.4.2, which keeps the same floor.

```bash
# offline, deterministic, CI-safe
python benchmarks/run_agent_bench.py --mode dry-run

# real completions on local Ollama (default http://localhost:11434/v1, model qwen2.5:7b)
ollama pull qwen2.5:7b
python benchmarks/run_agent_bench.py --mode live

# live paired A/B with real Claude Code sessions (uses your account; 2 sessions per run)
python benchmarks/run_hard_order_ab.py --runs 3 --model claude-opus-5-5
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

**Synthetic debugging traces** (`benchmarks/run_benchmark.py`): 10 traces replayed as 200 requests through the stateless chat pruner (`vexel prune`, `vexel proxy --stateless-chat`), epoch threshold 500, no offload.

| Metric | Result |
| --- | --- |
| **Tokens at final turn** | 126,495 raw → 121,051 Vexel (**4.3%**) |
| **Constraint retention** | **100%** (30 / 30) |
| **Cache-weighted input cost** | 216,032 → 214,790 token-equivalents (**0.6%**) |
| **Prune latency (200 requests)** | median 0.29 ms, p95 0.92 ms (machine-dependent) |

The traces repeat failures with small differences (line numbers, timestamps, retry counters). Vexel collapses only byte-identical output, so it leaves them alone.

---

## Compatibility

Tested:

- **Claude Code** through `/v1/messages` (`ANTHROPIC_BASE_URL`), streaming included. The `anthropic-*`, `user-agent` and `x-app` headers are forwarded. The proxy logs Anthropic's real `cache_read_input_tokens` / `cache_creation_input_tokens` (with the 5-minute / 1-hour split).
- **`vexel claude`** on Windows (PowerShell and cmd; `claude.cmd` npm shims and `claude.exe`) and on Linux. macOS is covered by CI from v0.4.2 on. A system `HTTP_PROXY` is fine: Claude Code gets `127.0.0.1` and `localhost` added to `NO_PROXY`. Ctrl+C goes to Claude Code, and the proxy stops when Claude Code exits.
- **OpenAI-compatible SDK clients and Ollama** through `/v1/chat/completions` (`OPENAI_BASE_URL`), streaming included. Azure's `api-key` header is forwarded.

Other OpenAI-compatible tools may work by overriding their base URL, but they are not tested. Editors whose model calls go through the vendor's own servers cannot reach a proxy on `127.0.0.1`.

`vexel install` adds an on-demand Claude Code / Cursor skill that suggests `vexel wrap` for long command output. It installs no hooks and no always-on rules, and it replaces stale files it wrote earlier (`--force` replaces any file).

## CLI Commands

| Command | Description |
| --- | --- |
| `vexel claude [args]` | Run Claude Code behind an in-process proxy on a free port and print a token / cache receipt on exit (`--no-offload`, `--port`, `--upstream`, `--quiet-receipt`, `--log-file`, `--claude-bin`; everything else goes to `claude`) |
| `vexel statusline` | One status line for Claude Code: cache hit rate, breaks, cache tokens read / written, tokens saved (`--snippet` prints the settings.json entry, `--url`) |
| `vexel proxy` | Local proxy for Anthropic `/v1/messages` and OpenAI-compatible routes, with `GET /health` and `GET /vexel/stats` (`--upstream`, `--target`, `--port`, `--offload-dir`, `--no-offload`, `--prefix-state-dir`, `--prefix-cache`, `--prefix-ttl`, `--epoch-threshold`, `--stateless-chat`, `--allow-host`) |
| `vexel stats` | Cumulative savings from `prune` / `wrap`, plus the proxy sessions' token usage (main thread and subagents), cache hit rate, breaks, compactions and read-backs |
| `vexel clean` | Delete old offloaded originals of a project that no recent conversation points to (`--older-than DAYS`, default 14; `--all`, `--dry-run`, `--dir`, `--prefix-state-dir`) |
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

`.github/workflows/ci.yml` runs on every push and pull request to `main`, and every Monday to notice new releases of Python or a dependency that break something:

- **CLI tests** (`cli/tests`, Linux, Windows and macOS, Python 3.11, 3.13 and 3.14): 1088 passed, 2 skipped locally for v0.5.1 (Windows, Python 3.10, 3.11, 3.13 and 3.14);
- **backend tests** (`backend/tests`): 721 passed, 5 skipped;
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
