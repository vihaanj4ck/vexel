# vexel-cli

Local Claude Code cost & cache-break forensics, plus safe, error-aware tail trimming. MIT licensed, no account, no cloud gateway. Deterministic, and it makes no LLM calls of its own.

```bash
uv tool install vexel-cli    # or: pip install vexel-cli
vexel claude                 # Claude Code behind Vexel; a cost / cache receipt prints on exit
```

Three runtime dependencies (`httpx`, `starlette`, `uvicorn`). Only the proxy (`vexel claude`, `vexel proxy`) touches the network, and only to reach the upstream you point it at. `vexel statusline` talks only to a local proxy. API keys are never logged or stored.

## `vexel claude`

```bash
vexel claude                          # = claude, through Vexel
vexel claude --continue               # claude's arguments pass through verbatim
vexel claude --no-offload -p "fix the failing test"
vexel claude --port 4100 -- --port x  # Vexel options first; after `--`, everything is claude's
```

1. Binds a free port on `127.0.0.1` (or `--port`), starts the proxy in-process, and waits until `GET /health` answers.
2. Runs Claude Code with `ANTHROPIC_BASE_URL` and `VEXEL_PROXY_URL` set to it, sharing your terminal. Ctrl+C goes to Claude Code.
3. When Claude Code exits, it stops the proxy, saves the session to `~/.vexel/stats.json` (for `vexel stats`), prints the receipt on stderr (`--quiet-receipt` to skip it), and exits with Claude Code's exit status.

Claude Code is found as `claude` on `PATH` (`claude.cmd` npm shims are run through `node` directly on Windows; `claude.exe` works too), or via `--claude-bin` / `$VEXEL_CLAUDE_BIN`. If it is missing, Vexel says how to install it and exits 127. Upstream: `--upstream`, else an `ANTHROPIC_BASE_URL` you had already set (a gateway), else `https://api.anthropic.com`. The request log goes to `~/.vexel/logs/claude-<time>-<pid>.log` (the last 20 are kept) or `--log-file`. The other options are the proxy's: `--no-offload`, `--offload-dir`, `--prefix-state-dir`. `vexel claude --vexel-help` lists them; `vexel claude --help` is Claude Code's help.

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

Costs are API list prices for the usage Anthropic reported. On a subscription they show what the usage weighs, not what you are billed. "Saved" is an estimate: the tail tokens Vexel removed, priced as the cache read or write they would have been.

## `vexel statusline`

```bash
vexel statusline --snippet    # prints the snippet below and checks your settings; writes nothing
```

```json
{ "statusLine": { "type": "command", "command": "vexel statusline", "padding": 0 } }
```

```text
vexel | $1.42 | 98.4% cache | 0 breaks | -18.4k tok
vexel | $2.89 | 94.1% cache | 1 break ($0.42: tools) | -18.4k tok
```

It reads Claude Code's JSON payload from stdin and asks the proxy (`--url`, `$VEXEL_PROXY_URL`, or `$ANTHROPIC_BASE_URL` only if it is a local address) for `GET /vexel/stats?session=<session_id>`, with a 150 ms timeout. It always prints one line and exits 0: `vexel | not proxied`, `vexel | proxy offline` or `vexel | ready | no requests yet` when there is nothing to show. If a settings file already has a `statusLine`, `--snippet` names it and does not replace it.

## `vexel proxy`

### Claude Code (Anthropic `/v1/messages`)

```bash
# terminal 1, in your project directory (forwards to https://api.anthropic.com)
vexel proxy

# terminal 2
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

```powershell
# Windows PowerShell, terminal 2
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"; claude
```

`--upstream https://my-gateway` sends Anthropic traffic to another Anthropic-compatible gateway. `--target <url>` serves the OpenAI route on the same port at the same time.

### OpenAI-compatible SDKs and Ollama (`/v1/chat/completions`)

```bash
vexel proxy --target https://api.openai.com/v1     # or http://localhost:11434/v1 (Ollama)
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1
```

These two paths are what the test suite covers. Other OpenAI-compatible clients may work by overriding their base URL, but they are untested.

### What the proxy changes

On both routes, `tools`, `system`, leading system/developer messages, user messages, `tool_use`, `thinking` / `redacted_thinking`, images and every `cache_control` marker pass through untouched. Only newly appended tool results (and, with `--stateless-chat`, exact-duplicate assistant messages) are ever rewritten:

- **Exact duplicates.** A tool result that repeats an earlier one byte for byte, is at least 40 tokens long, and is longer than the stub becomes `[vexel: duplicate of earlier tool_result <id>]`. Nothing is merged on similarity.
- **Large outputs** (>= 400 tokens). Repeated lines collapse to `[×N]` and repeated stack frames to a marker. That is near-lossless and always allowed.
- **Offload-backed trimming** (offload on, block >= 200 tokens). The verbatim original is written to the offload directory **first**, and a pointer is appended. If the write fails, the block is sent untrimmed. A command-specific filter then drops known noise: pytest `PASSED` / `SKIPPED` lines, progress dots and collection chatter; jest / vitest `✓` lines; cargo `Compiling` / `Downloaded`; npm / vite / webpack progress bars, `npm http fetch` and module counts. In build, tsc and cargo output, a repeated warning becomes one line tagged `[×N]`. Each drop leaves a marker such as `[vexel: 118 passing/skipped/progress lines omitted]`. The result is trimmed to 80 lines, but every error line, stack frame, assertion diff and `file:line` pointer is kept past that budget. The rewrite is used only if it saves at least 15% and 120 tokens (4,000 for a failing test run, below).
- **`is_error` results** (new in 0.4.0). These get the same offload-backed treatment, and output no filter recognizes is trimmed with every diagnostic line kept. Without offload (`--no-offload`), or below the thresholds, an error result is sent exactly as the tool produced it.
- **Failing test runs** (0.4.1). A failing (`is_error`) pytest or jest / vitest run is rewritten only if that saves at least **4,000 tokens** (`filters.MIN_ERROR_TEST_SAVING_TOKENS`). Below that it is sent verbatim, `PASSED` lines and all. The execution order is what diagnoses order-dependent failures, and on a small suite an agent that has to follow the pointer to read the order back spends an extra turn that costs more than the trim saved. Above the floor, a note precedes the pointer: `[vexel: failing test run trimmed; the full execution order (every test, in run order) is in the offloaded file below - search it with Grep]`. On the chat route, which has no error flag, output that reads as an error counts as failing. Failing tsc / cargo / build logs keep the 120-token floor.

Requests Vexel does not change are forwarded as the client's exact bytes, and query strings are kept. SSE streams are relayed as they arrive. Other `/v1/*` routes (`/v1/responses`, `/v1/messages/count_tokens`, …) are streamed through unpruned.

### Prefix tracking on `/v1/messages`

Claude Code re-sends the whole conversation each turn with a `cache_control` breakpoint on the newest message. Anthropic bills the matching prefix as a cache read (0.05× input on Sonnet 5.5 / Opus 5.5) and the rest as a cache write (1.25× for 5-minute, 2× for 1-hour TTL). On current models, `thinking` blocks are also bound to the exact history they were produced in. So already-sent history must never change. The `PrefixTracker` guarantees that:

1. **Replay.** A conversation is keyed by its first message. Each message is chained to the ones before it, so a rewind or edit matches only the shared part. `cache_control` markers are ignored when matching, because Claude Code moves them every turn. The longest matching prefix is replayed exactly as Vexel sent it last time, with the client's current `cache_control` markers.
2. **Tail.** Only newly appended messages are pruned, once. What Vexel sends becomes the cached prefix of every later turn.
3. **Persistence.** Records are written atomically to `--prefix-state-dir` (default `$VEXEL_STATE_DIR` or `~/.vexel/sessions`; private files, kept 30 days, at most 4096, swept on start-up). A restarted proxy reloads them and replays the same bytes (`prefix kept=N msg (byte-identical, restored from disk)`).
4. **Upgrade safety.** Each record stores the pruner version and offload fingerprint it was created with. A newer Vexel or a different `--offload-dir` replays the recorded bytes and never re-prunes them.
5. **Mid-session join.** If a conversation with existing history has no record (it started before the proxy, its record expired, or `--prefix-state-dir ''` was used and the proxy restarted), its history is passed through **untouched** and recorded raw. The log reads `prefix join: N msg of untracked history passed through untouched`. Later turns are tail-pruned as usual.
6. **Bounds.** In memory, at most `--prefix-cache` conversations (default 128, LRU), idle for at most `--prefix-ttl` seconds (default 3600). An evicted conversation is reloaded from disk. `--prefix-cache 0` turns tracking off. Requests with no `cache_control` at all are pruned statelessly.

Each request logs one line, with Anthropic's reported cache usage:

```
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
```

Token counts are approximate. Since 0.3.2 they include `tool_use` inputs and `thinking` blocks as unprunable tokens; 0.3.1 left those out, which inflated its percentages. For OpenAI upstreams, `in` is `prompt_tokens` and `cache_read` is `prompt_tokens_details.cached_tokens`.

### Cost, cache breaks and `/vexel/stats`

On Anthropic routes each log line ends with the request's API-equivalent cost (`cost $0.0039`). It is priced by model ID at list prices: Fable 5.2 $8 / $40, Opus 5.5 $4 / $20, Sonnet 5.5 $2 / $10, Haiku 5.5 $0.10 / $0.50 per MTok, and the earlier 5.x / 4.x models. Cache reads are 0.025× on Fable 5.2, 0.05× on the 5.5 models and 0.1× on 4.x. Cache writes are 1.25× (5-minute) or 2× (1-hour), using the `cache_creation` split when Anthropic reports it.

When a turn reads at least 1,024 fewer tokens from cache than the previous turn of the same conversation had cached, the proxy logs a cache break with its cause and its cost (rewrite or uncached price minus the cache-read price):

```
CACHE BREAK: -$0.42 | cause=tools_changed | 105.0k tokens rewritten
CACHE BREAK: -$0.12 | cause=ttl_or_upstream_eviction | 52.0k tokens rewritten | idle 7m00s (past the 5-min TTL)
```

The cause is the first part of the request that differs from the previous turn: `tools_changed`, `system_changed`, or `message_edited_at_<index>`. If nothing differs, it is `ttl_or_upstream_eviction`. Requests are grouped by model and first message, so a model switch or a side request (a title or summary call) is a different conversation, not a break. A rewind is not a break either.

`GET /health` returns `{"ok": true, "service": "vexel-proxy", "version": ...}`. `GET /vexel/stats` returns the totals: requests, cost by component, cache hit rate, breaks (count, wasted dollars, by cause, the most recent ones), and Vexel's trimming and estimated savings. `?session=<id>` adds that Claude Code session's bucket (from `metadata.user_id`). When the proxy stops, its totals are merged into `~/.vexel/stats.json` and shown by `vexel stats`. Accounting never fails or delays a request.

### Chat route

Since 0.4.0, `/v1/chat/completions` uses the same `PrefixTracker`, keyed by the leading system messages and the first user message. Messages sent before are replayed byte-identical, which keeps OpenAI's automatic prefix cache (or a local model's KV cache) hitting. Only new `tool` messages are deduplicated or trimmed behind an offload. Untracked history passes through untouched (`prefix join`). `--stateless-chat` restores 0.3's behavior: once the tail grows past `--epoch-threshold` tokens (default 500), older tail messages may be stubbed or offloaded (`cache_safe=prefix-only`). Assistant messages and `tool_calls` turns are never removed.

### Offloading

On by default for the proxy: `<cwd>/.vexel/offload` (or `$VEXEL_OFFLOAD_DIR`). It lives inside the workspace so an agent can read a pointer back without an out-of-workspace permission prompt, and the proxy warns if you point it outside the working directory. `--no-offload` or `--offload-dir ""` turns it off. A block of at least 200 tokens is written verbatim to `<dir>/<sha256[:12]>.txt`, followed by a pointer:

```
[Vexel offloaded 1,840 tokens -> /home/me/project/.vexel/offload/3f9a1c2b7d40.txt]
```

The pointer holds the resolved absolute path.

Files are content-addressed, so the same text always gets the same pointer and caches stay stable. They are the **raw, unredacted** original: treat the directory like any other local agent log. A directory Vexel creates gets a `.gitignore` of `*`, and writes go through exclusive owner-only temp files.

## `vexel prune`

```bash
vexel prune build.log                       # text: collapse repeats, trim to --max-lines, keep error lines
cat payload.json | vexel prune --json       # message arrays / chat or Anthropic bodies; JSON telemetry
vexel prune --offload-dir .vexel/offload build.log
```

Text mode collapses runs of identical lines (`[×N]`) and repeated stack frames, then trims to `--max-lines` (default 80), marking every gap `[... N lines omitted ...]`. Distinct error and traceback lines are kept past the budget. With `--offload-dir`, the full output is saved first and the pointer is the last line. Content is never redacted or summarized.

## `vexel wrap`

```bash
vexel wrap -- pytest -x --tb=long
vexel wrap --offload-dir .vexel/offload -- npm run build
```

Runs the command and prunes its combined output the same way (UTF-8 safe on Windows). Distinct error lines are kept unless the full output was offloaded. Offloading is off unless you pass `--offload-dir` or set `$VEXEL_OFFLOAD_DIR`.

## `vexel install`

```bash
vexel install                       # Claude Code and Cursor skills in this project
vexel install --target claude --global
```

Installs an on-demand `vexel` skill (with a `description`, so the agent loads it only when it is about to run a long, noisy command). No hooks and no always-on rules. Re-running it refreshes files that an earlier `vexel install` wrote and keeps files you edited, unless you pass `--force`. It also removes the `vexel hook-post-tool` hooks and the always-on Cursor rule that 0.3.0 installed. (`vexel hook-post-tool` itself remains a silent no-op, so a leftover hook never errors.)

## `vexel stats`

Shows cumulative token savings recorded by `prune` and `wrap`. It also shows the proxy sessions (`vexel claude` and `vexel proxy`): total API-equivalent cost, cache hit rate, breaks and what they cost, tail tokens trimmed, and the last session.

## Multi-turn agent benchmark

From a clone of the repository:

```bash
python benchmarks/run_agent_bench.py --mode dry-run    # offline, deterministic (what CI runs)
python benchmarks/run_agent_bench.py --mode live       # real completions on local Ollama
```

Six scripted coding tasks run as Baseline, `vexel-chat` and `vexel-messages` (plus `stateless-messages` in dry-run). The dry-run fails if any tracked arm rewrites an already-sent prefix, loses a needed fact, or leaves an offload pointer that does not read back the original. Failing commands are sent with `is_error`, the cost model uses current Anthropic cache multipliers (reads 0.05×, writes 1.25× for 5-minute or 2× for 1-hour), and dollar figures for Sonnet 5.5 and Opus 5.5 are printed. Results are in the [repository README](https://github.com/vihaanj4ck/vexel#benchmarks).
