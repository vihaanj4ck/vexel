# vexel-cli

Local Claude Code token & cache-break forensics, plus safe, error-aware tail trimming. MIT licensed, no account, no cloud gateway. Deterministic, and it makes no LLM calls of its own.

```bash
uv tool install vexel-cli    # or: pip install vexel-cli
vexel claude                 # Claude Code behind Vexel; a token / cache receipt prints on exit
```

Three runtime dependencies (`httpx`, `starlette`, `uvicorn`). Only the proxy (`vexel claude`, `vexel proxy`) touches the network, and only to reach the upstream you point it at. `vexel statusline` talks only to a local proxy. API keys are never logged or stored.

## `vexel claude`

**Always resume a Vexel session with `vexel claude --resume`** (or `--continue`), so its history is replayed byte for byte as it was sent. Plain `claude --resume` sends the untrimmed originals. If anything was trimmed in that session, everything from the first trimmed block on is written to the cache again, and **on Claude Opus 5.6 and Sonnet 5.6 the API can refuse the request with HTTP 400**: these models sign each `thinking` block over the system prompt, the tools and all messages before it (preserved thinking), so the history must be exactly what was sent before. Losing Vexel's record of the session has the same effect (see [Persistence](#prefix-tracking-on-v1messages)). If it happens, start a new session.

```bash
vexel claude                          # = claude, through Vexel
vexel claude --resume                 # claude's arguments pass through verbatim
vexel claude --no-offload -p "fix the failing test"
vexel claude --port 4100 -- --port x  # Vexel options first; after `--`, everything is claude's
```

1. Binds a free port on `127.0.0.1` (or `--port`), starts the proxy in-process, and waits until `GET /health` answers.
2. Runs Claude Code with `ANTHROPIC_BASE_URL` and `VEXEL_PROXY_URL` set to it, `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` unless you set it yourself (so that Claude Code says when it compacts), and `127.0.0.1` and `localhost` added to `NO_PROXY`, sharing your terminal. Ctrl+C goes to Claude Code.
3. When Claude Code exits, it stops the proxy, saves the session to `~/.vexel/stats.json` (for `vexel stats`), prints the receipt on stderr (`--quiet-receipt` to skip it), and exits with Claude Code's exit status.

Claude Code is found as `claude` on `PATH` (on Windows, `claude.exe`, or an npm `claude.cmd` shim, which is run without `cmd.exe`; for any other `.cmd` the arguments are quoted so that `&`, `|` or `%` in a prompt stay text), or via `--claude-bin` / `$VEXEL_CLAUDE_BIN`. If it is missing, Vexel says how to install it and exits 127. Upstream: `--upstream`, else an `ANTHROPIC_BASE_URL` you had already set (a gateway), else `https://api.anthropic.com`. The request log goes to `~/.vexel/logs/claude-<time>-<pid>.log` (the last 20 are kept) or `--log-file`. The other options are the proxy's: `--no-offload`, `--offload-dir`, `--prefix-state-dir`. `vexel claude --vexel-help` lists them; `vexel claude --help` is Claude Code's help.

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

- **Usage**, **Cache**: the API's own numbers. *Wasted* tokens are those a cache break forced to be written to the cache again.
- **Agents** (only if there were subagents): the same numbers for the main thread and for all subagents together. **Compactions** (only if there were any): how many, and what triggered them. A compaction counts when the compacted history is first used, not if you cancel it.
- **Saved**: what Vexel kept out of the prompts that were really sent, an estimate from its approximate counter. A trimmed block counts as cache write on the turn it is new (or rewritten after a break), and as cache read on every later request that carries it. A request that never happened is never counted.
- **Offloads**: originals saved to disk, and how often the agent read one back (with `Read`, a shell command such as `cat`, or another call that returned exactly the same text), with the approximate number of tokens those reads returned. Each read-back counts once, however many later requests carry it.

There are no dollar figures: rate cards, tiers and surcharges change faster than a local tool is upgraded, and subscriptions are not billed per token. Token counts work for every model. (v0.4.0 and v0.4.1 had a built-in price list; `vexel stats` still reads their history and leaves the old dollar totals in the file.)

## `vexel statusline`

```bash
vexel statusline --snippet    # prints the snippet below and checks your settings; writes nothing
```

```json
{ "statusLine": { "type": "command", "command": "vexel statusline", "padding": 0 } }
```

```text
vexel | 94.7% cache | 0 breaks | 636.2k read, 35.9k write | ~81.2k saved
vexel | 94.0% cache | 1 break (35.9k wasted: tools) | 1.31M read, 83.9k write | ~264.2k saved
```

It reads Claude Code's JSON payload from stdin and asks the proxy (`--url`, `$VEXEL_PROXY_URL`, or `$ANTHROPIC_BASE_URL` only if it is a local address) for `GET /vexel/stats?session=<session_id>`, with a 150 ms timeout. It always prints one line and exits 0: `vexel | not proxied`, `vexel | proxy offline` or `vexel | ready | no requests yet` when there is nothing to show. If several sessions share one proxy, each status line shows its own. If a settings file already has a `statusLine`, `--snippet` names it and does not replace it.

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

Also set `CLAUDE_CODE_GATEWAY_HINT_HEADERS=1` in terminal 2 to have compactions recognized and counted, and usage grouped by prompt. Without it, Claude Code sends only its session and agent ids. (`vexel claude` sets it.) Vexel reads these headers and does not forward them.

The proxy answers only requests that were addressed to this machine: the `Host` must be `127.0.0.1`, `localhost` or `[::1]`, and so must the `Origin` if there is one (browsers send it). Everything else gets a 403, so a web page you have open cannot use your `--target` (a local Ollama, say) or read `/vexel/stats`, not even by pointing its own domain at `127.0.0.1` (DNS rebinding). If you reach the proxy under another name, for example from a container, start it with `--allow-host host.docker.internal` (repeatable). With `--host` set to a non-loopback address, IP addresses are accepted as `Host` too.

`--upstream https://my-gateway` sends Anthropic traffic to another Anthropic-compatible gateway. `--target <url>` serves the OpenAI route on the same port at the same time.

### OpenAI-compatible SDKs and Ollama (`/v1/chat/completions`)

```bash
vexel proxy --target https://api.openai.com/v1     # or http://localhost:11434/v1 (Ollama)
export OPENAI_BASE_URL=http://127.0.0.1:4000/v1
```

These two paths are what the test suite covers. Other OpenAI-compatible clients may work by overriding their base URL, but they are untested.

### What the proxy changes

On both routes, `tools`, `system`, leading system/developer messages, user messages, `tool_use`, `thinking` / `redacted_thinking`, images and every `cache_control` marker pass through untouched. Only newly appended tool results (and, with `--stateless-chat`, exact-duplicate assistant messages) are ever rewritten:

- **Exact duplicates**, of any tool. A tool result that repeats an earlier one byte for byte, is at least 40 tokens long, and is longer than the stub becomes `[vexel: duplicate of earlier tool_result <id> (Bash make); full output: <path>]`; the path is there if the first copy was trimmed. If a *different* call returns the original of a trimmed result (`cat $F`, a background task's output), it may be reading the offload back, so it is sent whole. Nothing is merged on similarity.
- **Everything below applies to shell tools only** (`Bash`, `PowerShell`, `BashOutput`, and the usual names in other agents: `shell`, `exec`, `run_command`, ...; new in 0.4.2). Results of `Read`, `Grep`, `Glob`, `WebFetch`, MCP tools and unknown tools are forwarded whole. So is an offloaded original that the agent reads back, whichever tool it uses, and (since 0.5.1) the output of a shell command that does nothing but show files or a diff: `cat`, `head`, `tail`, `sed -n`, `git diff`, `git show` and the like, also after `cd`, in a `for` loop or piped into each other. `make; cat build.log` or `cat log | sort` is trimmed as usual.
- **Large outputs** (>= 400 tokens). Repeated lines collapse to `[×N]` and repeated stack frames to a marker. That is near-lossless and always allowed.
- **Offload-backed trimming** (offload on, block >= 200 tokens). The verbatim original is written to the offload directory **first**, and a pointer is appended. If the write fails, the block is sent untrimmed. A command-specific filter then drops known noise: pytest `PASSED` / `SKIPPED` lines, progress dots and collection chatter; jest / vitest `✓` lines; go test `=== RUN` / `--- PASS`; unittest `... ok`; cargo `Compiling` / `Downloaded` and `test ... ok`; npm / vite / webpack progress bars, `npm http fetch` and module counts. In build, tsc and cargo output, a repeated warning becomes one line tagged `[×N]`. Each drop leaves a marker such as `[vexel: 118 passing/skipped/progress lines omitted]`. The result is trimmed to 80 lines, but recognized error and diagnostic lines are kept past that budget (with the full original always saved to `.vexel/offload/`): error messages, stack frames, assertion diffs, linter findings and `file:line` pointers. Since 0.5.1 that includes shell and system failures (`make: ***`, `Killed`, `fatal:`, `command not found`, timeouts), counts (`2 errors generated`, `Failures: 1`), TAP and PHPUnit failures and container states (`CrashLoopBackOff`), and terminal colors do not hide them. Recognition is by pattern: an error in unusual words can be cut, and then only the saved original has it. Any other log keeps its first and last recognized error lines, at most 200 in all. The rewrite is used only if it saves at least 15% and 120 tokens (4,000 for a failing test run, below).
- **`is_error` results** (new in 0.4.0). These get the same offload-backed treatment, and output no filter recognizes is trimmed with every recognized diagnostic line kept. Without offload (`--no-offload`), or below the thresholds, an error result is sent exactly as the tool produced it.
- **Failing test runs.** A failing pytest, jest / vitest, go test, unittest or cargo test run is rewritten only if that saves at least **4,000 tokens** (`filters.MIN_ERROR_TEST_SAVING_TOKENS`). Below that it is sent verbatim, `PASSED` lines and all. The execution order is what diagnoses order-dependent failures, and on a small suite an agent that has to follow the pointer to read the order back spends an extra turn that costs more than the trim saved. Above the floor, a note precedes the pointer: `[vexel: failing test run trimmed; the full execution order (every test, in run order) is in the offloaded file below - search it with Grep]`. Since 0.4.2 the text decides, with or without `is_error` (`pytest | tail` exits 0). Failing tsc / cargo / build logs keep the 120-token floor.
- **Very long lines.** Lines over 4,000 characters are matched on their first and last 2,000 characters, so minified or base64 output cannot stall the proxy. An error word in the middle of such a line is not seen; the original is still offloaded before anything is trimmed.

Requests Vexel does not change are forwarded as the client's exact bytes, and query strings are kept. SSE streams are relayed as they arrive. A compressed request (`Content-Encoding: gzip`, `br`, ...) is forwarded as it is, neither trimmed nor counted. Cookies set by the upstream reach the client that caused them and are not kept by the proxy. `/v1/messages/count_tokens` gets the history as `/v1/messages` sent it, with nothing new trimmed, recorded or counted in the stats. Other `/v1/*` routes (`/v1/responses`, `/v1/messages/batches`, …) are streamed through unpruned.

### Prefix tracking on `/v1/messages`

Claude Code re-sends the whole conversation each turn with a `cache_control` breakpoint on the newest message. Anthropic bills the matching prefix as a cache read (0.05× input on Sonnet 5.5 / Opus 5.5) and the rest as a cache write (1.25× for 5-minute, 2× for 1-hour TTL). Claude Opus 5.6 and Sonnet 5.6 also sign each `thinking` block over the exact `system`, `tools` and messages it was produced from, and refuse a request whose history differs (HTTP 400). So already-sent history must never change, with or without prompt caching. The `PrefixTracker` guarantees that:

1. **Replay.** A conversation is keyed by its first message. Each message is chained to the ones before it, so a rewind or edit matches only the shared part. `cache_control` markers are ignored when matching, because Claude Code moves them every turn, and a string counts as the one text block it stands for (since 0.5.1; records of older versions are still found). The longest matching prefix is replayed exactly as Vexel sent it last time, with the client's current `cache_control` markers.
2. **Tail.** Only newly appended messages are pruned, once. What Vexel sends becomes the cached prefix of every later turn.
3. **Persistence.** Records are written atomically to `--prefix-state-dir` (default `$VEXEL_STATE_DIR` or `~/.vexel/sessions`; private files, kept 30 days, at most 4096, swept on start-up). A save that fails is reported and retried on the next turn. A restarted proxy reloads them and replays the same bytes (`prefix kept=N msg (byte-identical, restored from disk)`). A record is the only place that says what was trimmed: if it is lost, a session with trimmed output misses its cache, and on the 5.6 models it can be refused with HTTP 400.
4. **Upgrade safety.** Each record stores the pruner version and offload fingerprint it was created with. A newer Vexel or a different `--offload-dir` replays the recorded bytes and never re-prunes them.
5. **Mid-session join.** If a conversation with existing history has no record (it started before the proxy, its record expired, or `--prefix-state-dir ''` was used and the proxy restarted), its history is passed through **untouched** and recorded raw. A warning is logged, and the request's line reads `prefix join: N msg of untracked history passed through untouched`. Later turns are tail-pruned as usual. The same goes for a gap: turns sent with plain `claude --continue` between two `vexel claude` runs stay as they were sent (`N msg not on record passed through untouched`), and only what follows the last reply is pruned.
6. **Bounds.** In memory, at most `--prefix-cache` conversations (default 128, LRU), idle for at most `--prefix-ttl` seconds (default 3600). An evicted conversation is reloaded from disk. `--prefix-cache 0` turns tracking off, and `/v1/messages` is then forwarded unchanged. Requests with no `cache_control` are tracked like any other. (Until 0.5.1 both were pruned statelessly, which could rewrite history already sent.)

#### Message Threads and Resumable Messages

[Message Threads](https://platform.claude.com/docs/en/build-with-claude/message-threads) (`thread: {"type": "create"}`, then `"continue"` with a `previous_message_id`) send only the new messages; the API keeps the rest. For each response id Vexel remembers, in memory, the tool calls of the thread, the results it trimmed, and hashes of the `system` and `tools` it started with (at most 512 responses, 2 hours):

- A tool result on a `continue` is matched to the call in the reply before it, so shell output is trimmed and `Read` output is not, as in any other request.
- Trimmed blocks the thread still holds keep counting as saved, by whether the API read or wrote that part.
- A `404 thread_not_found` is counted as an expired thread (`expired_threads`), not as an error. After it the client sends the full conversation in a new `create`. The results in it are sent as the thread had them, also after a proxy restart.
- A `continue` of a response Vexel has not seen (the proxy was restarted in between) is passed through untouched. Its read-backs are counted if the result is a whole offloaded original, or else once the client sends the full conversation again. Calls made after that are handled as usual.

With [Resumable Messages](https://platform.claude.com/docs/en/build-with-claude/resumption), what matters is whether a request carries a token:

- `resumption: {"type": "enabled"}` without a `token` only allows the response to pause. The request is tracked, trimmed and replayed like any other, so a tool loop can enable it on every turn, or start to in the middle of a conversation.
- With a `token` the request goes on with a paused response, and the API answers `resumption_request_changed` if its messages differ from the paused request's. Vexel replays every message it has on record as it was sent, also in a new thread after the old one expired, and leaves the others untouched. JSON keys keep the client's order. The log reads `resumed turn: N msg as sent before, nothing trimmed`.

A resumed turn is never a cache break. With `--prefix-cache 0` it is forwarded unchanged, like every request.

Each request logs one line, with Anthropic's reported cache usage:

```
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
```

Token counts are approximate. Since 0.3.2 they include `tool_use` inputs and `thinking` blocks as unprunable tokens; 0.3.1 left those out, which inflated its percentages. For OpenAI upstreams, `in` is `prompt_tokens` and `cache_read` is `prompt_tokens_details.cached_tokens`.

### Tokens, cache breaks and `/vexel/stats`

When a turn reads at least 1,024 fewer tokens from the cache than an earlier turn left there for the part of the conversation both share, the proxy logs a cache break, with the tokens that had to be written again and the cause:

```
CACHE BREAK: 35.9k wasted cache-write tokens | cause=tools_changed | idle 29s
CACHE BREAK: 52.0k wasted cache-write tokens | cause=ttl_expired | idle 7m00s (past the 5-min TTL)
CACHE BREAK: 88.4k wasted cache-write tokens | cause=model_changed (also changed: effort) | idle 41s
```

| Cause | When |
| --- | --- |
| `ttl_expired` | the entry was idle for longer than its own TTL (`cache_control.ttl`: 5 minutes or 1 hour), counted from the start of the last request that used it |
| `model_changed`, `tools_changed`, `system_changed`, `speed_changed`, `tool_choice_changed`, `thinking_changed`, `effort_changed`, `params_changed` | that part of the request differs (the most invalidating one is named first) |
| `message_edited_at_<index>` | a message was changed in place and the history after it kept; 0 is the first message |
| `cache_ttl_changed`, `beta_header_changed` | only that differs |
| `upstream_eviction` | nothing differs and the TTL had not passed |

Conversations are told apart by Claude Code's session and agent ids (other clients: by the first message), and up to 32 branches of each are remembered. A request is compared with the branch it shares most with, and only that shared part is expected in the cache. So forks, subagents, side requests, rewinds, and a rewind followed by a new prompt are not breaks. A string and the one text block it stands for count as the same message.

A compaction is not a break either. Claude Code marks the request that writes the summary (`x-claude-code-compaction`) and the first one after it (`x-claude-code-context-compacted`): neither is checked, and what the old history had cached is forgotten, so the next check starts from the compacted history. A subagent that compacts starts afresh on its own; the main thread's expectations stay.

`GET /health` returns `{"ok": true, "service": "vexel-proxy", "version": ...}`. `GET /vexel/stats` returns the totals: requests, `tokens` by bucket, cache hit rate, `cache_breaks` (count, wasted cache-write tokens, by cause, the most recent ones), and under `vexel` the tokens pruned, the estimated savings by bucket (`saved_cache_write_tokens`, `saved_cache_read_tokens`, `saved_uncached_in_tokens`), `offload_files`, `offload_reads` and `offload_readback_tokens`. `agents` has the same token buckets, breaks and savings for `main`, for all `subagents` (with their `count`) and, under `by_id`, for the 50 most recent subagents with the `parent` that started them; `main` and `subagents` add up to the totals. `prompts` groups them by the user prompt they served, and `compactions` has a `count` and `by_trigger`. `?session=<id>` adds that Claude Code session's bucket (from `metadata.user_id`, else the `x-claude-code-session-id` header). The `cost_usd` and other `*_usd` fields of 0.4.0 / 0.4.1 are gone. When the proxy stops, its totals are merged into `~/.vexel/stats.json` and shown by `vexel stats`. Accounting never fails or delays a request.

### Chat route

Since 0.4.0, `/v1/chat/completions` uses the same `PrefixTracker`, keyed by the leading system messages and the first user message. Messages sent before are replayed byte-identical, which keeps OpenAI's automatic prefix cache (or a local model's KV cache) hitting. Only new `tool` messages are deduplicated, or trimmed behind an offload if a shell tool produced them. Untracked history passes through untouched (`prefix join`). `--stateless-chat` restores 0.3's behavior: once the tail grows past `--epoch-threshold` tokens (default 500), older tail messages may be stubbed or offloaded (`cache_safe=prefix-only`). Assistant messages and `tool_calls` turns are never removed.

### Offloading

On by default for the proxy: `<cwd>/.vexel/offload` (or `$VEXEL_OFFLOAD_DIR`). It lives inside the workspace so an agent can read a pointer back without an out-of-workspace permission prompt, and the proxy warns if you point it outside the working directory. `--no-offload` or `--offload-dir ""` turns it off. A block of at least 200 tokens is written verbatim to `<dir>/<sha256[:12]>.txt`, followed by a pointer:

```
[Vexel offloaded 1,840 tokens -> /home/me/project/.vexel/offload/3f9a1c2b7d40.txt]
```

The pointer holds the resolved absolute path.

Files are content-addressed, so the same text always gets the same pointer and caches stay stable. They are the **raw, unredacted** original: treat the directory like any other local agent log. A directory Vexel creates gets a `.gitignore` of `*`, and writes go through exclusive owner-only temp files.

When `vexel claude` or `vexel proxy` starts, it deletes old originals in the background: files in a `.vexel/offload` directory that have not been offloaded again for 30 days, unless a conversation used in that time points to them. `VEXEL_OFFLOAD_TTL_DAYS` changes the number of days (`0`: never). A directory with another name (`--offload-dir`, `$VEXEL_OFFLOAD_DIR`) is never cleaned up automatically.

## `vexel clean`

```bash
vexel clean                     # delete offloaded originals older than 14 days in ./.vexel/offload,
                                # except those a recent conversation points to
vexel clean --older-than 3      # ... older than 3 days (0: every file up to now)
vexel clean --all               # ... all of them, needed or not
vexel clean --dry-run           # only say how many files and bytes would go
vexel clean --dir ~/my-project  # another project
```

It prints one line: `Removed 18 offload files (4.2 MB) older than 14 days from .vexel/offload`. A file's age is the time since that text was last offloaded. Like the automatic clean-up, it keeps files that a saved conversation points to, if that was used in the last 14 days (or `--older-than` days, if more), and says how many. It looks for conversations in `--prefix-state-dir` (default `$VEXEL_STATE_DIR` or `~/.vexel/sessions`): give it the directory your proxy uses. `--all` skips this check, and a deleted original can no longer be read back, so do not use it while an agent is working. Both delete only regular files named `<12 hex digits>.txt`, never follow links, and refuse a `.vexel` or `offload` directory that is itself a link.

## `vexel prune`

```bash
vexel prune build.log                       # text: collapse repeats, trim to --max-lines, keep recognized error lines
cat payload.json | vexel prune --json       # message arrays / chat or Anthropic bodies; JSON telemetry
vexel prune --offload-dir .vexel/offload build.log
```

Text mode collapses runs of identical lines (`[×N]`) and repeated stack frames, then trims to `--max-lines` (default 80), marking every gap `[... N lines omitted ...]`. Distinct recognized error and traceback lines are kept past the budget. With `--offload-dir`, the full output is saved first and the pointer is the last line. Content is never redacted or summarized.

## `vexel wrap`

```bash
vexel wrap -- pytest -x --tb=long
vexel wrap --offload-dir .vexel/offload -- npm run build
```

Runs the command and prunes its combined output the same way (UTF-8 safe on Windows). Distinct recognized error lines are kept unless the full output was offloaded. Offloading is off unless you pass `--offload-dir` or set `$VEXEL_OFFLOAD_DIR`.

## `vexel install`

```bash
vexel install                       # Claude Code and Cursor skills in this project
vexel install --target claude --global
```

Installs an on-demand `vexel` skill (with a `description`, so the agent loads it only when it is about to run a long, noisy command). No hooks and no always-on rules. Re-running it refreshes files that an earlier `vexel install` wrote and keeps files you edited, unless you pass `--force`. It also removes the `vexel hook-post-tool` hooks and the always-on Cursor rule that 0.3.0 installed. (`vexel hook-post-tool` itself remains a silent no-op, so a leftover hook never errors.)

## `vexel stats`

Shows cumulative token savings recorded by `prune` and `wrap`. It also shows the proxy sessions (`vexel claude` and `vexel proxy`): tokens by bucket (split between main thread and subagents if there were any), cache hit rate, breaks and the cache-write tokens they wasted, compactions, tokens trimmed and saved, offloads and read-backs, and the last session. The file is locked while it is updated, so parallel sessions lose nothing. A damaged file is renamed to `stats.json.corrupt-<time>` before new totals are started.

## Multi-turn agent benchmark

From a clone of the repository:

```bash
python benchmarks/run_agent_bench.py --mode dry-run    # offline, deterministic (what CI runs)
python benchmarks/run_agent_bench.py --mode live       # real completions on local Ollama
python benchmarks/run_hard_order_ab.py --runs 3        # live A/B with real Claude Code sessions (uses your account)
```

Six scripted coding tasks run as Baseline, `vexel-chat` and `vexel-messages` (plus `stateless-messages` in dry-run). The dry-run fails if any tracked arm rewrites an already-sent prefix, loses a needed fact, or leaves an offload pointer that does not read back the original. Failing commands are sent with `is_error`. It reports cache-read and cache-write tokens, and a weighted cost in base-input-token equivalents (reads 0.05×, writes 1.25× for 5-minute or 2× for 1-hour). In v0.4.2 and v0.5.0 `vexel-messages` keeps 29.7% of the conversation tail's tokens out (5.4% once Claude Code's fixed system prompt and tools are counted); v0.4.1 showed 38.6%, because it also trimmed file reads.

`run_hard_order_ab.py` runs plain `claude` against `vexel claude` on an order-dependent test failure. v0.4.0: 4 of 4 Vexel runs read the offload back, +6.9% cost. v0.4.1, with the 4,000-token floor: 0 of 3, −0.7%. All results are in the [repository README](https://github.com/vihaanj4ck/vexel#benchmarks).
