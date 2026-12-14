# vexel-cli

Cache-aware context pruning for LLM coding agents: a local proxy and CLI. Deterministic, local-first, and it makes no LLM calls of its own.

```bash
uv tool install vexel-cli    # or: pip install vexel-cli
```

Three runtime dependencies (`httpx`, `starlette`, `uvicorn`). Only `vexel proxy` touches the network, and only to reach the upstream you point it at. API keys are never logged or stored.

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

On both routes, `tools`, `system`, leading system/developer messages, user messages, `tool_use`, `thinking` / `redacted_thinking`, images, `is_error` tool results and every `cache_control` marker pass through untouched. Only tool results (and, on the chat route, exact-duplicate assistant messages) are ever rewritten:

- **Exact duplicates.** A tool result that repeats an earlier one byte for byte, is at least 40 tokens long, and is longer than the stub becomes `[vexel: duplicate of earlier tool_result <id>]`. Nothing is merged on similarity.
- **Large outputs** (>= 400 tokens on `/v1/messages`). Repeated lines collapse to `[×N]` and repeated stack frames to a marker. That is near-lossless and always allowed. Trimming to 80 lines happens only after the verbatim original was written to the offload directory, and a pointer is appended. If the write fails, the block is sent untrimmed.

Requests Vexel does not change are forwarded as the client's exact bytes, and query strings are kept. SSE streams are relayed as they arrive. Other `/v1/*` routes (`/v1/responses`, `/v1/messages/count_tokens`, …) are streamed through unpruned.

### Prefix tracking on `/v1/messages`

Claude Code re-sends the whole conversation each turn with a `cache_control` breakpoint on the newest message. Anthropic bills the matching prefix as a cache read (0.05× input on Sonnet 5.5 / Opus 5.5) and the rest as a cache write (1.25× for 5-minute, 2× for 1-hour TTL). On current models, `thinking` blocks are also bound to the exact history they were produced in. So already-sent history must never change. The `PrefixTracker` guarantees that:

1. **Replay.** A conversation is keyed by its first message. Each message is chained to the ones before it, so a rewind or edit matches only the shared part. `cache_control` markers are ignored when matching, because Claude Code moves them every turn. The longest matching prefix is replayed exactly as Vexel sent it last time, with the client's current `cache_control` markers.
2. **Tail.** Only newly appended messages are pruned, once. What Vexel sends becomes the cached prefix of every later turn.
3. **Persistence.** Records are written atomically to `--prefix-state-dir` (default `$VEXEL_STATE_DIR` or `~/.vexel/sessions`; private files, kept 7 days, at most 512, swept on start-up). A restarted proxy reloads them and replays the same bytes (`prefix kept=N msg (byte-identical, restored from disk)`).
4. **Upgrade safety.** Each record stores the pruner version and offload fingerprint it was created with. A newer Vexel or a different `--offload-dir` replays the recorded bytes and never re-prunes them.
5. **Mid-session join.** If a conversation with existing history has no record (it started before the proxy, its record expired, or `--prefix-state-dir ''` was used and the proxy restarted), its history is passed through **untouched** and recorded raw. The log reads `prefix join: N msg of untracked history passed through untouched`. Later turns are tail-pruned as usual.
6. **Bounds.** In memory, at most `--prefix-cache` conversations (default 128, LRU), idle for at most `--prefix-ttl` seconds (default 3600). An evicted conversation is reloaded from disk. `--prefix-cache 0` turns tracking off. Requests with no `cache_control` at all are pruned statelessly.

Each request logs one line, with Anthropic's reported cache usage:

```
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.20 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
```

Token counts are approximate. Since 0.3.2 they include `tool_use` inputs and `thinking` blocks as unprunable tokens; 0.3.1 left those out, which inflated its percentages. For OpenAI upstreams, `in` is `prompt_tokens` and `cache_read` is `prompt_tokens_details.cached_tokens`.

### Chat route

`/v1/chat/completions` has no prefix tracking. The system prefix stays byte-identical. Once the tail grows past `--epoch-threshold` tokens (default 500), older tail messages may be stubbed (exact duplicates) or offloaded (`cache_safe=prefix-only`). The newest messages are never touched. Assistant messages and `tool_calls` turns are never removed.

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

Shows cumulative token savings recorded by `prune` and `wrap`.

## Multi-turn agent benchmark

From a clone of the repository:

```bash
python benchmarks/run_agent_bench.py --mode dry-run    # offline, deterministic (what CI runs)
python benchmarks/run_agent_bench.py --mode live       # real completions on local Ollama
```

Six scripted coding tasks run as Baseline, `vexel-chat` and `vexel-messages` (plus `stateless-messages` in dry-run). Failing commands are sent with `is_error`, the cost model uses current Anthropic cache multipliers (reads 0.05×, writes 1.25× for 5-minute or 2× for 1-hour), and dollar figures for Sonnet 5.5 and Opus 5.5 are printed. Results are in the [repository README](https://github.com/vihaanj4ck/vexel#benchmarks).
