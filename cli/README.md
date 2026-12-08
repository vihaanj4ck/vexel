# vexel-cli

Deterministic context pruning for LLM agent loops — fully local, makes no API calls of its own.

## Install

```bash
uv tool install vexel-cli    # includes the local proxy (httpx, starlette, uvicorn)
```

(`vexel-cli[proxy]` still installs; the extra is now a no-op.) Everything runs
locally. No command needs a network call except `vexel proxy`, which talks only
to the upstream you point it at.

## Commands

| Command | Description |
|---------|-------------|
| `vexel prune [file]` | Prune text, a message array or a chat request body from file or stdin |
| `vexel proxy [--target <url>]` | Local proxy: OpenAI `/v1/chat/completions` and native Anthropic `/v1/messages` (Claude Code), pruned before forwarding |
| `vexel wrap -- <cmd>` | Run a command and prune its output |
| `vexel install [--target cursor\|claude\|all]` | Install IDE rules / skills (no hooks; removes hooks installed by 0.3.0) |
| `vexel stats` | Show cumulative token savings |

## Examples

```bash
# Prune a noisy build log
vexel prune build.log

# JSON telemetry
cat output.txt | vexel prune --json

# Wrap a noisy test run so the IDE gets clean output
vexel wrap -- pytest -x --tb=long

# Install Vexel rules / skills into your project
vexel install
vexel install --target cursor
vexel install --global --target claude
```

## How it works

Vexel's pruning is fully deterministic (no LLM calls):

1. **Collapse** runs of identical consecutive lines into one line tagged `[×N]`
2. **Deduplicate** stack frames repeated within one traceback (chained and separate tracebacks stay whole), marked `[... N repeated frame lines omitted ...]`
3. **Preserve** error headers (including `KeyError:`-style exception names), exit codes, file paths, line numbers
4. **Trim** to max lines from the tail, keeping important head lines; every gap is marked `[... N lines omitted ...]`

Content is never redacted: rewriting `password = hash_password(raw)` would corrupt code.

For conversation arrays (`prune_messages`):

- **KEEP** all user/system/developer messages and anything with errors, paths, or constraints
- **COMPRESS** long tool/assistant blocks to their first sentence
- **DROP** exact, byte-identical duplicates (a `>` vs `>=` or `failures=3` vs `failures=2` change is never a duplicate); assistant messages and `tool` results with a `tool_call_id` are stubbed instead, e.g. `[vexel: duplicate of earlier tool_result call_3]`

Cache-aware rules, matching the backend optimizer:

- **Immutable prefix:** the leading system/developer messages (and `kind: "constraint"` items) are never changed, so provider prefix caches stay valid.
- **Epoch gating** (`--epoch-threshold N`): only the part of the tail below the last multiple of N tail tokens is triaged; newer messages pass through untouched until the tail grows by another N tokens.
- **Recency tail** (`--recency-tail`, default 4): the latest messages are never compressed.
- **OpenAI tool protocol and role alternation:** assistant messages are never removed, assistant `tool_calls` turns are always kept, and a duplicate `tool` result is replaced with a short stub.

## Local proxy

```bash
vexel proxy --target https://api.openai.com/v1        # or https://openrouter.ai/api/v1,
                                                      # https://api.groq.com/openai/v1,
                                                      # http://localhost:11434/v1 (Ollama)
# then point your client at http://127.0.0.1:4000/v1
```

`POST /v1/chat/completions` bodies are pruned (default `--epoch-threshold 500`) and
forwarded with your `Authorization` (or Azure `api-key`) header and query string;
SSE streams are relayed byte for byte, and a request Vexel did not change is
forwarded as your exact bytes. Other `/v1/*` routes pass through unchanged. One
line is printed per request:

```
vexel  3,655 -> 315 tok (91.4% saved, -3,340)  prune 0.07 ms  cache_safe=prefix-only  stream -> 200
```

`cache_safe=prefix-only` means the system prefix is byte-identical but earlier
history was rewritten, which an upstream prefix cache may already hold.

API keys are never logged or stored.

### Claude Code quickstart

```bash
# terminal 1: the proxy (Anthropic route -> https://api.anthropic.com)
vexel proxy --offload-dir .vexel/offload

# terminal 2: Claude Code, pointed at the proxy
ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude
```

```powershell
# Windows PowerShell, terminal 2
$env:ANTHROPIC_BASE_URL = "http://127.0.0.1:4000"; claude
```

`--offload-dir` is optional (see below); add `.vexel/` to your `.gitignore` if you
keep it inside a repository. Other options: `--upstream https://my-gateway` for any
Anthropic-compatible gateway, `--target https://api.openai.com/v1` to serve the
OpenAI route at the same time.

### Anthropic `/v1/messages` (Claude Code, Anthropic SDK)

`POST /v1/messages` is forwarded with its query string and with `x-api-key`,
`authorization`, every `anthropic-*` header, `user-agent` and `x-app` preserved; streaming (SSE) and plain
responses are relayed unchanged. `/v1/messages/count_tokens` and other
Anthropic-looking `/v1/*` calls pass through unpruned. `tools` and `system` are
never modified, messages are never removed (duplicates become stubs), and
`tool_use`, `thinking`, image and `is_error` blocks pass through untouched.

#### Tail-only prefix tracking (new in 0.3.0)

Claude Code re-sends the whole conversation every turn with either top-level
(automatic) `cache_control` or a breakpoint moved onto the newest message. Anthropic
bills the part of a request that matches an earlier cached request at **10%** of the
input price (a cache read) and the rest at 125% (a cache write). A stateless pruner
can only keep that discount by freezing everything up to the breakpoint, which here
means the whole history: in 0.2.x nothing was pruned for Claude Code.

0.3.0 keeps a small in-memory record, per conversation, of exactly what it sent:

1. A conversation is keyed by a hash of `(tools, system, first message)`; each
   message is chained to the ones before it, so a rewind or edit matches only the
   shared part. `cache_control` markers are ignored when matching, because Claude
   Code moves them every turn.
2. The longest prefix that matches the previous turn is **replayed with the same
   content Vexel sent last time**, so Anthropic's prefix lookup still hits and you
   keep the 90% cache-read discount. The `cache_control` markers are always the
   client's current ones, never stripped or moved.
3. Only the **newly appended tail** (the messages Anthropic has never seen) is
   pruned, once, even when it carries the trailing breakpoint:
   - a non-error `tool_result` that repeats an earlier one byte for byte becomes a
     stub naming the earlier `tool_use_id` (or an offload pointer);
   - a large non-error `tool_result` (>= 400 tokens) is log-pruned: repeated lines
     and stack frames collapse. With `--offload-dir`, it is also trimmed to 80 lines
     (error, exit-code and path lines plus the newest output) once the original is
     saved, with a pointer appended, so nothing is lost. If the write fails the
     block is sent untrimmed and one warning is printed.
   Because what Vexel sends for a message becomes the cached prefix of every later
   turn, the pruned tail is also what Anthropic writes to the cache: smaller cache
   writes now, cheaper cache reads afterwards.
4. Memory stays bounded: at most `--prefix-cache` conversations (default 128, LRU)
   that expire after `--prefix-ttl` idle seconds (default 3600). `--prefix-cache 0`
   restores the stateless 0.2 behaviour. The record lives only in proxy RAM. Tail
   pruning is prefix-pure (what is sent for a message depends only on the messages
   up to it), so after a restart, an expiry or a `tools` change the whole history
   is pruned exactly as before, with no re-inflation to raw history.

Requests that cache no message (no top-level or message-level `cache_control`) are
pruned statelessly as before. Each request logs the split plus what the upstream
reported about caching:

```
vexel  5,382 -> 2,764 tok (48.6% saved, -2,618)  prune 0.2 ms  cache_safe=yes  prefix kept=3 msg (byte-identical)  tail 2 msg 2,697 -> 79 tok  offloaded=1  usage in=12 out=340 cache_read=2,685 cache_write=79  json -> 200
```

Anthropic `in` excludes cached tokens; `cache_read` / `cache_write` are
`cache_read_input_tokens` / `cache_creation_input_tokens`. For OpenAI upstreams
`in` is `prompt_tokens` and `cache_read` is `prompt_tokens_details.cached_tokens`
(streams report usage only when the client asks for it with `stream_options`).

## Reversible local offloading (opt-in)

```bash
vexel proxy --offload-dir ~/.vexel/offload
vexel prune --offload-dir ~/.vexel/offload < payload.json     # or: export VEXEL_OFFLOAD_DIR=...
```

Off by default. When on, a block Vexel would drop or compress that is at least
200 tokens is first written verbatim to `<dir>/<sha256[:12]>.txt` and replaced by
a one-line pointer, so an agent can read the original instead of re-running the
command:

```
[Vexel offloaded 1,840 tokens -> /home/me/.vexel/offload/3f9a1c2b7d40.txt]
```

Files are content-addressed (same text, same file and pointer, so provider caches
stay stable) and are the **raw, unredacted** original, so treat the directory like
any other local agent log. A directory Vexel creates gets a `.gitignore` of `*`;
files are written through exclusive owner-only temp files. With `--offload-dir`,
text mode trims lines only after the original was written. Text mode (`vexel prune build.log`) keeps the pruned
view and appends the pointer as its last line. Offloading exists only in the CLI;
the stateless web API never writes payloads to disk.

## Multi-turn agent benchmark

From a clone of the repository:

```bash
# offline and deterministic (what CI runs): token savings, cache-prefix stability, pointer checks
python benchmarks/run_agent_bench.py --mode dry-run

# real completions on local Ollama (default http://localhost:11434/v1, qwen2.5:7b)
ollama pull qwen2.5:7b
python benchmarks/run_agent_bench.py --mode live
python benchmarks/run_agent_bench.py --mode live --model gpt-oss:20b --final-only   # faster
```

Six scripted coding tasks (traceback debugging, multi-file navigation, noisy pytest
and build logs, repeated file reads, a regression hunt) run as Baseline (unpruned),
`vexel-chat` (the `/v1/chat/completions` route) and `vexel-messages` (the Claude Code
route with prefix tracking). Live mode grades every final answer with exact regexes
and reports pass rate, total input tokens, token reduction, median prune latency and
offload recoveries. The JSON report goes to `benchmarks/results/latest.json`.
