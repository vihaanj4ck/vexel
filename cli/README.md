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
| `vexel proxy [--target <url>]` | Local proxy: OpenAI `/v1/chat/completions` and native Anthropic `/v1/messages`, pruned before forwarding |
| `vexel wrap -- <cmd>` | Run a command and prune its output |
| `vexel hook-post-tool` | PostToolUse hook (reads JSON from stdin) |
| `vexel install [--target cursor\|claude\|all]` | Install IDE configs |
| `vexel stats` | Show cumulative token savings |

## Examples

```bash
# Prune a noisy build log
vexel prune build.log

# JSON telemetry
cat output.txt | vexel prune --json

# Wrap a noisy test run so the IDE gets clean output
vexel wrap -- pytest -x --tb=long

# Install Vexel hooks into your project
vexel install
vexel install --target cursor
vexel install --global --target claude
```

## How it works

Vexel's pruning is fully deterministic (no LLM calls):

1. **Collapse** consecutive duplicate lines
2. **Deduplicate** repeated stack-trace frames
3. **Preserve** error headers, exit codes, file paths, line numbers
4. **Trim** to max lines from the tail, keeping important head lines
5. **Redact** secrets (API keys, tokens, passwords)

For conversation arrays (`prune_messages`):

- **KEEP** all user/system/developer messages and anything with errors, paths, or constraints
- **COMPRESS** long tool/assistant blocks to their first sentence
- **DROP** exact duplicates (content or tool-signature match)

Cache-aware rules, matching the backend optimizer:

- **Immutable prefix:** the leading system/developer messages (and `kind: "constraint"` items) are never changed, so provider prefix caches stay valid.
- **Epoch gating** (`--epoch-threshold N`): only the part of the tail below the last multiple of N tail tokens is triaged; newer messages pass through untouched until the tail grows by another N tokens.
- **Recency tail** (`--recency-tail`, default 4): the latest messages are never compressed.
- **Safe dedup:** turns under 40 tokens skip fuzzy dedup; stack traces and code blocks are compared on their file:line frames, exception messages and code bodies, so different errors are never merged.
- **OpenAI tool protocol:** assistant `tool_calls` turns are always kept, and a duplicate `tool` result is replaced with a short stub instead of being removed.

## Local proxy

```bash
vexel proxy --target https://api.openai.com/v1        # or https://openrouter.ai/api/v1,
                                                      # https://api.groq.com/openai/v1,
                                                      # http://localhost:11434/v1 (Ollama)
# then point your client at http://127.0.0.1:4000/v1
```

`POST /v1/chat/completions` bodies are pruned (default `--epoch-threshold 500`) and
forwarded with your `Authorization` header; SSE streams are relayed byte for byte.
Other `/v1/*` routes pass through unchanged. One line is printed per request:

```
vexel  3,655 -> 315 tok (91.4% saved, -3,340)  prune 0.07 ms  cache_safe=yes  stream -> 200
```

API keys are never logged or stored.

### Anthropic `/v1/messages` (Claude Code, Anthropic SDK)

```bash
vexel proxy                                   # Anthropic only: -> https://api.anthropic.com
vexel proxy --upstream https://my-gateway     # or any Anthropic-compatible gateway
vexel proxy --target https://api.openai.com/v1   # both routes at once
export ANTHROPIC_BASE_URL=http://127.0.0.1:4000
```

`POST /v1/messages` is forwarded with `x-api-key`, `authorization`,
`anthropic-version` and `anthropic-beta` preserved; streaming (SSE) and plain
responses are relayed unchanged. `/v1/messages/count_tokens` and other
Anthropic-looking `/v1/*` calls pass through unpruned.

Pruning is **`cache_control`-aware**: the last `cache_control` breakpoint across
`messages` marks Anthropic's cached prefix, and every block at or before it is
forwarded unchanged. `tools` and `system` are never modified, messages are never
removed (duplicates become stubs), and `tool_use`, `thinking` and non-text blocks
pass through untouched. A top-level (automatic) `cache_control` freezes the whole
history. Note that agents which move a breakpoint onto the newest message each
turn (Claude Code does) leave nothing after it to prune: that is the cache
discount being preserved, by design.

Each request logs what the upstream reported about caching:

```
vexel  9,120 -> 4,310 tok (52.7% saved, -4,810)  prune 0.4 ms  cache_safe=yes  usage in=12 out=340 cache_read=4,321 cache_write=567  json -> 200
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
any other local agent log. Text mode (`vexel prune build.log`) keeps the pruned
view and appends the pointer as its last line. Offloading exists only in the CLI;
the stateless web API never writes payloads to disk.
