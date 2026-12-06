# vexel-cli

Deterministic context pruning for LLM agent loops — fully local, zero API dependencies.

## Install

```bash
uv tool install vexel-cli            # core: Python standard library only
uv tool install "vexel-cli[proxy]"   # adds the local proxy (httpx, starlette, uvicorn)
```

Everything runs locally. No command needs a network call except `vexel proxy`,
which talks only to the upstream you point it at.

## Commands

| Command | Description |
|---------|-------------|
| `vexel prune [file]` | Prune text, a message array or a chat request body from file or stdin |
| `vexel proxy --target <url>` | OpenAI-compatible local proxy that prunes `messages` before forwarding |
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
