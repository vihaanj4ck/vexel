# vexel-cli

Deterministic context pruning for LLM agent loops — zero API dependencies.

## Install

```bash
uv tool install "git+https://github.com/vihaanj4ck/vexel#subdirectory=cli"
```

## Commands

| Command | Description |
|---------|-------------|
| `vexel prune [file]` | Prune text from file or stdin |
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
