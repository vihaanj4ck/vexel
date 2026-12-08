"""IDE configuration templates for `vexel install`.

No hook templates: a PostToolUse hook cannot replace a built-in tool's output,
so automatic pruning goes through `vexel proxy` instead.
"""

from __future__ import annotations

CURSOR_RULE = """\
---
description: Vexel deterministic context pruning
alwaysApply: true
---

## Vexel Context Pruning

When tool output or conversation context exceeds 1 500 tokens, Vexel
deterministically prunes duplicate retry blocks, collapses repeated stack
frames, and compresses verbose assistant/tool messages — keeping error
headers, file paths, exit codes and all user/system/developer messages
intact.

### Rules
- KEEP every user, system and developer message verbatim.
- KEEP lines containing errors, file paths, exit codes, or constraints.
- COMPRESS long tool/assistant blocks that are not protected.
- STUB exact duplicates only (byte-identical content; any one-character change is kept).
- Never drop a message whose content matches an error, constraint, or path pattern.
"""

CURSOR_SKILL = """\
# Vexel Pruning Skill

Invoke `vexel prune` or `vexel wrap -- <command>` to reduce noisy tool
output before it enters the context window.

## Usage

```bash
# Prune a file or stdin
vexel prune build.log
cat output.txt | vexel prune --json

# Wrap a noisy command
vexel wrap -- pytest -x --tb=long

# Show cumulative savings
vexel stats
```
"""

CLAUDE_SKILL = """\
# Vexel Pruning Skill

Deterministic context pruning for Claude Code agent loops.

## Commands

- `vexel prune [file]` — prune text from file or stdin
- `vexel wrap -- <cmd>` — run a command and prune its output
- `vexel proxy` — local proxy that prunes every request
  (`ANTHROPIC_BASE_URL=http://127.0.0.1:4000 claude`)
- `vexel stats` — cumulative token savings
- `vexel install` — install IDE configs for Cursor and/or Claude Code
"""
