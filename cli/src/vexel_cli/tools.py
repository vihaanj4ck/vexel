"""Which tool produced a result, and may its output be trimmed?

Only shell output (`Bash`, `PowerShell`, ...) is ever trimmed. `Read`, `Grep`,
`Glob`, `WebFetch`, MCP tools and anything unrecognized return what the model
asked for, so their results are forwarded whole. A result is matched to its
call by id (`tool_use_id` on /v1/messages, `tool_call_id` on
/v1/chat/completions); a result whose call is not in the request has an unknown
origin and is not trimmed either.

Everything here depends only on the request, never on the disk or on earlier
requests, so the same history always gets the same decisions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

# Compared case-insensitively against the whole tool name. MCP tools are named
# `mcp__server__tool` and so never match.
SHELL_TOOLS = frozenset({
    # Claude Code
    "bash", "powershell", "bashoutput",
    # other agents on either route
    "shell", "sh", "zsh", "pwsh", "cmd", "terminal", "local_shell", "container.exec",
    "run", "exec", "execute", "bash_output",
    "run_command", "run_shell", "run_shell_command", "run_bash", "run_terminal_cmd", "run_in_terminal",
    "exec_command", "execute_command", "execute_bash", "shell_command",
})

# An offload file is `<first 12 hex digits of its sha256>.txt` (offload.py). The
# name alone identifies one, however the directory is spelled (`cd` first, `~`,
# a Git Bash /c/ path, a custom --offload-dir).
_OFFLOAD_FILE = re.compile(r"(?<![0-9a-z])[0-9a-f]{12}\.txt(?![0-9a-z])")
_OFFLOAD_DIR = ".vexel/offload"
_MAX_ARGUMENT_CHARS = 20_000
_LABEL_KEYS = ("file_path", "path", "notebook_path", "command", "cmd", "pattern", "url", "query")
_LABEL_CHARS = 80


class ToolCall(NamedTuple):
    name: str
    input: Any  # the arguments: a dict, or the raw string when it is not valid JSON


def anthropic_tool_calls(messages: list[dict[str, Any]]) -> dict[str, ToolCall]:
    """`tool_use` id -> call, over a /v1/messages history. The first call with
    an id wins, so appending messages never changes an earlier decision."""
    calls: dict[str, ToolCall] = {}
    for msg in messages:
        content = msg.get("content") if isinstance(msg, dict) else None
        if not isinstance(content, list):
            continue
        for block in content:
            if isinstance(block, dict) and block.get("type") == "tool_use":
                call_id, name = block.get("id"), block.get("name")
                if isinstance(call_id, str) and isinstance(name, str):
                    calls.setdefault(call_id, ToolCall(name, block.get("input")))
    return calls


def chat_tool_calls(messages: list[dict[str, Any]]) -> dict[str, ToolCall]:
    """`tool_calls[].id` -> call, over a /v1/chat/completions history."""
    calls: dict[str, ToolCall] = {}
    for msg in messages:
        entries = msg.get("tool_calls") if isinstance(msg, dict) else None
        if not isinstance(entries, list):
            continue
        for entry in entries:
            function = entry.get("function") if isinstance(entry, dict) else None
            if not isinstance(function, dict):
                continue
            call_id, name = entry.get("id"), function.get("name")
            if isinstance(call_id, str) and isinstance(name, str):
                calls.setdefault(call_id, ToolCall(name, _arguments(function.get("arguments"))))
    return calls


def _arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def is_shell(call: ToolCall | None) -> bool:
    return call is not None and call.name.lower() in SHELL_TOOLS


def _strings(value: Any, depth: int = 0) -> list[str]:
    if isinstance(value, str):
        return [value[:_MAX_ARGUMENT_CHARS]]
    if depth < 4 and isinstance(value, dict):
        return [s for key, v in value.items() if key != "description" for s in _strings(v, depth + 1)]
    if depth < 4 and isinstance(value, list):
        return [s for v in value for s in _strings(v, depth + 1)]
    return []


def _slashes(text: str) -> str:
    return re.sub(r"[\\/]+", "/", text).lower()


def references_offload(call: ToolCall | None, directory: Path | str | None = None) -> bool:
    """True if a call's arguments name the offload directory or a file in it,
    whichever tool it is (`Read`, `cat`, `Get-Content`, `sed`, `head`, `tail`,
    ...). Such a result is the recovery path for trimmed output, so it is always
    forwarded whole: never trimmed, offloaded again or stubbed."""
    if call is None:
        return False
    needle = _slashes(str(directory)).rstrip("/") if directory else ""
    for value in _strings(call.input):
        text = _slashes(value)
        if _OFFLOAD_DIR in text or (needle and needle in text) or _OFFLOAD_FILE.search(text):
            return True
    return False


# Shell commands that name an offload file without reading it.
_NOT_READERS = frozenset({
    "ls", "dir", "get-childitem", "gci", "find", "stat", "du", "test", "[", "test-path", "rm", "del", "erase",
    "remove-item", "ri", "mv", "cp", "touch", "mkdir", "chmod", "git", "echo", "cd", "pushd", "set-location",
})
_NOT_READER_TOOLS = frozenset({"write", "edit", "multiedit", "notebookedit", "glob", "ls"})
_COMMAND_SPLIT = re.compile(r"&&|\|\||[;|\n]")
_CD = re.compile(r"^\s*(?:cd|pushd|set-location)\b")


def reads_offload(call: ToolCall | None, directory: Path | str | None = None) -> bool:
    """True if a call reads offloaded output back: a `Read` / `Grep` of an
    offload file, or a shell command such as `cat`, `Get-Content` or `sed` on
    one. Listing, copying or deleting the files is not a read."""
    if call is None or not references_offload(call, directory):
        return False
    if not is_shell(call):
        return call.name.lower() not in _NOT_READER_TOOLS
    inside = False  # a `cd` into the offload directory came first
    for value in _strings(call.input):
        for part in _COMMAND_SPLIT.split(value):
            words = part.strip().lower().split()
            here = references_offload(ToolCall(call.name, part), directory)
            if words and (here or inside) and words[0] not in _NOT_READERS:
                return True
            inside = inside or (here and bool(_CD.match(part.lower())))
    return False


def describe(call: ToolCall | None) -> str:
    """Short human-readable form of a call, e.g. `Read src/app.py`."""
    if call is None:
        return ""
    if isinstance(call.input, dict):
        for key in _LABEL_KEYS:
            value = call.input.get(key)
            if isinstance(value, str) and value.strip():
                argument = " ".join(value.split())
                if len(argument) > _LABEL_CHARS:
                    argument = argument[: _LABEL_CHARS - 3] + "..."
                return f"{call.name} {argument}"
    return call.name
