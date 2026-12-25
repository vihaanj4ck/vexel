"""Which tool produced a result, and may its output be trimmed?

Only shell output (`Bash`, `PowerShell`, ...) is ever trimmed, and not if the
command just shows files or a diff (`cat`, `sed -n`, `git show`). That, `Read`,
`Grep`, `Glob`, `WebFetch`, MCP tools and anything unrecognized return what the
model asked for, so their results are forwarded whole. A result is matched to its
call by id (`tool_use_id` on /v1/messages, `tool_call_id` on
/v1/chat/completions): the nearest call before it with that id, because some
servers number the calls of every turn from `call_0` or leave the id empty. A
result whose call is not in the request has an unknown origin and is not
trimmed either.

Everything here depends only on the request, never on the disk or on earlier
requests, so the same history always gets the same decisions.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, NamedTuple

from vexel_cli.shell_reads import inspects_files, prints_offload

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


def anthropic_tool_calls(msg: dict[str, Any]) -> dict[str, ToolCall]:
    """`tool_use` id -> call, for one /v1/messages message. Merged into a running
    dict message by message, it gives each result the nearest call before it, and
    appending messages never changes an earlier decision."""
    calls: dict[str, ToolCall] = {}
    content = msg.get("content")
    for block in content if isinstance(content, list) else ():
        if isinstance(block, dict) and block.get("type") == "tool_use":
            _add_call(calls, block.get("id"), block.get("name"), block.get("input"))
    return calls


def chat_tool_calls(msg: dict[str, Any]) -> dict[str, ToolCall]:
    """`tool_calls[].id` -> call, for one /v1/chat/completions message."""
    calls: dict[str, ToolCall] = {}
    entries = msg.get("tool_calls")
    for entry in entries if isinstance(entries, list) else ():
        function = entry.get("function") if isinstance(entry, dict) else None
        if isinstance(function, dict):
            _add_call(calls, entry.get("id"), function.get("name"), _arguments(function.get("arguments")))
    return calls


def _add_call(calls: dict[str, ToolCall], call_id: Any, name: Any, arguments: Any) -> None:
    """Parallel calls that share an id cannot be told apart, so they count as one
    call with the arguments of all, and as a shell call only if every one is."""
    if not (isinstance(call_id, str) and isinstance(name, str)):
        return
    call, other = ToolCall(name, arguments), calls.get(call_id)
    if other is not None:
        call = ToolCall(other.name if is_shell(call) else name, [other.input, arguments])
    calls[call_id] = call


def same_call(a: ToolCall | None, b: ToolCall | None) -> bool:
    """The same tool with the same arguments. Unknown arguments are never the same."""
    if a is None or b is None or a.input is None or a.name.lower() != b.name.lower():
        return False

    def arguments(value: Any) -> Any:
        return {k: v for k, v in value.items() if k != "description"} if isinstance(value, dict) else value

    return arguments(a.input) == arguments(b.input)


def _arguments(raw: Any) -> Any:
    if isinstance(raw, str):
        try:
            return json.loads(raw)
        except ValueError:
            return raw
    return raw


def is_shell(call: ToolCall | None) -> bool:
    return call is not None and call.name.lower() in SHELL_TOOLS


def trimmable(call: ToolCall | None) -> bool:
    """May the result of this call be trimmed? Shell output, unless the command only shows
    files or diffs: that is what `Read` does, and cutting it only makes the model ask again."""
    if not is_shell(call):
        return False
    calls = call.input if isinstance(call.input, list) and any(isinstance(i, dict) for i in call.input) else [call.input]
    for arguments in calls:  # several: parallel calls that share an id
        if isinstance(arguments, dict):
            arguments = next((arguments[k] for k in ("command", "cmd", "script") if k in arguments), None)
        commands = _commands(arguments)
        if not commands or not all(map(inspects_files, commands)):
            return True
    return False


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


# The arguments of a non-shell tool that hold a path, and tools that take one without returning its content.
_PATH_KEYS = frozenset({"file_path", "filepath", "path", "paths", "file", "files", "filename", "notebook_path",
                        "absolute_path", "target_file", "relative_workspace_path"})
_NOT_READER_TOOLS = re.compile(r"write|edit|create|delete|remove|move|replace|list|^(?:glob|ls)$")


def reads_offload(call: ToolCall | None, directory: Path | str | None = None) -> bool:
    """True if a call reads offloaded output back: a tool such as `Read` or `Grep`
    whose path argument is in the offload directory, or a shell command that prints
    a file of it (see `shell_reads`). Text that only mentions the directory (a
    prompt, a search pattern, a commit message) is not a read, nor is listing,
    copying or deleting the files."""
    if call is None or not references_offload(call, directory):
        return False

    def names(text: str) -> bool:
        return references_offload(ToolCall("", text), directory)

    if is_shell(call):
        def is_file(text: str) -> bool:
            return bool(_OFFLOAD_FILE.search(_slashes(text)))

        powershell = call.name.lower() in ("powershell", "pwsh")
        return any(prints_offload(c, names, is_file, powershell=powershell) for c in _commands(call.input))
    if _NOT_READER_TOOLS.search(call.name.lower()):
        return False
    inputs = call.input if isinstance(call.input, list) else [call.input]
    return any(names(path) for i in inputs if isinstance(i, dict)
               for key, value in i.items() if key.lower() in _PATH_KEYS for path in _strings(value))


def _commands(value: Any) -> list[str]:
    """The command lines in a shell call's arguments. A list of strings is one
    command given as its words (`["bash", "-lc", "cat x"]`)."""
    if isinstance(value, list) and value and all(isinstance(v, str) for v in value):
        return [" ".join(w if re.fullmatch(r"[^\s\"';|&()<>]+", w) else f"'{w}'" for w in value)[:_MAX_ARGUMENT_CHARS]]
    if isinstance(value, dict):
        return [c for key, v in value.items() if key != "description" for c in _commands(v)]
    if isinstance(value, list):
        return [c for v in value for c in _commands(v)]
    return _strings(value)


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
