"""Starting other programs and reaching the local proxy (standard library only)."""

from __future__ import annotations

import os
import shutil
import urllib.parse
import urllib.request
from typing import Any

LOCAL_HOSTS = frozenset({"127.0.0.1", "localhost", "::1"})
_NO_PROXY_HOSTS = ("127.0.0.1", "localhost")
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))
_CMD_MAX_CHARS = 8191  # cmd.exe's limit for one command line


def open_url(url: str, timeout: float) -> Any:
    """`urlopen`, except that a loopback address is always reached directly: a
    system HTTP_PROXY cannot reach this machine's own ports."""
    if urllib.parse.urlsplit(url).hostname in LOCAL_HOSTS:
        return _DIRECT.open(url, timeout=timeout)
    return urllib.request.urlopen(url, timeout=timeout)  # noqa: S310 - a proxy URL the user configured


def bypass_proxy_locally(env: dict[str, str]) -> None:
    """Add the loopback hosts to NO_PROXY in `env`, so a child process that has
    HTTP_PROXY set still talks to the Vexel proxy directly. Existing entries stay."""
    names = ("NO_PROXY",) if os.name == "nt" else ("NO_PROXY", "no_proxy")  # Windows ignores case
    current = [h.strip() for name in ("NO_PROXY", "no_proxy") for h in env.get(name, "").split(",") if h.strip()]
    hosts = list(dict.fromkeys([*current, *_NO_PROXY_HOSTS]))
    for name in names:
        env[name] = "*" if "*" in hosts else ",".join(hosts)


def _batch_quote(arg: str) -> str:
    """One argument for a batch file, inert both when cmd.exe reads the command
    line and when the script passes it on with `%*`.

    Inside double quotes every operator (`& | < > ^ ( )`) is text. A quote in the
    argument is doubled, which leaves cmd.exe in quoted state and reads as one
    quote in the program's own parser. `%` is still special inside quotes:
    `%cd:~,%` expands to nothing, which splits `%NAME%` so that it stays text."""
    out: list[str] = []
    backslashes = 0
    for ch in arg:
        if ch == '"':
            out.append("\\" * backslashes + '""')  # backslashes before a quote are doubled
        elif ch == "%":
            out.append("%%cd:~,%")
        else:
            out.append(ch)
        backslashes = backslashes + 1 if ch == "\\" else 0
    return '"' + "".join(out) + "\\" * backslashes + '"'


def batch_command_line(cmd: list[str]) -> str:
    """The cmd.exe command line that runs the batch file `cmd[0]` with exactly the
    arguments `cmd[1:]`. Given a list, Python quotes for an ordinary program, and
    cmd.exe would run what follows a `&` in an argument as a command of its own.
    Raises ValueError for arguments cmd.exe cannot carry."""
    if any(ch in arg for arg in cmd for ch in "\r\n\0"):
        raise ValueError("a Windows batch file cannot take an argument with a line break")
    shell = os.path.join(os.environ.get("SystemRoot") or r"C:\Windows", "System32", "cmd.exe")
    # /d: no AutoRun; /s: strip exactly the outer quotes; /v:off: `!` is text.
    line = f'"{shell}" /e:on /v:off /d /s /c "{" ".join(map(_batch_quote, cmd))}"'
    if len(line) > _CMD_MAX_CHARS:
        raise ValueError(f"the command line is too long for a Windows batch file ({len(line):,} characters)")
    return line


def child_command(cmd: list[str]) -> list[str] | str:
    """`cmd` as `subprocess` should get it: unchanged, or a safe cmd.exe command
    line if it starts a Windows `.cmd` / `.bat` file."""
    if os.name != "nt" or not cmd:
        return cmd
    # A bare name that is no .exe may be a batch file on PATH (npm, yarn, ...).
    path = shutil.which(cmd[0]) or cmd[0]
    # Windows drops trailing dots and spaces from a file name, so `x.cmd. ` is `x.cmd` too.
    if path.rstrip(". ").lower().endswith((".cmd", ".bat")):
        return batch_command_line([path, *cmd[1:]])
    return cmd
