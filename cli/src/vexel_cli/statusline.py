"""`vexel statusline`: one line for Claude Code's status bar.

Claude Code runs the configured `statusLine` command after each update, with
a JSON payload on stdin, and shows the first line it prints. This command
asks the running Vexel proxy (`$VEXEL_PROXY_URL`, set by `vexel claude`, or a
local `$ANTHROPIC_BASE_URL`) for `/vexel/stats` with a 150 ms timeout and prints
what Claude Code itself does not show: cache hit rate, cache breaks with the
cache-write tokens they wasted and why, tokens read from and written to the
cache so far, and roughly how many tokens Vexel kept out of the prompts:

    vexel | 98.4% cache | 0 breaks | 389.9k read, 27.3k write | ~24.0k saved
    vexel | 94.1% cache | 1 break (48.2k wasted: tools) | 389.9k read, 75.5k write | ~24.0k saved

It never fails: empty or malformed stdin, no proxy, a slow proxy or a bad
reply all degrade to a short fallback line, exit status 0. Standard library
only, so it starts fast.
"""

from __future__ import annotations

import json
import os
import sys
import urllib.parse
from pathlib import Path
from typing import Any

from vexel_cli.forensics import cause_label
from vexel_cli.system import LOCAL_HOSTS, open_url
from vexel_cli.usage import fmt_tokens

TIMEOUT_SECONDS = 0.15
SNIPPET = {"statusLine": {"type": "command", "command": "vexel statusline", "padding": 0}}


def proxy_url(env: dict[str, str] | None = None, explicit: str | None = None) -> str | None:
    """Base URL of the proxy to ask: --url, $VEXEL_PROXY_URL, or $ANTHROPIC_BASE_URL
    when it is a local address (a remote gateway is never queried)."""
    env = os.environ if env is None else env
    for value, local_only in ((explicit, False), (env.get("VEXEL_PROXY_URL"), False),
                              (env.get("ANTHROPIC_BASE_URL"), True)):
        if not value:
            continue
        parsed = urllib.parse.urlsplit(value.strip())
        if parsed.scheme not in ("http", "https") or not parsed.hostname:
            continue
        if local_only and parsed.hostname not in LOCAL_HOSTS:
            continue
        path = parsed.path.rstrip("/")
        if path.endswith("/v1"):
            path = path[:-3]
        return urllib.parse.urlunsplit((parsed.scheme, parsed.netloc, path, "", ""))
    return None


def read_payload(stream: Any = None) -> dict[str, Any]:
    """Claude Code's JSON from stdin; {} when there is none or it is not JSON."""
    stream = stream if stream is not None else sys.stdin
    try:
        if stream is None or stream.isatty():
            return {}
        data = json.loads(stream.read() or "{}")
    except (OSError, ValueError, AttributeError):
        return {}
    return data if isinstance(data, dict) else {}


def fetch_stats(base: str, session: str | None = None, timeout: float = TIMEOUT_SECONDS) -> dict[str, Any] | None:
    url = f"{base}/vexel/stats"
    if session:
        url += "?" + urllib.parse.urlencode({"session": session})
    try:
        with open_url(url, timeout) as resp:
            data = json.loads(resp.read(1 << 20))
    except Exception:  # noqa: BLE001 - any failure degrades to the fallback line
        return None
    return data if isinstance(data, dict) else None


def render(stats: dict[str, Any] | None) -> str:
    """The status line for a `/vexel/stats` reply: this session's bucket if one was
    asked for. The proxy's totals are shown only if its requests name no session."""
    if not stats:
        return "vexel | proxy offline"
    data = stats
    if isinstance(stats.get("session"), dict) and stats["session"].get("requests"):
        data = stats["session"]
    elif "session" in stats and stats.get("sessions_seen"):
        data = {}  # other sessions are using this proxy, this one has not yet
    try:
        if not data.get("requests"):
            return "vexel | ready | no requests yet"
        hit = data.get("cache_hit_rate")
        tokens, breaks, vx = data["tokens"], data["cache_breaks"], data["vexel"]
        count = breaks.get("count", 0)
        broken = f"{count} break{'s' if count != 1 else ''}"
        if count:
            top = next(iter(breaks.get("by_cause") or {}), None)
            broken += f" ({fmt_tokens(breaks.get('wasted_write_tokens', 0))} wasted{': ' + cause_label(top) if top else ''})"
        saved = sum(vx.get(f"saved_{key}_tokens", 0) for key in ("cache_write", "cache_read", "uncached_in"))
        return " | ".join([
            "vexel",
            f"{hit * 100:.1f}% cache" if isinstance(hit, (int, float)) else "-- cache",
            broken,
            f"{fmt_tokens(tokens['cache_read'])} read, {fmt_tokens(tokens['cache_write'])} write",
            f"~{fmt_tokens(saved)} saved",
        ])
    except (AttributeError, KeyError, TypeError, ValueError):
        return "vexel | stats unavailable"


def settings_paths(cwd: Path | None = None) -> list[Path]:
    cwd = cwd or Path.cwd()
    return [Path.home() / ".claude" / "settings.json", cwd / ".claude" / "settings.json",
            cwd / ".claude" / "settings.local.json"]


def existing_status_line(paths: list[Path] | None = None) -> list[tuple[Path, Any]]:
    """Every Claude Code settings file that already configures a statusLine."""
    found = []
    for path in paths or settings_paths():
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            continue
        if isinstance(data, dict) and data.get("statusLine"):
            found.append((path, data["statusLine"]))
    return found


def snippet_text(paths: list[Path] | None = None) -> str:
    """Setup help: the JSON to merge into ~/.claude/settings.json. Nothing is written."""
    lines = [
        "Add this to ~/.claude/settings.json (or .claude/settings.json in a project):",
        "",
        json.dumps(SNIPPET, indent=2),
        "",
        "Vexel never edits settings files itself.",
    ]
    for path, current in existing_status_line(paths):
        command = current.get("command") if isinstance(current, dict) else current
        if isinstance(command, str) and "vexel statusline" in command:
            lines.append(f"Already configured in {path}.")
        else:
            lines.append(f"Note: {path} already has a statusLine ({command!r}). Keep it, or call "
                         "`vexel statusline` from your own script and print both lines' text.")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    import argparse

    ap = argparse.ArgumentParser(prog="vexel statusline", description=__doc__.split("\n\n")[0])
    ap.add_argument("--snippet", action="store_true", help="print the settings.json snippet and exit")
    ap.add_argument("--url", default=None, help="proxy base URL (default: $VEXEL_PROXY_URL, or a local $ANTHROPIC_BASE_URL)")
    args = ap.parse_args(argv)
    if args.snippet:
        print(snippet_text())
        return 0
    try:
        payload = read_payload()
        session = payload.get("session_id") if isinstance(payload.get("session_id"), str) else None
        base = proxy_url(explicit=args.url)
        line = "vexel | not proxied" if base is None else render(fetch_stats(base, session))
    except Exception:  # noqa: BLE001 - a status line must never print a traceback
        line = "vexel"
    try:
        sys.stdout.write(line + "\n")
        sys.stdout.flush()
    except (OSError, UnicodeEncodeError):
        pass
    return 0
