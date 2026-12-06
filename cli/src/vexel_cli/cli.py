"""Vexel CLI — deterministic context pruning for LLM agent loops.

Zero external dependencies. Every command uses only the Python standard library.
"""

from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path

from vexel_cli import __version__
from vexel_cli.core import prune_messages, prune_text

STATS_PATH = Path.home() / ".vexel" / "stats.json"
CHAR_THRESHOLD = 1500


def _load_stats() -> dict:
    if STATS_PATH.exists():
        try:
            return json.loads(STATS_PATH.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    return {"runs": 0, "before_tokens": 0, "after_tokens": 0, "saved_tokens": 0}


def _save_stats(stats: dict) -> None:
    STATS_PATH.parent.mkdir(parents=True, exist_ok=True)
    STATS_PATH.write_text(json.dumps(stats, indent=2) + "\n", encoding="utf-8")


def _record(before: int, after: int) -> None:
    s = _load_stats()
    s["runs"] = s.get("runs", 0) + 1
    s["before_tokens"] = s.get("before_tokens", 0) + before
    s["after_tokens"] = s.get("after_tokens", 0) + after
    s["saved_tokens"] = s.get("saved_tokens", 0) + (before - after)
    _save_stats(s)


# ── vexel prune ──────────────────────────────────────────────────────────

def cmd_prune(args: argparse.Namespace) -> None:
    if args.file and args.file != "-":
        text = Path(args.file).read_text(encoding="utf-8", errors="replace")
    else:
        text = sys.stdin.read()

    result = prune_text(text, max_lines=args.max_lines)
    _record(result["before_tokens"], result["after_tokens"])

    if args.json:
        json.dump(
            {k: v for k, v in result.items() if k != "pruned"},
            sys.stdout,
            indent=2,
        )
        sys.stdout.write("\n")
    else:
        sys.stdout.write(result["pruned"])


# ── vexel wrap ───────────────────────────────────────────────────────────

def cmd_wrap(args: argparse.Namespace) -> None:
    cmd = args.cmd
    if cmd and cmd[0] == "--":
        cmd = cmd[1:]
    proc = subprocess.run(
        cmd,
        capture_output=True,
        text=True,
    )
    combined = proc.stdout + proc.stderr
    if len(combined) > CHAR_THRESHOLD:
        result = prune_text(combined, max_lines=getattr(args, "max_lines", 80))
        _record(result["before_tokens"], result["after_tokens"])
        sys.stdout.write(result["pruned"])
    else:
        sys.stdout.write(proc.stdout)
        sys.stderr.write(proc.stderr)
    sys.exit(proc.returncode)


# ── vexel hook-post-tool ─────────────────────────────────────────────────

def cmd_hook_post_tool(_args: argparse.Namespace) -> None:
    try:
        payload = json.loads(sys.stdin.read())
    except (json.JSONDecodeError, OSError):
        sys.exit(0)

    tool_response = payload.get("tool_response", "")
    if not isinstance(tool_response, str):
        tool_response = json.dumps(tool_response)

    stdout_field = payload.get("stdout", "")
    if isinstance(stdout_field, str) and len(stdout_field) > len(tool_response):
        tool_response = stdout_field

    if len(tool_response) <= CHAR_THRESHOLD:
        sys.exit(0)

    result = prune_text(tool_response)
    _record(result["before_tokens"], result["after_tokens"])

    output = {
        "hookSpecificOutput": {
            "updatedToolOutput": result["pruned"],
        }
    }
    json.dump(output, sys.stdout)
    sys.stdout.write("\n")


# ── vexel install ────────────────────────────────────────────────────────

def cmd_install(args: argparse.Namespace) -> None:
    from vexel_cli.templates import (
        CLAUDE_SETTINGS_HOOK,
        CLAUDE_SKILL,
        CURSOR_HOOKS,
        CURSOR_RULE,
        CURSOR_SKILL,
    )

    targets = args.target
    base = Path.home() if args.is_global else Path.cwd()

    installed: list[str] = []

    if targets in ("cursor", "all"):
        _install_cursor(base, CURSOR_RULE, CURSOR_SKILL, CURSOR_HOOKS)
        installed.append("Cursor")

    if targets in ("claude", "all"):
        _install_claude(base, CLAUDE_SKILL, CLAUDE_SETTINGS_HOOK)
        installed.append("Claude Code")

    if installed:
        print(f"Vexel installed for: {', '.join(installed)}")
        print(f"  Base: {base}")
    else:
        print("Nothing to install.")


def _write_if_absent(path: Path, content: str) -> bool:
    if path.exists():
        return False
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return True


def _merge_json(path: Path, patch: dict) -> None:
    existing: dict = {}
    if path.exists():
        try:
            existing = json.loads(path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError):
            pass
    _deep_merge(existing, patch)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(existing, indent=2) + "\n", encoding="utf-8")


def _deep_merge(base: dict, patch: dict) -> None:
    for key, val in patch.items():
        if key in base and isinstance(base[key], dict) and isinstance(val, dict):
            _deep_merge(base[key], val)
        elif key in base and isinstance(base[key], list) and isinstance(val, list):
            existing_json = {json.dumps(e, sort_keys=True) for e in base[key] if isinstance(e, dict)}
            for item in val:
                if isinstance(item, dict) and json.dumps(item, sort_keys=True) not in existing_json:
                    base[key].append(item)
        else:
            base.setdefault(key, val)


def _install_cursor(base: Path, rule: str, skill: str, hooks: dict) -> None:
    cursor = base / ".cursor"
    _write_if_absent(cursor / "rules" / "vexel.mdc", rule)
    _write_if_absent(cursor / "skills" / "vexel" / "SKILL.md", skill)
    _merge_json(cursor / "hooks.json", hooks)


def _install_claude(base: Path, skill: str, settings_hook: dict) -> None:
    claude = base / ".claude"
    _write_if_absent(claude / "skills" / "vexel" / "SKILL.md", skill)
    _merge_json(claude / "settings.json", settings_hook)


# ── vexel stats ──────────────────────────────────────────────────────────

def cmd_stats(_args: argparse.Namespace) -> None:
    s = _load_stats()
    runs = s.get("runs", 0)
    saved = s.get("saved_tokens", 0)
    before = s.get("before_tokens", 0)
    pct = round(saved / before * 100, 1) if before else 0.0
    print(f"Vexel stats ({STATS_PATH})")
    print(f"  Runs:         {runs}")
    print(f"  Before:       {before:,} tokens")
    print(f"  After:        {s.get('after_tokens', 0):,} tokens")
    print(f"  Saved:        {saved:,} tokens ({pct}%)")


# ── main ─────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        prog="vexel",
        description="Deterministic context pruning for LLM agent loops",
    )
    parser.add_argument("--version", action="version", version=f"vexel {__version__}")
    sub = parser.add_subparsers(dest="command")

    p_prune = sub.add_parser("prune", help="Prune text from file or stdin")
    p_prune.add_argument("file", nargs="?", default="-", help="File to prune (default: stdin)")
    p_prune.add_argument("--json", action="store_true", help="Output JSON telemetry instead of pruned text")
    p_prune.add_argument("--max-lines", type=int, default=80, help="Max output lines (default: 80)")

    p_wrap = sub.add_parser("wrap", help="Run a command and prune its output")
    p_wrap.add_argument("--max-lines", type=int, default=80, help="Max output lines")
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (after --)")

    p_hook = sub.add_parser("hook-post-tool", help="PostToolUse hook (reads JSON from stdin)")

    p_install = sub.add_parser("install", help="Install Vexel IDE configs")
    p_install.add_argument("--global", dest="is_global", action="store_true", help="Install to home directory")
    p_install.add_argument("--target", choices=["cursor", "claude", "all"], default="all", help="IDE target")

    sub.add_parser("stats", help="Show cumulative token savings")

    args = parser.parse_args(argv)

    if args.command == "prune":
        cmd_prune(args)
    elif args.command == "wrap":
        cmd_wrap(args)
    elif args.command == "hook-post-tool":
        cmd_hook_post_tool(args)
    elif args.command == "install":
        cmd_install(args)
    elif args.command == "stats":
        cmd_stats(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
