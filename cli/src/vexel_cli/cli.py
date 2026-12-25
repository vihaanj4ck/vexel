"""Vexel CLI — local Claude Code token usage & cache-break forensics plus safe,
cache-aware tail pruning for LLM agent loops.

Everything runs locally. `vexel prune` / `wrap` / `statusline` / `clean` use only the
standard library; `vexel proxy` / `vexel claude` additionally use httpx,
starlette and uvicorn (installed with the package) and talk only to the
upstream you point them at.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import NoReturn

from vexel_cli import __version__
from vexel_cli.core import is_anthropic_body, prune_anthropic, prune_messages, prune_text
from vexel_cli.offload import CLEAN_DAYS, GC_TTL_DAYS, PROJECT_OFFLOAD_DIR, Offloader
from vexel_cli.prefix_cache import DEFAULT_STATE_DIR
from vexel_cli.storage import read_json_object, update_json
from vexel_cli.system import child_command

STATS_PATH = Path.home() / ".vexel" / "stats.json"
CHAR_THRESHOLD = 1500
LEGACY_HOOK_COMMAND = "vexel hook-post-tool"
PROXY_HINT = (
    "  To run Claude Code through Vexel (live token usage, cache-break forensics, tail pruning), start it with\n"
    "  `vexel claude` (any claude arguments work: `vexel claude --continue`).\n"
    "  Status bar: `vexel statusline --snippet` prints the settings.json entry (nothing is changed for you).\n"
    "  Other clients: run `vexel proxy` and point ANTHROPIC_BASE_URL / OPENAI_BASE_URL at http://127.0.0.1:4000."
)


def _utf8_stdio() -> None:
    """Make stdout / stdin UTF-8 when they are not already (Windows pipes default
    to cp1252, which cannot encode most non-Latin text or the `[×N]` marker)."""
    for stream, encoding in ((sys.stdout, "utf-8"), (sys.stdin, "utf-8-sig")):
        current = (getattr(stream, "encoding", None) or "").lower().replace("-", "").replace("_", "")
        if current != "utf8" and hasattr(stream, "reconfigure"):
            with contextlib.suppress(ValueError, OSError, AttributeError):
                stream.reconfigure(encoding=encoding, errors="replace")


def _load_stats() -> dict:
    """The stats store, for reading. Damage is reported here and repaired (with a
    backup) by the next run that writes to it."""
    empty = {"runs": 0, "before_tokens": 0, "after_tokens": 0, "saved_tokens": 0}
    try:
        stats = read_json_object(STATS_PATH)
    except OSError as exc:
        sys.stderr.write(f"vexel: cannot read {STATS_PATH} ({type(exc).__name__})\n")
        return empty
    if stats is None:
        sys.stderr.write(f"vexel: {STATS_PATH} is not valid JSON; the next run keeps it as a backup and starts again\n")
        return empty
    return stats or empty


def _record(before: int, after: int) -> None:
    def change(stats: dict) -> None:
        for key, value in (("runs", 1), ("before_tokens", before), ("after_tokens", after),
                           ("saved_tokens", before - after)):
            current = stats.get(key, 0)
            stats[key] = (current if isinstance(current, (int, float)) else 0) + value

    update_json(STATS_PATH, change)


# ── vexel prune ──────────────────────────────────────────────────────────

def _fail(message: str, code: int) -> NoReturn:
    sys.stderr.write(f"vexel: {message}\n")
    sys.exit(code)


def _as_messages(text: str) -> tuple[list[dict], dict | None] | None:
    """Return (messages, wrapper) if `text` is a message array or a chat request
    body with a `messages` array; None means treat it as plain text."""
    try:
        data = json.loads(text)
    except ValueError:
        return None
    wrapper = None
    if isinstance(data, dict) and isinstance(data.get("messages"), list):
        wrapper, data = data, data["messages"]
    if (
        isinstance(data, list)
        and data
        and all(isinstance(m, dict) and "role" in m for m in data)
    ):
        return data, wrapper
    return None


def _offloader(args: argparse.Namespace) -> Offloader | None:
    return Offloader(args.offload_dir) if getattr(args, "offload_dir", None) else None


def _prune_messages_cmd(args: argparse.Namespace, messages: list[dict], wrapper: dict | None) -> None:
    options = {
        "epoch_token_threshold": args.epoch_threshold,
        "recency_tail": args.recency_tail,
        "offload": _offloader(args),
    }
    body = {**(wrapper or {}), "messages": messages}
    if is_anthropic_body(body):
        # Anthropic content blocks: honour cache_control, never touch tool_use/thinking.
        result = prune_anthropic(body, **options)
    else:
        result = prune_messages(messages, **options)
    _record(result["before_tokens"], result["after_tokens"])
    if args.json:
        output = json.dumps({k: v for k, v in result.items() if k != "messages"}, indent=2)
    else:
        pruned = {**wrapper, "messages": result["messages"]} if wrapper is not None else result["messages"]
        output = json.dumps(pruned, indent=2, ensure_ascii=False)
    sys.stdout.write(output + "\n")


def _prune_output(text: str, max_lines: int, offload: Offloader | None) -> dict:
    """Text-mode pruning shared by `prune` and `wrap`.

    * No offload: repeated lines / frames collapse and non-error noise is
      trimmed to `max_lines`; every distinct error / traceback line is kept.
    * Offload: the log may be trimmed past error lines, but only once the
      verbatim original is on disk; its pointer is appended.
    * Offload write fails: nothing is trimmed (only exact repeats collapse)."""
    if offload is None:
        return prune_text(text, max_lines=max_lines)
    result = prune_text(text, max_lines=max_lines, protect_errors=False)
    if result["after_tokens"] >= result["before_tokens"]:
        return result
    pointer = offload.offload(text, result["before_tokens"])
    if not pointer:
        return prune_text(text, max_lines=0)
    result["offloaded"] = pointer
    result["pruned"] = result["pruned"].rstrip("\n") + "\n" + pointer + "\n"
    return result


def cmd_prune(args: argparse.Namespace) -> None:
    # Fully local: no network access on this path.
    _utf8_stdio()
    if args.file and args.file != "-":
        try:
            text = Path(args.file).read_text(encoding="utf-8", errors="replace")
        except OSError as exc:
            _fail(f"cannot read {args.file} ({'it is a directory' if Path(args.file).is_dir() else exc.strerror or exc})", 1)
    else:
        text = sys.stdin.read()

    if args.mode != "text":
        try:
            parsed = _as_messages(text)
            if parsed is not None:
                _prune_messages_cmd(args, *parsed)
                return
        except RecursionError:
            _fail("the JSON input is nested too deeply (--mode text treats it as plain text)", 2)
        if args.mode == "messages":
            _fail("input is not a message array or a chat request body", 2)

    result = _prune_output(text, args.max_lines, _offloader(args))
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
    if not cmd or not cmd[0].strip():
        _fail("wrap needs a command to run, e.g. `vexel wrap -- pytest -x`", 2)
    # One stream, in the order the command wrote it; decoded as UTF-8 whatever
    # the console code page, so no output can crash the decode.
    try:
        command = child_command(cmd)
    except ValueError as exc:
        _fail(f"cannot run {cmd[0]} ({exc})", 2)
    try:
        proc = subprocess.run(
            command,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            encoding="utf-8",
            errors="replace",
        )
    except FileNotFoundError:
        _fail(f"command not found: {cmd[0]}", 127)
    except (OSError, ValueError) as exc:  # not executable, a NUL in an argument, ...
        _fail(f"cannot run {cmd[0]} ({getattr(exc, 'strerror', None) or exc})", 126)
    combined = proc.stdout or ""
    _utf8_stdio()
    if len(combined) > CHAR_THRESHOLD:
        result = _prune_output(combined, getattr(args, "max_lines", 80), _offloader(args))
        _record(result["before_tokens"], result["after_tokens"])
        sys.stdout.write(result["pruned"])
    else:
        sys.stdout.write(combined)
    sys.stdout.flush()
    sys.exit(proc.returncode)


# ── vexel hook-post-tool (deprecated) ────────────────────────────────────

def cmd_hook_post_tool(_args: argparse.Namespace) -> None:
    """No-op. v0.3.0 installed this as a Claude Code / Cursor PostToolUse hook,
    but a PostToolUse hook cannot replace a built-in tool's output, so its
    `updatedToolOutput` reply was never applied. It now exits 0 silently so
    hooks left behind by v0.3.0 never error; `vexel install` removes them."""
    with contextlib.suppress(OSError, ValueError):
        sys.stdin.read()
    sys.exit(0)


# ── vexel install ────────────────────────────────────────────────────────

def cmd_install(args: argparse.Namespace) -> None:
    from vexel_cli import templates

    targets = args.target
    base = Path.home() if args.is_global else Path.cwd()
    force = getattr(args, "force", False)

    installed: list[str] = []
    notes: list[str] = []
    removed = 0

    if targets in ("cursor", "all"):
        skill = base / ".cursor" / "skills" / "vexel" / "SKILL.md"
        notes.append(_install_file(skill, templates.CURSOR_SKILL, templates.LEGACY_CURSOR_SKILLS, force))
        rule = base / ".cursor" / "rules" / "vexel.mdc"
        if _remove_own_file(rule, templates.LEGACY_CURSOR_RULES):
            notes.append(f"  removed  {rule} (always-on rule from an earlier version)")
        removed += _remove_legacy_hooks(base / ".cursor" / "hooks.json")
        installed.append("Cursor")

    if targets in ("claude", "all"):
        skill = base / ".claude" / "skills" / "vexel" / "SKILL.md"
        notes.append(_install_file(skill, templates.CLAUDE_SKILL, templates.LEGACY_CLAUDE_SKILLS, force))
        removed += _remove_legacy_hooks(base / ".claude" / "settings.json")
        installed.append("Claude Code")

    if installed:
        print(f"Vexel {__version__} installed for: {', '.join(installed)}")
        print(f"  Base: {base}")
        for note in notes:
            print(note)
        if removed:
            print(f"  Removed {removed} `{LEGACY_HOOK_COMMAND}` hook(s) installed by an earlier version.")
        print("  No tool-output hook is installed: a PostToolUse hook cannot replace a built-in tool's output.")
        print(PROXY_HINT)
    else:
        print("Nothing to install.")


def _normalized(text: str) -> str:
    return "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").strip().splitlines())


def _is_own_file(current: str, legacy: tuple[str, ...]) -> bool:
    """True if `current` was written by some version of `vexel install`."""
    from vexel_cli.templates import GENERATED_MARKER

    return GENERATED_MARKER in current or _normalized(current) in {_normalized(t) for t in legacy}


def _install_file(path: Path, content: str, legacy: tuple[str, ...], force: bool) -> str:
    """Write `content` to `path`. An existing file is replaced only if Vexel
    wrote it (marker or an exact earlier template) or with `force`; a file the
    user wrote or edited is left alone. Returns a one-line status."""
    if path.exists():
        try:
            current = path.read_text(encoding="utf-8")
        except (OSError, UnicodeDecodeError):
            current = None
        if current is not None and _normalized(current) == _normalized(content):
            return f"  up to date  {path}"
        if not force and (current is None or not _is_own_file(current, legacy)):
            return f"  kept     {path} (not written by vexel install; --force to replace)"
        verb = "updated "
    else:
        verb = "created "
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return f"  {verb} {path}"


def _remove_own_file(path: Path, legacy: tuple[str, ...]) -> bool:
    """Delete `path` if an earlier `vexel install` wrote it unchanged."""
    try:
        current = path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return False
    if not _is_own_file(current, legacy):
        return False
    try:
        path.unlink()
    except OSError:
        return False
    return True


def _strip_legacy_hooks(node: object) -> tuple[object, int]:
    """`node` without any hook entry whose command is `vexel hook-post-tool`;
    containers left empty by the removal are dropped too."""
    if isinstance(node, list):
        kept, removed = [], 0
        for item in node:
            if isinstance(item, dict) and item.get("command") == LEGACY_HOOK_COMMAND:
                removed += 1
                continue
            new, n = _strip_legacy_hooks(item)
            removed += n
            if n and isinstance(new, dict) and isinstance(item.get("hooks"), list) and not new.get("hooks"):
                continue  # a Claude Code matcher group that only held the Vexel hook
            kept.append(new)
        return kept, removed
    if isinstance(node, dict):
        out, removed = {}, 0
        for key, value in node.items():
            new, n = _strip_legacy_hooks(value)
            removed += n
            if n and isinstance(new, (list, dict)) and not new:
                continue
            out[key] = new
        return out, removed
    return node, 0


def _remove_legacy_hooks(path: Path) -> int:
    """Remove hooks an earlier `vexel install` wrote to `path`. The file is
    rewritten only if it parses and actually contained one."""
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return 0
    if not isinstance(data, dict) or "hooks" not in data:
        return 0
    hooks, removed = _strip_legacy_hooks(data["hooks"])
    if not removed:
        return 0
    if hooks:
        data["hooks"] = hooks
    else:
        del data["hooks"]
    path.write_text(json.dumps(data, indent=2) + "\n", encoding="utf-8")
    return removed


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
    proxy = s.get("proxy")
    if isinstance(proxy, dict) and proxy.get("sessions"):
        _print_proxy_stats(proxy)


def _print_proxy_stats(p: dict) -> None:
    from vexel_cli.usage import fmt_tokens

    def num(key: str) -> float:
        value = p.get(key, 0)
        return value if isinstance(value, (int, float)) else 0

    prompt = num("input_tokens") + num("cache_read_tokens") + num("cache_write_tokens")
    hit = f"{num('cache_read_tokens') / prompt * 100:.1f}%" if prompt else "n/a"
    print("Proxy sessions (vexel proxy / vexel claude)")
    print(f"  Sessions:     {int(num('sessions'))} ({int(num('requests')):,} requests)")
    print(f"  Usage:        {fmt_tokens(num('cache_read_tokens'))} cache read, {fmt_tokens(num('cache_write_tokens'))} "
          f"cache write, {fmt_tokens(num('output_tokens'))} out, {fmt_tokens(num('input_tokens'))} uncached")
    print(f"  Cache:        {hit} hit rate, {int(num('cache_breaks'))} break(s), "
          f"{fmt_tokens(num('wasted_write_tokens'))} wasted cache-write tokens")
    print(f"  Trimmed:      {fmt_tokens(num('tokens_pruned'))} tail tokens, {int(num('offload_files'))} offloaded, "
          f"{int(num('offload_reads'))} read back"
          + (f" (~{fmt_tokens(num('offload_readback_tokens'))} tokens)" if num("offload_readback_tokens") else ""))
    print(f"  Saved:        ~{fmt_tokens(num('saved_cache_write_tokens'))} cache-write, "
          f"~{fmt_tokens(num('saved_cache_read_tokens'))} cache-read, "
          f"~{fmt_tokens(num('saved_uncached_in_tokens'))} uncached-input (est.)")
    agents = p.get("agents") if isinstance(p.get("agents"), dict) else {}
    shares = [(name, agents.get(name)) for name in ("main", "subagents")]
    if all(isinstance(share, dict) for _, share in shares) and shares[1][1].get("count"):
        for name, share in shares:
            tokens = {k: share.get(k) if isinstance(share.get(k), (int, float)) else 0
                      for k in ("count", "requests", "cache_read", "cache_write", "output", "uncached")}
            who = "main" if name == "main" else f"{int(tokens['count'])} subagent(s)"
            print(f"  {'Agents:' if name == 'main' else '':<13} {who}: {int(tokens['requests']):,} requests, "
                  f"{fmt_tokens(tokens['cache_read'])} cache read, {fmt_tokens(tokens['cache_write'])} cache write, "
                  f"{fmt_tokens(tokens['output'])} out, {fmt_tokens(tokens['uncached'])} uncached")
    compactions = p.get("compactions") if isinstance(p.get("compactions"), dict) else {}
    if compactions.get("count"):
        by = compactions.get("by_trigger") if isinstance(compactions.get("by_trigger"), dict) else {}
        print(f"  Compactions:  {compactions['count']}" + (f" ({', '.join(f'{n} {t}' for t, n in by.items())})" if by else ""))
    recent = p.get("recent_sessions")
    if isinstance(recent, list) and recent and isinstance(recent[-1], dict):
        last = recent[-1]
        import datetime as dt

        when = ""
        if isinstance(last.get("ended_at"), (int, float)):
            when = dt.datetime.fromtimestamp(last["ended_at"]).strftime("%Y-%m-%d %H:%M") + ", "
        print(f"  Last session: {when}{last.get('requests', 0)} requests, "
              f"{last.get('cache_breaks', 0)} break(s), model {last.get('primary_model') or 'n/a'}")


# ── vexel proxy ──────────────────────────────────────────────────────────

def cmd_proxy(args: argparse.Namespace) -> None:
    try:
        from vexel_cli.proxy import serve
    except ImportError:
        sys.stderr.write(
            "vexel proxy could not import httpx / starlette / uvicorn. Reinstall with:\n"
            "  uv tool install --reinstall vexel-cli\n"
        )
        sys.exit(1)
    serve(
        args.target,
        args.port,
        args.host,
        args.epoch_threshold,
        upstream=args.upstream,
        offload_dir=None if args.no_offload else (args.offload_dir or None),
        prefix_cache=args.prefix_cache,
        prefix_ttl=args.prefix_ttl,
        state_dir=args.prefix_state_dir or None,
        chat_prefix_tracking=not args.stateless_chat,
        allow_hosts=args.allow_host,
    )


# ── vexel clean ──────────────────────────────────────────────────────────

def _days(value: str) -> float:
    days = float(value)
    if not 0 <= days < float("inf"):
        raise argparse.ArgumentTypeError("must be 0 or more")
    return days


def _port(value: str) -> int:
    if not value.strip().isdecimal() or not 1 <= int(value) <= 65535:
        raise argparse.ArgumentTypeError(f"{value!r} is not a port number (1-65535)")
    return int(value)


def cmd_clean(args: argparse.Namespace) -> None:
    from vexel_cli.offload import clean, describe, offload_dir_of, referenced

    try:
        if not Path(args.dir).expanduser().is_dir():
            raise ValueError(f"{args.dir} is not a directory")
        directory = offload_dir_of(args.dir)
        keep: set[str] | None = set()
        if not args.all:  # what a conversation used lately points to, however short --older-than is
            keep = referenced(args.prefix_state_dir, time.time() - max(args.older_than, CLEAN_DAYS) * 86_400)
        if keep is None:
            raise ValueError(f"cannot read the saved conversations in {args.prefix_state_dir} to see which files they "
                             "need; nothing was removed (--all does not check)")
    except ValueError as exc:
        sys.stderr.write(f"vexel clean: {exc}\n")
        sys.exit(1)
    days = None if args.all else args.older_than
    print(describe(clean(directory, days, dry_run=args.dry_run, keep=keep), days, directory, dry_run=args.dry_run))


# ── vexel claude / vexel statusline ──────────────────────────────────────

def cmd_claude(argv: list[str]) -> None:
    try:
        from vexel_cli.launcher import run
    except ImportError:
        sys.stderr.write(
            "vexel claude could not import httpx / starlette / uvicorn. Reinstall with:\n"
            "  uv tool install --reinstall vexel-cli\n"
        )
        sys.exit(1)
    sys.exit(run(argv))


def cmd_statusline(argv: list[str]) -> None:
    from vexel_cli.statusline import main as statusline_main

    sys.exit(statusline_main(argv))


# ── main ─────────────────────────────────────────────────────────────────

def main(argv: list[str] | None = None) -> None:
    argv = list(sys.argv[1:] if argv is None else argv)
    # Dispatched before argparse: every argument after `claude` belongs to the
    # launcher / to Claude Code verbatim (argparse would swallow `-p`, `--help`, ...).
    if argv and argv[0] == "claude":
        cmd_claude(argv[1:])
        return
    if argv and argv[0] == "statusline":
        cmd_statusline(argv[1:])
        return
    parser = argparse.ArgumentParser(
        prog="vexel",
        description="Local Claude Code token usage & cache-break forensics, plus safe cache-aware tail pruning",
    )
    parser.add_argument("--version", action="version", version=f"vexel {__version__}")
    env_offload = os.environ.get("VEXEL_OFFLOAD_DIR")
    offload_default = env_offload or None
    offload_help = (
        "Opt-in: write large pruned blocks (>= 200 tokens) verbatim to <dir>/<sha256[:12]>.txt and leave a "
        "one-line pointer so the original can be read back. Local disk only (default: off, or $VEXEL_OFFLOAD_DIR)"
    )
    proxy_offload_help = (
        "Where large pruned blocks (>= 200 tokens) are written verbatim before being trimmed, leaving a "
        f"one-line pointer. Default: $VEXEL_OFFLOAD_DIR or {PROJECT_OFFLOAD_DIR} under the working directory "
        "(inside the project, so agents can read pointers without an out-of-workspace prompt). "
        "'' or --no-offload disables offloading. On start, originals in .vexel/offload not used for "
        f"$VEXEL_OFFLOAD_TTL_DAYS days (default: {GC_TTL_DAYS:g}; 0: never) and not needed by a recent conversation "
        "are deleted"
    )
    sub = parser.add_subparsers(dest="command")

    sub.add_parser(
        "claude", add_help=False,
        help="Run Claude Code through a private Vexel proxy in this terminal, with a token & cache receipt on "
             "exit (vexel claude [--no-offload] [--port N] [--quiet-receipt] [claude args...]; "
             "`vexel claude --vexel-help` for all options)",
    )
    sub.add_parser(
        "statusline", add_help=False,
        help="One-line status for Claude Code's statusLine: cache hit rate, cache breaks, tokens used and saved "
             "(`vexel statusline --snippet` prints the settings.json entry)",
    )

    p_prune = sub.add_parser("prune", help="Prune text or a message array from file or stdin (fully local)")
    p_prune.add_argument("file", nargs="?", default="-", help="File to prune (default: stdin)")
    p_prune.add_argument("--json", action="store_true", help="Output JSON telemetry instead of pruned output")
    p_prune.add_argument("--max-lines", type=int, default=80, help="Max output lines in text mode (default: 80)")
    p_prune.add_argument(
        "--mode", choices=["auto", "text", "messages"], default="auto",
        help="auto: JSON message arrays / chat request bodies get message pruning, anything else text pruning",
    )
    p_prune.add_argument("--offload-dir", default=offload_default, metavar="DIR", help=offload_help)
    p_prune.add_argument("--epoch-threshold", type=int, default=0,
                         help="Tail tokens per compaction epoch in messages mode (default: 0 = every call)")
    p_prune.add_argument("--recency-tail", type=int, default=4,
                         help="Most recent tail messages never compressed in messages mode (default: 4)")

    p_proxy = sub.add_parser(
        "proxy",
        help="Local proxy (OpenAI /v1/chat/completions + Anthropic /v1/messages) that prunes messages before "
             "forwarding; live stats at /vexel/stats",
    )
    p_proxy.add_argument("--target", default=None,
                         help="OpenAI-compatible upstream base URL including /v1, e.g. https://api.openai.com/v1, "
                              "https://openrouter.ai/api/v1, https://api.groq.com/openai/v1, http://localhost:11434/v1. "
                              "Needed for /v1/chat/completions; omit when only proxying Anthropic")
    p_proxy.add_argument("--upstream", default="https://api.anthropic.com",
                         help="Anthropic upstream for /v1/messages (default: https://api.anthropic.com)")
    p_proxy.add_argument("--offload-dir", default=env_offload if env_offload is not None else str(PROJECT_OFFLOAD_DIR),
                         metavar="DIR", help=proxy_offload_help)
    p_proxy.add_argument("--no-offload", action="store_true",
                         help="Do not offload: without a recoverable original, tail pruning stays near-lossless")
    p_proxy.add_argument("--port", type=_port, default=4000, help="Local port, 1-65535 (default: 4000)")
    p_proxy.add_argument("--host", default="127.0.0.1", help="Bind address (default: 127.0.0.1)")
    p_proxy.add_argument("--allow-host", action="append", default=[], metavar="NAME",
                         help="Also answer requests whose Host or Origin is NAME, e.g. host.docker.internal; can be "
                              "repeated. By default only 127.0.0.1, localhost and [::1] are answered (and, with another "
                              "--host, IP addresses), so that no web page can reach the proxy")
    p_proxy.add_argument("--epoch-threshold", type=int, default=500,
                         help="Tail tokens per compaction epoch, with --stateless-chat (default: 500)")
    p_proxy.add_argument("--prefix-cache", type=int, default=128, metavar="N",
                         help="Anthropic tail-only prefix tracking: remember what was sent for up to N conversations "
                              "(in memory, LRU) so what was sent is replayed exactly and only new messages are "
                              "pruned. 0 disables it: /v1/messages is then forwarded unchanged (default: 128)")
    p_proxy.add_argument("--prefix-ttl", type=float, default=3600.0, metavar="SECONDS",
                         help="Drop a tracked conversation from memory after this many idle seconds; a saved "
                              "record is reloaded from --prefix-state-dir when it comes back (default: 3600)")
    p_proxy.add_argument("--prefix-state-dir", default=os.environ.get("VEXEL_STATE_DIR", str(DEFAULT_STATE_DIR)),
                         metavar="DIR",
                         help="Save tracked prefixes here (atomic writes, kept 30 days, at most 4096 files) so a "
                              "restarted proxy replays exactly what it sent before. '' keeps them in memory only. "
                              "If a record is lost, or a trimmed session goes on without Vexel, its history no longer "
                              "is what was sent: the prompt cache misses, and Claude Opus 5.6 / Sonnet 5.6 can refuse "
                              "the session with HTTP 400 (preserved thinking) "
                              f"(default: $VEXEL_STATE_DIR or {DEFAULT_STATE_DIR})")
    p_proxy.add_argument("--stateless-chat", action="store_true",
                         help="/v1/chat/completions: v0.3's stateless pruning (may rewrite already-sent history once "
                              "the tail passes --epoch-threshold) instead of tail-only prefix tracking")

    p_wrap = sub.add_parser("wrap", help="Run a command and prune its output")
    p_wrap.add_argument("--max-lines", type=int, default=80,
                        help="Line budget for non-error lines (default: 80). Distinct error / traceback lines are "
                             "always kept unless the full output was offloaded")
    p_wrap.add_argument("--offload-dir", default=offload_default, metavar="DIR", help=offload_help)
    p_wrap.add_argument("cmd", nargs=argparse.REMAINDER, help="Command to run (after --)")

    sub.add_parser("hook-post-tool", help="Deprecated no-op (kept so hooks installed by v0.3.0 exit cleanly)")

    p_install = sub.add_parser(
        "install",
        help="Install the Vexel skill for Claude Code / Cursor; refreshes files an earlier version wrote and "
             "removes v0.3.0 hooks and the old always-on Cursor rule",
    )
    p_install.add_argument("--global", dest="is_global", action="store_true", help="Install to home directory")
    p_install.add_argument("--target", choices=["cursor", "claude", "all"], default="all", help="IDE target")
    p_install.add_argument("--force", action="store_true",
                           help="Also replace skill files that were not written by vexel install")

    sub.add_parser("stats", help="Show cumulative savings: prune / wrap runs and proxy sessions "
                                 "(token usage, cache breaks, tokens saved)")

    p_clean = sub.add_parser(
        "clean",
        help="Delete old offloaded originals of a project (.vexel/offload), except those a recent conversation "
             "points to; a pointer to a deleted file can no longer be read back",
        epilog="A proxy does this by itself when it starts, for files not used for $VEXEL_OFFLOAD_TTL_DAYS days "
               f"(default: {GC_TTL_DAYS:g}; 0: never).",
    )
    which = p_clean.add_mutually_exclusive_group()
    which.add_argument("--older-than", type=_days, default=CLEAN_DAYS, metavar="DAYS",
                       help="Only files not used for this many days; 0: every file up to now "
                            f"(default: {CLEAN_DAYS:g})")
    which.add_argument("--all", action="store_true", help="Every offload file, whatever its age, "
                       "even if a recent conversation points to it")
    p_clean.add_argument("--dry-run", action="store_true", help="Only say how many files and bytes would go")
    p_clean.add_argument("--dir", default=".", metavar="PATH",
                         help="The project directory (default: the current one)")
    p_clean.add_argument("--prefix-state-dir", default=os.environ.get("VEXEL_STATE_DIR", str(DEFAULT_STATE_DIR)),
                         metavar="DIR", help="Where the proxy saves conversations "
                                             f"(default: $VEXEL_STATE_DIR or {DEFAULT_STATE_DIR})")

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
    elif args.command == "clean":
        cmd_clean(args)
    elif args.command == "proxy":
        cmd_proxy(args)
    else:
        parser.print_help()
        sys.exit(1)


if __name__ == "__main__":
    main()
