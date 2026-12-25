"""`vexel claude [vexel options] [claude args...]`: one command, one terminal.

Starts the Vexel proxy inside this process (a background thread serving a
socket pre-bound to 127.0.0.1 on a free ephemeral port, so several terminals
never collide on 4000), waits until `/health` answers, then runs Claude Code
with `ANTHROPIC_BASE_URL` (and `VEXEL_PROXY_URL`, for `vexel statusline`)
pointing at it, with the terminal passed straight through. When Claude Code
exits, however it exits, the proxy is stopped (it is a thread of this
process, so it can never be orphaned), the session is saved to the stats
store and a Vexel Session Receipt is printed to stderr.

The proxy's per-request log lines would corrupt Claude Code's full-screen UI,
so they go to a log file (`~/.vexel/logs/`), named in the receipt.

Vexel options come first; the first argument Vexel does not recognize, or
everything after `--`, is passed to `claude` unchanged.
"""

from __future__ import annotations

import contextlib
import datetime as dt
import logging
import os
import re
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

from vexel_cli.system import bypass_proxy_locally, child_command, open_url
from vexel_cli.usage import fmt_tokens

LOG_DIR = Path.home() / ".vexel" / "logs"
MAX_LOG_FILES = 20
READY_TIMEOUT = 15.0

HELP = """\
usage: vexel claude [vexel options] [--] [claude arguments ...]

Run Claude Code through a private Vexel proxy in this terminal. Everything Vexel
does not recognize (or everything after `--`) is passed to `claude` unchanged:

  vexel claude                      # interactive session
  vexel claude --continue           # continue the last session
  vexel claude --resume             # pick a session; always resume Vexel sessions this way
  vexel claude -p "fix the tests"   # headless
  vexel claude --no-offload -- --model claude-opus-5-5

vexel options (must come before any claude argument):
  --port N              bind the proxy to 127.0.0.1:N (default 0: a free ephemeral port)
  --upstream URL        Anthropic upstream (default: $ANTHROPIC_BASE_URL if set, else
                        https://api.anthropic.com)
  --offload-dir DIR     where trimmed originals are saved (default: .vexel/offload)
  --no-offload          do not offload (tail pruning stays near-lossless; is_error
                        results are never changed)
  --prefix-state-dir D  where prefix records are kept (default: ~/.vexel/sessions). A session
                        with trimmed output needs its record: without it, or without Vexel,
                        Claude Opus 5.6 / Sonnet 5.6 can refuse it with HTTP 400
  --log-file PATH       proxy log (default: ~/.vexel/logs/claude-<time>-<pid>.log)
  --claude-bin PATH     Claude Code executable (default: $VEXEL_CLAUDE_BIN or `claude` on PATH)
  --quiet-receipt       do not print the session receipt on exit
  --vexel-help          show this help (`--help` is passed to claude)

environment:
  VEXEL_OFFLOAD_TTL_DAYS  on start, delete originals in .vexel/offload not used for this many
                          days and not needed by a recent conversation (default: 30; 0: never)
"""

# flag -> takes a value
_FLAGS: dict[str, bool] = {
    "--port": True,
    "--upstream": True,
    "--offload-dir": True,
    "--no-offload": False,
    "--prefix-state-dir": True,
    "--log-file": True,
    "--claude-bin": True,
    "--quiet-receipt": False,
    "--vexel-help": False,
}


class UsageError(ValueError):
    pass


@dataclass
class LaunchOptions:
    port: int = 0
    upstream: str | None = None
    offload_dir: str | None = None
    no_offload: bool = False
    prefix_state_dir: str | None = None
    log_file: str | None = None
    claude_bin: str | None = None
    quiet_receipt: bool = False
    help: bool = False
    claude_args: list[str] = field(default_factory=list)


def parse_args(argv: list[str]) -> LaunchOptions:
    """Leading Vexel options, then everything else for claude, verbatim."""
    opts = LaunchOptions()
    i = 0
    while i < len(argv):
        arg = argv[i]
        if arg == "--":
            opts.claude_args = list(argv[i + 1:])
            return opts
        name, eq, inline = arg.partition("=")
        if name not in _FLAGS:
            opts.claude_args = list(argv[i:])
            return opts
        if _FLAGS[name]:
            if eq:
                value = inline
            elif i + 1 < len(argv):
                i += 1
                value = argv[i]
            else:
                raise UsageError(f"vexel claude: {name} needs a value")
        elif eq:
            raise UsageError(f"vexel claude: {name} takes no value")
        else:
            value = ""
        attr = name[2:].replace("-", "_")
        if name == "--port":
            try:
                opts.port = int(value)
            except ValueError:
                raise UsageError(f"vexel claude: --port expects a number, got {value!r}") from None
            if not 0 <= opts.port <= 65535:
                raise UsageError("vexel claude: --port must be between 0 and 65535")
        elif name == "--vexel-help":
            opts.help = True
        elif _FLAGS[name]:
            setattr(opts, attr, value)
        else:
            setattr(opts, attr, True)
        i += 1
    return opts


# ---- finding Claude Code -----------------------------------------------------

_NPM_SHIM_SCRIPT = re.compile(r'"%(?:~?dp0%|dp0%)(?!\\?node\.exe")\\?([^"%]+?\.(?:c?js|mjs|exe))"', re.I)


def _unwrap_npm_cmd(path: str) -> list[str] | None:
    """[node, script] (or [program]) for an npm-generated `claude.cmd` shim, so the Ctrl+C that
    Claude Code handles itself never reaches a cmd.exe batch wrapper (which
    would ask "Terminate batch job (Y/N)?"). None if it is not such a shim."""
    try:
        text = Path(path).read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None
    match = _NPM_SHIM_SCRIPT.search(text)
    if not match:
        return None
    base = Path(path).parent
    script = base / match.group(1).replace("\\", os.sep)
    if not script.is_file():
        return None
    if script.suffix.lower() == ".exe":
        return [str(script)]
    local_node = base / "node.exe"
    node = str(local_node) if local_node.is_file() else shutil.which("node")
    return [node, str(script)] if node else None


def find_claude(explicit: str | None = None, *, which: Callable[[str], str | None] = shutil.which) -> list[str] | None:
    """The command that starts Claude Code, or None if it is not installed.
    Honors --claude-bin / $VEXEL_CLAUDE_BIN; on Windows resolves `claude.exe`
    or an npm `claude.cmd` shim through PATHEXT."""
    candidate = explicit or os.environ.get("VEXEL_CLAUDE_BIN") or None
    if candidate:
        resolved = which(candidate) or (candidate if Path(candidate).is_file() else None)
    else:
        resolved = which("claude")
    if not resolved:
        return None
    if os.name == "nt" and resolved.lower().endswith((".cmd", ".bat")):
        return _unwrap_npm_cmd(resolved) or [resolved]
    return [resolved]


NOT_FOUND = (
    "vexel: Claude Code (`claude`) was not found on PATH.\n"
    "  Install it (https://docs.claude.com/en/docs/claude-code), or point Vexel at it with\n"
    "  --claude-bin PATH or VEXEL_CLAUDE_BIN. To proxy another client, run `vexel proxy` instead."
)


# ---- log file ----------------------------------------------------------------------


class FileLog:
    """Thread-safe line log to a file (falls back to dropping lines if the
    file cannot be opened: logging must never stop a session)."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._lock = threading.Lock()
        self._fh = None
        with contextlib.suppress(OSError):
            path.parent.mkdir(parents=True, exist_ok=True)
            self._fh = open(path, "a", encoding="utf-8", errors="replace")  # noqa: SIM115

    def write(self, line: str) -> None:
        if self._fh is None:
            return
        stamp = dt.datetime.now().strftime("%H:%M:%S")
        with self._lock, contextlib.suppress(OSError, ValueError):
            self._fh.write(f"{stamp} {line}\n")
            self._fh.flush()

    def close(self) -> None:
        with self._lock:
            if self._fh is not None:
                with contextlib.suppress(OSError):
                    self._fh.close()
                self._fh = None


def default_log_path(now: dt.datetime | None = None) -> Path:
    now = now or dt.datetime.now()
    return LOG_DIR / f"claude-{now:%Y%m%d-%H%M%S}-{os.getpid()}.log"


def sweep_logs(directory: Path = LOG_DIR, keep: int = MAX_LOG_FILES) -> None:
    with contextlib.suppress(OSError):
        logs = sorted(directory.glob("claude-*.log"), key=lambda p: p.stat().st_mtime)
        for old in logs[: max(0, len(logs) - keep)]:
            with contextlib.suppress(OSError):
                old.unlink()


# ---- the in-process proxy ----------------------------------------------------------


def bind_socket(port: int = 0, host: str = "127.0.0.1") -> socket.socket:
    """A listening-ready socket on host:port (0: the OS picks a free port).
    Bound before the server starts, so the port is known and race-free; not
    inheritable, so Claude Code never holds it open."""
    sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        if os.name == "nt" and hasattr(socket, "SO_EXCLUSIVEADDRUSE"):
            sock.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        sock.bind((host, port))
        sock.set_inheritable(False)
    except OSError:
        sock.close()
        raise
    return sock


class ProxyThread:
    """uvicorn serving `app` on `sock` in a daemon thread, stoppable on demand."""

    def __init__(self, app: Any, sock: socket.socket, log: Callable[[str], None] | None = None) -> None:
        import uvicorn

        self.sock = sock
        host, port = sock.getsockname()[:2]
        self.url = f"http://{host}:{port}"
        # uvicorn's own warnings go to the log file, never onto Claude Code's screen.
        uv_logger = logging.getLogger("uvicorn")
        uv_logger.propagate = False
        for old in [h for h in uv_logger.handlers if isinstance(h, _LineHandler)]:
            uv_logger.removeHandler(old)
        uv_logger.addHandler(_LineHandler(log) if log is not None else logging.NullHandler())
        config = uvicorn.Config(app, log_config=None, log_level="warning", access_log=False, lifespan="on")
        self.server = uvicorn.Server(config)
        self.thread = threading.Thread(target=self._run, name="vexel-proxy", daemon=True)
        self.error: BaseException | None = None

    def _run(self) -> None:
        try:
            self.server.run(sockets=[self.sock])
        except BaseException as exc:  # noqa: BLE001 - reported by start()
            self.error = exc

    def start(self, timeout: float = READY_TIMEOUT) -> None:
        """Start serving and wait until GET /health answers."""
        self.thread.start()
        deadline = time.monotonic() + timeout
        while time.monotonic() < deadline:
            if not self.thread.is_alive():
                raise RuntimeError(f"proxy stopped during start-up ({self.error!r})")
            if self.server.started and health(self.url, timeout=1.0):
                return
            time.sleep(0.02)
        raise RuntimeError(f"proxy did not answer {self.url}/health within {timeout:g}s")

    def stop(self, timeout: float = 5.0) -> None:
        self.server.should_exit = True
        self.thread.join(timeout)
        if self.thread.is_alive():
            self.server.force_exit = True
            self.thread.join(2.0)
        with contextlib.suppress(OSError):
            self.sock.close()


class _LineHandler(logging.Handler):
    """Logging handler that writes records through a line-log function."""

    def __init__(self, log: Callable[[str], None]) -> None:
        super().__init__()
        self._log = log

    def emit(self, record: logging.LogRecord) -> None:
        with contextlib.suppress(Exception):
            self._log(f"uvicorn {record.levelname.lower()}: {record.getMessage()}")


def health(url: str, timeout: float = 1.0) -> bool:
    try:
        with open_url(f"{url}/health", timeout) as resp:
            return resp.status == 200
    except (OSError, ValueError):
        return False


# ---- running Claude Code -------------------------------------------------------------


def run_child(cmd: list[str], env: dict[str, str]) -> int:
    """Run Claude Code attached to this terminal and return its exit code.

    Ctrl+C reaches Claude Code directly (same console / process group) and
    Claude Code decides what it means, so Vexel ignores SIGINT while it runs.
    A termination signal sent to Vexel is passed on to Claude Code. The child
    is never left running: if it outlives us, it is terminated, then killed.
    Raises ValueError for arguments a Windows batch wrapper cannot take."""
    proc = subprocess.Popen(child_command(cmd), env=env)  # stdin / stdout / stderr inherited: full TTY passthrough

    def forward(_signum: int, _frame: Any) -> None:
        with contextlib.suppress(OSError):
            proc.terminate()

    handlers: dict[int, Any] = {signal.SIGINT: signal.SIG_IGN}
    for name in ("SIGTERM", "SIGHUP", "SIGBREAK"):
        if hasattr(signal, name):
            handlers[getattr(signal, name)] = forward
    previous: dict[int, Any] = {}
    for sig, handler in handlers.items():
        with contextlib.suppress(ValueError, OSError):  # ValueError: not the main thread
            previous[sig] = signal.signal(sig, handler)
    try:
        while True:
            try:
                return proc.wait()
            except KeyboardInterrupt:
                continue
    finally:
        for sig, handler in previous.items():
            with contextlib.suppress(ValueError, OSError):
                signal.signal(sig, handler)
        if proc.poll() is None:
            with contextlib.suppress(OSError):
                proc.terminate()
            try:
                proc.wait(5)
            except subprocess.TimeoutExpired:
                with contextlib.suppress(OSError):
                    proc.kill()
                proc.wait()


# ---- the receipt -------------------------------------------------------------------------


def _duration(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def _plural(n: int, noun: str) -> str:
    return f"{n} {noun}{'s' if n != 1 else ''}"


def _short(n: int) -> str:
    return re.sub(r"\.0+(?=[kM]$)", "", fmt_tokens(n))


def _share(share: dict[str, Any]) -> str:
    hit = share.get("cache_hit_rate")
    return (f"({share['requests']} req: {_short(share['cache_read'])} read, {_short(share['cache_write'])} write, "
            + (f"{hit * 100:.1f}% hit)" if hit is not None else "no usage reported)"))


def format_compactions(compactions: dict[str, Any]) -> str:
    """`1 (auto)`, `3 (2 auto, 1 manual)`"""
    triggers = sorted(compactions["by_trigger"].items(), key=lambda kv: (-kv[1], kv[0]))
    names = triggers[0][0] if len(triggers) == 1 else ", ".join(f"{n} {name}" for name, n in triggers)
    return f"{compactions['count']} ({names})"


def format_receipt(snap: dict[str, Any], *, log_path: Path | str | None = None, width: int = 66) -> str:
    """The end-of-session summary (ASCII only, so any console encoding prints it).
    Usage is what the API reported; figures marked ~ are Vexel's estimates."""
    rule = "-" * width
    head = "-- Vexel Session Receipt " + "-" * (width - 25)
    if not snap.get("requests"):
        lines = [head, "  No API requests went through the proxy this session."]
        if log_path:
            lines.append(f"  Log        {log_path}")
        return "\n".join([*lines, rule])
    tokens, breaks, vx = snap["tokens"], snap["cache_breaks"], snap["vexel"]
    model = snap.get("primary_model") or "unknown model"
    others = len(snap.get("models") or {}) - 1
    model_text = model + (f" (+{others} more)" if others > 0 else "")
    errors = f", {snap['errors']} failed" if snap.get("errors") else ""
    if snap.get("expired_threads"):
        errors += f", {_plural(snap['expired_threads'], 'expired thread')}"
    hit = snap.get("cache_hit_rate")
    hit_text = f"{hit * 100:.1f}% hit rate" if hit is not None else "no usage reported"
    lines = [
        head,
        f"  Requests   {snap['requests']}{errors}  |  {model_text}  |  {_duration(snap.get('uptime_seconds', 0))}",
        f"  Usage      {fmt_tokens(tokens['cache_read'])} cache read  |  {fmt_tokens(tokens['cache_write'])} cache write"
        f"  |  {fmt_tokens(tokens['output'])} out  |  {fmt_tokens(tokens['input'])} uncached",
        f"  Cache      {hit_text}  |  {_plural(breaks['count'], 'break')} "
        f"({fmt_tokens(breaks['wasted_write_tokens'])} wasted cache-write tok)",
    ]
    for cause, info in list(breaks["by_cause"].items())[:3]:
        resent = info["tokens"] - info["wasted_write_tokens"]
        lines.append(f"               {cause} x{info['count']}  {fmt_tokens(info['wasted_write_tokens'])} rewritten"
                     + (f", {fmt_tokens(resent)} re-sent uncached" if resent else ""))
    agents = snap.get("agents") or {}
    if (agents.get("subagents") or {}).get("count"):
        lines.append(f"  Agents     main {_share(agents['main'])}")
        lines.append(f"             {_plural(agents['subagents']['count'], 'subagent')} {_share(agents['subagents'])}")
    if (snap.get("compactions") or {}).get("count"):
        lines.append(f"  Compactions  {format_compactions(snap['compactions'])}")
    saved = [f"~{fmt_tokens(vx[key])} {label}" for key, label in (
        ("saved_cache_write_tokens", "cache-write"), ("saved_cache_read_tokens", "cache-read"),
        ("saved_uncached_in_tokens", "uncached-input")) if vx.get(key)]
    lines.append(f"  Saved      {'  +  '.join(saved)}  (est.)" if saved else "  Saved      nothing was trimmed")
    reads = vx.get("offload_reads", 0)
    lines.append(f"  Offloads   {_plural(vx.get('offload_files', 0), 'file')}  |  {reads} read back"
                 + (f" (~{fmt_tokens(vx.get('offload_readback_tokens', 0))} tok)" if reads else ""))
    if log_path:
        lines.append(f"  Log        {log_path}")
    lines.append(rule)
    return "\n".join(lines)


# ---- entry point ---------------------------------------------------------------------------


def _upstream(opts: LaunchOptions, env: dict[str, str]) -> str:
    from vexel_cli.proxy import DEFAULT_ANTHROPIC_UPSTREAM

    if opts.upstream:
        return opts.upstream
    inherited = env.get("ANTHROPIC_BASE_URL", "").strip()
    # A base URL set by an outer `vexel claude` points at that proxy: do not chain.
    if inherited and inherited.rstrip("/") != env.get("VEXEL_PROXY_URL", "").rstrip("/"):
        return inherited
    return DEFAULT_ANTHROPIC_UPSTREAM


def run(argv: list[str], *, stderr: Any = None) -> int:
    from vexel_cli.offload import PROJECT_OFFLOAD_DIR, start_collecting
    from vexel_cli.prefix_cache import DEFAULT_STATE_DIR
    from vexel_cli.proxy import build_proxy

    err = stderr or sys.stderr
    try:
        opts = parse_args(argv)
    except UsageError as exc:
        print(exc, file=err)
        return 2
    if opts.help:
        print(HELP, file=sys.stdout)
        return 0
    command = find_claude(opts.claude_bin)
    if command is None:
        print(NOT_FOUND, file=err)
        return 127

    env = dict(os.environ)
    upstream = _upstream(opts, env)
    offload_dir = None if opts.no_offload else (
        opts.offload_dir if opts.offload_dir is not None else env.get("VEXEL_OFFLOAD_DIR") or str(PROJECT_OFFLOAD_DIR)
    )
    state_dir = opts.prefix_state_dir if opts.prefix_state_dir is not None else (
        env.get("VEXEL_STATE_DIR", str(DEFAULT_STATE_DIR)))
    log_path = Path(opts.log_file) if opts.log_file else default_log_path()
    if not opts.log_file:
        sweep_logs()
    log = FileLog(log_path)
    app, stats, info = build_proxy(None, upstream=upstream, offload_dir=offload_dir or None,
                                    state_dir=state_dir or None, log=log.write)
    try:
        sock = bind_socket(opts.port)
    except OSError as exc:
        print(f"vexel: cannot bind 127.0.0.1:{opts.port} ({exc.strerror or exc})", file=err)
        log.close()
        return 1
    proxy = ProxyThread(app, sock, log.write)
    try:
        proxy.start()
    except RuntimeError as exc:
        print(f"vexel: {exc}; see {log_path}", file=err)
        proxy.stop()
        log.close()
        return 1
    start_collecting(info["offload"], state_dir, log.write)
    log.write(f"vexel claude: proxy {proxy.url} -> {upstream}; offload={offload_dir or 'off'}; "
              f"claude={' '.join(command)}")
    env["ANTHROPIC_BASE_URL"] = proxy.url
    env["VEXEL_PROXY_URL"] = proxy.url
    # Claude Code tells a gateway about compactions and prompts only if asked to.
    env.setdefault("CLAUDE_CODE_GATEWAY_HINT_HEADERS", "1")
    bypass_proxy_locally(env)
    print(f"vexel: proxy {proxy.url} -> {upstream}  (log: {log_path})", file=err, flush=True)
    code = 1
    try:
        code = run_child([*command, *opts.claude_args], env)
    except (OSError, ValueError) as exc:
        print(f"vexel: could not start Claude Code ({exc})", file=err)
        code = 127
    finally:
        proxy.stop()
        stats.persist()
        log.write(f"vexel claude: Claude Code exited with {code}")
        log.close()
        if not opts.quiet_receipt:
            print(format_receipt(stats.snapshot(), log_path=log_path), file=err, flush=True)
    return code
