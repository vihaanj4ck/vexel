"""v0.4.0: `vexel claude` launcher: argument forwarding, ephemeral port binding,
in-process proxy start / stop, exit-code passthrough and the session receipt.

The end-to-end test runs a real proxy thread and a fake `claude` (a Python
script) against a local fake Anthropic upstream: no network beyond 127.0.0.1."""

from __future__ import annotations

import io
import json
import socket
import sys
import textwrap
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

pytest.importorskip("httpx")
pytest.importorskip("uvicorn")

from vexel_cli import launcher, telemetry  # noqa: E402
from vexel_cli.launcher import (  # noqa: E402
    LaunchOptions,
    ProxyThread,
    UsageError,
    _unwrap_npm_cmd,
    bind_socket,
    find_claude,
    format_receipt,
    health,
    parse_args,
)
from vexel_cli.proxy import build_proxy  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402


# ---- argument forwarding ------------------------------------------------------------


def test_everything_vexel_does_not_know_goes_to_claude_verbatim():
    assert parse_args([]) == LaunchOptions()
    assert parse_args(["--continue"]).claude_args == ["--continue"]
    opts = parse_args(["--no-offload", "--port", "4100", "-p", "fix it --port 9", "--model", "x"])
    assert opts.no_offload and opts.port == 4100
    assert opts.claude_args == ["-p", "fix it --port 9", "--model", "x"]
    opts = parse_args(["--port=0", "--quiet-receipt", "--", "--port", "5"])
    assert opts.port == 0 and opts.quiet_receipt and opts.claude_args == ["--port", "5"]
    # Vexel options stop at the first claude argument: later ones are claude's.
    assert parse_args(["--resume", "abc", "--no-offload"]).claude_args == ["--resume", "abc", "--no-offload"]
    assert parse_args(["--help"]).claude_args == ["--help"] and parse_args(["--vexel-help"]).help
    opts = parse_args(["--upstream=https://gw.test", "--offload-dir", "", "--claude-bin", "/x/claude"])
    assert opts.upstream == "https://gw.test" and opts.offload_dir == "" and opts.claude_bin == "/x/claude"


@pytest.mark.parametrize("argv", [["--port"], ["--port", "abc"], ["--port", "70000"], ["--no-offload=1"]])
def test_bad_vexel_options_are_usage_errors(argv):
    with pytest.raises(UsageError):
        parse_args(argv)


def test_usage_error_exits_2_and_help_exits_0(capsys):
    err = io.StringIO()
    assert launcher.run(["--port"], stderr=err) == 2 and "--port needs a value" in err.getvalue()
    assert launcher.run(["--vexel-help"]) == 0
    assert "usage: vexel claude" in capsys.readouterr().out


# ---- finding Claude Code ------------------------------------------------------------------


def test_missing_claude_gives_a_clear_error_and_127(monkeypatch, tmp_path):
    monkeypatch.delenv("VEXEL_CLAUDE_BIN", raising=False)
    assert find_claude(which=lambda _name: None) is None
    err = io.StringIO()
    code = launcher.run(["--claude-bin", str(tmp_path / "nope" / "claude")], stderr=err)
    assert code == 127 and "Claude Code (`claude`) was not found" in err.getvalue()


def test_claude_is_resolved_with_which_and_env(monkeypatch, tmp_path):
    monkeypatch.delenv("VEXEL_CLAUDE_BIN", raising=False)
    fake = tmp_path / ("claude.exe" if sys.platform == "win32" else "claude")
    fake.write_text("", encoding="utf-8")
    assert find_claude(which=lambda name: str(fake) if name == "claude" else None) == [str(fake)]
    monkeypatch.setenv("VEXEL_CLAUDE_BIN", str(fake))
    assert find_claude(which=lambda _name: None) == [str(fake)]


NPM_SHIM = textwrap.dedent(r"""
    @ECHO off
    GOTO start
    :find_dp0
    SET dp0=%~dp0
    EXIT /b
    :start
    SETLOCAL
    CALL :find_dp0
    IF EXIST "%dp0%\node.exe" (
      SET "_prog=%dp0%\node.exe"
    ) ELSE (
      SET "_prog=node"
      SET PATHEXT=%PATHEXT:;.JS;=;%
    )
    endLocal & goto #_undefined_# 2>NUL || title %COMSPEC% & "%_prog%"  "%dp0%\node_modules\@anthropic-ai\claude-code\cli.js" %*
""")


def test_npm_cmd_shim_is_unwrapped_to_node_and_script(tmp_path):
    shim = tmp_path / "claude.cmd"
    shim.write_text(NPM_SHIM, encoding="utf-8")
    script = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "cli.js"
    script.parent.mkdir(parents=True)
    script.write_text("// cli", encoding="utf-8")
    (tmp_path / "node.exe").write_text("", encoding="utf-8")
    assert _unwrap_npm_cmd(str(shim)) == [str(tmp_path / "node.exe"), str(script)]
    script.unlink()
    assert _unwrap_npm_cmd(str(shim)) is None  # broken install: fall back to the shim itself
    other = tmp_path / "other.cmd"
    other.write_text("@echo hi\n", encoding="utf-8")
    assert _unwrap_npm_cmd(str(other)) is None


# ---- ephemeral port + in-process proxy ----------------------------------------------------------


def _refused(url: str) -> bool:
    host, port = url.rsplit("//", 1)[1].split(":")
    with socket.socket() as s:
        s.settimeout(1.0)
        return s.connect_ex((host, int(port))) != 0


def test_two_launchers_get_different_free_ports():
    a, b = bind_socket(0), bind_socket(0)
    try:
        pa, pb = a.getsockname()[1], b.getsockname()[1]
        assert pa and pb and pa != pb and a.getsockname()[0] == "127.0.0.1"
        assert not a.get_inheritable()
        with pytest.raises(OSError):
            bind_socket(pa)  # taken: a clear error, never a silent share
    finally:
        a.close()
        b.close()


def test_proxy_thread_serves_health_and_stats_then_stops_cleanly():
    lines: list[str] = []
    app, stats, _ = build_proxy(None, offload_dir=None, prefix_cache=0, log=lines.append)
    proxy = ProxyThread(app, bind_socket(0), lines.append)
    proxy.start()
    try:
        assert health(proxy.url)
        import urllib.request

        with urllib.request.urlopen(proxy.url + "/vexel/stats", timeout=2) as resp:
            assert json.loads(resp.read())["requests"] == 0
    finally:
        proxy.stop()
    assert not proxy.thread.is_alive() and _refused(proxy.url)


# ---- receipt -------------------------------------------------------------------------------------


def _filled_stats() -> ProxyStats:
    stats = ProxyStats()
    body = {"model": "claude-sonnet-5-5", "system": "s", "tools": [{"name": "a"}],
            "messages": [{"role": "user", "content": "go"}]}
    stats.record(body=body, result={"mode": "tail", "tail_before_tokens": 20_000, "tail_after_tokens": 1_600,
                                    "decisions": [{"reason": "offloaded", "message_index": 0, "original_tokens": 20_000,
                                                   "resulting_tokens": 1_600}]},
                 status=200, usage={"in": 3, "out": 900, "cache_read": 0, "cache_write": 110_000}, conversation="c")
    changed = {**body, "tools": [{"name": "a"}, {"name": "b"}],
               "messages": body["messages"] + [{"role": "assistant", "content": "x"}, {"role": "user", "content": "y"}]}
    stats.record(body=changed, result={}, status=200,
                 usage={"in": 3, "out": 400, "cache_read": 0, "cache_write": 111_000}, conversation="c")
    return stats


def test_receipt_lists_usage_breaks_and_savings_in_ascii():
    text = format_receipt(_filled_stats().snapshot(), log_path="/tmp/v.log")
    text.encode("ascii")  # prints on any console code page
    assert "Vexel Session Receipt" in text
    assert "Requests   2  |  claude-sonnet-5-5" in text
    assert "Usage      0 cache read  |  221.0k cache write  |  1.3k out  |  6 uncached" in text and "$" not in text
    assert "0.0% hit rate  |  1 break (110.0k wasted cache-write tok)" in text
    assert "tools_changed x1  110.0k rewritten" in text
    assert "Saved      ~18.4k uncached-input  (est.)" in text  # this request had no cache breakpoint
    assert "Offloads   1 file  |  0 read back" in text
    assert text.rstrip().endswith("-" * 66) and "Log        /tmp/v.log" in text


def test_receipt_without_requests():
    text = format_receipt(ProxyStats().snapshot())
    assert "No API requests went through the proxy" in text


# ---- end to end: fake claude, real proxy, fake upstream ------------------------------------------


class _Upstream(BaseHTTPRequestHandler):
    def do_POST(self):  # noqa: N802
        body = json.loads(self.rfile.read(int(self.headers["content-length"])))
        reply = json.dumps({"id": "msg_1", "type": "message", "model": body["model"],
                            "content": [{"type": "text", "text": "ok"}],
                            "usage": {"input_tokens": 5, "output_tokens": 300,
                                      "cache_read_input_tokens": 0, "cache_creation_input_tokens": 20_000}}).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *_args):
        pass


FAKE_CLAUDE = textwrap.dedent("""
    import json, os, sys, urllib.request
    base = os.environ["ANTHROPIC_BASE_URL"]
    body = json.dumps({"model": "claude-sonnet-5-5", "max_tokens": 5,
                       "messages": [{"role": "user", "content": "hi"}]}).encode()
    req = urllib.request.Request(base + "/v1/messages", data=body, method="POST",
                                 headers={"content-type": "application/json", "x-api-key": "k",
                                          "anthropic-version": "2023-06-01"})
    reply = json.loads(urllib.request.urlopen(req, timeout=10).read())
    stats = json.loads(urllib.request.urlopen(base + "/vexel/stats", timeout=5).read())
    with open(sys.argv[1], "w") as fh:
        json.dump({"base": base, "proxy": os.environ.get("VEXEL_PROXY_URL"), "args": sys.argv[2:],
                   "reply": reply["content"][0]["text"], "requests": stats["requests"]}, fh)
    sys.exit(7)
""")


def test_vexel_claude_end_to_end(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "DEFAULT_STATS_PATH", tmp_path / "stats.json")
    monkeypatch.delenv("ANTHROPIC_BASE_URL", raising=False)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Upstream)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    script = tmp_path / "fake_claude.py"
    script.write_text(FAKE_CLAUDE, encoding="utf-8")
    out = tmp_path / "out.json"
    log_file = tmp_path / "proxy.log"
    err = io.StringIO()
    try:
        code = launcher.run([
            "--upstream", f"http://127.0.0.1:{server.server_address[1]}", "--no-offload",
            "--prefix-state-dir", "", "--log-file", str(log_file), "--claude-bin", sys.executable,
            str(script), str(out), "--continue", "-p", "x",
        ], stderr=err)
    finally:
        server.shutdown()
        server.server_close()

    assert code == 7  # Claude Code's exit status is passed through
    seen = json.loads(out.read_text(encoding="utf-8"))
    assert seen["base"].startswith("http://127.0.0.1:") and seen["proxy"] == seen["base"]
    assert not seen["base"].endswith(":4000") and seen["args"] == ["--continue", "-p", "x"]
    assert seen["reply"] == "ok" and seen["requests"] in (0, 1)  # recorded once the reply is sent
    # The proxy is gone, no thread left behind.
    assert _refused(seen["base"])
    assert not any(t.name == "vexel-proxy" and t.is_alive() for t in threading.enumerate())
    # Receipt on stderr, request log in the file (never on Claude Code's screen).
    receipt = err.getvalue()
    assert "Vexel Session Receipt" in receipt and "Requests   1  |  claude-sonnet-5-5" in receipt
    assert "cache write" in receipt and "$" not in receipt and str(log_file) in receipt
    logged = log_file.read_text(encoding="utf-8")
    assert "json -> 200" in logged and "exited with 7" in logged
    # The session is in the stats store for `vexel stats`.
    saved = json.loads((tmp_path / "stats.json").read_text(encoding="utf-8"))
    assert saved["proxy"]["sessions"] == 1 and saved["proxy"]["requests"] == 1


def test_quiet_receipt_and_inherited_gateway_upstream(tmp_path, monkeypatch):
    monkeypatch.setattr(telemetry, "DEFAULT_STATS_PATH", tmp_path / "stats.json")
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://gateway.example")
    monkeypatch.delenv("VEXEL_PROXY_URL", raising=False)
    assert launcher._upstream(LaunchOptions(), dict(__import__("os").environ)) == "https://gateway.example"
    nested = {"ANTHROPIC_BASE_URL": "http://127.0.0.1:5555", "VEXEL_PROXY_URL": "http://127.0.0.1:5555"}
    assert launcher._upstream(LaunchOptions(), nested) == "https://api.anthropic.com"

    script = tmp_path / "exit0.py"
    script.write_text("import sys; sys.exit(0)\n", encoding="utf-8")
    err = io.StringIO()
    code = launcher.run(["--quiet-receipt", "--no-offload", "--prefix-state-dir", "", "--log-file",
                         str(tmp_path / "l.log"), "--claude-bin", sys.executable, str(script)], stderr=err)
    assert code == 0 and "Receipt" not in err.getvalue() and "vexel: proxy http://127.0.0.1:" in err.getvalue()
    assert not (tmp_path / "stats.json").exists()  # no requests: nothing persisted
