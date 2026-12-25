"""v0.4.0: `vexel statusline`: rendering from live mock stats, break alerts,
the unreachable / slow proxy fallback, stdin handling, and the settings
snippet that never clobbers an existing statusLine."""

from __future__ import annotations

import io
import json
import socket
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli import statusline  # noqa: E402
from vexel_cli.statusline import fetch_stats, proxy_url, read_payload, render, snippet_text  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402

BODY = {"model": "claude-sonnet-5-5", "system": "s", "tools": [{"name": "a"}],
        "messages": [{"role": "user", "content": "go"}]}


def _stats(with_break: bool) -> dict:
    stats = ProxyStats()
    stats.record(body=BODY, result={"mode": "tail", "tail_before_tokens": 20_000, "tail_after_tokens": 1_600, "decisions": [
                     {"reason": "offloaded", "message_index": 0, "original_tokens": 20_000, "resulting_tokens": 1_600}]},
                 status=200, usage={"in": 3, "out": 500, "cache_read": 100_000, "cache_write": 2_000},
                 conversation="c")
    if with_break:
        changed = {**BODY, "tools": [{"name": "a"}, {"name": "b"}],
                   "messages": BODY["messages"] + [{"role": "assistant", "content": "x"},
                                                   {"role": "user", "content": "y"}]}
        stats.record(body=changed, result={}, status=200,
                     usage={"in": 3, "out": 500, "cache_read": 0, "cache_write": 103_000}, conversation="c")
    return stats.snapshot()


# ---- render -------------------------------------------------------------------------------


def test_render_clean_session():
    assert render(_stats(False)) == "vexel | 98.0% cache | 0 breaks | 100.0k read, 2.0k write | ~18.4k saved"


def test_render_break_alert_names_wasted_tokens_and_cause():
    assert render(_stats(True)) == (
        "vexel | 48.8% cache | 1 break (102.0k wasted: tools) | 100.0k read, 105.0k write | ~18.4k saved")


def test_render_prefers_the_claude_code_session_bucket():
    whole = _stats(True)
    whole["session"] = _stats(False)
    assert "0 breaks" in render(whole)
    whole["session"] = {"requests": 0}
    assert "1 break" in render(whole)  # empty bucket: show the proxy totals


@pytest.mark.parametrize("stats, expected", [
    (None, "vexel | proxy offline"),
    ({}, "vexel | proxy offline"),
    ({"requests": 0}, "vexel | ready | no requests yet"),
    ({"requests": 3, "tokens": "bad"}, "vexel | stats unavailable"),
    ({"requests": 3}, "vexel | stats unavailable"),
])
def test_render_degrades_never_raises(stats, expected):
    assert render(stats) == expected


# ---- proxy discovery and fetching ---------------------------------------------------------


def test_proxy_url_only_trusts_local_base_urls():
    assert proxy_url({}) is None
    assert proxy_url({"VEXEL_PROXY_URL": "http://127.0.0.1:5000/"}) == "http://127.0.0.1:5000"
    assert proxy_url({"ANTHROPIC_BASE_URL": "http://localhost:4000/v1"}) == "http://localhost:4000"
    assert proxy_url({"ANTHROPIC_BASE_URL": "https://api.anthropic.com"}) is None  # never query a remote gateway
    assert proxy_url({"VEXEL_PROXY_URL": "not a url", "ANTHROPIC_BASE_URL": "http://[::1]:9"}) == "http://[::1]:9"
    assert proxy_url({"VEXEL_PROXY_URL": "http://127.0.0.1:1"}, explicit="http://h.test:2") == "http://h.test:2"


class _Stats(BaseHTTPRequestHandler):
    delay = 0.0
    seen: list[str] = []

    def do_GET(self):  # noqa: N802
        type(self).seen.append(self.path)
        time.sleep(type(self).delay)
        body = json.dumps(_stats(True)).encode()
        self.send_response(200)
        self.send_header("content-type", "application/json")
        self.send_header("content-length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *_args):
        pass


@pytest.fixture
def stats_server():
    _Stats.delay, _Stats.seen = 0.0, []
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Stats)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()
    server.server_close()


def test_fetch_passes_the_session_id(stats_server):
    assert fetch_stats(stats_server, "abc 1", timeout=2)["requests"] == 2
    assert _Stats.seen[-1] == "/vexel/stats?session=abc+1"


def test_slow_proxy_hits_the_150ms_timeout(stats_server):
    _Stats.delay = 1.0
    start = time.perf_counter()
    assert fetch_stats(stats_server) is None
    assert time.perf_counter() - start < 0.9


def test_unreachable_proxy_is_offline():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert fetch_stats(f"http://127.0.0.1:{port}") is None


# ---- main: stdin payload, exit status ------------------------------------------------------


class _Stdin(io.StringIO):
    def isatty(self):
        return False


@pytest.mark.parametrize("raw", ["", "not json", "[1,2]", "￾\x00"])
def test_malformed_stdin_is_ignored(raw):
    assert read_payload(_Stdin(raw)) == {}


def test_tty_stdin_is_not_read():
    class Tty(_Stdin):
        def isatty(self):
            return True

        def read(self, *_a):
            raise AssertionError("would block on a terminal")

    assert read_payload(Tty("")) == {}


def test_main_prints_one_line_and_exits_0(stats_server, monkeypatch, capsys):
    monkeypatch.setenv("VEXEL_PROXY_URL", stats_server)
    monkeypatch.setattr(sys, "stdin", _Stdin('{"session_id": "s-1", "model": {"id": "x"}}'))
    assert statusline.main([]) == 0
    out = capsys.readouterr().out
    assert out.count("\n") == 1 and "1 break" in out and _Stats.seen[-1].endswith("session=s-1")


def test_main_fallbacks(monkeypatch, capsys):
    monkeypatch.delenv("VEXEL_PROXY_URL", raising=False)
    monkeypatch.setenv("ANTHROPIC_BASE_URL", "https://api.anthropic.com")
    monkeypatch.setattr(sys, "stdin", _Stdin("garbage"))
    assert statusline.main([]) == 0 and capsys.readouterr().out == "vexel | not proxied\n"
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    assert statusline.main(["--url", f"http://127.0.0.1:{port}"]) == 0
    assert capsys.readouterr().out == "vexel | proxy offline\n"


# ---- snippet ---------------------------------------------------------------------------------


def test_snippet_never_writes_and_warns_about_an_existing_status_line(tmp_path):
    mine = tmp_path / "settings.json"
    mine.write_text(json.dumps({"statusLine": {"type": "command", "command": "~/bin/my-line.sh"}}), encoding="utf-8")
    ours = tmp_path / "project.json"
    ours.write_text(json.dumps({"statusLine": {"type": "command", "command": "vexel statusline"}}), encoding="utf-8")
    broken = tmp_path / "broken.json"
    broken.write_text("{nope", encoding="utf-8")
    before = {p: p.read_bytes() for p in (mine, ours, broken)}

    text = snippet_text([mine, ours, broken, tmp_path / "missing.json"])
    assert '"command": "vexel statusline"' in text and "never edits settings files" in text
    assert f"Note: {mine} already has a statusLine ('~/bin/my-line.sh')" in text
    assert f"Already configured in {ours}." in text
    assert {p: p.read_bytes() for p in before} == before
    assert json.loads(text.split("\n\n")[1]) == statusline.SNIPPET


def test_cli_dispatches_statusline(monkeypatch, capsys):
    from vexel_cli import cli

    monkeypatch.setattr(statusline, "settings_paths", lambda cwd=None: [])
    with pytest.raises(SystemExit) as exc:
        cli.main(["statusline", "--snippet"])
    assert exc.value.code == 0
    assert '"statusLine"' in capsys.readouterr().out
