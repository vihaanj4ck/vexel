"""v0.4.2: the stats store under parallel writers and damage, loopback traffic
with a system HTTP proxy, batch-file arguments on Windows, and session ids."""

from __future__ import annotations

import io
import json
import os
import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

SRC = str(Path(__file__).resolve().parent.parent / "src")
sys.path.insert(0, SRC)

from vexel_cli import cli, launcher, statusline, storage, system, telemetry  # noqa: E402
from vexel_cli.launcher import ProxyThread, _unwrap_npm_cmd, bind_socket, find_claude, health  # noqa: E402
from vexel_cli.storage import file_lock, read_json_object, update_json  # noqa: E402
from vexel_cli.system import batch_command_line, bypass_proxy_locally, child_command  # noqa: E402
from vexel_cli.telemetry import ProxyStats, _claude_session  # noqa: E402

UUID = "0f8fad5b-d9cb-469f-a165-70867728950e"
OTHER = "7c9e6679-7425-40de-944b-e07fc1f90ae7"
windows_only = pytest.mark.skipif(os.name != "nt", reason="cmd.exe")


# ---- parallel writers -------------------------------------------------------------------

WRITER = """
import sys, time
from pathlib import Path
from vexel_cli import cli, telemetry
path, start, n = Path(sys.argv[1]), Path(sys.argv[2]), int(sys.argv[3])
cli.STATS_PATH = path
stats = telemetry.ProxyStats()
stats.record(body={"model": "m", "messages": [{"role": "user", "content": "x"}]}, result={}, status=200,
             usage={"in": 1, "out": 1, "cache_read": 10, "cache_write": 1})
print("ready", flush=True)
while not start.exists():
    time.sleep(0.002)
for _ in range(n):
    cli._record(100, 40)
    assert stats.persist(path)
"""


def test_parallel_processes_lose_no_record(tmp_path):
    path, start = tmp_path / "stats.json", tmp_path / "go"
    script = tmp_path / "writer.py"
    script.write_text(WRITER, encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": SRC}
    workers = [subprocess.Popen([sys.executable, str(script), str(path), str(start), "15"], env=env,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for _ in range(4)]
    for worker in workers:
        assert worker.stdout.readline().strip() == "ready"
    start.touch()
    # A reader (`vexel stats`) at the same time only ever sees complete files.
    while any(worker.poll() is None for worker in workers):
        try:
            assert read_json_object(path) is not None
        except PermissionError:
            pass  # Windows, during a rename
        time.sleep(0.002)
    for worker in workers:
        _out, err = worker.communicate()
        assert worker.returncode == 0 and err == ""
    data = json.loads(path.read_text(encoding="utf-8"))
    assert data["runs"] == 60 and data["saved_tokens"] == 3600
    assert data["proxy"]["sessions"] == 60 and data["proxy"]["cache_read_tokens"] == 600
    assert sorted(p.name for p in tmp_path.iterdir()) == ["go", "stats.json", "stats.json.lock", "writer.py"]


def test_threads_exclude_each_other_too(tmp_path):
    path = tmp_path / "s.json"

    def bump(data):
        n = data.get("n", 0)
        time.sleep(0.001)
        data["n"] = n + 1

    threads = [threading.Thread(target=lambda: [update_json(path, bump) for _ in range(10)]) for _ in range(5)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert read_json_object(path) == {"n": 50}


def test_a_lock_held_too_long_gives_up_without_touching_the_file(tmp_path, monkeypatch):
    path = tmp_path / "s.json"
    path.write_text('{"n": 1}', encoding="utf-8")
    monkeypatch.setattr(storage.file_lock.__wrapped__, "__defaults__", (0.05,))
    warnings: list[str] = []
    with file_lock(tmp_path / "s.json.lock"):
        assert update_json(path, lambda d: d.clear(), warn=warnings.append) is False
    assert json.loads(path.read_text()) == {"n": 1} and len(warnings) == 1
    assert update_json(path, lambda d: d.update(n=2)) is True


# ---- damaged files -------------------------------------------------------------------------


@pytest.mark.parametrize("damage", [b'{"runs": 12, "before_to', b"\x00" * 40, b"[1, 2]", b"\xff\xfe\x00garbage"])
def test_a_corrupt_store_is_backed_up_not_wiped(tmp_path, monkeypatch, capsys, damage):
    path = tmp_path / "stats.json"
    path.write_bytes(damage)
    monkeypatch.setattr(cli, "STATS_PATH", path)
    cli.main(["stats"])  # reading changes nothing
    assert "not valid JSON" in capsys.readouterr().err and path.read_bytes() == damage
    cli._record(100, 40)
    (backup,) = tmp_path.glob("stats.json.corrupt-*")
    assert backup.read_bytes() == damage
    assert backup.name in capsys.readouterr().err
    assert json.loads(path.read_text(encoding="utf-8"))["runs"] == 1
    path.write_bytes(damage)  # again, within the same second
    cli._record(100, 40)
    assert len(list(tmp_path.glob("stats.json.corrupt-*"))) == 2


def test_if_the_backup_fails_the_file_is_left_alone(tmp_path, monkeypatch):
    path = tmp_path / "stats.json"
    path.write_bytes(b"{broken")

    def denied(*_a):
        raise PermissionError("no")

    monkeypatch.setattr(storage.os, "replace", denied)
    monkeypatch.setattr(storage.time, "sleep", lambda _s: None)
    assert update_json(path, lambda d: d.update(n=1), warn=lambda _m: None) is False
    assert path.read_bytes() == b"{broken" and not list(tmp_path.glob("*.tmp"))


def test_empty_and_bom_files_are_not_corrupt(tmp_path, capsys):
    path = tmp_path / "stats.json"
    path.write_bytes(b"")
    assert update_json(path, lambda d: d.update(n=1))
    path.write_bytes(b"\xef\xbb\xbf" + b'{"n": 5}')  # saved by an editor
    assert update_json(path, lambda d: d.update(n=d["n"] + 1))
    assert read_json_object(path) == {"n": 6} and capsys.readouterr().err == ""


# ---- a system HTTP proxy ----------------------------------------------------------------------


@pytest.fixture
def dead_http_proxy(monkeypatch):
    for name in ("NO_PROXY", "no_proxy"):
        monkeypatch.delenv(name, raising=False)
    for name in ("HTTP_PROXY", "http_proxy", "HTTPS_PROXY", "https_proxy", "ALL_PROXY"):
        monkeypatch.setenv(name, "http://127.0.0.1:9")


def test_health_and_statusline_ignore_http_proxy(dead_http_proxy):
    from vexel_cli.proxy import build_proxy

    app, _stats, _info = build_proxy(None, offload_dir=None, state_dir=None, log=lambda _line: None)
    proxy = ProxyThread(app, bind_socket())
    proxy.start(timeout=10)
    try:
        assert health(proxy.url)
        assert statusline.fetch_stats(proxy.url, timeout=5)["requests"] == 0
    finally:
        proxy.stop()


def test_a_remote_address_still_uses_the_configured_proxy(monkeypatch):
    seen: list[str] = []
    monkeypatch.setattr(system.urllib.request, "urlopen", lambda url, timeout: seen.append(url))
    system.open_url("http://gateway.example/vexel/stats", 1)
    assert seen == ["http://gateway.example/vexel/stats"]


@pytest.mark.parametrize("before, after", [
    ({}, "127.0.0.1,localhost"),
    ({"NO_PROXY": "corp.example, localhost"}, "corp.example,localhost,127.0.0.1"),
    ({"NO_PROXY": "*"}, "*"),
])
def test_loopback_is_added_to_no_proxy(before, after):
    env = {"HTTP_PROXY": "http://p:1", **before}
    bypass_proxy_locally(env)
    assert env["NO_PROXY"] == after and env["HTTP_PROXY"] == "http://p:1"
    assert ("no_proxy" in env) is (os.name != "nt")  # Windows: one name, whatever its case


def test_both_spellings_of_no_proxy_are_kept():
    env = {"NO_PROXY": "a.example", "no_proxy": "b.example"}
    bypass_proxy_locally(env)
    assert env["NO_PROXY"] == "a.example,b.example,127.0.0.1,localhost"


def test_claude_reaches_the_proxy_despite_http_proxy(tmp_path, monkeypatch, dead_http_proxy):
    monkeypatch.setattr(telemetry, "DEFAULT_STATS_PATH", tmp_path / "stats.json")
    script = tmp_path / "child.py"
    script.write_text(
        "import os, sys, urllib.request\n"
        "ok = urllib.request.urlopen(os.environ['ANTHROPIC_BASE_URL'] + '/health', timeout=5).status == 200\n"
        "sys.exit(0 if ok and os.environ['HTTP_PROXY'] else 1)\n", encoding="utf-8")
    code = launcher.run(["--quiet-receipt", "--no-offload", "--prefix-state-dir", "", "--log-file",
                         str(tmp_path / "l.log"), "--claude-bin", sys.executable, str(script)], stderr=io.StringIO())
    assert code == 0


# ---- batch files ---------------------------------------------------------------------------------

NASTY = ["fix&echo pwned>pwned.txt", 'say "hi"&echo pwned>pwned.txt', "%OS%", "%PATH", "100%", "a|more", "a^b", "<in",
         ">out.txt", "(x)", "!OS!", "", "two words", "C:\\dir\\", 'C:\\dir\\"', '\\"&echo pwned>pwned.txt', '"', "é ü ✓",
         "a,b;c=d", "\t", "'single'", "&&", "%cd:~,%"]


@windows_only
def test_batch_arguments_arrive_unchanged_and_run_nothing(tmp_path):
    folder = tmp_path / "with space & sign"
    folder.mkdir()
    dump = folder / "dump.py"
    dump.write_text("import json, sys\nopen(sys.argv[1], 'w').write(json.dumps(sys.argv[2:]))\n", encoding="utf-8")
    shim = folder / "claude.cmd"
    shim.write_text(f'@"{sys.executable}" "%~dp0dump.py" %*\n', encoding="utf-8")
    out = folder / "out.json"
    for args in (NASTY, *([arg] for arg in NASTY[:3])):
        done = subprocess.run(child_command([str(shim), str(out), *args]), cwd=folder, capture_output=True, text=True)
        assert done.returncode == 0, done.stderr
        assert json.loads(out.read_text()) == args
    assert sorted(p.name for p in folder.iterdir()) == ["claude.cmd", "dump.py", "out.json"]


@windows_only
def test_vexel_claude_and_wrap_use_it(tmp_path, monkeypatch, capsys):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(telemetry, "DEFAULT_STATS_PATH", tmp_path / "stats.json")
    monkeypatch.setenv("PATH", str(tmp_path) + os.pathsep + os.environ["PATH"])
    (tmp_path / "tool.cmd").write_text("@echo got %1\n@exit /b 5\n", encoding="utf-8")
    options = ["--quiet-receipt", "--no-offload", "--prefix-state-dir", "", "--log-file", str(tmp_path / "l.log"),
               "--claude-bin", "tool"]
    err = io.StringIO()
    assert launcher.run([*options, "-p", "fix&echo pwned>pwned.txt"], stderr=err) == 5
    assert launcher.run([*options, "-p", "line one\nline two"], stderr=err) == 127
    assert "line break" in err.getvalue()
    with pytest.raises(SystemExit) as exit_info:
        cli.main(["wrap", "--", "tool", "x&echo pwned>pwned.txt"])
    assert exit_info.value.code == 5 and 'got "x&echo pwned>pwned.txt"' in capsys.readouterr().out
    assert not (tmp_path / "pwned.txt").exists()


def test_batch_command_line_quoting():
    line = batch_command_line(["C:\\a b\\claude.cmd", "fix&echo", 'a"b', "%X%", "d\\"])
    assert line.endswith('/e:on /v:off /d /s /c ""C:\\a b\\claude.cmd" "fix&echo" "a""b" "%%cd:~,%X%%cd:~,%" "d\\\\""')
    for bad in ("a\nb", "a\rb", "a\0b"):
        with pytest.raises(ValueError, match="line break"):
            batch_command_line(["x.cmd", bad])
    with pytest.raises(ValueError, match="too long"):
        batch_command_line(["x.cmd", "y" * 9000])


def test_other_commands_are_left_to_subprocess():
    cmd = [sys.executable, "a&b"]
    assert child_command(cmd) is cmd and child_command([]) == []


def test_npm_shim_of_a_native_binary_is_unwrapped(tmp_path):
    shim = tmp_path / "claude.cmd"
    shim.write_text('@ECHO off\nIF EXIST "%dp0%\\node.exe" (\n  SET "_prog=%dp0%\\node.exe"\n)\n'
                    '"%dp0%\\node_modules\\@anthropic-ai\\claude-code\\bin\\claude.exe"   %*\n', encoding="utf-8")
    assert _unwrap_npm_cmd(str(shim)) is None  # not installed
    binary = tmp_path / "node_modules" / "@anthropic-ai" / "claude-code" / "bin" / "claude.exe"
    binary.parent.mkdir(parents=True)
    binary.write_bytes(b"")
    assert _unwrap_npm_cmd(str(shim)) == [str(binary)]
    if os.name == "nt":
        assert find_claude(which=lambda _name: str(shim)) == [str(binary)]


# ---- session ids ------------------------------------------------------------------------------------


def _user(session: str) -> str:
    return json.dumps({"device_id": "d" * 64, "account_uuid": OTHER, "session_id": session}, separators=(",", ":"))


@pytest.mark.parametrize("user_id, session", [
    (_user(UUID), UUID),
    (json.dumps({"session_id": UUID, "device_id": "session_x"}, indent=1), UUID),  # any order, any spacing
    (f"user_{'a' * 64}_account_{OTHER}_session_{UUID}", UUID),
    (f"user_{'a' * 64}_account__session_{UUID}", UUID),
    (json.dumps({"device_id": "d", "account_uuid": OTHER}), None),
    (json.dumps({"session_id": 5}), None), (json.dumps({"session_id": ""}), None),
    ('{"session_id": "cut', None), ("user-1234", None), ("", None), (None, None), (7, None),
])
def test_session_id_forms(user_id, session):
    assert _claude_session({"metadata": {"user_id": user_id}}) == session


def _record(stats: ProxyStats, session: str | None, read: int, headers: dict | None = None) -> None:
    body = {"model": "claude-opus-6-0", "messages": [{"role": "user", "content": f"hi {read}"}]}
    if session:
        body["metadata"] = {"user_id": _user(session)}
    stats.record(body=body, result={}, status=200, headers=headers,
                 usage={"in": 0, "out": 1, "cache_read": read, "cache_write": 1_000})


def test_statusline_shows_the_active_session_only():
    stats = ProxyStats()
    _record(stats, UUID, 9_000)
    _record(stats, OTHER, 400_000)
    assert "9.0k read, 1.0k write" in statusline.render(stats.snapshot(UUID))
    assert "400.0k read" in statusline.render(stats.snapshot(OTHER))
    # A session that has sent nothing yet does not show the others' numbers.
    assert statusline.render(stats.snapshot("new-session")) == "vexel | ready | no requests yet"
    assert "409.0k read" in statusline.render(stats.snapshot())


def test_the_session_header_is_the_fallback_and_unnamed_traffic_shows_totals():
    stats = ProxyStats()
    _record(stats, None, 5_000)
    assert "5.0k read" in statusline.render(stats.snapshot(UUID))  # a client that names no session
    _record(stats, None, 7_000, headers={"x-claude-code-session-id": UUID})
    assert "7.0k read" in statusline.render(stats.snapshot(UUID))
