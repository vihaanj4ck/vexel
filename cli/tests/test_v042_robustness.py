"""v0.4.2: long lines never stall the event loop, and prefix state survives
transient write failures and a month on disk."""

from __future__ import annotations

import json
import os
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli import core, filters, storage  # noqa: E402
from vexel_cli.core import LINE_EDGE_CHARS, clip_line, prune_anthropic_tail, prune_text  # noqa: E402
from vexel_cli.offload import Offloader  # noqa: E402
from vexel_cli.prefix_cache import DEFAULT_MAX_STATE_FILES, DEFAULT_STATE_TTL_SECONDS, PrefixTracker  # noqa: E402

DAY = 24 * 3600.0
N = 25_000


def _of(unit: str) -> str:
    return (unit * (N // len(unit) + 1))[:N]


LONG_LINES = {
    "one letter": _of("a"),
    "base64": _of("QUJDREVGR0hJSktMTU5PUFFSU1RVVldYWVo"),
    "minified js": _of("var a=function(b,c){return b.d[c]||e/2};"),
    "minified js, no spaces": _of("a.b(c,d);e.f=g/h;"),
    "dots": _of("."),
    "dotted": _of("a."),
    "path": _of("a/b."),
    "backslashes": _of("x\\"),
    "scopes": _of("a::"),
    "colons": _of("1:"),
    "spaces": _of(" ") + "x",
    "brackets": _of("[# "),
    "passed": _of("= passed "),
    "xdist": "[gw0] [ 1%] PASSED a" + _of(" ") + "b",
    "ansi": _of("\x1b["),
}


def _fastest_ms(run) -> float:
    """Best of three without the memo caches, so a busy machine cannot fail this."""
    best = float("inf")
    for _ in range(3):
        for cached in (core._approx_tokens, core._is_protected, core._redact):
            cached.cache_clear()
        start = time.perf_counter()
        run()
        best = min(best, (time.perf_counter() - start) * 1000)
    return best


# ---- long lines ------------------------------------------------------------------------


@pytest.mark.parametrize("name", LONG_LINES)
def test_a_25000_character_line_takes_under_100_ms(name, tmp_path):
    line = LONG_LINES[name]
    body = {"messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Bash", "input": {"command": "x"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": f"start\n{line}\nend"}]},
    ]}
    offload = Offloader(tmp_path / "off")
    assert _fastest_ms(lambda: prune_text(line)) < 100
    assert _fastest_ms(lambda: [filters.filter_output(line, kind) for kind in filters._RULES]) < 100
    assert _fastest_ms(lambda: (filters.detect(line), filters.failing_test_run(line), filters.has_findings(line))) < 100
    assert _fastest_ms(lambda: core._is_protected("assistant", None, line)) < 100
    assert _fastest_ms(lambda: prune_anthropic_tail(body, [], offload=offload)) < 100


@pytest.mark.parametrize("text", [
    "\n" * N, "a line without that punctuation mark\n" * 1500, "   \n" * (N // 4), "a::b\n" * (N // 5),
], ids=["blank lines", "no colons", "space lines", "short scopes"])
def test_many_short_lines_are_linear_too(text):
    assert _fastest_ms(lambda: (filters.detect(text), filters.failing_test_run(text), filters.has_findings(text))) < 100


def test_matching_sees_both_ends_of_a_long_line_and_nothing_is_clipped_from_the_output():
    pad = "x" * N
    assert len(clip_line(pad)) == 2 * LINE_EDGE_CHARS + 3 and clip_line("short") == "short"
    assert core._has_error(f"ValueError: {pad}") and core._has_error(f"{pad} error")
    assert not core._has_error(f"{pad} error {pad}")
    assert core._has_error(f"{pad}\nsome error\n{pad}")  # the cap is per line, not per text
    log = "".join(f"line {i}\n" for i in range(300)) + f"ERROR {pad}\n" + "".join(f"more {i}\n" for i in range(300))
    assert f"ERROR {pad}\n" in prune_text(log, max_lines=20)["pruned"]


def test_a_failure_on_a_very_long_line_is_still_seen():
    name = "tests/test_a.py::test_p[" + "v" * N + "]"
    text = "=== test session starts ===\n" + f"{name} PASSED [ 50%]\n" + f"{name[:-2]}w] FAILED [100%]\n"
    assert filters.detect(text) == "pytest" and filters.failing_test_run(text, "pytest")
    kept = filters.filter_output(text).text
    assert "FAILED" in kept and " PASSED" not in kept


def test_cut_names_never_stand_in_for_each_other():
    """Two xdist tests whose names differ only in the part the patterns skip."""
    a, b = ("tests/test_a.py::test_p[" + "v" * 9000 + mark + "v" * 9000 + "]" for mark in "12")
    text = f"[gw0] [ 50%] PASSED {a}\n{a}\n{b}\n"  # b was scheduled and never finished
    assert b in filters.filter_output(text, "pytest").text


@pytest.mark.parametrize("text, found", [
    ("KeyError: 'x'", True), ("my_app.Custom2Error raised", True), ("RuntimeException", True), ("an error", True),
    ("Errors", False), ("terror", False), ("mirrored", False), ("5Error", False),
])
def test_the_linear_error_pattern_matches_what_it_did(text, found):
    assert core._has_error(text) is found


@pytest.mark.parametrize("line", ["src/app.py:12", "main.ts(3,5)", 'File "x.py", line 3', "  --> src/main.rs:4:5"])
def test_file_line_pointers_are_still_protected(line):
    assert filters.is_diagnostic(line)


# ---- saving state -------------------------------------------------------------------------


def _turns(n: int) -> dict:
    messages = [{"role": "user", "content": "go"}]
    for i in range(n):
        messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{i}", "name": "Bash", "input": {}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{i}", "content": f"result {i}"}]},
        ]
    return {"model": "m", "cache_control": {"type": "ephemeral"}, "messages": messages}


@pytest.fixture
def flaky(monkeypatch):
    """`os.replace` that fails while `state["error"]` is set."""
    state = {"error": None, "calls": 0}
    real = os.replace

    def replace(source, target):
        state["calls"] += 1
        if state["error"]:
            raise state["error"]
        real(source, target)

    monkeypatch.setattr(storage.os, "replace", replace)
    monkeypatch.setattr(storage.time, "sleep", lambda _s: None)
    return state


def test_a_transient_save_failure_recovers_on_the_next_turn(tmp_path, flaky):
    warnings: list[str] = []
    tracker = PrefixTracker(state_dir=tmp_path, warn=warnings.append)
    tracker.prune(_turns(0))
    flaky["error"] = OSError("disk full")
    for n in (1, 2):
        tracker.prune(_turns(n))
    assert tracker.persist_failed and len(warnings) == 1 and "retried every turn" in warnings[0]
    assert not list(tmp_path.glob(".*.tmp"))  # no debris
    flaky["error"] = None
    tracker.prune(_turns(3))
    assert not tracker.persist_failed and len(warnings) == 2 and "again" in warnings[1]
    # Everything sent during the outage is on disk too: a restarted proxy replays it all.
    after = PrefixTracker(state_dir=tmp_path).prune(_turns(4))
    assert after["mode"] == "tail"
    (record,) = (json.loads(p.read_text(encoding="utf-8")) for p in tmp_path.glob("*.json"))
    assert len(record["patches"]) == 9


def test_a_failed_save_is_retried_even_if_the_next_turn_adds_nothing(tmp_path, flaky):
    tracker = PrefixTracker(state_dir=tmp_path, warn=lambda _m: None)
    flaky["error"] = OSError("busy")
    tracker.prune(_turns(1))
    flaky["error"] = None
    tracker.prune(_turns(1))  # the same request, retried by the client
    assert len(list(tmp_path.glob("*.json"))) == 1
    calls = flaky["calls"]
    tracker.prune(_turns(1))
    assert flaky["calls"] == calls  # saved: nothing left to write


def test_a_file_held_open_for_a_moment_is_retried_at_once(tmp_path, flaky, monkeypatch):
    """Windows: another process has the target open, so the rename is denied."""
    flaky["error"] = PermissionError("in use")
    waits: list[float] = []

    def sleep(seconds):
        waits.append(seconds)
        if len(waits) == 3:
            flaky["error"] = None

    monkeypatch.setattr(storage.time, "sleep", sleep)
    storage.write_atomic(tmp_path / "a.json", "{}")
    assert (tmp_path / "a.json").read_text() == "{}" and len(waits) == 3
    flaky["error"] = PermissionError("locked for good")
    with pytest.raises(PermissionError):
        storage.write_atomic(tmp_path / "a.json", "[]")
    assert (tmp_path / "a.json").read_text() == "{}" and sum(waits[3:]) < 0.5


# ---- retention -----------------------------------------------------------------------------


@pytest.mark.parametrize("days, mode", [(8, "tail"), (29, "tail"), (31, "join")])
def test_state_is_kept_for_30_days(tmp_path, days, mode):
    now = [time.time()]
    PrefixTracker(state_dir=tmp_path, wall_clock=lambda: now[0]).prune(_turns(0))
    PrefixTracker(state_dir=tmp_path, wall_clock=lambda: now[0]).prune(_turns(1))
    now[0] += days * DAY
    later = PrefixTracker(state_dir=tmp_path, wall_clock=lambda: now[0])
    assert later.sweep() == (1 if days > 30 else 0)
    assert later.prune(_turns(2))["mode"] == mode


def test_a_month_of_conversations_fits(tmp_path):
    assert DEFAULT_STATE_TTL_SECONDS == 30 * DAY and DEFAULT_MAX_STATE_FILES == 4096
    now = time.time()
    for i in range(12):
        path = tmp_path / f"{i}.json"
        path.write_text("{}")
        os.utime(path, (now - i * 3 * DAY + 60, now - i * 3 * DAY + 60))
    assert PrefixTracker(state_dir=tmp_path).sweep() == 1  # only the one that is 33 days old
    assert PrefixTracker(state_dir=tmp_path, max_state_files=5).sweep() == 6  # the oldest go first
    assert sorted(int(p.stem) for p in tmp_path.glob("*.json")) == [0, 1, 2, 3, 4]
