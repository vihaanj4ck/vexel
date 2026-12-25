"""v0.4.2: a test failure (or a linter finding) is never trimmed away, whether or
not the tool result was flagged as an error."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli.core import TEST_ORDER_NOTE, _approx_tokens, prune_anthropic_tail, prune_chat_tail  # noqa: E402
from vexel_cli.filters import detect, failing_test_run, filter_output, has_findings, is_diagnostic  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402


# ---- realistic outputs: n passing tests around one failure ------------------


def go_test(n: int, fail: bool = True) -> str:
    lines = []
    for i in range(n):
        lines += [f"=== RUN   TestHandler{i}", f"--- PASS: TestHandler{i} (0.0{i % 10}s)"]
        if fail and i == n // 2:
            lines += ["=== RUN   TestRefund", "=== RUN   TestRefund/partial", "    refund_test.go:41: ",
                      "        \tError:      \tNot equal: ", "        \t            \texpected: 20",
                      "        \t            \tactual  : 18", "--- FAIL: TestRefund (0.00s)",
                      "    --- FAIL: TestRefund/partial (0.00s)"]
    lines += ["FAIL", "FAIL\tgithub.com/acme/shop/refund\t0.412s", "FAIL"] if fail else ["PASS", "ok  \tgithub.com/acme/shop\t0.4s"]
    return "\n".join(lines) + "\n"


def unittest_run(n: int, fail: bool = True) -> str:
    lines = [f"test_case_{i} (tests.test_api.ApiTests.test_case_{i}) ... ok" for i in range(n)]
    if fail:
        lines.insert(n // 2, "test_total (tests.test_api.ApiTests.test_total) ... FAIL")
        lines += ["", "=" * 70, "FAIL: test_total (tests.test_api.ApiTests.test_total)", "-" * 70,
                  "Traceback (most recent call last):", '  File "/work/tests/test_api.py", line 31, in test_total',
                  "    self.assertEqual(order.total, 20)", "AssertionError: 18 != 20"]
    lines += ["", "-" * 70, f"Ran {n + fail} tests in 0.812s", "", "FAILED (failures=1)" if fail else "OK"]
    return "\n".join(lines) + "\n"


def cargo_test(n: int, fail: bool = True) -> str:
    lines = ["   Compiling shop v0.1.0 (/work/shop)", "    Finished `test` profile [unoptimized] target(s) in 2.1s",
             "     Running unittests src/lib.rs (target/debug/deps/shop-0a1b)", "", f"running {n + fail} tests"]
    lines += [f"test orders::tests::case_{i} ... ok" for i in range(n)]
    if fail:
        lines.insert(5 + n // 2, "test orders::tests::total ... FAILED")
        lines += ["", "failures:", "", "---- orders::tests::total stdout ----",
                  "thread 'orders::tests::total' panicked at src/orders.rs:88:9:",
                  "assertion `left == right` failed", "  left: 18", " right: 20", "", "failures:",
                  "    orders::tests::total", ""]
    lines += [f"test result: {'FAILED' if fail else 'ok'}. {n} passed; {int(fail)} failed; 0 ignored; finished in 0.31s"]
    if fail:
        lines += ["", "error: test failed, to rerun pass `--lib`"]
    return "\n".join(lines) + "\n"


def xdist_run(n: int, fail: bool = True) -> str:
    lines = ["============================= test session starts =============================", "8 workers [600 items]", ""]
    for i in range(n):
        lines += [f"tests/test_api.py::test_case_{i} ", f"[gw{i % 8}] [{i * 100 // n:3d}%] PASSED tests/test_api.py::test_case_{i} "]
        if fail and i == n // 2:
            lines += ["[gw3] [ 50%] FAILED tests/test_api.py::test_total "]
    if fail:
        lines += ["=================================== FAILURES ===================================",
                  "[gw3] linux -- Python 3.12.4 /usr/bin/python", ">       assert order.total == 20",
                  "E       assert 18 == 20", "tests/test_api.py:31: AssertionError",
                  "FAILED tests/test_api.py::test_total - assert 18 == 20"]
    lines += [f"================== {'1 failed, ' if fail else ''}{n} passed in 3.10s =================="]
    return "\n".join(lines) + "\n"


def pytest_run(n: int, fail: bool = True) -> str:
    lines = [f"tests/test_api.py::test_case_{i} PASSED [{i * 100 // n:3d}%]" for i in range(n)]
    if fail:
        lines.insert(n // 2, "tests/test_api.py::test_total FAILED [ 50%]")
        lines += [">       assert order.total == 20", "E       assert 18 == 20", "tests/test_api.py:31: AssertionError",
                  "FAILED tests/test_api.py::test_total - assert 18 == 20"]
    return "\n".join([*lines, f"================== {'1 failed, ' if fail else ''}{n} passed in 3.10s =================="]) + "\n"


def vitest_run(n: int, fail: bool = True) -> str:
    lines = [f" ✓ src/widgets/Widget{i}.test.tsx (4 tests) {i % 40}ms" for i in range(n)]
    if fail:
        lines.insert(n // 2, " FAIL  src/money.test.ts > rounds half up")
        lines += ["AssertionError: expected '1.24' to be '1.25'", " ❯ src/money.test.ts:18:32"]
    return "\n".join([*lines, f"      Tests  {'1 failed | ' if fail else ''}{n} passed ({n + fail})"]) + "\n"


RUNS = {
    "pytest": (pytest_run, "pytest", ["test_api.py::test_total FAILED", "E       assert 18 == 20"]),
    "xdist": (xdist_run, "pytest", ["[gw3] [ 50%] FAILED tests/test_api.py::test_total", "E       assert 18 == 20"]),
    "vitest": (vitest_run, "jest", ["FAIL  src/money.test.ts", "expected '1.24' to be '1.25'"]),
    "go": (go_test, "go", ["--- FAIL: TestRefund (0.00s)", "    --- FAIL: TestRefund/partial", "refund_test.go:41",
                           "expected: 20", "actual  : 18"]),
    "unittest": (unittest_run, "unittest", ["test_total (tests.test_api.ApiTests.test_total) ... FAIL",
                                            "FAIL: test_total", "    self.assertEqual(order.total, 20)",
                                            "AssertionError: 18 != 20"]),
    "cargo_test": (cargo_test, "cargo_test", ["test orders::tests::total ... FAILED", "panicked at src/orders.rs:88:9",
                                              "  left: 18", " right: 20"]),
}


def send(output: str, tmp_path: Path, *, is_error: bool = False, name: str = "Bash", command: str = "make test") -> str:
    """What the model receives for one tool result."""
    result = {"type": "tool_result", "tool_use_id": "t1", "content": output, **({"is_error": True} if is_error else {})}
    body = {"model": "m", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": name, "input": {"command": command}}]},
        {"role": "user", "content": [result]}]}
    out = prune_anthropic_tail(body, [], offload=Offloader(tmp_path / "off"))
    return out["messages"][-1]["content"][0]["content"]


def send_chat(output: str, tmp_path: Path) -> str:
    messages = [{"role": "user", "content": "go"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "make test"}'}}]},
                {"role": "tool", "tool_call_id": "c1", "content": output}]
    return prune_chat_tail(messages, [], offload=Offloader(tmp_path / "off"))["messages"][-1]["content"]


@pytest.mark.parametrize("name", list(RUNS))
def test_a_small_failing_run_is_verbatim_whether_or_not_it_is_flagged(name, tmp_path):
    make, kind, _ = RUNS[name]
    raw = make(90)
    assert detect(raw) == kind and filter_output(raw).saved_tokens > 400  # it would be worth trimming otherwise
    assert send(raw, tmp_path) == raw
    assert send(raw, tmp_path, is_error=True) == raw
    assert send_chat(raw, tmp_path) == raw


@pytest.mark.parametrize("name", list(RUNS))
def test_a_large_failing_run_keeps_every_failure_line(name, tmp_path):
    make, _, needles = RUNS[name]
    raw = make(1200)
    for sent in (send(raw, tmp_path), send(raw, tmp_path, is_error=True), send_chat(raw, tmp_path)):
        assert _approx_tokens(sent) <= _approx_tokens(raw) - 4_000 and TEST_ORDER_NOTE in sent
        assert read_pointer(find_pointers(sent)[0]) == raw
        for needle in needles:
            assert needle in sent, needle
        for line in raw.splitlines():
            if is_diagnostic(line) and "ok" not in line.split() and "PASS" not in line and "✓" not in line:
                assert line in sent, line


@pytest.mark.parametrize("name", list(RUNS))
def test_a_passing_run_is_still_filtered_at_the_120_token_floor(name, tmp_path):
    make, kind, _ = RUNS[name]
    raw = make(90, fail=False)
    assert detect(raw) == kind and not failing_test_run(raw, kind)
    for sent in (send(raw, tmp_path), send_chat(raw, tmp_path)):
        assert 120 <= _approx_tokens(raw) - _approx_tokens(sent) < 4_000
        assert find_pointers(sent) and TEST_ORDER_NOTE not in sent


@pytest.mark.parametrize("tail", [
    "FAILED tests/test_api.py::test_total - assert 18 == 20\n=========== 1 failed, 90 passed in 3.10s ===========\n",
    "1 failed, 90 passed in 3.10s\n",
    "ERROR tests/test_api.py - ImportError: no module named x\n",
    "FAIL\tgithub.com/acme/shop\t0.412s\n",
    "Ran 91 tests in 0.8s\n\nFAILED (failures=1)\n",
    "test result: FAILED. 90 passed; 1 failed; 0 ignored\n",
    "Tests:       1 failed, 90 passed, 91 total\n",
    "        FAIL [   0.004s] shop orders::tests::total\n",
])
def test_any_surviving_piece_of_a_failing_run_is_recognized(tail):
    assert failing_test_run(tail, detect(tail))


@pytest.mark.parametrize("text", [
    "91 passed in 3.10s\n",
    "=========== 90 passed, 1 xfailed, 2 warnings in 3.10s ===========\n",
    "test_error_handler (t.T.test_error_handler) ... ok\nRan 1 test in 0.1s\n\nOK\n",
    "test result: ok. 90 passed; 0 failed; 0 ignored\n",
    "Tests:       90 passed, 90 total\n  ● Console\n    console.log\n",
    "--- PASS: TestError (0.00s)\nok  \tgithub.com/acme/shop\t0.4s\n",
    "✗ Build failed in 1.20s\nerror during build:\n",
    "error[E0308]: mismatched types\nerror: could not compile `app`\n",
])
def test_passing_runs_and_failed_builds_are_not_failing_test_runs(text):
    assert not failing_test_run(text, detect(text))


def test_piped_pytest_that_exits_zero_is_not_trimmed_below_the_floor(tmp_path):
    piped = "".join(pytest_run(400).splitlines(keepends=True)[-60:])  # `pytest -v | tail -60`
    assert send(piped, tmp_path, command="pytest -v | tail -60") == piped


def test_go_keeps_the_name_of_a_test_that_crashed_before_reporting(tmp_path):
    raw = go_test(1200, fail=False).rsplit("PASS\nok", 1)[0] + (
        "=== RUN   TestSegfault\npanic: runtime error: invalid memory address or nil pointer dereference\n"
        "goroutine 7 [running]:\n\t/work/refund.go:12 +0x1d\nFAIL\tgithub.com/acme/shop\t0.02s\n")
    filtered = filter_output(raw).text
    assert "=== RUN   TestSegfault" in filtered and "TestHandler7" not in filtered
    sent = send(raw, tmp_path)
    assert "=== RUN   TestSegfault" in sent and "panic: runtime error" in sent and "refund.go:12" in sent


def test_a_passing_test_is_noise_whatever_it_is_called():
    raw = "".join(f"--- PASS: TestParseError{i} (0.00s)\n" for i in range(50)) + "FAIL\tx/y\t0.1s\n"
    assert "TestParseError" not in filter_output(raw).text


def test_test_failure_markers_are_diagnostic():
    for line in ("--- FAIL: TestX (0.00s)", "    --- FAIL: TestX/sub (0.00s)", "test_x (t.T.test_x) ... FAIL",
                 "test_x (t.T.test_x) ... ERROR", "test a::b ... FAILED", "tests/test_a.py ..F.. [ 40%]",
                 "[gw1] [ 50%] FAILED tests/test_a.py::test_x", "panic: boom", "  left: 3", "---- a::b stdout ----"):
        assert is_diagnostic(line), line
    for line in ("--- PASS: TestX (0.00s)", "test_x (t.T.test_x) ... ok", "tests/test_a.py ..... [ 40%]", "ok"):
        assert not is_diagnostic(line), line


# ---- build logs keep the low floor ------------------------------------------------


@pytest.mark.parametrize("is_error", [True, False])
def test_cargo_build_is_still_filtered_at_120_tokens(is_error, tmp_path):
    raw = "".join(f"   Compiling crate_{i} v0.{i}.0\n" for i in range(60)) + (
        "error[E0308]: mismatched types\n  --> src/main.rs:4:18\nerror: could not compile `app` (bin \"app\")\n")
    assert detect(raw) == "cargo"
    sent = send(raw, tmp_path, is_error=is_error)
    assert 120 <= _approx_tokens(raw) - _approx_tokens(sent) < 4_000
    assert "error[E0308]" in sent and "src/main.rs:4:18" in sent and TEST_ORDER_NOTE not in sent


# ---- linters and type checkers ---------------------------------------------------


def mypy(n: int = 150) -> str:
    lines = []
    for i in range(n):
        lines += [f'src/app/mod_{i}.py:{i + 1}: error: Argument 1 to "f{i}" has incompatible type "str"  [arg-type]',
                  f"src/app/mod_{i}.py:{i + 1}: note: See https://mypy.rtfd.io/{i}"]
    return "\n".join([*lines, f"Found {n} errors in {n} files (checked 400 source files)"]) + "\n"


def eslint(n: int = 60) -> str:
    lines = []
    for i in range(n):
        lines += [f"/work/web/src/Widget{i}.tsx", f"   {i + 1}:7  warning  'x{i}' is assigned a value but never used  no-unused-vars",
                  f"  {i + 9}:3  error    Unexpected any. Specify a different type       no-explicit-any", ""]
    return "\n".join([*lines, f"✖ {2 * n} problems ({n} errors, {n} warnings)"]) + "\n"


def ruff(n: int = 200) -> str:
    return "".join(f"src/mod_{i}.py:{i + 1}:5: F841 Local variable `x{i}` is assigned to but never used\n" for i in range(n))


@pytest.mark.parametrize("make", [mypy, eslint, ruff])
@pytest.mark.parametrize("prefix", ["", "> web@1.0.0 lint\n> run-lint src\n\n"])
def test_no_linter_finding_is_lost_to_the_line_budget(make, prefix, tmp_path):
    raw = prefix + make()
    assert len(raw.splitlines()) > 180 and has_findings(raw)
    for sent in (send(raw, tmp_path), send_chat(raw, tmp_path)):
        for line in make().splitlines():
            assert line in sent, line


def test_noise_around_findings_is_still_trimmed(tmp_path):
    noise = "".join(f"LOG:  Processing SCC singleton number {i} queued\n" for i in range(600))
    raw = noise + mypy(20)
    sent = send(raw, tmp_path)
    assert _approx_tokens(sent) < _approx_tokens(raw) / 3 and find_pointers(sent)
    for line in mypy(20).splitlines():
        assert line in sent


def test_plain_logs_have_no_findings():
    assert not has_findings("2026-12-14 10:00:01 INFO worker processed job 3\ncompiled chunk 3 in 2 ms\n")


def test_xdist_scheduling_lines_go_with_their_result_unless_the_worker_died():
    raw = xdist_run(100, fail=False) + "tests/test_api.py::test_kills_worker \n[gw2] node down: Not properly terminated\n"
    filtered = filter_output(raw).text
    assert "test_case_7" not in filtered and filtered.count("lines omitted]") <= 2
    assert "tests/test_api.py::test_kills_worker" in filtered and "node down" in filtered
