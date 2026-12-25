"""v0.4.0: command-aware, error-preserving filters and the strict offload gate
for `is_error` tool results on the tail-only /v1/messages path."""

from __future__ import annotations

import copy
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli.core import ERROR_RE, _approx_tokens, prune_anthropic_tail  # noqa: E402
from vexel_cli.filters import detect, filter_output, is_diagnostic, worthwhile  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402

EPHEMERAL = {"type": "ephemeral"}


# ---- realistic outputs ------------------------------------------------------------


def pytest_verbose(n: int = 200) -> str:
    lines = ["============================= test session starts ==============================",
             "platform linux -- Python 3.12.4, pytest-8.3.2, pluggy-1.5.0",
             "cachedir: .pytest_cache", "rootdir: /work/app", "collecting ... collected 203 items", ""]
    for i in range(n):
        status = "SKIPPED (needs redis)" if i % 37 == 0 else "PASSED"
        lines.append(f"tests/test_api.py::test_endpoint_{i:03d} {status}{' ' * 8}[{(i + 1) * 100 // 203:3d}%]")
    lines += [
        "tests/test_errors.py::test_error_handler_logs PASSED                    [ 99%]",
        "tests/test_api.py::test_create_order FAILED                             [ 99%]",
        "tests/test_api.py::test_refund ERROR                                    [100%]",
        "",
        "==================================== ERRORS ====================================",
        "_________________________ ERROR at setup of test_refund _________________________",
        "    @pytest.fixture",
        "    def payment_gateway():",
        ">       return Gateway(os.environ['GATEWAY_URL'])",
        "E       KeyError: 'GATEWAY_URL'",
        "",
        "tests/conftest.py:14: KeyError",
        "=================================== FAILURES ===================================",
        "______________________________ test_create_order _______________________________",
        "",
        "    def test_create_order(client):",
        "        resp = client.post('/orders', json={'sku': 'A-1', 'qty': 2})",
        ">       assert resp.json() == {'id': 1, 'total': 20}",
        "E       AssertionError: assert {'id': 1, 'total': 18} == {'id': 1, 'total': 20}",
        "E         Differing items:",
        "E         {'total': 18} != {'total': 20}",
        "E         - {'id': 1, 'total': 20}",
        "E         + {'id': 1, 'total': 18}",
        "",
        "tests/test_api.py:41: AssertionError",
        "=========================== short test summary info ============================",
        "FAILED tests/test_api.py::test_create_order - AssertionError: assert {'id': 1, 'total': 18} == ...",
        "ERROR tests/test_api.py::test_refund - KeyError: 'GATEWAY_URL'",
        f"============= 1 failed, {n - 6} passed, 6 skipped, 1 error in 7.31s =============",
    ]
    return "\n".join(lines) + "\n"


def vitest_run(n: int = 150) -> str:
    lines = [" RUN  v2.1.4 /work/web", ""]
    lines += [f" ✓ src/components/Widget{i}.test.tsx (4 tests) {i % 40 + 3}ms" for i in range(n)]
    lines += [
        " ↓ src/legacy/old.test.ts (3 tests | 3 skipped)",
        " ❯ src/utils/money.test.ts (5 tests | 1 failed) 12ms",
        "   × formatMoney > rounds half up 5ms",
        "     → expected '1.24' to be '1.25'",
        "",
        "⎯⎯⎯⎯⎯⎯⎯ Failed Tests 1 ⎯⎯⎯⎯⎯⎯⎯",
        "",
        " FAIL  src/utils/money.test.ts > formatMoney > rounds half up",
        "AssertionError: expected '1.24' to be '1.25' // Object.is equality",
        "",
        "- Expected",
        "+ Received",
        "",
        "- 1.25",
        "+ 1.24",
        "",
        " ❯ src/utils/money.test.ts:18:32",
        "     16|   it('rounds half up', () => {",
        "     17|     expect(formatMoney(1.245)).toBe('1.25')",
        "       |                                ^",
        "",
        " Test Files  1 failed | 150 passed | 1 skipped (152)",
        "      Tests  1 failed | 604 passed | 3 skipped (608)",
    ]
    return "\n".join(lines) + "\n"


def jest_run(n: int = 120) -> str:
    lines = [f"PASS src/feature{i}.test.js" for i in range(n // 2)]
    lines += [f"  ✓ feature works {i} ({i % 9} ms)" for i in range(n // 2)]
    lines += [
        "FAIL src/cart.test.js",
        "  ● cart › applies discount",
        "",
        "    expect(received).toBe(expected) // Object.is equality",
        "",
        "    Expected: 90",
        "    Received: 100",
        "",
        "      at Object.<anonymous> (src/cart.test.js:22:31)",
        "",
        "Tests:       1 failed, 60 passed, 61 total",
    ]
    return "\n".join(lines) + "\n"


def cargo_build(n: int = 120) -> str:
    lines = ["    Updating crates.io index"]
    lines += [f"  Downloaded crate_{i} v0.{i}.0" for i in range(n // 2)]
    lines += [f"   Compiling crate_{i} v0.{i}.0" for i in range(n // 2)]
    warning = ["warning: unused variable: `x`", " --> src/lib.rs:10:9", "  |", "10 |     let x = 5;",
               "  |         ^ help: if this is intentional, prefix it with an underscore: `_x`", ""]
    lines += warning * 3
    lines += [
        "error[E0308]: mismatched types",
        "  --> src/main.rs:4:18",
        "   |",
        "4  |     let n: u32 = \"five\";",
        "   |            ---   ^^^^^^ expected `u32`, found `&str`",
        "",
        "error: could not compile `app` (bin \"app\") due to 1 previous error",
    ]
    return "\n".join(lines) + "\n"


def tsc_build(n: int = 80) -> str:
    lines = ["> web@1.0.0 build", "> tsc -p . && vite build", ""]
    lines += [f"src/pages/Page{i}.tsx(3,1): error TS6133: 'React' is declared but its value is never read."
              for i in range(3)]
    lines += ["vite v5.4.2 building for production...", "transforming (1) index.html"]
    lines += [f"transforming ({i}) src/components/C{i}.tsx" for i in range(2, n)]
    lines += ["✓ 412 modules transformed.", "rendering chunks (1)...", "computing gzip size (0)..."]
    lines += [f"dist/assets/chunk-{i:04x}.js   {i * 3 + 1}.42 kB │ gzip: {i + 1}.10 kB" for i in range(n // 2)]
    lines += ["(!) Some chunks are larger than 500 kB after minification."] * 4
    lines += ["error during build:", "src/main.tsx:7:10: ERROR: Could not resolve \"./App\""]
    return "\n".join(lines) + "\n"


def npm_install(n: int = 100) -> str:
    lines = [f"npm http fetch GET 200 https://registry.npmjs.org/pkg-{i} {i % 50}ms (cache hit)" for i in range(n)]
    lines += ["npm WARN deprecated inflight@1.0.6: This module is not supported"] * 5
    lines += ["npm ERR! code ERESOLVE", "npm ERR! ERESOLVE unable to resolve dependency tree",
              "npm ERR! Found: react@18.3.1", "npm ERR! Could not resolve dependency: peer react@\"^17\" from x@1.0"]
    return "\n".join(lines) + "\n"


CASES = {
    "pytest": pytest_verbose,
    "jest": jest_run,
    "vitest": vitest_run,
    "cargo": cargo_build,
    "tsc": tsc_build,
    "npm": npm_install,
}
DETECTED = {"pytest": "pytest", "jest": "jest", "vitest": "jest", "cargo": "cargo", "tsc": "tsc", "npm": "build"}


def _diagnostic_lines(text: str) -> set[str]:
    return {line for line in text.splitlines() if is_diagnostic(line) and not line.rstrip().endswith(
        ("PASSED", "]")) or ERROR_RE.search(line) and "PASSED" not in line}


@pytest.mark.parametrize("name", list(CASES))
def test_filters_keep_every_diagnostic_line_and_drop_noise(name):
    text = CASES[name]()
    assert detect(text) == DETECTED[name]
    result = filter_output(text)
    assert result is not None and result.kind == DETECTED[name]
    assert result.after_tokens < result.before_tokens * 0.6, name
    kept = result.text
    for line in text.splitlines():
        if not line.strip():
            continue
        passing = line.rstrip().endswith("PASSED") or " PASSED " in line
        if (is_diagnostic(line) or ERROR_RE.search(line)) and not passing:
            # warnings repeated byte for byte are kept once, tagged [×N]
            assert line in kept, f"{name}: lost diagnostic line {line!r}"
    assert "omitted]" in kept


def test_pytest_filter_specifics():
    out = filter_output(pytest_verbose()).text
    assert " PASSED" not in out and "SKIPPED" not in out and "collecting" not in out
    for needle in ("tests/test_api.py::test_create_order FAILED", "E         - {'id': 1, 'total': 20}",
                   "tests/test_api.py:41: AssertionError", "tests/conftest.py:14: KeyError",
                   "ERROR tests/test_api.py::test_refund - KeyError: 'GATEWAY_URL'", "1 failed, 194 passed"):
        assert needle in out
    # A passing test whose *name* contains "error" is still noise.
    assert "test_error_handler_logs" not in out


def test_vitest_and_jest_keep_failures_and_diffs():
    v = filter_output(vitest_run()).text
    assert "✓" not in v and "↓" not in v
    for needle in ("× formatMoney > rounds half up", "- 1.25", "+ 1.24", "src/utils/money.test.ts:18:32",
                   "Tests  1 failed | 604 passed"):
        assert needle in v
    j = filter_output(jest_run()).text
    assert "PASS src/" not in j and "✓ feature" not in j
    assert "● cart › applies discount" in j and "(src/cart.test.js:22:31)" in j and "Received: 100" in j


def test_build_filters_collapse_chatter_and_duplicate_warnings():
    c = filter_output(cargo_build()).text
    assert "Compiling crate_" not in c and "Downloaded crate_" not in c
    assert c.count("warning: unused variable: `x` [×3]") == 1 and "error[E0308]: mismatched types" in c
    assert "  --> src/main.rs:4:18" in c
    t = filter_output(tsc_build()).text
    assert "transforming (" not in t and "dist/assets/chunk-" not in t
    assert t.count("error TS6133") == 3  # every error kept, even identical-looking ones
    assert "(!) Some chunks are larger than 500 kB after minification. [×4]" in t
    n = filter_output(npm_install()).text
    assert "npm http fetch" not in n and "npm ERR! code ERESOLVE" in n
    assert "npm WARN deprecated inflight@1.0.6: This module is not supported [×5]" in n


def test_unrecognized_output_and_small_savings_are_left_alone():
    assert detect("hello\nworld\n") is None and filter_output("hello\n") is None
    assert not worthwhile(500, 450)  # 10%
    assert not worthwhile(600, 490)  # 18% but only 110 tokens
    assert worthwhile(1000, 800)


# ---- the offload gate for is_error results -----------------------------------------------


def _convo(output: str, *, is_error: bool = True) -> dict:
    messages = [
        {"role": "user", "content": [{"type": "text", "text": "Make the tests pass."}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_1", "name": "Bash",
                                           "input": {"command": "pytest -v"}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "toolu_1", "content": output,
                                      **({"is_error": True} if is_error else {}),
                                      "cache_control": dict(EPHEMERAL)}]},
    ]
    return {"model": "claude-sonnet-5-5", "system": "s", "messages": messages}


def _result_block(result: dict) -> dict:
    return result["messages"][2]["content"][0]


def _unwritable(tmp_path: Path) -> Path:
    blocker = tmp_path / "blocker"
    blocker.write_text("not a directory", encoding="utf-8")
    return blocker / "off"


def test_error_result_is_untouched_without_offload():
    body = _convo(pytest_verbose())
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=None)
    assert _result_block(result) == body["messages"][2]["content"][0]


def test_error_result_is_untouched_when_the_offload_write_fails(tmp_path):
    warnings: list[str] = []
    body = _convo(pytest_verbose(600))  # big enough to clear the v0.4.1 failing-test floor
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(_unwritable(tmp_path),
                                                                             warn=warnings.append))
    assert _result_block(result) == body["messages"][2]["content"][0]
    assert result["offloaded_blocks"] == 0 and len(warnings) == 1


def test_error_result_is_filtered_only_behind_a_verified_pointer(tmp_path):
    raw = pytest_verbose(600)  # saves > 4,000 tokens: the v0.4.1 failing-test floor
    body = _convo(raw)
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(tmp_path / "off"))
    block = _result_block(result)
    assert block["is_error"] is True and block["cache_control"] == EPHEMERAL and block["tool_use_id"] == "toolu_1"
    pointers = find_pointers(block["content"])
    assert len(pointers) == 1 and read_pointer(pointers[0]) == raw  # byte-exact original on disk
    assert block["content"].rstrip().endswith(pointers[0])
    assert _approx_tokens(block["content"]) < _approx_tokens(raw) * 0.4
    decision = next(d for d in result["decisions"] if d["message_index"] == 2)
    assert decision["reason"] == "offloaded" and decision["filter"] == "pytest"
    for needle in ("E       KeyError: 'GATEWAY_URL'", "E         + {'id': 1, 'total': 18}", "tests/test_api.py:41"):
        assert needle in block["content"]


def test_small_error_results_stay_raw_even_with_offload(tmp_path):
    raw = "Traceback (most recent call last):\n  File \"app.py\", line 3, in <module>\nNameError: name 'x' is not defined\n"
    body = _convo(raw * 3)
    off = tmp_path / "off"
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(off))
    assert _result_block(result)["content"] == raw * 3
    assert not off.exists() or not any(p.suffix == ".txt" for p in off.iterdir())


def test_unrecognized_error_log_keeps_every_error_and_traceback_line(tmp_path):
    lines = [f"2026-12-14T10:00:{i % 60:02d}Z INFO worker processed job {i} in {i % 13} ms" for i in range(300)]
    lines[150:150] = ["Traceback (most recent call last):", '  File "jobs/run.py", line 88, in handle',
                      "    total = job.cost['usd']", "KeyError: 'usd'"]
    raw = "\n".join(lines) + "\n"
    result = prune_anthropic_tail(_convo(raw), [], offload=Offloader(tmp_path / "off"))
    content = _result_block(result)["content"]
    for needle in ("Traceback (most recent call last):", 'File "jobs/run.py", line 88, in handle',
                   "    total = job.cost['usd']", "KeyError: 'usd'"):
        assert needle in content
    assert "lines omitted" in content and read_pointer(find_pointers(content)[0]) == raw
    assert next(d for d in result["decisions"] if d["message_index"] == 2)["filter"] == "error_trim"


def test_error_filtering_is_tail_only_and_replayed_byte_identical(tmp_path):
    tracker = PrefixTracker()
    off = Offloader(tmp_path / "off")
    body = _convo(pytest_verbose())
    first = tracker.prune(copy.deepcopy(body), offload=off)
    sent = _result_block(first)["content"]
    # Next turn: the breakpoint moves on, the filtered error result is replayed exactly.
    body["messages"][2]["content"][0].pop("cache_control")
    body["messages"] += [{"role": "assistant", "content": [{"type": "text", "text": "Fixing."}]},
                         {"role": "user", "content": [{"type": "text", "text": "go", "cache_control": EPHEMERAL}]}]
    second = tracker.prune(copy.deepcopy(body), offload=Offloader(tmp_path / "other"))
    assert second["mode"] == "tail" and second["prefix_replayed"] == 3
    assert _result_block(second)["content"] == sent


def test_a_joined_session_never_filters_existing_error_history(tmp_path):
    body = _convo(pytest_verbose())
    body["messages"] += [{"role": "assistant", "content": [{"type": "text", "text": "Looking."}]},
                         {"role": "user", "content": [{"type": "text", "text": "continue"}]}]
    result = PrefixTracker().prune(copy.deepcopy(body), offload=Offloader(tmp_path / "off"))
    assert result["mode"] == "join" and result["messages"] == body["messages"]


@pytest.mark.skipif(os.name != "nt", reason="Windows console encodings")
def test_markers_are_plain_ascii_brackets():
    out = filter_output(pytest_verbose()).text
    assert "[vexel: " in out and "passing/skipped/progress lines omitted]" in out


# ---- v0.4.1: failing test runs keep their execution order --------------------------------
#
# Dropping the PASSED lines of a *failing* pytest / jest run also drops the order
# the tests ran in, which is what diagnoses order-dependent failures (shared
# state, fixtures, test pollution). Such a run is trimmed only if that saves
# >= 4,000 tokens; everything else keeps the 120-token floor.

from vexel_cli import filters  # noqa: E402
from vexel_cli.core import TEST_ORDER_NOTE, prune_chat_tail  # noqa: E402


def passing_pytest(n: int) -> str:
    lines = ["============================= test session starts ==============================",
             "platform linux -- Python 3.12.4, pytest-8.3.2, pluggy-1.5.0", f"collecting ... collected {n} items", ""]
    lines += [f"tests/test_api.py::test_endpoint_{i:03d} PASSED{' ' * 8}[{(i + 1) * 100 // n:3d}%]" for i in range(n)]
    lines += ["", f"============================== {n} passed in 3.20s =============================="]
    return "\n".join(lines) + "\n"


def _offloaded_files(directory: Path) -> list[Path]:
    return [p for p in directory.iterdir() if p.suffix == ".txt"] if directory.exists() else []


def test_min_saving_tokens_and_worthwhile_floors():
    assert filters.MIN_ERROR_TEST_SAVING_TOKENS == 4_000 and filters.TEST_ORDER_KINDS == {
        "pytest", "jest", "go", "unittest", "cargo_test"}
    for kind in sorted(filters.TEST_ORDER_KINDS):
        assert filters.min_saving_tokens(kind, is_error=True) == 4_000
        assert filters.min_saving_tokens(kind, is_error=False) == 120
    for kind in ("tsc", "cargo", "build", None):
        assert filters.min_saving_tokens(kind, is_error=True) == 120
    assert filters.min_saving_tokens() == 120
    # Backwards compatible: the positional form and an explicit `tokens` behave as before.
    assert worthwhile(1_000, 800) and not worthwhile(1_000, 900)
    assert worthwhile(1_000, 800, tokens=150) and not worthwhile(1_000, 800, tokens=300)
    assert not worthwhile(6_000, 3_000, kind="pytest", is_error=True)  # saves 3,000 < 4,000
    assert worthwhile(10_000, 5_000, kind="jest", is_error=True)
    assert worthwhile(6_000, 3_000, kind="pytest", is_error=False)
    assert worthwhile(6_000, 3_000, kind="pytest", is_error=True, tokens=120)  # explicit floor wins


def test_small_failing_pytest_run_is_sent_verbatim(tmp_path):
    raw = pytest_verbose(65)
    assert 1_300 < _approx_tokens(raw) < 1_700  # ~1.5k tokens; the filter alone would save ~850
    body = _convo(raw, is_error=True)
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(tmp_path / "off"))
    assert _result_block(result) == body["messages"][2]["content"][0]  # execution order intact
    assert result["offloaded_blocks"] == 0 and not _offloaded_files(tmp_path / "off")


def test_small_passing_pytest_run_is_still_trimmed(tmp_path):
    raw = passing_pytest(110)
    assert 1_300 < _approx_tokens(raw) < 1_700
    result = prune_anthropic_tail(copy.deepcopy(_convo(raw, is_error=False)), [], offload=Offloader(tmp_path / "off"))
    content = _result_block(result)["content"]
    assert content.count("PASSED") < 110 and "110 passed in 3.20s" in content
    assert TEST_ORDER_NOTE not in content
    pointers = find_pointers(content)
    assert len(pointers) == 1 and read_pointer(pointers[0]) == raw


def test_a_failure_in_the_text_counts_without_the_is_error_flag(tmp_path):
    # `pytest | tail` exits 0, so the result is not flagged; its text still says FAILED.
    raw = pytest_verbose(65)
    body = _convo(raw, is_error=False)
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(tmp_path / "off"))
    assert _result_block(result) == body["messages"][2]["content"][0]
    # Above the 4,000-token floor it is trimmed exactly like a flagged run.
    big = pytest_verbose(600)
    piped, flagged = (_result_block(prune_anthropic_tail(_convo(big, is_error=flag), [],
                                                         offload=Offloader(tmp_path / "off")))["content"]
                      for flag in (False, True))
    assert piped == flagged and TEST_ORDER_NOTE in piped


def test_large_failing_pytest_run_is_trimmed_with_an_execution_order_note(tmp_path):
    raw = pytest_verbose(600)
    assert filter_output(raw).saved_tokens >= 4_000
    body = _convo(raw, is_error=True)
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(tmp_path / "off"))
    block = _result_block(result)
    content = block["content"]
    assert block["is_error"] is True and result["offloaded_blocks"] == 1
    lines = content.rstrip("\n").splitlines()
    pointers = find_pointers(content)
    assert len(pointers) == 1 and lines[-1] == pointers[0] and read_pointer(pointers[0]) == raw
    assert lines[-2] == TEST_ORDER_NOTE and "Grep" in TEST_ORDER_NOTE and "execution order" in TEST_ORDER_NOTE
    for needle in ("E       KeyError: 'GATEWAY_URL'", "E         + {'id': 1, 'total': 18}", "tests/test_api.py:41",
                   "tests/conftest.py:14: KeyError", "1 failed, 594 passed, 6 skipped, 1 error"):
        assert needle in content


@pytest.mark.parametrize("make", [jest_run, vitest_run], ids=["jest", "vitest"])
def test_small_failing_jest_runs_are_sent_verbatim(make, tmp_path):
    raw = make()
    assert filter_output(raw).kind == "jest" and 120 < filter_output(raw).saved_tokens < 4_000
    body = _convo(raw, is_error=True)
    result = prune_anthropic_tail(copy.deepcopy(body), [], offload=Offloader(tmp_path / "off"))
    assert _result_block(result) == body["messages"][2]["content"][0]


@pytest.mark.parametrize("make, kind", [(tsc_build, "tsc"), (cargo_build, "cargo"), (npm_install, "build")])
def test_failing_build_logs_keep_the_120_token_floor(make, kind, tmp_path):
    raw = make()
    res = filter_output(raw)
    assert res.kind == kind and 120 <= res.saved_tokens < 4_000  # would be refused under the test floor
    result = prune_anthropic_tail(copy.deepcopy(_convo(raw, is_error=True)), [], offload=Offloader(tmp_path / "off"))
    content = _result_block(result)["content"]
    assert content != raw and TEST_ORDER_NOTE not in content
    pointers = find_pointers(content)
    assert len(pointers) == 1 and read_pointer(pointers[0]) == raw
    decision = next(d for d in result["decisions"] if d["message_index"] == 2)
    assert decision["filter"] == kind


def test_chat_route_applies_the_same_floor(tmp_path):
    def tool(content: str) -> list[dict]:
        return [{"role": "user", "content": "run the tests"},
                {"role": "assistant", "content": None, "tool_calls": [
                    {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c1", "content": content}]

    small = pytest_verbose(65)
    out = prune_chat_tail(tool(small), [], offload=Offloader(tmp_path / "a"))
    assert out["messages"][-1]["content"] == small
    big = pytest_verbose(600)
    out = prune_chat_tail(tool(big), [], offload=Offloader(tmp_path / "b"))
    sent = out["messages"][-1]["content"]
    assert TEST_ORDER_NOTE in sent and read_pointer(find_pointers(sent)[0]) == big
