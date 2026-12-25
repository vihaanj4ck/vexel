"""v0.5.1: which lines survive trimming, how fast that is decided, and shell commands
that only show files."""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli import core, filters  # noqa: E402
from vexel_cli.core import TAIL_MAX_ERRORS, TAIL_MAX_LINES, prune_anthropic_tail, prune_chat_tail, prune_text  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.shell_reads import inspects_files  # noqa: E402
from vexel_cli.tools import ToolCall, trimmable  # noqa: E402


def send(tmp_path: Path, output: str, command: str = "make", *, name: str = "Bash", is_error: bool = False,
         chat: bool = False, repeat: int = 1) -> list[str]:
    """What the proxy sends for `output`, the result of `repeat` equal shell calls."""
    offload = Offloader(tmp_path / "off")
    messages: list[dict] = [{"role": "user", "content": "go"}]
    for n in range(repeat):
        if chat:
            messages += [{"role": "assistant", "content": None, "tool_calls": [{"id": f"t{n}", "type": "function", "function": {
                "name": name, "arguments": json.dumps({"command": command})}}]},
                {"role": "tool", "tool_call_id": f"t{n}", "content": output}]
        else:
            messages += [{"role": "assistant", "content": [{"type": "tool_use", "id": f"t{n}", "name": name,
                                                            "input": {"command": command, "description": "Do it"}}]},
                         {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{n}", "content": output,
                                                       **({"is_error": True} if is_error else {})}]}]
    if chat:
        return [m["content"] for m in prune_chat_tail(messages, [], offload=offload)["messages"][2::2]]
    sent = prune_anthropic_tail({"messages": messages}, [], offload=offload)["messages"]
    return [m["content"][0]["content"] for m in sent[2::2]]


def around(line: str, n: int = 1500) -> str:
    """`line` in the middle of a long log that no filter knows."""
    noise = [f"processed record {i} of batch {i % 7}" for i in range(n)]
    return "\n".join([*noise[: n // 2], line, *noise[n // 2:]]) + "\n"


# ---- recognized failures ---------------------------------------------------------------------

FAILURES = {
    "make": "make: *** No rule to make target 'dist/app.js', needed by 'all'.  Stop.",
    "make, nested": "make[2]: *** [CMakeFiles/app.dir/build.make:76: main.o] Interrupt",
    "segfault": "Segmentation fault (core dumped)",
    "segfault, bash": "./run.sh: line 3: 12345 Segmentation fault      ./server --once",
    "killed": "Killed",
    "killed, bash": "./run.sh: line 8:  4242 Killed                  python train.py",
    "oom": "Out of memory: Killed process 4242 (node) total-vm:9000kB",
    "git": "fatal: not a git repository (or any of the parent directories): .git",
    "git push": " ! [rejected]        main -> main (non-fast-forward)",
    "missing file": "cat: config/app.yaml: No such file or directory",
    "missing command": "bash: line 1: poetry: command not found",
    "missing command, cmd": "'poetry' is not recognized as an internal or external command,",
    "timed out": "Command timed out after 2m 0s",
    "timeout": "curl: (28) Connection timeout after 10001 ms",
    "timeout, kubectl": "Unable to connect to the server: context deadline exceeded",
    "timeout, jest": "thrown: \"Exceeded timeout of 5000 ms for a test.",
    "refused": "curl: (7) Failed to connect: Connection refused",
    "errno": "connect ECONNREFUSED 127.0.0.1:5432",
    "exit code": "Process exited with code 137",
    "npm": "npm ERR! code ELIFECYCLE",
    "node": "  code: 'ERR_MODULE_NOT_FOUND',",
    "clang": "2 errors generated.",
    "linker": "main.o: undefined reference to `parse_config'",
    "count": "17 failures",
    "mocha": "  3 failing",
    "maven": "Tests run: 12, Failures: 2, Errors: 0, Skipped: 1",
    "maven, errors": "Tests run: 12, Failures: 0, Errors: 1, Skipped: 0",
    "phpunit, banner": "FAILURES!",
    "phpunit, count": "There were 2 failures:",
    "phpunit, item": "1) Tests\\Unit\\CartTest::testTotal",
    "phpunit, summary": "Tests: 31, Assertions: 90, Failures: 2.",
    "tap": "not ok 14 - parses an empty file",
    "tap, nested": "    not ok 2 - trailing comma",
    "docker": "denied: requested access to the resource is denied",
    "docker, build": "The command '/bin/sh -c make' returned a non-zero code: 2",
    "kubernetes": "api-7d9f   0/1   CrashLoopBackOff   12 (3m ago)   40m",
    "kubernetes, image": "web-55c4   0/1   ImagePullBackOff   0   2m",
    "log level": "2026-12-25 10:00:01 CRITICAL db: replication stopped",
}


@pytest.mark.parametrize("chat", [False, True], ids=["messages", "chat"])
@pytest.mark.parametrize("line", FAILURES.values(), ids=FAILURES)
def test_a_failure_in_the_middle_of_a_log_survives(tmp_path, line, chat):
    log = around(line)
    (sent,) = send(tmp_path, log, chat=chat)
    assert line in sent.splitlines()
    assert len(sent) < len(log) / 4 and read_pointer(find_pointers(sent)[0]) == log


@pytest.mark.parametrize("line", ["\x1b[31mERROR\x1b[0m in ./src/app.ts", "\x1b[1;31mnpm\x1b[0m \x1b[31mERR!\x1b[0m code 1",
                                  "\x1b[31;1mfatal:\x1b[m bad object", "\x1b[38;5;196mKilled\x1b[0m",
                                  "\x1b]8;;https://x.test\x1b\\error\x1b]8;;\x1b\\: see link", "\x1b(Bnot ok 3 - x"])
@pytest.mark.parametrize("is_error", [False, True])
def test_a_coloured_failure_survives_with_its_colours(tmp_path, line, is_error):
    (sent,) = send(tmp_path, around(line), is_error=is_error)
    assert line in sent.splitlines() and find_pointers(sent)


def test_a_coloured_traceback_is_kept_whole(tmp_path):
    """As Python 3.13+ prints it to a terminal."""
    lines = ["\x1b[1mTraceback (most recent call last):\x1b[0m",
             "\x1b[0m  File \x1b[35m\"/srv/app.py\"\x1b[0m, line \x1b[35m12\x1b[0m, in \x1b[35mmain\x1b[0m",
             "\x1b[0m    \x1b[31mrun\x1b[0m\x1b[1;31m()\x1b[0m", "\x1b[1;35mshop.Oops\x1b[0m: \x1b[35mno stock\x1b[0m"]
    (sent,) = send(tmp_path, around("\n".join(lines)))
    assert "\n".join(lines) in sent


@pytest.mark.parametrize("line", [
    "Tests run: 5, Failures: 0, Errors: 0, Skipped: 0", "0 errors, 0 warnings", "0 failures", "exited with code 0",
    "connect timeout=30 retries=3", "ok 3 - not okay", "skilled workers", "ERRATA", "make: Nothing to be done for 'all'.",
])
def test_what_is_not_a_failure(line):
    assert not core._has_error(line)


def test_the_prefilter_covers_the_patterns():
    for line in FAILURES.values():
        found = bool(core.ERROR_WORDS_RE.search(line.lower()) or core.ERROR_RE.search(line))
        assert found and core.is_error_text(line), line
    for pattern in (core.ERROR_WORDS_RE, core.ERROR_RE):  # every literal alternative, one by one
        for word in ("Traceback exception error failed failure crash crashed assertion fatal panic panicked aborted segfault "
                     "denied etimedout make:_*** npm_ERR! ERR_X ETIMEDOUT ECONNREFUSED ECONNRESET ENOENT EACCES EADDRINUSE "
                     "Killed CRITICAL SEVERE FAILURES ERRORS [rejected] [remote_rejected] KeyError X1Exception 1)_a::b "
                     "address_already_in_use time-out_of_5 read_time-out exit_status_1 oomkilled errimagepull").split():
            text = word.replace("_", " ") if "ERR_" not in word else word
            if pattern.search(text) or pattern.search(text.lower()):
                assert core.is_error_text(text), text


# ---- bounds ------------------------------------------------------------------------------------


def test_a_log_of_nothing_but_errors_is_still_bounded(tmp_path):
    log = "".join(f"10:00:{i % 60:02d} ERROR request {i} was refused\n" for i in range(10_000))
    (sent,) = send(tmp_path, log)
    lines = sent.splitlines()
    assert len(lines) <= TAIL_MAX_LINES + TAIL_MAX_ERRORS + 10 and read_pointer(lines[-1]) == log
    assert log.splitlines()[0] in lines and log.splitlines()[-1] in lines
    assert "lines omitted ...]" in sent


def test_max_errors_keeps_the_first_and_the_last():
    text = "".join(f"error {i}\nnoise {i}\n" for i in range(1000))
    kept = [line for line in prune_text(text, max_lines=10, max_errors=20)["pruned"].splitlines() if "error" in line]
    assert {f"error {i}" for i in (*range(10), *range(990, 1000))} <= set(kept) and len(kept) < 30
    assert sum("error" in line for line in prune_text(text, max_lines=10)["pruned"].splitlines()) == 1000


# ---- pytest status words in a parameter ------------------------------------------------------------


@pytest.mark.parametrize("line, passed", [
    ("tests/test_a.py::test_b PASSED                         [ 12%]", True),
    ("tests/test_a.py::test_b SKIPPED (needs a GPU)          [ 12%]", True),
    ("tests/test_a.py::test_b XFAIL (see #12 (later))  [3/90]", True),
    ("tests/test_a.py::test_b[x FAILED y] PASSED [ 12%]", True),
    ("tests/test_a.py::test_b some output PASSED", True),
    ("[gw1] [ 12%] PASSED tests/test_a.py::test_b", True),
    ("tests/test_a.py::test_b[was PASSED before] FAILED [ 12%]", False),
    ("tests/test_a.py::test_b[was PASSED (before)] FAILED [ 12%]", False),
    ("tests/test_a.py::test_b[ PASSED ] ERROR", False),
    ("tests/test_a.py::test_b[was PASSED before] ", False),  # no result: the run crashed here
    ("tests/test_a.py::test_b[was PASSED before] Segmentation fault", False),
    ("tests/test_a.py::test_b FAILED [ 12%]", False),
])
def test_the_result_of_a_test_is_its_last_status_word(line, passed):
    assert filters._pytest_passed(line) is passed
    assert (line in filters.filter_output(f"{line}\nnext\n", "pytest").text) is not passed


# ---- linear time -------------------------------------------------------------------------------------

LONG = 4_000  # characters of a line that the patterns see
HOSTILE = {
    "progress of failures": "F" * LONG, "progress without end": ".F" * (LONG // 2), "arrows": "-->" * (LONG // 3),
    "passed": "= " + "passed " * (LONG // 7), "status words": "a::b" + " PASSED (" * (LONG // 9),
    "status and spaces": "a::b PASSED" + " " * (LONG - 20) + "x", "threads": "thread '" + "' panicked " * (LONG // 11),
    "digits": "1" * LONG, "exceptions": "a1" * (LONG // 2), "escapes": "\x1b[" * (LONG // 2),
    "links": "\x1b]" * (LONG // 2), "exit codes": "exit code " * (LONG // 10), "timeouts": "timeout " * (LONG // 8),
    "counts": "1 " * (LONG // 2), "warnings": "warning: " * (LONG // 9), "brackets": "[" * LONG,
    "spaces": " " * LONG + "x", "blank lines": "\n" * LONG, "one long line": None,
}


@pytest.mark.parametrize("line", HOSTILE.values(), ids=HOSTILE)
def test_hostile_output_is_handled_in_linear_time(tmp_path, line):
    """1 MB. A quadratic pattern needs 10 seconds or more for it."""
    text = "Traceback \x1b[ 1 error" * 45_000 if line is None else "".join(
        f"{line}{i}\n" for i in range(1_000_000 // len(line)))
    started = time.perf_counter()
    send(tmp_path, text, is_error=True)
    send(tmp_path, text)
    core._has_error(text)
    assert time.perf_counter() - started < 6


# ---- M1: commands that only show files ------------------------------------------------------------------

SOURCE = "".join(f"def handler_{i}(request):\n    return render(request, {i})\n\n" for i in range(400))


@pytest.mark.parametrize("command", [
    "cat src/app.py", "cat src/app.py src/b.py", "/bin/cat 'my file.py'", "head -100 src/app.py", "head -n 50 a.py",
    "tail -n +200 src/app.py", "sed -n '1,200p' src/app.py", "sed -nE '/a/,/b/p' src/app.py", "sed --quiet 5p a.py",
    "git diff", "git diff HEAD~3 -- src/", "git show HEAD:src/app.py", "git show 45f4282 --stat",
    "git --no-pager diff --cached", "git -C ../other -c color.ui=never show abc", "GIT_PAGER=cat git diff",
    "cd backend && cat api.py", "cat a.py; echo ----; cat b.py", "cat a.py && git diff a.py", "cat < a.py",
    "git diff | head -300", "cat a.py | sed -n 1,200p", "cat a.py 2>/dev/null", "cat a.py || true",
    "for f in src/*.py; do echo \"== $f\"; cat $f; done", "bash -lc 'cat src/app.py'", "cat a.py  # the handlers",
    "Get-Content src\\app.py", "gc src\\app.py | more", "type src\\app.py", "wc -l a.py && cat a.py", "nl -ba a.py",
])
def test_a_command_that_only_shows_files_is_not_trimmed(tmp_path, command):
    assert inspects_files(command)
    for chat in (False, True):
        first, second = send(tmp_path, SOURCE, command, chat=chat, repeat=2)
        assert first == SOURCE and second.startswith("[vexel: duplicate of earlier tool_result t0")  # as with `Read`


@pytest.mark.parametrize("command", [
    "make", "make && cat build.log", "cat a.py; pytest", "pytest | tail -100", "npm test 2>&1 | head -50", "cat a | sort",
    "python show.py", "git log -p", "git status", "git fetch && git diff", "sed s/a/b/ a.py", "sed -i -n 1p a.py", "head",
    "cat", "echo cat a.py", "ls -R", "cat $(find . -name '*.log')", "docker logs web | tail -200", "xargs cat < list",
    "bash -c 'make; cat a.py'", "bash cat.sh", "cat <<EOF\ntext\nEOF", "git", "", "tail -5 a.py | python -", "catalog a.py",
])
def test_any_other_command_is_trimmed_as_before(tmp_path, command):
    assert not inspects_files(command)
    (sent,) = send(tmp_path, SOURCE, command)
    assert find_pointers(sent) and read_pointer(find_pointers(sent)[0]) == SOURCE


def test_an_error_result_of_a_file_command_is_sent_whole(tmp_path):
    text = around("cat: b.py: No such file or directory")
    assert send(tmp_path, text, "cat a.py b.py", is_error=True) == [text]


@pytest.mark.parametrize("call, expected", [
    (ToolCall("Read", {"file_path": "a"}), False), (None, False), (ToolCall("Bash", {"command": "cat a"}), False),
    (ToolCall("Bash", {"command": "make"}), True), (ToolCall("Bash", {}), True), (ToolCall("Bash", None), True),
    (ToolCall("BashOutput", {"bash_id": "cat 1"}), True), (ToolCall("shell", {"command": ["cat", "a b.py"]}), False),
    (ToolCall("container.exec", {"cmd": ["bash", "-lc", "sed -n 1,5p a"], "workdir": "/w"}), False),
    (ToolCall("Bash", "cat a"), False), (ToolCall("Bash", {"command": 7}), True),
    (ToolCall("Bash", [{"command": "cat a"}, {"command": "git diff"}]), False),  # parallel calls sharing an id
    (ToolCall("Bash", [{"command": "cat a"}, {"command": "make"}]), True),
])
def test_trimmable(call, expected):
    assert trimmable(call) is expected


def test_reading_a_long_command_is_linear():
    started = time.perf_counter()
    for command in ("cat a; " * 3_000, "cat '" * 4_000, "cat <<A " * 2_500, "$(" * 10_000, "a=1 " * 5_000, "bash -c " * 2_500):
        inspects_files(command)
    assert time.perf_counter() - started < 3
