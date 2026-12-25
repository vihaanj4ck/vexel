"""Command-aware filters for noisy test / build output (standard library only).

A filter drops only what it knows to be noise and keeps every line it recognizes
as diagnostic (`is_diagnostic`): errors, stack trace frames, assertion diffs and
`file:line` pointers. An error in words no pattern knows can be dropped; the
original is on disk by then.

* pytest          drops PASSED / SKIPPED / XFAIL lines, progress-only dot
                  lines and collection chatter; keeps FAILED / ERROR lines,
                  the FAILURES / ERRORS sections, warnings and the summary.
* vitest / jest   drops passing tests (`✓`, `√`, `✔`) and `PASS <file>` lines
                  plus skipped / todo markers; keeps FAIL, `×` / `✗`, `●`
                  error blocks, diffs and the summary.
* go test         drops `=== RUN` / `--- PASS` / `--- SKIP` lines of tests that
                  passed; keeps `--- FAIL: TestX`, panics, `file_test.go:12`
                  lines, and the RUN line of a test that never finished.
* unittest        drops `test_x (...) ... ok` / `skipped` lines; keeps
                  `... FAIL`, `... ERROR` and the failure sections.
* cargo, cargo test
                  drops Compiling / Downloading / Updating / Fresh chatter,
                  progress bars and `test ... ok` lines; keeps `error[...]`,
                  `test ... FAILED`, panics, and warnings (identical ones once)
                  with their `-->` pointers.
* tsc, npm, vite, webpack, next (build)
                  drops progress bars, install / resolution / transform
                  chatter and asset-size listings, and keeps one copy of an
                  identical warning; keeps every error and unique warning.

The proxy applies a filter only to a tool result it can offload first, so
the verbatim original stays one pointer away, and only when the filter saves
at least `MIN_SAVING_SHARE` of the block and `MIN_SAVING_TOKENS` tokens:
small error messages are always sent raw.

Failing test runs (`TEST_ORDER_KINDS`: pytest, jest / vitest, go test,
unittest, cargo test) get a much higher floor: they are rewritten only if that
saves at least `MIN_ERROR_TEST_SAVING_TOKENS` (4,000) tokens. Dropping the
passing lines of a failing run also drops the execution order around the
failure (which tests ran before it, in what order), and order-dependent
failures (shared state, fixtures, test pollution) are diagnosed from exactly
that. Below the floor the output is sent verbatim. Above it, the trimmed text
says that the full execution order is in the offloaded file and can be searched
with Grep. A run counts as failing if the tool result is flagged `is_error` or
if its text reports a failure (`failing_test_run`): `pytest | tail` exits 0.
Passing runs and cargo build / tsc / npm logs keep the `MIN_SAVING_TOKENS`
floor.

Linter and type-checker output (mypy, eslint, ruff, flake8, `file:12: error:`)
has no filter, but every finding in it is protected from the generic line
budget (`has_findings`, `protector`).

Patterns only ever see the first and last `LINE_EDGE_CHARS` characters of a
line, without terminal codes, and must run in linear time on those: avoid two
adjacent unbounded repeats that can match the same characters.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from vexel_cli.core import ANSI_RE, LINE_EDGE_CHARS, _approx_tokens, _collapse_runs, clip_line, is_error_text

MIN_SAVING_SHARE = 0.15
MIN_SAVING_TOKENS = 120
# Failing test runs: execution order matters for diagnosis, so trim
# only when it pays off a lot (see the module docstring).
MIN_ERROR_TEST_SAVING_TOKENS = 4_000
TEST_ORDER_KINDS = frozenset({"pytest", "jest", "go", "unittest", "cargo_test"})
# Output is classified by its first and last this many characters.
_SAMPLE_CHARS = 200_000

# `path/to/file.ext:12` / `file.ts(12,5)` / `File "x.py", line 3` / `--> src/main.rs:4:5`
FILE_LINE = re.compile(
    r"(?:[\w./\\-]\.[A-Za-z]{1,5}(?::\d+|\(\d+,\d+\)))|(?:File \"[^\"]+\", line \d+)|(?:^\s*-->\s*\S+:\d+)"
)
WARNING = re.compile(r"(?i)\bwarn(?:ing)?s?\b|^\s*\(!\)")  # `(!)`: Vite / Rollup warnings
# Diagnostic regardless of wording: tracebacks, pytest `E   ` / `>   ` lines, diff markers.
_DIAGNOSTIC = re.compile(
    r"^\s*(?:Traceback \(most recent call last\)|E\s{2,}|>\s{3,}|[-+]\s|Expected|Received|"
    r"assert\b|AssertionError|panicked at|thread '.*' panicked|●|×|✗|✕|FAIL\b|FAILED\b|ERROR\b|error"
    r"|--- FAIL:|panic:|(?:expected|actual|got|want|left|right|error trace|messages)\s*:|---- .+ ----$)"
    r"|\.\.\. (?:FAIL|FAILED|ERROR)\s*$"  # unittest / cargo test: `test_x (...) ... FAIL`
    r"|^(?:\S+\.py\s+)?(?=[.sxX]*[FE])[.sxXFE]+\s+\[\s*\d+%\]\s*$"  # pytest progress line with an F / E
)
# One finding of a linter or type checker: mypy / gcc `a.py:3: error:`, eslint
# `  3:5  warning  ...`, ruff / flake8 `a.py:3:5: F401`.
_FINDING = re.compile(
    r"^(?:[A-Za-z]:)?[^\s:][^:\n]*:\d+(?::\d+)?: (?:(?:fatal )?error|note|warning)\b"
    r"|^\s+\d+:\d+\s+(?:error|warning)\s+\S|^\S+\.\w+:\d+:\d+: [A-Z]{1,4}\d{2,4}\b"
    r"|^[A-Z]{1,4}\d{3,4} (?:\[\*\] )?\S|^✖ \d+ problems?\b|^Found \d+ errors?\b", re.M
)
# eslint names the file once, on its own line above that file's findings.
_FINDING_FILE = re.compile(r"^(?:/|\./|[A-Za-z]:[\\/])?\S(?:.*[\\/])?[^\\/:]+\.\w{1,6}$")


def _plain(line: str) -> str:
    """What the patterns see of a line: no colour codes, no line ending, and only
    the two ends of a very long one."""
    return clip_line(line.rstrip("\r\n"))


def is_diagnostic(line: str) -> bool:
    """Lines a filter may never drop: errors, failures, tracebacks, assertion
    diffs, file:line pointers."""
    text = _plain(line)
    return bool(
        is_error_text(text) or _DIAGNOSTIC.search(text) or FILE_LINE.search(text) or _FINDING.search(text)
    )


def _sample(text: str) -> str:
    if len(text) > 2 * _SAMPLE_CHARS:
        text = text[:_SAMPLE_CHARS] + "\n" + text[-_SAMPLE_CHARS:]
    # Blank lines say nothing, and `^\s*` would rescan a long run of them from each one.
    return "\n".join(clip_line(line) for line in ANSI_RE.sub("", text).splitlines() if line.strip())


def has_findings(text: str) -> bool:
    """Is this linter / type-checker output (mypy, eslint, ruff, ...)?"""
    return bool(_FINDING.search(_sample(text)))


def protector(findings: bool = False) -> Callable[[str], bool]:
    """The lines no trim may drop: `is_diagnostic`, plus the file heading above
    each group of eslint findings when the output has `findings`."""
    if not findings:
        return is_diagnostic
    return lambda line: is_diagnostic(line) or bool(_FINDING_FILE.match(_plain(line)))


# ---- detection -----------------------------------------------------------

_PYTEST = re.compile(
    r"(?m)(?:^=+ test session starts =+|^(?=\S+::\S).*\s(?:PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b"
    r"|^\[gw\d+\] \[\s*\d+%\] [A-Z]+ |^(?:FAILED|ERROR) \S+\.py\b"
    r"|^(?=[=\d].* in [\d.]+s)(?:=+ .*|\d+ )(?:passed|failed|errors?)\b)"
)
_GO = re.compile(
    r"(?m)^(?:\s*--- (?:PASS|FAIL|SKIP): \S+ \([\d.]+s\)|=== RUN\s+\S+"
    r"|(?:ok|FAIL)[ \t]+\S+[ \t]+(?:\(cached\)|[\d.]+s\b|\[\w+ failed\]))"
)
_UNITTEST = re.compile(
    r"(?m)^(?:\w+ \([\w.]+\) \.\.\. (?:ok|FAIL|ERROR|skipped|expected failure)\b|Ran \d+ tests? in [\d.]+s)"
)
_JEST = re.compile(
    r"(?m)(?:^\s*(?:PASS|FAIL)\s+\S+\.(?:[jt]sx?|mjs|cjs|vue|svelte)\b|^\s*(?:Test Files|Tests|Test Suites):?\s"
    r"|^\s*RUN\s+v\d|^\s*[✓√✔×✗✕]\s+\S+\.(?:test|spec)\.[cm]?[jt]sx?\b)"
)
_CARGO = re.compile(r"(?m)^\s*(?:Compiling|Downloaded|Downloading|Updating|Checking|Finished|Fresh)\s+\S+.*"
                    r"|^error\[E\d{4}\]|^test result: ")
_CARGO_TEST = re.compile(
    r"(?m)^(?:running \d+ tests?$|test result: |test .+ \.\.\. (?:ok|FAILED|ignored)\b"
    r"|\s*(?:PASS|FAIL) \[\s*[\d.]+s\] )"  # the last form: cargo nextest
)
_TSC = re.compile(r"(?m)(?:^\S+\.tsx?\(\d+,\d+\): error TS\d+|^\S+\.tsx?:\d+:\d+ - error TS\d+|error TS\d{4}:)")
_BUILD = re.compile(
    r"(?im)(?:^>\s+\S+@\S+\s+\w+|^npm (?:warn|err|error|http|timing|sill|verb)\b|webpack|vite v?\d|"
    r"\bnext build\b|creating an optimized production build|modules transformed|^\s*added \d+ packages)"
)


def detect(text: str) -> str | None:
    """Which tool produced `text`: pytest, go, unittest, cargo_test, cargo, tsc,
    jest (vitest too), build, or None."""
    sample = _sample(text)
    if _PYTEST.search(sample):
        return "pytest"
    if _GO.search(sample):
        return "go"
    if _UNITTEST.search(sample):
        return "unittest"
    if _CARGO_TEST.search(sample):
        return "cargo_test"
    if _CARGO.search(sample) and ("cargo" in sample or "rustc" in sample or "Compiling " in sample
                                  or "error[E" in sample):
        return "cargo"
    if _TSC.search(sample):
        return "tsc"
    if _JEST.search(sample):
        return "jest"
    if _BUILD.search(sample):
        return "build"
    return None


# What a failing run prints, whichever part of it survived a pipe.
_TEST_FAILURE = re.compile(
    r"(?m)^(?:"
    r"(?:FAILED|ERROR) \S+\.py\b|(?=\S+::\S).*\s(?:FAILED|ERROR)\b|\[gw\d+\] \[\s*\d+%\] (?:FAILED|ERROR)\b"  # pytest
    r"|(?:=+ )?(?:\d+ \w+, )*[1-9]\d* (?:failed|errors?)\b.* in [\d.]+s|=+ (?:FAILURES|ERRORS) =+"
    r"|\s*FAIL\s+\S+\.(?:[jt]sx?|mjs|cjs|vue|svelte)\b"  # jest / vitest
    r"|\s*(?:Test Files|Tests|Test Suites):?\s.*\b[1-9]\d* failed\b"
    r"|\s*--- FAIL: |FAIL[ \t]+\S+[ \t]+(?:[\d.]+s\b|\[\w+ failed\])"  # go test
    r"|(?:FAIL|ERROR): \w+ \(|FAILED \((?:failures|errors|unexpected successes)="  # unittest
    r"|test .+ \.\.\. FAILED\b|test result: FAILED|error: (?:\d+ )?(?:test|doctest) failed"  # cargo test
    r"|\s*FAIL \[\s*[\d.]+s\] )"
)
# Signs that are only conclusive once the tool is known.
_KIND_FAILURE = {
    "pytest": re.compile(r"(?m)^E {3,}\S"),
    "jest": re.compile(r"(?m)^\s*(?:[×✗✕]\s+\S|● .+ › |● Test suite failed to run)"),
    "go": re.compile(r"(?m)^(?:FAIL\s*$|panic: )"),
    "unittest": re.compile(r"(?m)\.\.\. (?:FAIL|ERROR)\s*$"),
    "cargo_test": re.compile(r"(?m)^(?:failures:|thread '.*panicked at)"),
}


def failing_test_run(text: str, kind: str | None = None, *, is_error: bool = False) -> bool:
    """Is this the output of a test run that failed? True if the text reports a
    failed test, or if test output of a known `kind` is flagged `is_error`."""
    if is_error and kind in TEST_ORDER_KINDS:
        return True
    sample = _sample(text)
    extra = _KIND_FAILURE.get(kind or "")
    return bool(_TEST_FAILURE.search(sample) or (extra is not None and extra.search(sample)))


# ---- per-tool drop rules ---------------------------------------------------

_PYTEST_ID = re.compile(r"^\S+::\S")
_PYTEST_STATUS = re.compile(r"\s(PASSED|SKIPPED|XFAIL|XPASS|FAILED|ERROR)(?=\s|$)")
_PYTEST_AFTER = re.compile(r"(?: \(.*\))?(?:\s*\[[^\[\]]*\])?")  # ` (reason)`, ` [ 42%]`
_XDIST_PASS = re.compile(r"^\[gw\d+\] \[\s*\d+%\] (?:PASSED|SKIPPED|XFAIL|XPASS)\b")
_PYTEST_PROGRESS = re.compile(r"^(?:\S+\.py\s+)?[.sx]+\s*(?:\[\s*\d+%\])?\s*$")
_PYTEST_CHATTER = re.compile(r"^(?:collecting\b|collected \d+ items|<(?:Module|Function|Class|Package|Dir)\b)")


def _drop_pytest(line: str) -> bool:
    text = _plain(line)
    return bool(_PYTEST_PROGRESS.match(text) or _PYTEST_CHATTER.match(text))


def _pytest_passed(text: str) -> bool:
    """Does this line only say that a test passed (or was skipped)? Its last status word
    counts, at the end of the line: a parameter can contain ` PASSED ` too."""
    if _XDIST_PASS.match(text):
        return True
    if not _PYTEST_ID.match(text):
        return False
    text = text.rstrip()
    status = None
    for status in _PYTEST_STATUS.finditer(text):
        pass
    return (status is not None and status.group(1) not in ("FAILED", "ERROR")
            and _PYTEST_AFTER.fullmatch(text, status.end()) is not None)


_JEST_PASS = re.compile(r"^\s*(?:[✓√✔]|PASS\s)\s*\S")
_JEST_SKIP = re.compile(r"^\s*(?:↓|○|-)\s+\S.*(?:\[skipped\]|skipped|todo)\b|^\s*[↓○]\s+\S")


def _drop_jest(line: str) -> bool:
    text = _plain(line)
    return bool(_JEST_PASS.match(text) or _JEST_SKIP.match(text))


_CARGO_CHATTER = re.compile(
    r"^\s*(?:Compiling|Downloaded|Downloading|Updating|Checking|Fresh|Blocking|Locking|Adding|Unpacking|"
    r"Packaging|Verifying|Building)\s+\S|^\s*Building \[[=> ]*\]|"
    r"^\s*Running (?:unittests|tests/)"
)


def _drop_cargo(line: str) -> bool:
    return bool(_CARGO_CHATTER.match(_plain(line)))


_XDIST_DONE = re.compile(r"^\[gw\d+\] \[\s*\d+%\] (?:PASSED|SKIPPED|XFAIL|XPASS)\s+(\S.*)$")
_CARGO_PASS = re.compile(r"^test .+ \.\.\. (?:ok|ignored\b.*)$|^\s*(?:PASS|SKIP) \[\s*[\d.]*s?\] ")
_UNITTEST_PASS = re.compile(r"^.+ \.\.\. (?:ok|skipped\b.*|expected failure)$")
_GO_DONE = re.compile(r"^\s*--- (?:PASS|SKIP): (\S+)")
_GO_START = re.compile(r"^=== (?:RUN|PAUSE|CONT|NAME)\s+(\S+)")


def _never(line: str) -> bool:
    return False


def _passing(kind: str, text: str) -> Callable[[str], bool]:
    """Matches the lines that only report a passing / skipped test. They are
    noise whatever the test is called (`test_error_handler PASSED`)."""
    if kind == "go":
        # A test that started but never passed keeps its start line: after a crash
        # that line may be the only place its name appears.
        done = {m.group(1) for m in map(_GO_DONE.match, map(_plain, text.splitlines())) if m}

        def go(line: str) -> bool:
            plain = _plain(line)
            if len(line) > 2 * LINE_EDGE_CHARS:  # its name is cut: it could be another test's
                return False
            start = _GO_START.match(plain)
            return start.group(1) in done if start else bool(_GO_DONE.match(plain))

        return go
    if kind == "pytest" and "[gw" in text:
        # xdist prints a test's name when it is scheduled and again with its result.
        # A scheduled test with no passing result keeps its line (a crashed worker).
        ran = {m.group(1).rstrip() for m in map(_XDIST_DONE.match, map(_plain, text.splitlines())) if m}

        def xdist(line: str) -> bool:
            plain = _plain(line)
            return _pytest_passed(plain) or (
                len(line) <= 2 * LINE_EDGE_CHARS and plain.strip() in ran)  # a cut name could be another test's

        return xdist
    if kind == "pytest":
        return lambda line: _pytest_passed(_plain(line))
    pattern = {"unittest": _UNITTEST_PASS, "cargo_test": _CARGO_PASS}.get(kind)
    return (lambda line: bool(pattern.match(_plain(line)))) if pattern else _never


_BUILD_CHATTER = re.compile(
    r"(?ix)^\s*(?:"
    r"npm\s+(?:http|timing|sill|verb)\b"
    r"|(?:resolving|fetching|downloading|extracting|linking|reify|idealTree)\b.*"
    r"|added\ \d+\ packages?\b.*|up\ to\ date\b.*|\d+\ packages?\ are\ looking\ for\ funding|run\ `npm\ fund`.*"
    r"|transforming\b.*|rendering\ chunks\b.*|computing\ gzip\ size\b.*|✓\ \d+\ modules\ transformed\.?"
    r"|<[ise]>\ \[webpack\.Progress\].*|\d{1,3}%\ (?:building|sealing|emitting|optimizing|after|before).*"
    r"|(?:asset|chunk)\b.*\b\d+(?:\.\d+)?\ ?(?:[kKM]i?B|bytes)\b.*"
    r"|\S+\.(?:js|mjs|cjs|css|map|html|wasm|svg|png|woff2?)\s+\d+(?:\.\d+)?\ ?(?:[kKM]i?B|bytes)\b.*"
    r"|\S.*\[(?:built|emitted|code\ generated|cached)\].*"
    r"|starting\ compilation\b.*|watching\ for\ file\ changes\b.*"
    r")"
)
_PROGRESS_BAR = re.compile(r"[█▓▒░■□#=]{6,}|\[[#=>.\- ]{8,}\]|⸨[#░]+⸩|\b\d{1,3}%\s*\|")


def _drop_build(line: str) -> bool:
    text = _plain(line)
    return bool(_BUILD_CHATTER.match(text) or _PROGRESS_BAR.search(text))


_RULES: dict[str, Callable[[str], bool]] = {
    "pytest": _drop_pytest,
    "jest": _drop_jest,
    "go": lambda line: _plain(line).startswith("?") and "[no test files]" in line,
    "unittest": _never,
    "cargo_test": _drop_cargo,
    "cargo": _drop_cargo,
    "tsc": _drop_build,
    "build": _drop_build,
}
_NOISE = {
    "pytest": "passing/skipped/progress",
    "jest": "passing/skipped test",
    "go": "passing/skipped test",
    "unittest": "passing/skipped test",
    "cargo_test": "compile/passing-test",
    "cargo": "compile/download",
    "tsc": "progress/build-chatter",
    "build": "progress/install/asset-listing",
}


@dataclass(frozen=True)
class FilterResult:
    kind: str
    text: str
    dropped_lines: int
    deduplicated_lines: int
    before_tokens: int
    after_tokens: int

    @property
    def saved_tokens(self) -> int:
        return self.before_tokens - self.after_tokens


def _dedup_warnings(lines: list[str]) -> tuple[list[str], int]:
    """A warning line repeated byte for byte (anywhere, not just in a run) is
    kept once and tagged `[×N]`. Error lines are never merged."""
    counts: dict[str, int] = {}
    for line in lines:
        body = line.rstrip("\r\n")
        plain = _plain(body)
        if WARNING.search(plain) and not is_error_text(plain):
            counts[body] = counts.get(body, 0) + 1
    out: list[str] = []
    emitted: set[str] = set()
    removed = 0
    for line in lines:
        body = line.rstrip("\r\n")
        n = counts.get(body, 1)
        if n > 1:
            if body in emitted:
                removed += 1
                continue
            emitted.add(body)
            out.append(f"{body} [×{n}]" + line[len(body):])
        else:
            out.append(line)
    return out, removed


def filter_output(text: str, kind: str | None = None) -> FilterResult | None:
    """Filtered `text`, or None if no filter recognizes it. A run of dropped
    lines becomes one marker line: `[vexel: N <noise> lines omitted]`."""
    kind = kind or detect(text)
    if kind is None or kind not in _RULES:
        return None
    drop, passing = _RULES[kind], _passing(kind, text)
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    dropped = run = 0

    def flush() -> None:
        nonlocal run
        if run:
            out.append(f"[vexel: {run} {_NOISE[kind]} lines omitted]\n")
            run = 0

    for line in lines:
        if passing(line) or (drop(line) and not is_diagnostic(line)):
            dropped += 1
            run += 1
            continue
        flush()
        out.append(line)
    flush()
    out, deduped = _collapse_runs(out)  # identical consecutive lines -> one line tagged [×N]
    if kind in ("build", "tsc", "cargo", "cargo_test"):
        out, more = _dedup_warnings(out)
        deduped += more
    filtered = "".join(out)
    if not text.endswith("\n") and filtered.endswith("\n"):
        filtered = filtered[:-1]
    return FilterResult(kind, filtered, dropped, deduped, _approx_tokens(text), _approx_tokens(filtered))


def min_saving_tokens(kind: str | None = None, *, is_error: bool = False) -> int:
    """The token floor a rewrite must save: `MIN_ERROR_TEST_SAVING_TOKENS` for
    a failing (`is_error`) test run whose execution order matters
    (`TEST_ORDER_KINDS`), else `MIN_SAVING_TOKENS`."""
    return MIN_ERROR_TEST_SAVING_TOKENS if is_error and kind in TEST_ORDER_KINDS else MIN_SAVING_TOKENS


def worthwhile(
    before: int,
    after: int,
    *,
    share: float = MIN_SAVING_SHARE,
    tokens: int | None = None,
    kind: str | None = None,
    is_error: bool = False,
) -> bool:
    """Is replacing a block worth it: saves >= `share` of it and >= `tokens`?
    With `tokens` unset, the floor is `min_saving_tokens(kind, is_error=is_error)`,
    which is `MIN_SAVING_TOKENS` (120) unless this is a failing test run."""
    floor = min_saving_tokens(kind, is_error=is_error) if tokens is None else tokens
    saved = before - after
    return saved >= floor and saved >= before * share
