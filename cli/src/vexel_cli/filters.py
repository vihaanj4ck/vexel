"""Command-aware filters for noisy test / build output (standard library only).

A filter drops only non-diagnostic noise and keeps every error line, stack
trace frame, assertion diff and `file:line` pointer:

* pytest          drops PASSED / SKIPPED / XFAIL lines, progress-only dot
                  lines and collection chatter; keeps FAILED / ERROR lines,
                  the FAILURES / ERRORS sections, warnings and the summary.
* vitest / jest   drops passing tests (`✓`, `√`, `✔`) and `PASS <file>` lines
                  plus skipped / todo markers; keeps FAIL, `×` / `✗`, `●`
                  error blocks, diffs and the summary.
* cargo           drops Compiling / Downloading / Updating / Fresh chatter,
                  progress bars and `test ... ok` lines; keeps `error[...]`,
                  warnings (identical ones once) with their `-->` pointers.
* tsc, npm, vite, webpack, next (build)
                  drops progress bars, install / resolution / transform
                  chatter and asset-size listings, and keeps one copy of an
                  identical warning; keeps every error and unique warning.

The proxy applies a filter only to a tool result it can offload first, so
the verbatim original stays one pointer away, and only when the filter saves
at least `MIN_SAVING_SHARE` of the block and `MIN_SAVING_TOKENS` tokens:
small error messages are always sent raw.

Failing test runs get a much higher floor. When a tool result is flagged as
an error (`is_error`) and is pytest or jest / vitest output (`TEST_ORDER_KINDS`),
it is rewritten only if that saves at least `MIN_ERROR_TEST_SAVING_TOKENS`
(4,000) tokens. Dropping the passing lines of a failing run also drops the
execution order around the failure (which tests ran before it, in what
order), and order-dependent failures (shared state, fixtures, test
pollution) are diagnosed from exactly that. Below the floor the output is
sent verbatim. Above it, the trimmed text says that the full execution order
is in the offloaded file and can be searched with Grep. Passing runs and
failing tsc / cargo / build logs keep the `MIN_SAVING_TOKENS` floor.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Callable

from vexel_cli.core import ERROR_RE, _approx_tokens, _collapse_runs

MIN_SAVING_SHARE = 0.15
MIN_SAVING_TOKENS = 120
# Failing pytest / jest runs: execution order matters for diagnosis, so trim
# only when it pays off a lot (see the module docstring).
MIN_ERROR_TEST_SAVING_TOKENS = 4_000
TEST_ORDER_KINDS = frozenset({"pytest", "jest"})

_ANSI = re.compile(r"\x1b\[[0-9;?]*[ -/]*[@-~]")
# `path/to/file.ext:12` / `file.ts(12,5)` / `File "x.py", line 3` / `--> src/main.rs:4:5`
FILE_LINE = re.compile(
    r"(?:[\w./\\-]+\.[A-Za-z]{1,5}(?::\d+|\(\d+,\d+\)))|(?:File \"[^\"]+\", line \d+)|(?:-->\s*\S+:\d+)"
)
WARNING = re.compile(r"(?i)\bwarn(?:ing)?s?\b|^\s*\(!\)")  # `(!)`: Vite / Rollup warnings
# Diagnostic regardless of wording: tracebacks, pytest `E   ` / `>   ` lines, diff markers.
_DIAGNOSTIC = re.compile(
    r"^\s*(?:Traceback \(most recent call last\)|E\s{2,}|>\s{3,}|[-+]\s|Expected|Received|"
    r"assert\b|AssertionError|panicked at|thread '.*' panicked|●|×|✗|✕|FAIL\b|FAILED\b|ERROR\b|error)"
)


def _plain(line: str) -> str:
    return _ANSI.sub("", line).rstrip("\r\n")


def is_diagnostic(line: str) -> bool:
    """Lines a filter may never drop: errors, failures, tracebacks, assertion
    diffs, file:line pointers."""
    text = _plain(line)
    return bool(ERROR_RE.search(text) or _DIAGNOSTIC.search(text) or FILE_LINE.search(text))


# ---- detection -----------------------------------------------------------

_PYTEST = re.compile(
    r"(?m)(?:^=+ test session starts =+|^\S+::\S+.*\b(?:PASSED|FAILED|SKIPPED|ERROR|XFAIL|XPASS)\b"
    r"|^=+ .*\b(?:passed|failed|errors?)\b.* in [\d.]+s)"
)
_JEST = re.compile(
    r"(?m)(?:^\s*(?:PASS|FAIL)\s+\S+\.(?:[jt]sx?|mjs|cjs|vue|svelte)\b|^\s*(?:Test Files|Tests|Test Suites):?\s"
    r"|^\s*RUN\s+v\d|^\s*[✓√✔×✗✕]\s+\S+\.(?:test|spec)\.[cm]?[jt]sx?\b)"
)
_CARGO = re.compile(r"(?m)^\s*(?:Compiling|Downloaded|Downloading|Updating|Checking|Finished|Fresh)\s+\S+.*"
                    r"|^error\[E\d{4}\]|^test result: ")
_TSC = re.compile(r"(?m)(?:^\S+\.tsx?\(\d+,\d+\): error TS\d+|^\S+\.tsx?:\d+:\d+ - error TS\d+|error TS\d{4}:)")
_BUILD = re.compile(
    r"(?im)(?:^>\s+\S+@\S+\s+\w+|^npm (?:warn|err|error|http|timing|sill|verb)\b|webpack|vite v?\d|"
    r"\bnext build\b|creating an optimized production build|modules transformed|^\s*added \d+ packages)"
)


def detect(text: str) -> str | None:
    """Which tool produced `text`: pytest, jest (vitest too), cargo, tsc, build, or None."""
    sample = _ANSI.sub("", text[:200_000])
    if _PYTEST.search(sample):
        return "pytest"
    if _CARGO.search(sample) and ("cargo" in sample or "rustc" in sample or "Compiling " in sample
                                  or "error[E" in sample or "test result: " in sample):
        return "cargo"
    if _TSC.search(sample):
        return "tsc"
    if _JEST.search(sample):
        return "jest"
    if _BUILD.search(sample):
        return "build"
    return None


# ---- per-tool drop rules ---------------------------------------------------

_PYTEST_PASS = re.compile(r"^\S+::\S+.*\s(?:PASSED|SKIPPED|XFAIL|XPASS)\b")
_PYTEST_PROGRESS = re.compile(r"^(?:\S+\.py\s+)?[.sx]+\s*(?:\[\s*\d+%\])?\s*$")
_PYTEST_CHATTER = re.compile(r"^(?:collecting\b|collected \d+ items|<(?:Module|Function|Class|Package|Dir)\b)")


def _drop_pytest(line: str) -> bool:
    text = _plain(line)
    if _PYTEST_PASS.match(text):
        return True  # a passing / skipped test, whatever its name says
    return bool(_PYTEST_PROGRESS.match(text) or _PYTEST_CHATTER.match(text))


_JEST_PASS = re.compile(r"^\s*(?:[✓√✔]|PASS\s)\s*\S")
_JEST_SKIP = re.compile(r"^\s*(?:↓|○|-)\s+\S.*(?:\[skipped\]|skipped|todo)\b|^\s*[↓○]\s+\S")


def _drop_jest(line: str) -> bool:
    text = _plain(line)
    return bool(_JEST_PASS.match(text) or _JEST_SKIP.match(text))


_CARGO_CHATTER = re.compile(
    r"^\s*(?:Compiling|Downloaded|Downloading|Updating|Checking|Fresh|Blocking|Locking|Adding|Unpacking|"
    r"Packaging|Verifying|Building)\s+\S|^\s*Building \[[=> ]*\]|^test \S+ \.\.\. (?:ok|ignored)$|"
    r"^\s*Running (?:unittests|tests/)"
)


def _drop_cargo(line: str) -> bool:
    return bool(_CARGO_CHATTER.match(_plain(line)))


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
    "cargo": _drop_cargo,
    "tsc": _drop_build,
    "build": _drop_build,
}
_NOISE = {
    "pytest": "passing/skipped/progress",
    "jest": "passing/skipped test",
    "cargo": "compile/download/passing-test",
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
        if WARNING.search(body) and not ERROR_RE.search(body):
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
    drop = _RULES[kind]
    lines = text.splitlines(keepends=True)
    out: list[str] = []
    dropped = run = 0

    def flush() -> None:
        nonlocal run
        if run:
            out.append(f"[vexel: {run} {_NOISE[kind]} lines omitted]\n")
            run = 0

    for line in lines:
        if not is_diagnostic(line) and drop(line) or (kind == "pytest" and _PYTEST_PASS.match(_plain(line))):
            dropped += 1
            run += 1
            continue
        flush()
        out.append(line)
    flush()
    out, deduped = _collapse_runs(out)  # identical consecutive lines -> one line tagged [×N]
    if kind in ("build", "tsc", "cargo"):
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
