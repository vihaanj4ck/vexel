"""Deterministic multi-turn coding tasks for `run_agent_bench.py`.

Each task is a scripted agent trajectory: the tool calls an agent makes and the
(noisy, realistic) outputs it gets back, followed by a question whose answer is
checked with exact regular expressions. Tool outputs are generated here, with
no randomness, so every run sees byte-identical inputs.

* `answer_patterns`: every regex must match the model's final answer (live mode).
* `evidence`: literal strings the answer depends on; dry-run checks that each
  is still in the pruned context, or recoverable through an offload pointer.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field


@dataclass(frozen=True)
class Step:
    tool: str | None = None  # None: a user message instead of a tool call
    args: dict = field(default_factory=dict)
    output: str = ""
    text: str = ""  # user message text when tool is None
    # The command exited non-zero. Claude Code then sends the tool_result with
    # `is_error: true`, and Vexel never prunes such a block.
    is_error: bool = False


@dataclass(frozen=True)
class Task:
    name: str
    prompt: str
    steps: tuple[Step, ...]
    question: str
    answer_patterns: tuple[str, ...]
    evidence: tuple[str, ...]


def _numbered(lines: list[str], start: int = 1) -> str:
    """File contents the way coding agents show them: right-aligned line numbers."""
    return "\n".join(f"{n:>6}\t{line}" for n, line in enumerate(lines, start)) + "\n"


def _code(total: int, special: dict[int, str], stem: str) -> list[str]:
    """`total` lines of plausible filler Python with `special` lines at fixed numbers."""
    lines: list[str] = []
    for n in range(1, total + 1):
        if n in special:
            lines.append(special[n])
        elif n % 9 == 1:
            lines.append("")
        elif n % 9 == 2:
            lines.append(f"def {stem}_helper_{n}(value):")
        elif n % 9 == 3:
            lines.append(f'    """Normalize {stem} value #{n} before it is cached."""')
        elif n % 9 in (4, 5, 6):
            lines.append(f"    value = value  # keep {stem} step {n} explicit")
        else:
            lines.append(f"    return value  # {stem} {n}")
    return lines


# ---- 1. debugging a traceback -------------------------------------------

_REGIONS = ("us", "eu", "apac", "latam")


def _nightly_log() -> str:
    lines = [
        f"2026-03-14T02:00:{i % 60:02d}Z INFO billing.nightly processed invoice INV-{10400 + i} "
        f"customer=C{(i * 37) % 900:03d} region={_REGIONS[i % 4]} amount={(i * 7919) % 50000 / 100:.2f}"
        for i in range(140)
    ]
    lines += [
        "Traceback (most recent call last):",
        '  File "src/billing/nightly.py", line 41, in run',
        "    totals = [inv.total() for inv in batch]",
        '  File "src/billing/invoice.py", line 88, in total',
        "    rate = self.region_rates[self.region]['tax_rate']",
        "KeyError: 'tax_rate'",
    ]
    lines += [f"2026-03-14T02:03:{i:02d}Z INFO billing.worker-{i % 4} draining queue (0 pending)" for i in range(20)]
    return "\n".join(lines) + "\n"


def _invoice_py() -> str:
    special = {
        80: "class Invoice:",
        81: "    def __init__(self, region, lines, region_rates):",
        82: "        self.region = region",
        83: "        self.lines = lines",
        84: "        self.region_rates = region_rates",
        85: "",
        86: "    def total(self):",
        87: "        subtotal = sum(line.amount for line in self.lines)",
        88: "        rate = self.region_rates[self.region]['tax_rate']",
        89: "        return round(subtotal * (1 + rate), 2)",
    }
    return _numbered(_code(96, special, "invoice"))


TRACEBACK = Task(
    name="traceback-keyerror",
    prompt="The nightly invoice job crashes in production. Find the root cause. Do not change the public API of Invoice.",
    steps=(
        Step("run", {"cmd": "python -m billing.nightly --date 2026-03-14"}, _nightly_log(), is_error=True),
        Step("read_file", {"path": "src/billing/invoice.py"}, _invoice_py()),
        Step("read_file", {"path": "config/regions.yaml"},
             "regions:\n" + "".join(f"  {r}:\n    currency: {c}\n    vat_rate: 0.{i + 1}0\n"
                                    for i, (r, c) in enumerate(zip(_REGIONS, ("USD", "EUR", "SGD", "BRL"))))),
        Step("run", {"cmd": "python -m billing.nightly --date 2026-03-14"}, _nightly_log(), is_error=True),
    ),
    question=("Which file and line raised the exception, and which dictionary key was missing? "
              "Reply on one line as: <path>:<line> <key>"),
    answer_patterns=(r"src/billing/invoice\.py:88", r"tax_rate"),
    evidence=('File "src/billing/invoice.py", line 88', "KeyError: 'tax_rate'"),
)


# ---- 2. navigating a multi-file repo ------------------------------------


def _listing() -> str:
    pkgs = ("net", "auth", "store", "ui", "jobs", "metrics", "search", "billing")
    rows = [f"-rw-r--r-- 1 dev dev {(i * 1543) % 20000 + 300:>6} Mar 14 src/{pkgs[i % 8]}/module_{i:03d}.py"
            for i in range(160)]
    rows += ["-rw-r--r-- 1 dev dev   2210 Mar 14 src/net/settings.py",
             "-rw-r--r-- 1 dev dev   5120 Mar 14 src/net/client.py",
             "-rw-r--r-- 1 dev dev   1984 Mar 14 src/net/legacy.py"]
    return "\n".join(rows) + "\n"


def _grep() -> str:
    hits = [
        "src/net/settings.py:12:DEFAULT_TIMEOUT_MS = 7500",
        "src/net/client.py:3:from net.settings import DEFAULT_TIMEOUT_MS, MAX_RETRIES",
        "src/net/client.py:58:        timeout=DEFAULT_TIMEOUT_MS / 1000,",
        "src/net/legacy.py:9:# DEFAULT_TIMEOUT_MS used to live here; see settings.py",
        "docs/net.md:44:`DEFAULT_TIMEOUT_MS` controls the HTTP session timeout.",
    ]
    hits += [f"src/jobs/module_{i:03d}.py:{i % 90 + 1}:    # TODO(timeouts): migrate to DEFAULT_TIMEOUT_MS" for i in range(40)]
    return "\n".join(hits) + "\n"


def _settings_py() -> str:
    special = {10: "LEGACY_TIMEOUT_MS = 3000  # deprecated", 11: "", 12: "DEFAULT_TIMEOUT_MS = 7500",
               13: "MAX_RETRIES = 4"}
    return _numbered(_code(40, special, "settings"))


def _client_py() -> str:
    special = {
        3: "from net.settings import DEFAULT_TIMEOUT_MS, MAX_RETRIES",
        50: "def fetch_once(session, url):",
        51: "    return session.get(url, timeout=5)",
        52: "",
        55: "def fetch_with_retry(session, url):",
        56: "    for attempt in range(MAX_RETRIES):",
        57: "        response = session.get(url,",
        58: "        timeout=DEFAULT_TIMEOUT_MS / 1000,",
        59: "        )",
        60: "        if response.ok:",
        61: "            return response",
    }
    return _numbered(_code(90, special, "client"))


NAVIGATION = Task(
    name="multi-file-navigation",
    prompt="Figure out how the HTTP client timeout is configured in this repository.",
    steps=(
        Step("ls", {"path": "src", "recursive": True}, _listing()),
        Step("grep", {"pattern": "DEFAULT_TIMEOUT_MS", "path": "."}, _grep()),
        Step("read_file", {"path": "src/net/settings.py"}, _settings_py()),
        Step("read_file", {"path": "src/net/client.py"}, _client_py()),
        Step("read_file", {"path": "src/net/legacy.py"},
             _numbered(_code(30, {9: "# DEFAULT_TIMEOUT_MS used to live here; see settings.py",
                                  10: "LEGACY_TIMEOUT_MS = 3000"}, "legacy"))),
    ),
    question=("What is the value of DEFAULT_TIMEOUT_MS in src/net/settings.py, and which function in "
              "src/net/client.py passes it to the HTTP session? Reply as: <value> <function_name>"),
    answer_patterns=(r"\b7,?500\b", r"fetch_with_retry"),
    evidence=("DEFAULT_TIMEOUT_MS = 7500", "def fetch_with_retry"),
)


# ---- 3. noisy pytest output ----------------------------------------------


def _pytest_run(seed: int) -> str:
    lines = ["============================= test session starts ==============================",
             "platform linux -- Python 3.11.9, pytest-8.2.0, pluggy-1.5.0",
             "rootdir: /work/parser", "collected 241 items", ""]
    for i in range(240):
        lines.append(f"tests/test_{('lexer', 'grammar', 'ast', 'emit')[i % 4]}.py::test_case_{i:03d} PASSED"
                     f"{' ' * 12}[{(i + 1) * 100 // 241:3d}%]")
    lines += [
        "tests/test_parser.py::test_unicode_escape FAILED                        [100%]",
        "",
        "=================================== FAILURES ===================================",
        "___________________________ test_unicode_escape ________________________________",
        "",
        "    def test_unicode_escape():",
        ">       assert parse('\"\\\\u00e9\"') == 'é'",
        "E       AssertionError: assert '\\\\u00e9' == 'é'",
        "",
        "tests/test_parser.py:88: AssertionError",
        "=========================== short test summary info ============================",
        "FAILED tests/test_parser.py::test_unicode_escape - AssertionError: assert '\\\\u00e9' == 'é'",
        f"======================= 1 failed, 240 passed in {3 + seed}.{41 + seed}s ========================",
    ]
    return "\n".join(lines) + "\n"


PYTEST = Task(
    name="pytest-noise",
    prompt="CI is red on the parser package. Find which test is failing.",
    steps=(
        Step("run", {"cmd": "pytest -v"}, _pytest_run(0), is_error=True),
        Step("read_file", {"path": "src/parser/escapes.py"},
             _numbered(_code(70, {33: "def decode_escapes(text):", 34: "    return text  # BUG: escapes not decoded"},
                             "escapes"))),
        Step("run", {"cmd": "pytest -v"}, _pytest_run(1), is_error=True),
    ),
    question="Give the pytest node id of the single failing test. Reply with the node id only.",
    answer_patterns=(r"tests/test_parser\.py::test_unicode_escape",),
    evidence=("FAILED tests/test_parser.py::test_unicode_escape",),
)


# ---- 4. repeated file reads ----------------------------------------------


def _sku_py() -> str:
    special = {
        20: "def normalize_sku(raw: str) -> str:",
        21: '    """Canonical SKU form used as the inventory key."""',
        22: '    return raw.strip().upper().replace("-", "_")',
    }
    return _numbered(_code(75, special, "sku"))


REPEATED_READS = Task(
    name="repeated-file-reads",
    prompt="Inventory lookups miss some SKUs. Work out how SKUs are normalized.",
    steps=(
        Step("read_file", {"path": "src/catalog/sku.py"}, _sku_py()),
        Step("run", {"cmd": "git status --short"}, " M src/catalog/lookup.py\n?? notes.txt\n"),
        Step("read_file", {"path": "src/catalog/sku.py"}, _sku_py()),
        Step("read_file", {"path": "tests/test_sku.py"},
             _numbered(_code(40, {12: "def test_normalize_strips_space():",
                                  13: "    assert normalize_sku(' x ') == 'X'"}, "test_sku"))),
        Step("read_file", {"path": "src/catalog/sku.py"}, _sku_py()),
    ),
    question=("What does normalize_sku(' ab-12 ') return? Reply with the exact returned string in double quotes."),
    answer_patterns=(r'"AB_12"',),
    evidence=('return raw.strip().upper().replace("-", "_")',),
)


# ---- 5. regression hunt ---------------------------------------------------


def _git_log() -> str:
    subjects = ("bump deps", "docs: typo", "ci: cache pip", "refactor: rename vars", "chore: lint")
    rows = [f"{(0x9f3c2a1 + i * 0x1b7e5) & 0xFFFFFFF:07x} {subjects[i % 5]} ({i + 2} days ago)" for i in range(36)]
    rows.insert(3, "4e7a91c refactor retry loop (5 days ago)")
    rows.insert(1, "b81d07e add jitter to backoff (3 days ago)")
    return "\n".join(rows) + "\n"


def _git_show(commit: str, subject: str, diff: list[str]) -> str:
    head = [f"commit {commit}{'0' * 33}", "Author: Dev <dev@example.com>", "Date:   Mon Mar 9 10:12:00 2026", "",
            f"    {subject}", "", "diff --git a/src/net/retry.py b/src/net/retry.py",
            "--- a/src/net/retry.py", "+++ b/src/net/retry.py", "@@ -18,9 +18,9 @@ def call_with_retry(fn):"]
    context = [f"     # retry bookkeeping line {i}" for i in range(12)]
    return "\n".join(head + context[:6] + diff + context[6:]) + "\n"


REGRESSION = Task(
    name="regression-hunt",
    prompt="test_retry_budget started failing this week. Find the commit that caused it and the fix.",
    steps=(
        Step("run", {"cmd": "pytest tests/test_retry.py -q"},
             "F" + "." * 30 + "\n" + "\n".join([
                 "=================================== FAILURES ===================================",
                 "______________________________ test_retry_budget _______________________________",
                 "    def test_retry_budget():",
                 "        calls = run_with_failures(MAX_RETRIES)",
                 ">       assert calls == 3",
                 "E       AssertionError: assert 2 == 3",
                 "tests/test_retry.py:27: AssertionError",
                 "1 failed, 30 passed in 0.84s"]) + "\n", is_error=True),
        Step("run", {"cmd": "git log --oneline -n 38"}, _git_log()),
        Step("run", {"cmd": "git show b81d07e"},
             _git_show("b81d07e", "add jitter to backoff",
                       ["-    time.sleep(BACKOFF_S)", "+    time.sleep(BACKOFF_S + random.random() / 10)"])),
        Step("run", {"cmd": "git show 4e7a91c"},
             _git_show("4e7a91c", "refactor retry loop",
                       ["-    for attempt in range(MAX_RETRIES):", "+    for attempt in range(1, MAX_RETRIES):"])),
    ),
    question=("Which commit introduced the regression, and what should the changed line be? "
              "Reply as: <7-char hash> | <corrected line of code>"),
    answer_patterns=(r"4e7a91c", r"for attempt in range\(\s*MAX_RETRIES\s*\)"),
    evidence=("4e7a91c refactor retry loop", "-    for attempt in range(MAX_RETRIES):"),
)


# ---- 6. noisy build log ---------------------------------------------------


def _build_log(attempt: int) -> str:
    lines = [f"> dashboard@2.4.0 build", "> next build", "", f"   Creating an optimized production build (attempt {attempt}) ..."]
    lines += ["warn  - Compiled with warnings: The following asset(s) exceed the recommended size limit (244 KiB)."] * 90
    lines += [f"   chunk {i:02d}: static/chunks/{(i * 7907) % 99991:05x}.js {(i * 13) % 200 + 20} kB" for i in range(30)]
    lines += ["", "Failed to compile.", "", "./src/components/Chart.tsx:42:7",
              "Module not found: Error: Can't resolve 'd3-scale' in '/work/dashboard/src/components'",
              "", "> Build failed because of webpack errors"]
    return "\n".join(lines) + "\n"


BUILD = Task(
    name="build-log",
    prompt="The dashboard production build fails. Find out why.",
    steps=(
        Step("run", {"cmd": "npm run build"}, _build_log(1), is_error=True),
        Step("read_file", {"path": "package.json"},
             json.dumps({"name": "dashboard", "version": "2.4.0",
                         "dependencies": {"next": "14.2.3", "react": "18.3.1", "d3-shape": "3.2.0"}}, indent=2)),
        Step(None, text="I cleared the cache; try the build once more."),
        Step("run", {"cmd": "npm run build"}, _build_log(2), is_error=True),
    ),
    question=("Which module could not be resolved, and in which source file? Reply as: <module> <file>"),
    answer_patterns=(r"d3-scale", r"src/components/Chart\.tsx"),
    evidence=("Can't resolve 'd3-scale'", "./src/components/Chart.tsx:42:7"),
)


TASKS: tuple[Task, ...] = (TRACEBACK, NAVIGATION, PYTEST, REPEATED_READS, REGRESSION, BUILD)
