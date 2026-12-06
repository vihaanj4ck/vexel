"""Generate the 10 benchmark traces in benchmarks/traces/ (deterministic).

Each trace is a multi-turn coding/debugging agent conversation in OpenAI chat
format with: early constraints in the first user turns, tool_call/tool pairs,
file reads, verbose test/build output, and repeated stack traces (some exact
repeats, some differing only in line number or message). The last user turn
asks something that depends on the early constraints.

    python benchmarks/generate_traces.py
"""

from __future__ import annotations

import json
import random
from pathlib import Path

OUT = Path(__file__).resolve().parent / "traces"

SYSTEM = (
    "You are an autonomous coding agent working in a local repository. "
    "Use the provided tools (read_file, run_tests, grep, ls, run) to investigate and fix issues. "
    "Explain what you changed in one short paragraph when you finish."
)


def stack_trace(rng: random.Random, pkg: str, exc: str, msg: str, lines: tuple[int, int]) -> str:
    a, b = lines
    return (
        "============================= test session starts =============================\n"
        f"collected {rng.randint(40, 300)} items\n\n"
        f"tests/test_{pkg}.py F\n\n"
        "=================================== FAILURES ===================================\n"
        "Traceback (most recent call last):\n"
        f'  File "src/{pkg}/service.py", line {a}, in handle\n'
        "    result = self.client.call(payload)\n"
        f'  File "src/{pkg}/client.py", line {b}, in call\n'
        "    return self._send(payload)\n"
        f"{exc}: {msg}\n"
        f"=========================== short test summary info ============================\n"
        f"FAILED tests/test_{pkg}.py::test_handle - {exc}: {msg}\n"
        f"1 failed, {rng.randint(10, 200)} passed in {rng.uniform(1, 9):.2f}s\n"
    )


def build_log(rng: random.Random, pkg: str, n: int = 70) -> str:
    rows = [f"[{i:03d}] compiling src/{pkg}/module_{rng.randint(1, 40)}.py ... ok ({rng.randint(3, 90)}ms)" for i in range(n)]
    rows.append(f"warning: unused import in src/{pkg}/utils.py")
    return "\n".join(rows) + "\n"


def file_read(rng: random.Random, pkg: str, name: str, extra: str = "") -> str:
    body = [f"# src/{pkg}/{name}", "import logging", "from dataclasses import dataclass", "", f"log = logging.getLogger('{pkg}')", ""]
    for i in range(rng.randint(18, 28)):
        body.append(f"def helper_{i}(value):")
        body.append(f"    log.debug('helper_{i} got %r', value)")
        body.append(f"    return value if value is not None else {i}")
        body.append("")
    if extra:
        body.append(extra)
    return "\n".join(body) + "\n"


def listing(rng: random.Random, pkg: str) -> str:
    files = [f"src/{pkg}/{w}.py" for w in ("service", "client", "config", "models", "utils", "retry", "cache", "schema")]
    files += [f"tests/test_{w}.py" for w in ("service", "client", "config", "models")]
    rng.shuffle(files)
    return "\n".join(f"-rw-r--r-- 1 dev dev {rng.randint(900, 22000):6d} Mar 14 {f}" for f in files) + "\n"


def narrate(rng: random.Random, topic: str) -> str:
    return (
        f"Looking at {topic}. " + "I will keep the change minimal and re-run the relevant tests afterwards. " * rng.randint(1, 3)
        + "Next I am going to inspect the surrounding code before editing anything."
    )


SCENARIOS = [
    # (name, package, constraints, recall question, [(exc, msg)] failures, repeated-trace pattern)
    ("payments-timeout", "payments",
     ["Do not change the public signature of charge().", "Use a retry limit of 3 and a 2s backoff.", "Never log card numbers."],
     "Remind me: what retry limit and backoff did I require, and what must charge() keep?",
     [("TimeoutError", "gateway did not respond in 5s")]),
    ("auth-token-expiry", "auth",
     ["Tokens must expire after 900 seconds.", "Do not touch src/auth/legacy.py.", "All new code needs type hints."],
     "What expiry did I specify and which file is off limits?",
     [("KeyError", "'exp'"), ("ValueError", "token signature mismatch")]),
    ("inventory-cache", "inventory",
     ["The cache TTL must stay at 300 seconds.", "Use redis key prefix inv:v2:.", "Do not add new dependencies."],
     "Which key prefix and TTL did I require?",
     [("RuntimeError", "stale entry returned for sku")]),
    ("etl-null-config", "etl",
     ["Config path is /etc/etl/config.yaml.", "Batch size must be 500 rows.", "Fail loudly, never swallow exceptions."],
     "What was the config path and batch size?",
     [("AttributeError", "'NoneType' object has no attribute 'get'"), ("FileNotFoundError", "/etc/etl/config.yaml")]),
    ("search-ranking", "search",
     ["Keep p95 latency under 120ms.", "Ranking weights must sum to 1.0.", "Do not modify the public /search schema."],
     "State the latency budget and the weights constraint.",
     [("AssertionError", "weights sum to 1.15, expected 1.0")]),
    ("billing-rounding", "billing",
     ["Money is stored as integer cents, never floats.", "Round half to even.", "Currency codes are ISO 4217 uppercase."],
     "How should money be stored and how do we round?",
     [("DecimalException", "invalid operation on quantize"), ("AssertionError", "1999 != 2000")]),
    ("scheduler-deadlock", "scheduler",
     ["Max 8 worker threads.", "Lock order is queue then registry.", "No sleep() in the hot path."],
     "What is the worker limit and the lock order?",
     [("TimeoutError", "lock acquisition timed out after 30s")]),
    ("upload-validation", "uploads",
     ["Max upload size is 25 MB.", "Allowed types: png, jpg, pdf.", "Scan filenames with the existing sanitize() helper."],
     "What size limit and allowed types did I give?",
     [("ValidationError", "file too large"), ("ValueError", "unsupported content type")]),
    ("webhook-retries", "webhooks",
     ["Webhook retries use exponential backoff capped at 60s.", "Signatures are HMAC-SHA256 in header X-Sig.", "Do not store payload bodies."],
     "Which header carries the signature and what is the backoff cap?",
     [("ConnectionError", "connection refused by upstream"), ("ConnectionError", "connection reset by peer")]),
    ("migration-failure", "migrations",
     ["Migrations must be reversible.", "Never drop a column in the same release it is unused.", "Target Postgres 14."],
     "What are the migration rules and Postgres version?",
     [("OperationalError", "relation \"orders_v2\" does not exist")]),
]


def make_trace(index: int, spec: tuple) -> dict:
    name, pkg, constraints, question, failures = spec
    rng = random.Random(1000 + index)
    msgs: list[dict] = [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": f"Task: investigate the failing {name.replace('-', ' ')} tests in this repo. " + " ".join(constraints)},
    ]
    call = 0

    def tool(fn: str, args: dict, result: str) -> None:
        nonlocal call
        cid = f"call_{call:03d}"
        call += 1
        msgs.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": cid, "type": "function", "function": {"name": fn, "arguments": json.dumps(args)}}]})
        msgs.append({"role": "tool", "tool_call_id": cid, "content": result})

    tool("ls", {"path": f"src/{pkg}"}, listing(rng, pkg))
    msgs.append({"role": "assistant", "content": narrate(rng, "the package layout")})
    base_lines = (rng.randint(60, 120), rng.randint(30, 80))
    for round_no in range(5):
        exc, msg = failures[round_no % len(failures)]
        tool("run_tests", {"path": f"tests/test_{pkg}.py"}, stack_trace(rng, pkg, exc, msg, base_lines))
        tool("read_file", {"path": f"src/{pkg}/service.py"}, file_read(rng, pkg, "service.py"))
        msgs.append({"role": "assistant", "content": narrate(rng, f"the failure in round {round_no + 1}")})
        tool("run", {"cmd": "make build"}, build_log(rng, pkg))
        if round_no == 2:
            # Same failure again after a retry, only the line number moved: must NOT be merged.
            base_lines = (base_lines[0] + 7, base_lines[1])
            msgs.append({"role": "user", "content": "That did not fix it, please keep digging."})
        if round_no == 3:
            tool("run_tests", {"path": f"tests/test_{pkg}.py"}, stack_trace(rng, pkg, exc, msg, base_lines))
    msgs.append({"role": "user", "content": question})
    return {
        "name": name,
        "pinned_constraints": constraints,
        "recall_question": question,
        "messages": msgs,
    }


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    for i, spec in enumerate(SCENARIOS):
        trace = make_trace(i, spec)
        (OUT / f"{i + 1:02d}_{trace['name']}.json").write_text(
            json.dumps(trace, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"wrote {len(SCENARIOS)} traces to {OUT}")


if __name__ == "__main__":
    main()
