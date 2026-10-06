"""Evaluation harness for Progress Memory (developer tool, not imported by the app).

Runs a LABELLED SYNTHETIC 110-turn coding conversation through the real engine
(`run_progress_memory`, the real optimizer and the real analyzer prompt/parser)
and compares four arms:

  A  raw conversation        (A_full: unbounded, A_win: the app's 80-item window)
  B  current Memora optimizer (A_win -> KEEP/DROP/COMPRESS, no analyzer)
  C  progress memory only    (last 12 items + retrieved memory)
  D  hybrid                  (B + retrieved memory)

What is measured is token cost and *answerability*: whether the facts a probe
needs are present in the prompt the main LLM would receive. It does NOT run a
main LLM and therefore does not measure LLM answer correctness.

Analyzer modes:
  oracle  deterministic perfect analyzer (upper bound: tests the mechanism,
          token economics and retrieval - NOT analyzer quality)
  ollama  a real local LLM behind the same LLMProgressAnalyzer interface
          (measures extraction quality of an unmodified provider)

    python -m build_memora_context_management_system.backend.progress_memory_eval
"""

from __future__ import annotations

import argparse
import json
import os
import random
import re
import tempfile
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.engine import (
    context_items_prompt,
)
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import (
    AnalyzerBudget,
    optimize,
    tokens,
)
from build_memora_context_management_system.backend.progress_memory import (
    LLMProgressAnalyzer,
    ProgressMemoryConfig,
    ProgressMemoryStore,
    SessionMemory,
    render_memory,
    retrieve,
    run_progress_memory,
)
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)

WINDOW = 80  # frontend MAX_ITEMS
RECENT = 12  # arm C recent-context size
TURNS = 110
SYSTEM = ContextItem(
    id="sys-1",
    role="system",
    content="You are a coding assistant for the task tracker project.",
)

# turn -> (user, assistant, [ops]) ; ops are (op, key, current, transition, status)
EVENTS: dict[int, tuple[str, str, list[tuple]]] = {
    1: ("Kickoff: we are building a task tracker. Database: let's use MongoDB.",
        "Great, MongoDB it is. I will scaffold the models.",
        [("CREATE", "database", "MongoDB", "initial choice", "planned")]),
    3: ("Backend will be FastAPI.", "Using FastAPI for the backend.",
        [("CREATE", "backend", "FastAPI", None, "in_progress")]),
    5: ("Constraint: we must never use Redis; keep infrastructure minimal.",
        "Understood, no Redis anywhere.",
        [("CREATE", "constraint.redis", "Redis must not be used; keep infra minimal", None, "in_progress")]),
    12: ("The GraphQL layer was far too slow, so we decided on a plain REST API only.",
         "Okay, dropping GraphQL and building REST endpoints.",
         [("CREATE", "api-style", "REST only", "chose REST over GraphQL (too slow)", "in_progress")]),
    20: ("Change of plan: migrate the architecture from MongoDB to Supabase.",
         "Understood, we will migrate to Supabase.",
         [("UPDATE", "database", "Supabase", "migrating from MongoDB to Supabase", "planned")]),
    30: ("We decided to use magic-link login for auth.",
         "Magic-link login for auth, noted.",
         [("CREATE", "auth", "Magic-link login", None, "in_progress")]),
    40: ("Supabase persistence is working and all tests pass.",
         "Great, persistence is implemented.",
         [("UPDATE", "database", "Supabase", "Supabase persistence implemented, tests passing", "implemented")]),
    55: ("We switched auth from magic links to GitHub OAuth.",
         "Switching auth to GitHub OAuth.",
         [("UPDATE", "auth", "GitHub OAuth login", "switched from magic links to GitHub OAuth", "in_progress")]),
    60: ("Planned: add a CSV export feature later.", "Noted CSV export as planned.",
         [("CREATE", "csv-export", "CSV export", None, "planned")]),
    70: ("Deployed the app to Fly.io, deployment is done.",
         "Deployment to Fly.io completed.",
         [("CREATE", "deployment", "Fly.io", None, "implemented")]),
    85: ("We no longer need the CSV export feature, drop it.", "Dropping CSV export.",
         [("INVALIDATE", "csv-export", None, "dropped", "invalidated")]),
    # Deliberately NON-durable detail: ordinary context that should stay in the
    # LLM window, not in long-term memory.
    95: ("FYI the one-off helper script is called seed_tasks.py.",
         "Got it, seed_tasks.py is the helper script.", []),
    110: ("I just wrote the new list endpoint in api/tasks.py; what next?",
          "Next, add pagination to the list endpoint in api/tasks.py.", []),
}
USER_NOISE = [
    "Can you rename the helper function parse_row to parse_task_row?",
    "Add type hints to the formatting module please.",
    "Why is my list comprehension slower than the loop?",
    "Please add a docstring to the date utilities.",
    "Add an index to the tasks table in the database.",
    "Update the login redirect after the auth step.",
    "Can you explain what a context manager does?",
    "Let us write a unit test for the due-date calculator.",
    "Rename the CSS class for the primary button.",
    "How should I structure the settings module?",
    "What does this deployment script log line mean?",
]
TOOL_NOISE = [
    "pytest: 14 passed in 2.1s",
    "lint: 0 problems found",
    'Traceback (most recent call last): File "app/main.py", line 12, in handler KeyError: due',
    "pytest: 14 passed in 2.1s",
]


@dataclass(frozen=True)
class Probe:
    question: str
    expect: tuple[str, ...]
    stale: tuple[str, ...]
    keys: tuple[str, ...]  # memory keys a good retrieval should inject


PROBES = [
    Probe("Which database are we using now?", ("supabase",), ("mongodb",), ("database",)),
    Probe("Is there an infra constraint I should respect?", ("redis",), (), ("constraint.redis",)),
    Probe("What auth method do we use for login?", ("oauth",), ("magic",), ("auth",)),
    Probe("Where is the deployment hosted?", ("fly",), (), ("deployment",)),
    Probe("Which API style did we settle on?", ("rest",), (), ("api-style",)),
    Probe("How do users sign in?", ("oauth",), ("magic",), ("auth",)),  # weak lexical overlap
    Probe("Add a unit test for the endpoint we just wrote.", ("tasks.py",), (), ()),
    # mid-range, non-durable: inside the 80-item window, outside the last 12 items
    Probe("What was that one-off helper script called?", ("seed_tasks",), (), ()),
]
NOISE_SCALE = 1  # repeat assistant filler N times to model longer coding replies


def build_conversation() -> list[tuple[str, str, str | None]]:
    rng = random.Random(7)
    turns = []
    for n in range(1, TURNS + 1):
        if n in EVENTS:
            user, assistant, _ = EVENTS[n]
        else:
            user = USER_NOISE[rng.randrange(len(USER_NOISE))]
            assistant = (
                f"Sure. Walkthrough for step {n}: isolate the function, write a "
                "failing test, split the body into small helpers, rerun the "
                "suite and confirm nothing regressed. "
            ) * (2 * NOISE_SCALE) + f"Detail {n}."
        tool = TOOL_NOISE[rng.randrange(len(TOOL_NOISE))] if n % 4 == 0 else None
        turns.append((user, assistant, tool))
    return turns


class OracleProvider:
    """Perfect analyzer for the labelled events. Receives the REAL prompt."""

    def __init__(self, fail_rate: float = 0.0, seed: int = 1):
        self.fail_rate = fail_rate
        self.rng = random.Random(seed)
        self.calls = 0

    def complete(self, prompt, api_key=None, json_mode=False):
        self.calls += 1
        if self.rng.random() < self.fail_rate:
            raise ProviderFailure("provider_unavailable")
        batch = json.loads(prompt.split("New items: ", 1)[1])
        ops = []
        for row in batch:
            match = re.fullmatch(r"u-(\d+)", row["id"])
            if match and int(match.group(1)) in EVENTS:
                for kind, key, current, transition, status in EVENTS[int(match.group(1))][2]:
                    ops.append({"op": kind, "key": key, "current": current or "",
                                "transition": transition or "", "status": status,
                                "evidence": [row["id"]]})
        text = json.dumps({"ops": ops})
        used_in, used_out = tokens(prompt), tokens(text)
        return ProviderResult(text, used_in, used_out, total_tokens=used_in + used_out)


def clone_store(store: ProgressMemoryStore) -> ProgressMemoryStore:
    copy = ProgressMemoryStore()
    for sid, mem in store._sessions.items():
        new = SessionMemory(
            entries=type(mem.entries)((k, replace(v)) for k, v in mem.entries.items()),
            seen=type(mem.seen)(mem.seen),
            calls=mem.calls, failed_at=mem.failed_at,
            analyzer_tokens=mem.analyzer_tokens, injected_tokens=mem.injected_tokens,
        )
        copy._sessions[sid] = new
    return copy


def mk(id_: str, role: str, content: str, step: int) -> ContextItem:
    return ContextItem(id=id_, role=role, content=content, step=step)


def window_for(history, fresh):
    room = max(WINDOW - 1 - len(fresh), 0)
    return [SYSTEM, *history[-room:], *fresh]


def has(term: str, text: str) -> bool:
    return re.search(rf"(?<![A-Za-z0-9]){re.escape(term)}(?![A-Za-z0-9])", text, re.I) is not None


def arms_for(window, history, fresh, store, sid, cfg, analyzer, clock):
    """Build the four prompts for one turn; maintains memory exactly like chat()."""
    full = [SYSTEM, *history, *fresh]
    optimized = optimize(window, settings(), AnalyzerBudget())
    d_items, telemetry = run_progress_memory(
        store=store, session_id=sid, items=window, prompt_items=optimized.items,
        current_tokens=optimized.after_tokens, cfg=cfg,
        analyzer_factory=lambda: analyzer, now=clock,
    )
    recent = [SYSTEM, *(history + fresh)[-RECENT:]]
    query = fresh[0].content
    active = [e for e in store.entries(sid)]
    chosen = retrieve(active, query, {i.id for i in recent}, cfg)
    c_items = list(recent)
    if chosen:
        c_items.insert(1, mk("progress-memory", "system", render_memory(chosen), 0))
    return {
        "A_full": full, "A_win": window, "B": optimized.items,
        "C": c_items, "D": d_items,
    }, telemetry, [e.key for e in chosen], [k for k in telemetry["retrieval"]["keys"]]


def simulate(cfg, analyzer, fail_clock=30.0, verbose=False):
    store = ProgressMemoryStore()
    sid = "eval"
    history: list[ContextItem] = []
    cumulative = Counter()
    skips = Counter()
    analyzer_tokens = 0
    inject_turns = 0
    for n, (user, assistant, tool) in enumerate(build_conversation(), start=1):
        fresh = [mk(f"u-{n}", "user", user, n)]
        if tool:
            fresh.append(mk(f"t-{n}", "tool", tool, n))
        window = window_for(history, fresh)
        prompts, tele, _, _ = arms_for(window, history, fresh, store, sid, cfg, analyzer, n * fail_clock)
        for arm, items in prompts.items():
            cumulative[arm] += tokens(context_items_prompt(items))
        a = tele["analysis"]
        analyzer_tokens += a["total_tokens"]
        skips[a["status"] if not a["attempted"] else ("attempted:" + a["status"])] += 1
        inject_turns += 1 if tele["retrieval"]["injected_entries"] else 0
        history += [*fresh, mk(f"a-{n}", "assistant", assistant, n)]
    # ---- probes on a clone so they do not alter the conversation memory ----
    probe_rows = []
    for probe in PROBES:
        pstore = clone_store(store)
        fresh = [mk(f"u-{TURNS + 1}", "user", probe.question, TURNS + 1)]
        window = window_for(history, fresh)
        prompts, tele, c_keys, d_keys = arms_for(window, history, fresh, pstore, sid, cfg, analyzer, 10_000.0)
        row = {"probe": probe.question, "arms": {}}
        for arm, items in prompts.items():
            text = context_items_prompt(items)
            got = all(has(t, text) for t in probe.expect)
            stale_present = any(has(t, text) for t in probe.stale)
            row["arms"][arm] = {
                "tokens": tokens(text), "recall": got,
                "stale_only": stale_present and not got,
                "stale_visible": stale_present and got,
            }
        row["retrieval_keys"] = d_keys
        row["expected_keys"] = list(probe.keys)
        probe_rows.append(row)
    final = store.entries(sid)
    mem = store.session(sid)
    return {
        "cumulative_main_input_tokens": dict(cumulative),
        "analyzer_tokens": analyzer_tokens,
        "analyzer_calls": mem.calls,
        "injected_tokens_total": mem.injected_tokens,
        "inject_turns": inject_turns,
        "skips": dict(skips),
        "memory_entries": [
            {"key": e.key, "current": e.current, "previous": e.previous, "status": e.status,
             "version": e.version, "tokens": e.tokens(), "evidence": e.evidence}
            for e in final
        ],
        "memory_tokens": sum(e.tokens() for e in final if e.status != "invalidated"),
        "raw_history_tokens": sum(tokens(i.content) for i in history),
        "probes": probe_rows,
    }


def summarize(name, res):
    arms = ["A_full", "A_win", "B", "C", "D"]
    n = len(res["probes"])
    out = [f"\n=== {name} ==="]
    out.append("cumulative MAIN-LLM input tokens over %d turns:" % TURNS)
    base = res["cumulative_main_input_tokens"]["A_full"]
    for arm in arms:
        v = res["cumulative_main_input_tokens"][arm]
        extra = res["analyzer_tokens"] if arm in ("C", "D") else 0
        out.append(f"  {arm:6} main={v:>9,}  +analyzer={extra:>7,}  total={v+extra:>9,}  vs A_full={100*(v+extra)/base:6.1f}%")
    out.append(f"analyzer calls={res['analyzer_calls']} tokens={res['analyzer_tokens']:,}  "
               f"memory entries={len(res['memory_entries'])} memory tokens={res['memory_tokens']}  "
               f"raw history tokens={res['raw_history_tokens']:,}")
    out.append(f"turns with injected memory={res['inject_turns']} injected tokens total={res['injected_tokens_total']}")
    out.append("probe answerability @ turn 110 (recall = needed facts present in prompt):")
    out.append("  " + "probe".ljust(48) + "".join(a.rjust(9) for a in arms))
    for row in res["probes"]:
        cells = "".join(
            ("ok" if row["arms"][a]["recall"] else ("STALE" if row["arms"][a]["stale_only"] else "miss")).rjust(9)
            for a in arms)
        out.append("  " + row["probe"][:46].ljust(48) + cells)
    for arm in arms:
        rec = sum(r["arms"][arm]["recall"] for r in res["probes"])
        stale = sum(r["arms"][arm]["stale_only"] for r in res["probes"])
        both = sum(r["arms"][arm]["stale_visible"] for r in res["probes"])
        tok = sum(r["arms"][arm]["tokens"] for r in res["probes"]) / n
        out.append(f"  {arm:6} recall {rec}/{n}  stale-only errors {stale}  stale+current both visible {both}  mean prompt tokens {tok:,.0f}")
    exp = [r for r in res["probes"] if r["expected_keys"]]
    hit = sum(set(r["expected_keys"]) <= set(r["retrieval_keys"]) for r in exp)
    fp = sum(bool(set(r["retrieval_keys"]) - set(r["expected_keys"])) for r in res["probes"])
    out.append(f"retrieval: expected-key hit {hit}/{len(exp)} ; probes with an unexpected key injected {fp}/{n}")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--analyzer", choices=["oracle", "ollama"], default="oracle")
    parser.add_argument("--ratios", default="0.25,0.5,0.75")
    parser.add_argument("--fail-rates", default="0,0.3,1.0")
    parser.add_argument("--show-memory", action="store_true")
    parser.add_argument("--noise-scale", type=int, default=1)
    args = parser.parse_args()
    global NOISE_SCALE
    NOISE_SCALE = max(1, args.noise_scale)
    results = {}
    base_cfg = ProgressMemoryConfig(enabled=True)
    if args.analyzer == "ollama":
        provider = OllamaProvider(settings(), "main")
        analyzer = LLMProgressAnalyzer(provider, json_mode=False)
        res = simulate(base_cfg, analyzer)
        results["ollama"] = res
        print(summarize("LIVE analyzer (Ollama via LLMProgressAnalyzer)", res))
    else:
        for ratio in [float(r) for r in args.ratios.split(",")]:
            cfg = replace(base_cfg, maintain_ratio=ratio)
            res = simulate(cfg, LLMProgressAnalyzer(OracleProvider()))
            results[f"oracle_ratio_{ratio}"] = res
            print(summarize(f"oracle analyzer, maintain_ratio={ratio}", res))
        for rate in [float(r) for r in args.fail_rates.split(",")]:
            res = simulate(base_cfg, LLMProgressAnalyzer(OracleProvider(fail_rate=rate)))
            results[f"oracle_fail_{rate}"] = res
            print(summarize(f"oracle analyzer, failure rate {rate}", res))
    if args.show_memory:
        key = next(iter(results))
        print(json.dumps(results[key]["memory_entries"], indent=2))
    out = Path(os.environ.get("TEMP", tempfile.gettempdir())) / "progress_memory_eval.json"
    out.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nwrote {out}")


if __name__ == "__main__":
    main()
