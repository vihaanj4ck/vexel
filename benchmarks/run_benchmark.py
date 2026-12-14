"""Offline robustness benchmark on synthetic traces: raw history vs Vexel's
stateless OpenAI-route pruning. A stress test of protection rules (pinned
constraints, errors, paths) on generated data; not a billing measurement.

    python benchmarks/run_benchmark.py            # Markdown summary
    python benchmarks/run_benchmark.py --json     # machine-readable

No network, no API keys. Uses vexel_cli.core.prune_messages with
epoch_token_threshold=500 and recency_tail=4 (the `vexel proxy` defaults).

Method
- Every trace is replayed as an agent loop: a request is sent after each user
  and tool message, carrying the whole history so far (raw) or its pruned form.
- Tokens use Vexel's own approximate counter (regex word/punctuation count),
  not a provider tokenizer, so absolute numbers are estimates; the raw-vs-Vexel
  comparison uses the same counter on both sides.
- Latency: wall time of prune_messages on a freshly JSON-decoded copy of the
  history for every request, caches carried across a trace's requests
  (the "ongoing conversation" case a proxy sees).
- Cost: Anthropic-style prefix caching is simulated. For each request the
  cached part is the longest common prefix (by whole message) with the
  previous request of the same trace, billed as a cache read (0.05x base
  input); the rest is a 5-minute cache write (1.25x). Pruning that rewrites
  earlier messages therefore pays for the cache it breaks.
- Constraint retention: share of the pinned constraint strings still present
  verbatim in the pruned history at the final request.
"""

from __future__ import annotations

import argparse
import json
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cli" / "src"))

from vexel_cli import core  # noqa: E402

EPOCH_THRESHOLD = 500
RECENCY_TAIL = 4
# Anthropic prompt-caching multipliers (Claude Sonnet 5.5 / Opus 5.5).
CACHE_READ = 0.05
CACHE_WRITE = 1.25  # 5-minute TTL


def msg_tokens(m: dict) -> int:
    n = core._content_tokens(m.get("content"))
    for call in m.get("tool_calls") or []:
        n += core._approx_tokens(json.dumps(call.get("function", {})))
    return n


def total_tokens(msgs: list[dict]) -> int:
    return sum(msg_tokens(m) for m in msgs)


def request_points(msgs: list[dict]) -> list[int]:
    return [i + 1 for i, m in enumerate(msgs) if m["role"] in ("user", "tool") and i > 0]


def billed(request: list[dict], previous: list[dict] | None) -> float:
    cached = 0
    if previous:
        for a, b in zip(previous, request):
            if a != b:
                break
            cached += msg_tokens(a)
    total = total_tokens(request)
    return cached * CACHE_READ + (total - cached) * CACHE_WRITE


def run_trace(trace: dict) -> dict:
    msgs = trace["messages"]
    for fn in (core._approx_tokens, core._redact, core._is_protected):
        fn.cache_clear()

    prev_raw = prev_vex = None
    cost_raw = cost_vex = 0.0
    latencies: list[float] = []
    final_pruned: list[dict] = []
    cache_safe_all = True
    for end in request_points(msgs):
        raw = msgs[:end]
        copy = json.loads(json.dumps(raw))  # what a proxy decodes per request
        t0 = time.perf_counter()
        result = core.prune_messages(copy, epoch_token_threshold=EPOCH_THRESHOLD, recency_tail=RECENCY_TAIL)
        latencies.append((time.perf_counter() - t0) * 1000)
        pruned = result["messages"]
        cache_safe_all &= result["cache_safe"]
        cost_raw += billed(raw, prev_raw)
        cost_vex += billed(pruned, prev_vex)
        prev_raw, prev_vex = raw, pruned
        final_pruned = pruned

    final_text = "\n".join(m["content"] for m in final_pruned if isinstance(m.get("content"), str))
    constraints = trace["pinned_constraints"]
    kept = sum(c in final_text for c in constraints)
    raw_final = total_tokens(msgs)
    vex_final = total_tokens(final_pruned)
    return {
        "name": trace["name"],
        "requests": len(latencies),
        "raw_tokens": raw_final,
        "vexel_tokens": vex_final,
        "reduction_pct": round((1 - vex_final / raw_final) * 100, 1),
        "constraints": len(constraints),
        "constraints_kept": kept,
        "cost_raw": round(cost_raw),
        "cost_vexel": round(cost_vex),
        "cost_saved_pct": round((1 - cost_vex / cost_raw) * 100, 1),
        "cache_safe": cache_safe_all,
        "latencies": latencies,
    }


def pct(values: list[float], q: float) -> float:
    s = sorted(values)
    return s[min(len(s) - 1, int(round(q * (len(s) - 1))))]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--json", action="store_true", help="print JSON instead of Markdown")
    args = ap.parse_args()

    files = sorted((ROOT / "traces").glob("*.json"))
    if not files:
        sys.exit("no traces found; run: python benchmarks/generate_traces.py")
    rows = [run_trace(json.loads(f.read_text(encoding="utf-8"))) for f in files]
    lat = [x for r in rows for x in r["latencies"]]

    raw = sum(r["raw_tokens"] for r in rows)
    vex = sum(r["vexel_tokens"] for r in rows)
    kept = sum(r["constraints_kept"] for r in rows)
    total_c = sum(r["constraints"] for r in rows)
    cr = sum(r["cost_raw"] for r in rows)
    cv = sum(r["cost_vexel"] for r in rows)
    summary = {
        "traces": len(rows),
        "requests": len(lat),
        "raw_tokens": raw,
        "vexel_tokens": vex,
        "reduction_pct": round((1 - vex / raw) * 100, 1),
        "latency_median_ms": round(statistics.median(lat), 3),
        "latency_p95_ms": round(pct(lat, 0.95), 3),
        "constraint_retention_pct": round(kept / total_c * 100, 1),
        "cost_raw": cr,
        "cost_vexel": cv,
        "cost_saved_pct": round((1 - cv / cr) * 100, 1),
    }

    if args.json:
        for r in rows:
            r.pop("latencies")
        print(json.dumps({"summary": summary, "traces": rows}, indent=2))
        return

    print("| Trace | Raw tokens | Vexel tokens | Reduction | Constraints kept | Cost raw | Cost Vexel | Cost saved |")
    print("|---|---:|---:|---:|---:|---:|---:|---:|")
    for r in rows:
        print(f"| {r['name']} | {r['raw_tokens']:,} | {r['vexel_tokens']:,} | {r['reduction_pct']}% | "
              f"{r['constraints_kept']}/{r['constraints']} | {r['cost_raw']:,} | {r['cost_vexel']:,} | {r['cost_saved_pct']}% |")
    print(f"| **All {summary['traces']} traces** | **{raw:,}** | **{vex:,}** | **{summary['reduction_pct']}%** | "
          f"**{summary['constraint_retention_pct']}%** | **{cr:,}** | **{cv:,}** | **{summary['cost_saved_pct']}%** |")
    print()
    print(f"Prune latency over {summary['requests']} requests (warm, ongoing conversations): "
          f"median {summary['latency_median_ms']} ms, p95 {summary['latency_p95_ms']} ms.")
    print(f"Cost is in base-input-token equivalents: cached prefix x{CACHE_READ}, the rest x{CACHE_WRITE} "
          f"(Anthropic 5-minute cache writes; epoch_token_threshold={EPOCH_THRESHOLD}, recency_tail={RECENCY_TAIL}, "
          "no offload). Synthetic traces: a robustness check, not a billing measurement.")


if __name__ == "__main__":
    main()
