"""Multi-turn coding-agent benchmark: Baseline (unpruned) vs Vexel.

    python benchmarks/run_agent_bench.py --mode dry-run          # offline, deterministic, CI-safe
    python benchmarks/run_agent_bench.py --mode live             # local Ollama, qwen2.5:7b
    python benchmarks/run_agent_bench.py --mode live --model gpt-oss:20b --final-only
    python benchmarks/run_agent_bench.py --mode live --base-url https://api.openai.com/v1 \\
        --api-key "$OPENAI_API_KEY" --model gpt-4o-mini

Tasks (`agent_tasks.py`) are scripted agent trajectories: the tool calls and
their noisy outputs are fixed, so every arm sees the same inputs. The agent's
history is kept in Anthropic /v1/messages form (as Claude Code sends it) and
converted to OpenAI chat format for the model.

Arms
  baseline            the full, unpruned history every request
  vexel-chat          pruned like `vexel proxy` /v1/chat/completions (v0.4: the
                      PrefixTracker replays every prefix it already sent and
                      prunes only newly appended tool output)
  vexel-messages      pruned like `vexel proxy` /v1/messages for Claude Code: a
                      cache_control breakpoint on the newest message, the proxy's
                      PrefixTracker replays every prefix it already sent and
                      prunes only the new tail
  stateless-messages  (dry-run only) the same traffic with prefix tracking off,
                      i.e. v0.2 behaviour: the breakpoint freezes everything
Vexel arms offload originals to a temporary directory unless --no-offload.

live     Real multi-turn completions against any OpenAI-compatible endpoint.
         After every tool output the model writes a short note (it goes into
         the history, as in an agent loop); then it answers a final question
         graded with exact regexes. A reply of `VEXEL_READ <path>` for an
         offload pointer gets the original back (an offload recovery).

dry-run  No model: notes are scripted and identical in every arm. Checks:
         1. evidence: each fact the answer needs is still in the final context
            of every Vexel arm, or recoverable byte-exact through a pointer;
         2. cache-prefix stability: vexel-messages never changes a message it
            already sent (0 prefix rewrites);
         3. pointers: every offload pointer reads back an original tool output.
         Exits 1 if a check fails.

Tokens use Vexel's approximate counter on every arm (live also reports the
server's prompt_tokens when available). "Cache-weighted cost" bills each
request as Anthropic would with a breakpoint on the newest message: the part
identical to the previous request is a cache read, the rest a cache write.
Multipliers are Anthropic's current ones for Claude Sonnet 5.5 and Opus 5.5:
cache read 0.05x base input, cache write 1.25x (5-minute TTL, the default
and the primary figure) or 2.0x (1-hour TTL, reported alongside). Dollar
figures use base input / output prices per MTok (PRICING) and include the
replies' output tokens, which are identical across arms in dry-run. The JSON
report goes to benchmarks/results/latest.json.

Failing commands (non-zero exit) carry `is_error: true` on their tool_result,
as Claude Code sends them. Since v0.4 Vexel trims such a block only when its
verbatim original was offloaded first, with a command-aware filter (pytest,
jest/vitest, cargo, tsc / npm builds) or an error-keeping trim that never
drops an error line, frame, assertion diff or file:line pointer; with
--no-offload they are sent untouched. (OpenAI chat messages have no error
flag; the vexel-chat arm treats output containing error lines the same way.)

Those numbers measure the conversation tail, which is all Vexel touches. A
real Claude Code request also carries a fixed system prompt + tool
definitions (about FIXED_PREFIX_TOKENS = 15,000 tokens) that no arm can prune
and that is cached after the first request. The "fixed-prefix projection"
adds that prefix to every arm: P tokens per request, billed as one cache
write (P x 1.25, or P x 2.0 at 1 hour) on a task's first request and a cache
read (P x 0.05) on each later one. It is computed, not measured; short
sessions save much less net than the tail figures, and the gap closes as
sessions grow.

Evidence facts are reported as "visible" (still in the final context the
model reads) or "via pointer" (elided from the context, recoverable
byte-exact only if the model follows an offload pointer).
"""

from __future__ import annotations

import argparse
import copy
import datetime as dt
import json
import os
import re
import statistics
import sys
import tempfile
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Callable

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT.parent / "cli" / "src"))
sys.path.insert(0, str(ROOT))

from agent_tasks import TASKS, Task  # noqa: E402
from vexel_cli import core  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402
from vexel_cli.proxy import DEFAULT_EPOCH_THRESHOLD, RECENCY_TAIL  # noqa: E402

SCHEMA_VERSION = 2  # v2: 1-hour write tier, output tokens, per-model dollar figures
DEFAULT_OUTPUT = ROOT / "results" / "latest.json"
DEFAULT_OFFLOAD_DIR = Path(tempfile.gettempdir()) / "vexel-agent-bench" / "offload"
DEFAULT_BASE_URL = "http://localhost:11434/v1"
DEFAULT_MODEL = "qwen2.5:7b"
# Anthropic prompt-caching multipliers of base input price (Claude Sonnet 5.5 / Opus 5.5).
CACHE_READ = 0.05
CACHE_WRITE = 1.25  # 5-minute TTL (default): the primary figure
CACHE_WRITE_1H = 2.00  # 1-hour TTL
# Anthropic first-party list prices, USD per million tokens (checked 2026-12).
PRICING = {
    "claude-sonnet-5-5": {"label": "Sonnet 5.5", "input": 2.00, "output": 10.00},
    "claude-opus-5-5": {"label": "Opus 5.5", "input": 4.00, "output": 20.00},
}
# Claude Code's system prompt + tool definitions: a fixed, cached prefix that
# Vexel never prunes. Used only for the computed projection.
FIXED_PREFIX_TOKENS = 15_000
MAX_RECOVERIES = 2
MAX_TOOL_REFUSALS = 2
TOOLS_UNAVAILABLE = "Tool calls are unavailable now. Answer directly from the conversation so far."

BASELINE = "baseline"
VEXEL_CHAT = "vexel-chat"
VEXEL_MESSAGES = "vexel-messages"
STATELESS_MESSAGES = "stateless-messages"
LIVE_ARMS = (BASELINE, VEXEL_CHAT, VEXEL_MESSAGES)
DRY_ARMS = (BASELINE, VEXEL_CHAT, VEXEL_MESSAGES, STATELESS_MESSAGES)

SYSTEM_PROMPT = (
    "You are an autonomous coding agent working in a local repository. You see the tool calls you made "
    "and their outputs. Keep intermediate notes to one or two sentences. Some large tool outputs may be "
    "replaced by, or end with, a line like `[Vexel offloaded N tokens -> PATH]`; if you need that original, "
    "reply with only `VEXEL_READ PATH` and it will be provided. When asked a final question, answer it "
    "directly in the requested format, without calling tools."
)
TOOLS = [
    {"type": "function", "function": {"name": name, "description": desc, "parameters": {
        "type": "object", "properties": {k: {"type": "string"} for k in props}}}}
    for name, desc, props in (
        ("run", "Run a shell command", ("cmd",)),
        ("read_file", "Read a file", ("path",)),
        ("grep", "Search files", ("pattern", "path")),
        ("ls", "List files", ("path",)),
    )
]
_READ_REQUEST = re.compile(r"VEXEL_READ\s+(.+?)\s*$", re.M)
EPHEMERAL = {"type": "ephemeral"}

ReplyFn = Callable[[list[dict]], tuple[str, dict]]


# ---- format conversion & token accounting ---------------------------------


def _block_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(b["text"] for b in content if isinstance(b, dict) and isinstance(b.get("text"), str))
    return ""


def to_chat(system: str, messages: list[dict]) -> list[dict]:
    """Anthropic messages -> OpenAI chat messages (one-to-one per message, so
    an unchanged Anthropic prefix is an unchanged chat prefix)."""
    chat: list[dict] = [{"role": "system", "content": system}]
    for msg in messages:
        blocks = msg["content"] if isinstance(msg["content"], list) else [{"type": "text", "text": msg["content"]}]
        text = "\n".join(b["text"] for b in blocks if b.get("type") == "text")
        if msg["role"] == "assistant":
            calls = [{"id": b["id"], "type": "function",
                      "function": {"name": b["name"], "arguments": json.dumps(b["input"])}}
                     for b in blocks if b.get("type") == "tool_use"]
            chat.append({"role": "assistant", "content": text or None, **({"tool_calls": calls} if calls else {})})
            continue
        for b in blocks:
            if b.get("type") == "tool_result":
                chat.append({"role": "tool", "tool_call_id": b["tool_use_id"], "content": _block_text(b["content"])})
        if text:
            chat.append({"role": "user", "content": text})
    return chat


def chat_tokens(messages: list[dict]) -> list[int]:
    out = []
    for m in messages:
        n = core._content_tokens(m.get("content"))
        for call in m.get("tool_calls") or []:
            n += core._approx_tokens(json.dumps(call.get("function", {})))
        out.append(n)
    return out


def _pct(before: float, after: float) -> float:
    return round((1 - after / before) * 100, 1) if before else 0.0


# ---- offload helpers ----------------------------------------------------------


def recover(request: str, offload: Offloader | None) -> str | None:
    """Original text for a `VEXEL_READ <path>` request, read only from inside
    the offload directory (the model never gets to name an arbitrary file)."""
    if offload is None:
        return None
    path = Path(request.strip().strip("`'\"[]"))
    try:
        path.resolve().relative_to(offload.directory.resolve())
    except (ValueError, OSError):
        return None
    return path.read_bytes().decode("utf-8", errors="replace") if path.is_file() else None


def _view_text(chat: list[dict]) -> str:
    return "\n".join(m["content"] for m in chat if isinstance(m.get("content"), str))


def verify_pointers(text: str, originals: set[str]) -> tuple[int, int]:
    """(pointers found, pointers that read back an exact original)."""
    pointers = find_pointers(text)
    return len(pointers), sum(read_pointer(p) in originals for p in pointers)


def evidence_status(task: Task, text: str) -> dict[str, str]:
    """Each evidence string: 'present', 'recoverable' (via a pointer) or 'lost'."""
    recovered = [read_pointer(p) or "" for p in find_pointers(text)]
    status = {}
    for needle in task.evidence:
        if needle in text:
            status[needle] = "present"
        elif any(needle in original for original in recovered):
            status[needle] = "recoverable"
        else:
            status[needle] = "lost"
    return status


# ---- one arm of one task --------------------------------------------------------


class Arm:
    """Turns the raw (Anthropic-format) history into what one arm sends."""

    def __init__(self, name: str, offload: Offloader | None) -> None:
        self.name = name
        self.offload = offload if name != BASELINE else None
        self.tracker = PrefixTracker() if name in (VEXEL_MESSAGES, VEXEL_CHAT) else None

    def view(self, system: str, raw: list[dict]) -> tuple[list[dict], float, int]:
        """(chat messages to send, prune ms, blocks offloaded this request)."""
        decoded = json.loads(json.dumps(raw))  # what a proxy decodes per request
        if self.name == BASELINE:
            return to_chat(system, decoded), 0.0, 0
        if self.name == VEXEL_CHAT:
            chat = to_chat(system, decoded)
            t0 = time.perf_counter()
            assert self.tracker is not None
            result = self.tracker.prune_chat(chat, offload=self.offload)  # as the v0.4 proxy does
            return result["messages"], (time.perf_counter() - t0) * 1000, result["offloaded_blocks"]
        # Claude Code traffic: the breakpoint sits on the newest block.
        decoded[-1]["content"][-1]["cache_control"] = dict(EPHEMERAL)
        body = {"system": [{"type": "text", "text": system, "cache_control": dict(EPHEMERAL)}],
                "messages": decoded}
        options = {"epoch_token_threshold": DEFAULT_EPOCH_THRESHOLD, "recency_tail": RECENCY_TAIL,
                   "offload": self.offload}
        t0 = time.perf_counter()
        if self.tracker is not None:
            result = self.tracker.prune(body, **options)
        else:
            result = core.prune_anthropic(body, **options)
        elapsed = (time.perf_counter() - t0) * 1000
        return to_chat(system, result["messages"]), elapsed, result["offloaded_blocks"]


def run_arm(task: Task, arm: Arm, reply: ReplyFn, *, final_only: bool = False) -> dict[str, Any]:
    """Drive one task as an agent loop. A request goes through the arm after
    the task prompt, after every tool output (the reply becomes the agent's
    note) and for the final question. With `final_only` the intermediate
    requests are still built and counted (a proxy would see them) but answered
    with a fixed note instead of a model call."""
    raw: list[dict] = [{"role": "user", "content": [{"type": "text", "text": task.prompt}]}]
    stats: dict[str, Any] = {"requests": 0, "input_tokens": 0, "server_tokens": 0, "server_usage": True,
                             "cost": 0.0, "cost_1h": 0.0, "output_tokens": 0, "prefix_rewrites": 0,
                             "prune_ms": [], "offloaded_blocks": 0, "recoveries": 0}
    previous: list[dict] = []

    def send(use_model: bool = True) -> str:
        nonlocal previous
        for attempt in range(MAX_RECOVERIES + 1):
            chat, prune_ms, offloaded = arm.view(SYSTEM_PROMPT, raw)
            sizes = chat_tokens(chat)
            cached = 0
            for i, (old, new) in enumerate(zip(previous, chat)):
                if old != new:
                    break
                cached += sizes[i]
            if previous and chat[: len(previous)] != previous:
                stats["prefix_rewrites"] += 1
            stats["cost"] += cached * CACHE_READ + (sum(sizes) - cached) * CACHE_WRITE
            stats["cost_1h"] += cached * CACHE_READ + (sum(sizes) - cached) * CACHE_WRITE_1H
            stats["requests"] += 1
            stats["input_tokens"] += sum(sizes)
            stats["offloaded_blocks"] += offloaded
            if arm.name != BASELINE:
                stats["prune_ms"].append(prune_ms)
            previous = chat
            text, usage = reply(chat) if use_model else (f"Step {stats['requests'] - 1}: reviewed.", {})
            stats["output_tokens"] += core._approx_tokens(text or "")
            if isinstance(usage.get("prompt_tokens"), int):
                stats["server_tokens"] += usage["prompt_tokens"]
            else:
                stats["server_usage"] = False
            match = _READ_REQUEST.search(text or "")
            original = recover(match.group(1), arm.offload) if match and attempt < MAX_RECOVERIES else None
            if original is None:
                return text or ""
            raw.append({"role": "assistant", "content": [{"type": "text", "text": text}]})
            raw.append({"role": "user", "content": [
                {"type": "text", "text": f"Contents of {match.group(1).strip()}:\n{original}"}]})
            stats["recoveries"] += 1
        return ""

    # Like a real agent session, the first request is the bare task prompt.
    note = send(use_model=not final_only)
    for i, step in enumerate(task.steps):
        head = [{"type": "text", "text": note}] if note else []
        if step.tool is None:
            raw.append({"role": "assistant", "content": head or [{"type": "text", "text": "Okay."}]})
            raw.append({"role": "user", "content": [{"type": "text", "text": step.text}]})
        else:
            tool_id = f"toolu_{i:02d}"
            raw.append({"role": "assistant", "content": head + [
                {"type": "tool_use", "id": tool_id, "name": step.tool, "input": step.args}]})
            result: dict[str, Any] = {"type": "tool_result", "tool_use_id": tool_id, "content": step.output}
            if step.is_error:
                result["is_error"] = True  # as Claude Code sends a failing command
            raw.append({"role": "user", "content": [result]})
        note = send(use_model=not final_only)

    raw.append({"role": "assistant", "content": [{"type": "text", "text": note or "Okay."}]})
    raw.append({"role": "user", "content": [{"type": "text", "text": task.question}]})
    stats["answer"] = send()
    stats["final_view"] = previous
    return stats


# ---- live model -------------------------------------------------------------------


def make_live_reply(base_url: str, api_key: str, model: str, *, max_tokens: int, timeout: float,
                    send_tools: bool) -> ReplyFn:
    url = base_url.rstrip("/") + "/chat/completions"

    def complete(messages: list[dict]) -> dict:
        payload: dict[str, Any] = {"model": model, "messages": messages, "temperature": 0, "seed": 7,
                                   "max_tokens": max_tokens, "stream": False}
        if send_tools:
            payload.update(tools=TOOLS, tool_choice="none")
        request = urllib.request.Request(url, data=json.dumps(payload).encode("utf-8"), method="POST",
                                         headers={"Content-Type": "application/json",
                                                  "Authorization": f"Bearer {api_key}"})
        try:
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:300]
            raise RuntimeError(f"{url} returned HTTP {exc.code}: {detail}") from None
        except (urllib.error.URLError, TimeoutError, OSError, ValueError) as exc:
            raise RuntimeError(f"could not get a completion from {url}: {exc}") from None

    def reply(messages: list[dict]) -> tuple[str, dict]:
        """The model's text. Some servers (Ollama) ignore tool_choice="none";
        a tool call gets a tool result saying tools are unavailable and the
        model is asked again, as an agent loop would. prompt_tokens are summed."""
        convo = list(messages)
        prompt_tokens: int | None = 0
        for _ in range(MAX_TOOL_REFUSALS + 1):
            data = complete(convo)
            usage = data.get("usage") or {}
            if prompt_tokens is not None and isinstance(usage.get("prompt_tokens"), int):
                prompt_tokens += usage["prompt_tokens"]
            else:
                prompt_tokens = None
            message = (data.get("choices") or [{}])[0].get("message") or {}
            calls = message.get("tool_calls") or []
            if message.get("content") or not calls:
                break
            convo.append({"role": "assistant", "content": None, "tool_calls": calls})
            convo += [{"role": "tool", "tool_call_id": c.get("id", ""), "content": TOOLS_UNAVAILABLE} for c in calls]
        return message.get("content") or "", ({"prompt_tokens": prompt_tokens} if prompt_tokens is not None else {})

    return reply


def grade(task: Task, answer: str) -> bool:
    return all(re.search(p, answer or "", re.I) for p in task.answer_patterns)


def _scripted_reply(messages: list[dict]) -> tuple[str, dict]:
    """Dry-run stand-in for the model: a fixed note, identical in every arm."""
    return "Noted; continuing with the next step.", {}


# ---- running & reporting ------------------------------------------------------------


def run(tasks: list[Task], arms: tuple[str, ...], offload: Offloader | None, reply: ReplyFn, *,
        live: bool, final_only: bool = False, progress: Callable[[str], None] = lambda _: None) -> list[dict]:
    rows: list[dict] = []
    for task in tasks:
        originals = {s.output for s in task.steps if s.tool}
        results: dict[str, dict] = {}
        for name in arms:
            progress(f"  {task.name}: {name} ...")
            results[name] = run_arm(task, Arm(name, offload), reply, final_only=final_only)
        base = results[BASELINE]
        server = live and all(r["server_usage"] for r in results.values())
        row: dict[str, Any] = {"task": task.name, "token_source": "server" if server else "approx", "arms": {}}
        for name, r in results.items():
            text = _view_text(r["final_view"])
            found, verified = verify_pointers(text, originals)
            evidence = evidence_status(task, text)
            tokens = r["server_tokens"] if server else r["input_tokens"]
            base_tokens = base["server_tokens"] if server else base["input_tokens"]
            entry: dict[str, Any] = {
                "requests": r["requests"],
                "input_tokens": tokens,
                "input_tokens_approx": r["input_tokens"],
                "token_reduction_pct": _pct(base_tokens, tokens),
                "cache_weighted_cost": round(r["cost"]),
                "cost_reduction_pct": _pct(base["cost"], r["cost"]),
                "cache_weighted_cost_1h": round(r["cost_1h"]),
                "cost_reduction_pct_1h": _pct(base["cost_1h"], r["cost_1h"]),
                "output_tokens": r["output_tokens"],
                "prefix_rewrites": r["prefix_rewrites"],
                "median_prune_latency_ms": round(statistics.median(r["prune_ms"]), 3) if r["prune_ms"] else 0.0,
                "offloaded_blocks": r["offloaded_blocks"],
                "offload_recoveries": r["recoveries"],
                "pointers_found": found,
                "pointers_verified": verified,
                "evidence": evidence,
                "evidence_retained": all(v != "lost" for v in evidence.values()),
                "evidence_visible": sum(v == "present" for v in evidence.values()),
                "evidence_via_pointer": sum(v == "recoverable" for v in evidence.values()),
                "evidence_total": len(evidence),
            }
            if live:
                entry["pass"] = grade(task, r["answer"])
                entry["answer"] = r["answer"]
            row["arms"][name] = entry
        rows.append(row)
    return rows


def with_fixed_prefix(entry: dict, prefix: int = FIXED_PREFIX_TOKENS, *, one_hour: bool = False) -> tuple[int, float]:
    """(input tokens, cache-weighted cost) of one task's arm once an unprunable,
    cached prefix of `prefix` tokens rides on every request: written once on
    the first request, read from cache on each later one. `one_hour`: the
    1-hour cache-write tier (2.0x) instead of the 5-minute one (1.25x)."""
    n = entry["requests"]
    tokens = entry["input_tokens"] + prefix * n
    write, key = (CACHE_WRITE_1H, "cache_weighted_cost_1h") if one_hour else (CACHE_WRITE, "cache_weighted_cost")
    cost = entry[key] + (prefix * write + prefix * CACHE_READ * (n - 1) if n else 0)
    return tokens, cost


def usd(cost_units: float, output_tokens: int, model: str) -> float:
    """Dollars for cache-weighted input units (multiples of base input) plus output."""
    price = PRICING[model]
    return (cost_units * price["input"] + output_tokens * price["output"]) / 1_000_000


def summarize(rows: list[dict], arms: tuple[str, ...], *, live: bool) -> dict[str, Any]:
    per_arm: dict[str, dict] = {}
    base_tokens = sum(r["arms"][BASELINE]["input_tokens"] for r in rows)
    base_cost = sum(r["arms"][BASELINE]["cache_weighted_cost"] for r in rows)
    base_cost_1h = sum(r["arms"][BASELINE]["cache_weighted_cost_1h"] for r in rows)
    base_fixed = [with_fixed_prefix(r["arms"][BASELINE]) for r in rows]
    base_fixed_tokens = sum(t for t, _ in base_fixed)
    base_fixed_cost = sum(c for _, c in base_fixed)
    base_fixed_cost_1h = sum(with_fixed_prefix(r["arms"][BASELINE], one_hour=True)[1] for r in rows)
    base_output = sum(r["arms"][BASELINE]["output_tokens"] for r in rows)
    for name in arms:
        entries = [r["arms"][name] for r in rows]
        tokens = sum(e["input_tokens"] for e in entries)
        cost = sum(e["cache_weighted_cost"] for e in entries)
        cost_1h = sum(e["cache_weighted_cost_1h"] for e in entries)
        output = sum(e["output_tokens"] for e in entries)
        latencies = [e["median_prune_latency_ms"] for e in entries if name != BASELINE]
        summary: dict[str, Any] = {
            "input_tokens": tokens,
            "output_tokens": output,
            "token_reduction_pct": _pct(base_tokens, tokens),
            "cache_weighted_cost": cost,
            "cost_reduction_pct": _pct(base_cost, cost),
            "cache_weighted_cost_1h": cost_1h,
            "cost_reduction_pct_1h": _pct(base_cost_1h, cost_1h),
            "prefix_rewrites": sum(e["prefix_rewrites"] for e in entries),
            "median_prune_latency_ms": round(statistics.median(latencies), 3) if latencies else 0.0,
            "offload_recovery_count": sum(e["offload_recoveries"] for e in entries),
            "pointers_verified": f"{sum(e['pointers_verified'] for e in entries)}/{sum(e['pointers_found'] for e in entries)}",
            "evidence_retained": sum(e["evidence_retained"] for e in entries),
            "evidence_facts": sum(e["evidence_total"] for e in entries),
            "evidence_visible": sum(e["evidence_visible"] for e in entries),
            "evidence_via_pointer": sum(e["evidence_via_pointer"] for e in entries),
        }
        fixed = [with_fixed_prefix(e) for e in entries]
        fixed_tokens = sum(t for t, _ in fixed)
        fixed_cost = sum(c for _, c in fixed)
        fixed_cost_1h = sum(with_fixed_prefix(e, one_hour=True)[1] for e in entries)
        summary["fixed_prefix_projection"] = {
            "prefix_tokens": FIXED_PREFIX_TOKENS,
            "input_tokens": fixed_tokens,
            "token_reduction_pct": _pct(base_fixed_tokens, fixed_tokens),
            "cache_weighted_cost": round(fixed_cost),
            "cost_reduction_pct": _pct(base_fixed_cost, fixed_cost),
            "cache_weighted_cost_1h": round(fixed_cost_1h),
            "cost_reduction_pct_1h": _pct(base_fixed_cost_1h, fixed_cost_1h),
        }
        # API-equivalent dollars for the whole suite, fixed prefix + output included.
        summary["usd"] = {}
        for model in PRICING:
            five, hour = usd(fixed_cost, output, model), usd(fixed_cost_1h, output, model)
            base5, base1 = usd(base_fixed_cost, base_output, model), usd(base_fixed_cost_1h, base_output, model)
            summary["usd"][model] = {
                "usd_5m": round(five, 4), "reduction_pct_5m": _pct(base5, five),
                "usd_1h": round(hour, 4), "reduction_pct_1h": _pct(base1, hour),
            }
        if live:
            summary["pass_rate"] = round(sum(e["pass"] for e in entries) / len(entries) * 100, 1)
        per_arm[name] = summary
    result: dict[str, Any] = {"tasks": len(rows), "arms": per_arm}
    if live:
        result["token_source"] = "server" if all(r["token_source"] == "server" for r in rows) else "approx"
    else:
        vexel = [a for a in arms if a.startswith("vexel")]
        checks = {
            "evidence_retained": all(r["arms"][a]["evidence_retained"] for r in rows for a in vexel),
            "prefix_stable": all(per_arm.get(a, {}).get("prefix_rewrites", 0) == 0
                                 for a in (VEXEL_MESSAGES, VEXEL_CHAT)),
            "pointers_ok": all(r["arms"][a]["pointers_verified"] == r["arms"][a]["pointers_found"]
                               for r in rows for a in arms),
        }
        result["checks"] = checks
        result["checks_passed"] = all(checks.values())
    return result


def _delta(reduction_pct: float) -> str:
    return "±0%" if not reduction_pct else f"{-reduction_pct:+}%"


def markdown(rows: list[dict], summary: dict, arms: tuple[str, ...], *, live: bool) -> str:
    first = "Pass" if live else "Evidence"
    out = [f"| Task | Arm | {first} | Requests | Input tokens | Reduction | Cache-weighted cost | Prefix rewrites "
           "| Median prune ms | Offloaded | Recoveries |",
           "|---|---|:-:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        for name in arms:
            e = r["arms"][name]
            ok = e["pass"] if live else e["evidence_retained"]
            out.append(f"| {r['task']} | {name} | {'pass' if ok else 'FAIL'} | {e['requests']} | "
                       f"{e['input_tokens']:,} | {e['token_reduction_pct']}% | {e['cache_weighted_cost']:,} "
                       f"({_delta(e['cost_reduction_pct'])}) | {e['prefix_rewrites']} | "
                       f"{e['median_prune_latency_ms'] if name != BASELINE else '-'} | {e['offloaded_blocks']} | "
                       f"{e['offload_recoveries']} |")
    out += ["", f"**All {summary['tasks']} tasks**", "",
            f"| Arm | {'Pass rate' if live else 'Evidence retained'} | Input tokens | Reduction | "
            "Cache-weighted cost (5-min writes) | (1-hour writes) | Prefix rewrites | Median prune ms | "
            "Offload recoveries | Pointers verified |",
            "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for name in arms:
        s = summary["arms"][name]
        rate = f"{s['pass_rate']}%" if live else f"{s['evidence_retained']}/{summary['tasks']}"
        out.append(f"| {name} | {rate} | {s['input_tokens']:,} | {s['token_reduction_pct']}% | "
                   f"{s['cache_weighted_cost']:,} ({_delta(s['cost_reduction_pct'])}) | "
                   f"{s['cache_weighted_cost_1h']:,} ({_delta(s['cost_reduction_pct_1h'])}) | {s['prefix_rewrites']} | "
                   f"{s['median_prune_latency_ms'] if name != BASELINE else '-'} | {s['offload_recovery_count']} | "
                   f"{s['pointers_verified']} |")
    out += ["", f"**Evidence and fixed-prefix projection** (computed: + {FIXED_PREFIX_TOKENS:,} unprunable, "
            "cached system+tools tokens per request, as Claude Code sends)", "",
            "| Arm | Facts visible | Facts via pointer only | Tail reduction | Tail cost | "
            "Net reduction with prefix | Net cost with prefix |",
            "|---|---:|---:|---:|---:|---:|---:|"]
    for name in arms:
        s = summary["arms"][name]
        f = s["fixed_prefix_projection"]
        out.append(f"| {name} | {s['evidence_visible']}/{s['evidence_facts']} | {s['evidence_via_pointer']} | "
                   f"{s['token_reduction_pct']}% | {_delta(s['cost_reduction_pct'])} | "
                   f"{f['token_reduction_pct']}% | {_delta(f['cost_reduction_pct'])} |")
    labels = [(m, p["label"]) for m, p in PRICING.items()]
    out += ["", "**API-equivalent dollars, all tasks** (computed: fixed prefix + output tokens included; "
            + ", ".join(f"{p['label']} ${p['input']:g} / ${p['output']:g} per MTok in / out" for p in PRICING.values())
            + ")", "",
            "| Arm | " + " | ".join(f"{label} (5-min writes) | {label} (1-hour writes)" for _, label in labels) + " |",
            "|---|" + "---:|" * (2 * len(labels))]
    for name in arms:
        cells = []
        for model, _ in labels:
            d = summary["arms"][name]["usd"][model]
            cells += [f"${d['usd_5m']:.4f} ({_delta(d['reduction_pct_5m'])})",
                      f"${d['usd_1h']:.4f} ({_delta(d['reduction_pct_1h'])})"]
        out.append(f"| {name} | " + " | ".join(cells) + " |")
    out.append("")
    pricing = (f"Cache multipliers (Sonnet 5.5 / Opus 5.5): reads x{CACHE_READ}, writes x{CACHE_WRITE} (5-minute TTL) "
               f"or x{CACHE_WRITE_1H} (1-hour TTL).")
    if live:
        source = "server-reported prompt_tokens" if summary["token_source"] == "server" else "Vexel's approximate counter"
        out.append(f"Input tokens: {source}. {pricing} Cost columns use the approximate counter.")
    else:
        checks = ", ".join(f"{k}={'ok' if v else 'FAIL'}" for k, v in summary["checks"].items())
        out.append(f"Checks: {checks}. {pricing}")
    return "\n".join(out)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", choices=["dry-run", "live"], default="dry-run")
    ap.add_argument("--base-url", default=os.environ.get("VEXEL_BENCH_BASE_URL", DEFAULT_BASE_URL),
                    help=f"OpenAI-compatible base URL including /v1 (default: {DEFAULT_BASE_URL}, local Ollama)")
    ap.add_argument("--api-key", default=os.environ.get("VEXEL_BENCH_API_KEY", "ollama"),
                    help="Sent as a Bearer token (default: $VEXEL_BENCH_API_KEY or 'ollama')")
    ap.add_argument("--model", default=os.environ.get("VEXEL_BENCH_MODEL", DEFAULT_MODEL),
                    help=f"Model name (default: {DEFAULT_MODEL})")
    ap.add_argument("--tasks", default="", help="Comma-separated task names (default: all)")
    ap.add_argument("--arms", default="", help=f"Comma-separated arms (default: all; baseline is always run)")
    ap.add_argument("--offload-dir", default=None,
                    help=f"Where Vexel arms offload originals (default: {DEFAULT_OFFLOAD_DIR})")
    ap.add_argument("--no-offload", action="store_true", help="Run Vexel arms without offloading")
    ap.add_argument("--final-only", action="store_true",
                    help="live: only the final question goes to the model; earlier turns still run through each "
                         "arm with a fixed note as the reply (much faster; tokens use the approximate counter)")
    ap.add_argument("--no-tools-param", action="store_true",
                    help="live: do not send tool definitions (for servers that reject tools / tool_choice)")
    ap.add_argument("--max-tokens", type=int, default=512)
    ap.add_argument("--timeout", type=float, default=300.0, help="live: seconds per completion")
    ap.add_argument("--output", default=str(DEFAULT_OUTPUT), help=f"JSON report path (default: {DEFAULT_OUTPUT})")
    ap.add_argument("--json", action="store_true", help="Print the JSON report instead of Markdown tables")
    args = ap.parse_args(argv)

    live = args.mode == "live"
    tasks = [t for t in TASKS if not args.tasks or t.name in args.tasks.split(",")]
    if not tasks:
        ap.error(f"no task matches --tasks {args.tasks!r}; known: {', '.join(t.name for t in TASKS)}")
    available = LIVE_ARMS if live else DRY_ARMS
    wanted = [a for a in args.arms.split(",") if a] if args.arms else list(available)
    unknown = [a for a in wanted if a not in available]
    if unknown:
        ap.error(f"unknown arm(s) {', '.join(unknown)}; {args.mode} arms: {', '.join(available)}")
    arms = tuple(a for a in available if a == BASELINE or a in wanted)

    # A fixed default directory: pointers embed the path, so a stable path keeps
    # token counts identical run to run (files are content-addressed, reuse is safe).
    offload = None if args.no_offload else Offloader(args.offload_dir or DEFAULT_OFFLOAD_DIR)
    config: dict[str, Any] = {}
    if live:
        reply = make_live_reply(args.base_url, args.api_key, args.model, max_tokens=args.max_tokens,
                                timeout=args.timeout, send_tools=not args.no_tools_param)
        config = {"base_url": args.base_url, "model": args.model, "final_only": args.final_only,
                  "tools_param": not args.no_tools_param, "max_tokens": args.max_tokens}
        print(f"live benchmark: {args.model} @ {args.base_url}, {len(tasks)} tasks x {len(arms)} arms",
              file=sys.stderr)
        try:
            rows = run(tasks, arms, offload, reply, live=True, final_only=args.final_only,
                       progress=lambda line: print(line, file=sys.stderr, flush=True))
        except RuntimeError as exc:
            print(f"error: {exc}", file=sys.stderr)
            return 2
    else:
        rows = run(tasks, arms, offload, _scripted_reply, live=False)
    summary = summarize(rows, arms, live=live)

    from vexel_cli import __version__

    report = {
        "schema_version": SCHEMA_VERSION,
        "benchmark": "vexel-agent-bench",
        "mode": args.mode,
        "generated_at": dt.datetime.now(dt.timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z"),
        "vexel_cli_version": __version__,
        "config": {
            "arms": list(arms),
            "tasks": [t.name for t in tasks],
            "epoch_threshold": DEFAULT_EPOCH_THRESHOLD,
            "recency_tail": RECENCY_TAIL,
            "offload": offload is not None,
            "cache_read_multiplier": CACHE_READ,
            "cache_write_multiplier": CACHE_WRITE,
            "cache_write_multiplier_1h": CACHE_WRITE_1H,
            "pricing_usd_per_mtok": PRICING,
            "failing_commands_marked_is_error": True,
            "fixed_prefix_tokens": FIXED_PREFIX_TOKENS,
            **config,
        },
        "summary": summary,
        "tasks": rows,
    }
    output = Path(args.output)
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    if args.json:
        print(json.dumps(report, indent=2, ensure_ascii=False))
    else:
        print(markdown(rows, summary, arms, live=live))
        print(f"\nReport: {output}")
    return 0 if live or summary["checks_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
