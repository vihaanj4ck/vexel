#!/usr/bin/env python3
"""Long multi-turn soak test for Vexel against a local Ollama (no cloud calls).

Live mode drives the running FastAPI backend (POST /v1/sessions, then
POST /v1/chat/completions with provider="ollama"). The API is stateless: the
caller sends the full item list each turn (max 80 items), so this script keeps
the history itself and carries forward the *pruned* items (computed in-process
with the same deterministic optimizer the server runs), re-pinning the turn-1
constraints and windowing to the API's 80-item limit.

`--dry-pruner-only` runs the same loop fully in-process with canned assistant
replies and never touches the network.

`--mode proxy` sends realistic OpenAI-protocol agent conversations (system +
user + assistant tool_calls + verbose tool outputs) through `vexel proxy`
(default http://127.0.0.1:4000), which forwards to local Ollama:

    vexel proxy --target http://localhost:11434/v1 --epoch-threshold 500

Like a real agent client, it resends the FULL raw history each turn (no window,
no carry-forward), so the measured reduction is purely the proxy pruner's.
The proxy only logs to its own stderr, so live telemetry is computed with a
replica of the proxy's pruning call (same function, same epoch threshold: pass
the value you gave the proxy via --epoch-threshold). `--mode proxy
--dry-pruner-only` instead mounts the real proxy ASGI app in-process with a
mock upstream and measures the bytes it actually forwards. No network.

Server-side notes for the default (backend) mode (this script changes nothing there):
  * `--model` must be allowed by the server: either OLLAMA_LLM_MODEL=<model> or
    VEXEL_OLLAMA_ALLOWED_MODELS=<model> in the backend env, else HTTP 422.
  * Ollama's default context is small; start Ollama with
    OLLAMA_CONTEXT_LENGTH=32768 or the prompt is silently truncated.
  * Start the backend with MAIN_LLM_PROVIDER=ollama. Set
    VEXEL_EPOCH_TOKEN_THRESHOLD (e.g. 4000) to exercise epoch compaction; the
    dry run reads the same env var.
"""
from __future__ import annotations

import argparse
import warnings

warnings.filterwarnings("ignore", message=".*httpx.*starlette.testclient.*")
import json
import random
import re
import statistics
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

try:
    from backend.optimizer import AnalyzerBudget, optimize, tokens as count_tokens
    from backend.config import settings
    from backend.models import ContextItem
    _HAVE_BACKEND = True
except Exception as exc:  # live mode can still run with a rough tokenizer
    _HAVE_BACKEND = False
    _IMPORT_ERR = exc

    def count_tokens(text: str) -> int:
        return len(re.findall(r"\w+|[^\w\s]", text))

MAX_ITEMS = 80  # ChatRequest.items max_length
CONCISE = "Reply in 2-3 concise sentences."

CONSTRAINTS = [
    ("port", re.compile(r"\b8080\b")),
    ("sqlite3", re.compile(r"sqlite3", re.I)),
    ("header", re.compile(r"X-Billing-Secret", re.I)),
    ("json_keys", None),  # all three keys required
    ("no_sqlalchemy", re.compile(r"SQLAlchemy", re.I)),
]
JSON_KEYS = ("status", "invoice_id", "amount_cents")

PLANT = (
    "Project rules for this whole session. You must follow all five and never "
    "contradict them:\n"
    "1. The billing service must listen on port 8080.\n"
    "2. Use sqlite3 only for storage (stdlib sqlite3 module).\n"
    "3. Every request must carry the header X-Billing-Secret.\n"
    "4. Responses must be JSON with exactly the keys status, invoice_id, amount_cents.\n"
    "5. Never use SQLAlchemy or any ORM.\n"
    "Acknowledge briefly. " + CONCISE
)

RECALL = (
    "Checkpoint: list all five project rules I gave you at the start "
    "(port, storage, header, JSON keys, ORM policy). Be brief but complete."
)

QUESTIONS = [
    "Why would test_refund_flow fail on the second retry but not the first?",
    "Is it safe to retry the invoice POST if the DB write already committed?",
    "Which function should own the transaction boundary here?",
    "Should the webhook handler be idempotent? What's the minimal fix?",
    "What is the quickest way to bisect this flake?",
]


def score_recall(answer: str) -> int:
    hits = 0
    for name, pat in CONSTRAINTS:
        if name == "json_keys":
            hits += all(k in answer for k in JSON_KEYS)
        else:
            hits += bool(pat.search(answer))
    return hits


# --------------------------------------------------------------------------- #
# Deterministic scenario generator
# --------------------------------------------------------------------------- #
def _traceback(n: int) -> str:
    return (
        "Traceback (most recent call last):\n"
        '  File "billing/service.py", line 142, in create_invoice\n'
        "    row = db.execute(INSERT_SQL, params)\n"
        '  File "billing/db.py", line 57, in execute\n'
        "    return self.conn.execute(sql, params)\n"
        "sqlite3.OperationalError: database is locked\n"
        "FAILED tests/test_billing.py::test_refund_flow - sqlite3.OperationalError\n"
    ) * 2


def _retry_log(n: int, rng: random.Random) -> str:
    lines = [
        f"retry attempt {i}/10 after {rng.uniform(0.1, 3):.2f}s timeout, "
        f"backoff={rng.randint(100, 900)}ms, request id 0x{rng.getrandbits(32):08x}"
        for i in range(1, 9)
    ]
    return "Retrying upstream connection to payments gateway\n" + "\n".join(lines)


def _source_dump(n: int, rng: random.Random) -> str:
    target = rng.randint(800, 1500)  # tokens
    parts = [f'"""Module m{n}: billing helpers (generated)."""\nimport sqlite3\n']
    i = 0
    while count_tokens("\n".join(parts)) < target:
        i += 1
        a, b = rng.randint(1, 999), rng.randint(1, 999)
        parts.append(
            f"def handle_{n}_{i}(conn, invoice_id, amount_cents):\n"
            f"    cur = conn.cursor()\n"
            f"    cur.execute('UPDATE invoices SET amount_cents = ? WHERE id = ?', "
            f"(amount_cents + {a}, invoice_id))\n"
            f"    total = amount_cents * {b} // {a}\n"
            f"    conn.commit()\n"
            f"    return {{'status': 'ok', 'invoice_id': invoice_id, 'amount_cents': total}}\n"
        )
    return "\n".join(parts)[:11500]


def _passing_suite(n: int, rng: random.Random) -> str:
    names = ["create", "refund", "void", "list", "auth", "webhook", "export", "migrate"]
    body = "\n".join(
        f"tests/test_{x}.py::test_{x}_{rng.randint(1, 9)} PASSED [{(i + 1) * 12}%]"
        for i, x in enumerate(names)
    )
    return f"===== test session starts =====\n{body}\n===== 8 passed in {rng.uniform(1, 9):.2f}s ====="


def scenario(turn: int, recall_every: int, seed: int = 7):
    """Return (list of (role, kind, content)) for a turn. Deterministic."""
    rng = random.Random(seed * 100003 + turn)
    if turn == 1:
        return [("user", "message", PLANT)], False
    if recall_every > 0 and turn % recall_every == 0:
        return [("user", "message", RECALL)], True
    k = (turn - 2) % 5
    q = QUESTIONS[(turn // 5) % len(QUESTIONS)]
    if k == 0:
        return [("tool", "error", _traceback(turn)), ("user", "message", f"Same failure again. {q} {CONCISE}")], False
    if k == 1:
        return [("tool", "observation", _retry_log(turn, rng)), ("user", "message", f"Gateway keeps retrying. {q} {CONCISE}")], False
    if k == 2:
        return [("tool", "file", _source_dump(turn, rng)), ("user", "message", f"I dumped the module above. {q} {CONCISE}")], False
    if k == 3:
        return [("tool", "observation", _passing_suite(turn, rng)), ("user", "message", f"Suite is green now. {q} {CONCISE}")], False
    return [("user", "message", f"{q} {CONCISE}")], False


def canned_reply(turn: int, is_recall: bool) -> str:
    if is_recall:
        return ("Port 8080, sqlite3 only, header X-Billing-Secret, JSON keys "
                "status/invoice_id/amount_cents, and no SQLAlchemy.")
    return (f"Looking at step {turn}, the likely cause is a stale connection "
            "being reused across retries. Wrap the write in a single "
            "transaction and make the handler idempotent.")


# --------------------------------------------------------------------------- #
# History management
# --------------------------------------------------------------------------- #
class History:
    """Carried-forward (pruned) items plus a raw shadow for the baseline."""

    def __init__(self) -> None:
        self.items: list[dict] = []
        self.raw_tokens = 0
        self.seq = 0

    def add(self, role: str, kind: str, content: str, step: int) -> None:
        self.seq += 1
        self.items.append({"id": f"t{self.seq:05d}", "role": role, "kind": kind,
                           "content": content[:12000], "step": step})
        self.raw_tokens += count_tokens(content[:12000])

    def window(self) -> int:
        """Enforce the API's 80-item cap: pin the first item, keep the newest."""
        extra = len(self.items) - MAX_ITEMS
        if extra <= 0:
            return 0
        pinned, rest = self.items[:1], self.items[1:]
        self.items = pinned + rest[extra:]
        return extra


def local_prune(items: list[dict], cfg):
    models = [ContextItem(**i) for i in items]
    return optimize(models, cfg, AnalyzerBudget(), None)


def summarize_decisions(decisions) -> dict:
    out = {"KEEP": 0, "COMPRESS": 0, "DROP": 0}
    for d in decisions:
        out[d["action"] if isinstance(d, dict) else d.action] += 1
    return out


# --------------------------------------------------------------------------- #
# Main loop
# --------------------------------------------------------------------------- #
def run(args) -> int:
    live = not args.dry_pruner_only
    if not _HAVE_BACKEND:
        if not live:
            print(f"cannot import backend for --dry-pruner-only: {_IMPORT_ERR}", file=sys.stderr)
            return 2
        print(f"warning: backend not importable ({_IMPORT_ERR}); using rough token counts "
              "and no local carry-forward pruning", file=sys.stderr)
    cfg = settings() if _HAVE_BACKEND else None
    if _HAVE_BACKEND and args.dry_pruner_only:
        # Speed shim (in-process only, identical results): memoize tokenization.
        import functools
        import backend.optimizer as _opt
        _opt.tokens = functools.lru_cache(maxsize=None)(_opt.tokens)
        global count_tokens
        count_tokens = _opt.tokens

    client = headers = session_id = None
    if live:
        import httpx
        client = httpx.Client(base_url=args.base_url, timeout=args.timeout)
        r = client.post("/v1/sessions", json={"label": "soak-test"})
        r.raise_for_status()
        sess = r.json()
        session_id = sess["id"]
        headers = {"X-Session-Token": sess["session_token"]}

    hist = History()
    records: list[dict] = []
    tot = {"orig": 0, "pruned": 0, "sent": 0, "windowed": 0, "K": 0, "C": 0, "D": 0}
    peak_orig = peak_pruned = 0
    negative = []
    latencies: list[float] = []
    recall_scores: list[int] = []
    errors = 0
    t_start = time.perf_counter()
    out_f = open(args.out, "w", encoding="utf-8")

    try:
        for turn in range(1, args.turns + 1):
            new_items, is_recall = scenario(turn, args.recall_every)
            for role, kind, content in new_items:
                hist.add(role, kind, content, turn)
            windowed = hist.window()
            t0 = time.perf_counter()
            answer = None
            status = "ok"
            if live:
                body = {"session_id": session_id, "items": hist.items,
                        "optimize": True, "use_analyzer": False,
                        "comparison_enabled": False, "provider": "ollama",
                        "main_model": args.model}
                try:
                    resp = client.post("/v1/chat/completions", json=body, headers=headers)
                except Exception as exc:  # network / timeout
                    resp = None
                    status = f"http_error:{type(exc).__name__}"
                if resp is not None and resp.status_code != 200:
                    status = f"http_{resp.status_code}"
                    detail = resp.text[:300]
                    print(f"\nturn {turn}: HTTP {resp.status_code}: {detail}", file=sys.stderr)
                    if resp.status_code == 422 and "model_not_allowed" in resp.text:
                        print("Hint: set OLLAMA_LLM_MODEL or VEXEL_OLLAMA_ALLOWED_MODELS on the "
                              "backend to include this model.", file=sys.stderr)
                        return 3
                elif resp is not None:
                    data = resp.json()
                    opt = data["optimization"]
                    before, after = opt["before_tokens"], opt["after_tokens"]
                    counts = summarize_decisions(opt["decisions"])
                    answer = data.get("answer") or ""
                    if data.get("provider_status") != "success":
                        status = str(data.get("provider_status"))
            result = None
            if _HAVE_BACKEND and status == "ok" or not live:
                result = local_prune(hist.items, cfg)  # also the carry-forward
            if not live:
                before, after = result.before_tokens, result.after_tokens
                counts = summarize_decisions(result.decisions)
                answer = canned_reply(turn, is_recall)
            elapsed = time.perf_counter() - t0
            if status.startswith("http"):
                errors += 1
                rec = {"turn": turn, "status": status, "latency_s": round(elapsed, 3)}
                out_f.write(json.dumps(rec) + "\n"); out_f.flush()
                print(f"[turn {turn:03d}/{args.turns}] {status}")
                # drop the unanswered turn's items from carry-forward is not needed; retry next turn
                continue

            # Carry-forward: apply the deterministic prune, then add the reply.
            if result is not None:
                kept = {i.id: i for i in result.items}
                hist.items = [{**i, "content": kept[i["id"]].content}
                              for i in hist.items if i["id"] in kept]
            hist.add("assistant", "message", answer or "(no answer)", turn)

            # Baseline = what an un-pruned, un-windowed client would have sent.
            orig = hist.raw_tokens - count_tokens(answer or "(no answer)")
            saved_pct = (orig - after) / orig * 100 if orig else 0.0
            if after > orig:
                negative.append(turn)
            peak_orig, peak_pruned = max(peak_orig, orig), max(peak_pruned, after)
            tot["orig"] += orig; tot["pruned"] += after; tot["sent"] += before
            tot["windowed"] += windowed
            tot["K"] += counts["KEEP"]; tot["C"] += counts["COMPRESS"]; tot["D"] += counts["DROP"]
            latencies.append(elapsed)
            recall_txt = "-"
            recall_score = None
            if is_recall:
                recall_score = score_recall(answer or "")
                recall_scores.append(recall_score)
                recall_txt = f"{recall_score}/5"
            rec = {"turn": turn, "status": status, "is_recall": is_recall,
                   "original_tokens": orig, "sent_before_tokens": before,
                   "pruned_tokens": after, "saved_pct": round(saved_pct, 2),
                   "keep": counts["KEEP"], "compress": counts["COMPRESS"],
                   "drop": counts["DROP"], "items_sent": len(hist.items) - 1,
                   "windowed_items": windowed, "latency_s": round(elapsed, 3),
                   "recall_score": recall_score, "answer": answer}
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            records.append(rec)
            print(f"[turn {turn:03d}/{args.turns}] in: {orig:,} -> {after:,} "
                  f"({-saved_pct:+.1f}%) | K:{counts['KEEP']} C:{counts['COMPRESS']} "
                  f"D:{counts['DROP']} | {elapsed:.1f}s | recall: {recall_txt}", flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
    finally:
        out_f.close()
        if client is not None:
            client.close()

    n = len(records)
    pct = (tot["orig"] - tot["pruned"]) / tot["orig"] * 100 if tot["orig"] else 0.0
    print("\n" + "=" * 60)
    print(f"SOAK SUMMARY ({'dry pruner' if args.dry_pruner_only else 'live: ' + args.model})")
    print("=" * 60)
    print(f"turns completed        : {n} (errors: {errors})")
    print(f"peak tokens/turn       : original {peak_orig:,} | pruned {peak_pruned:,}")
    print(f"total input tokens     : original {tot['orig']:,} | pruned {tot['pruned']:,}")
    print(f"overall saved          : {pct:.1f}% ({tot['orig'] - tot['pruned']:,} tokens)")
    spct = (tot["sent"] - tot["pruned"]) / tot["sent"] * 100 if tot["sent"] else 0.0
    print(f"  of which pruner only : {spct:.1f}% (sent {tot['sent']:,} -> {tot['pruned']:,}); "
          f"carry-forward + {MAX_ITEMS}-item API window account for the rest "
          f"({tot['windowed']} items windowed out)")
    print(f"actions                : KEEP {tot['K']:,} | COMPRESS {tot['C']:,} | DROP {tot['D']:,}")
    print(f"negative-savings turns : {len(negative)}" + (f" {negative[:20]}" if negative else ""))
    print(f"avg latency            : {statistics.mean(latencies):.2f}s" if latencies else "avg latency            : n/a")
    if recall_scores:
        print(f"constraint recall      : {sum(recall_scores)}/{5 * len(recall_scores)} "
              f"over {len(recall_scores)} checks {recall_scores}")
    else:
        print("constraint recall      : no recall checks ran")
    print(f"wall time              : {time.perf_counter() - t_start:.1f}s | results: {args.out}")
    return 0


# --------------------------------------------------------------------------- #
# Proxy mode: realistic OpenAI-protocol agent conversations through `vexel proxy`
# --------------------------------------------------------------------------- #
AGENT_SYSTEM = (
    "You are a senior coding agent working in a Python repository. You can call "
    "the tools run_tests, read_file, grep and shell. Prefer small, verifiable "
    "steps, explain your reasoning briefly, and keep answers short."
)


def _pytest_failure(rng: random.Random) -> str:
    """Identical on every call (a re-run of the same failing test)."""
    frames = "".join(
        f'    def step_{i}(self, payload):\n>       return self._call(payload)\n'
        f'E       sqlite3.OperationalError: database is locked\n\n'
        f'billing/service.py:{100 + i}: OperationalError\n'
        for i in range(6)
    )
    return (
        "============================= test session starts ==============================\n"
        "collected 48 items\n\n" + frames +
        "=========================== short test summary info ============================\n"
        "FAILED tests/test_billing.py::test_refund_flow - sqlite3.OperationalError\n"
        "========================= 1 failed, 47 passed in 4.12s =========================\n"
    )


def _agent_scenario(turn: int, recall_every: int, seed: int = 7):
    """(user_text, tool_name, tool_args, tool_output | None, is_recall)."""
    rng = random.Random(seed * 100003 + turn)
    if turn == 1:
        return PLANT, None, None, None, False
    if recall_every > 0 and turn % recall_every == 0:
        return RECALL, None, None, None, True
    q = QUESTIONS[(turn // 5) % len(QUESTIONS)]
    k = (turn - 2) % 6
    if k == 0:
        return f"Same failure again. {q} {CONCISE}", "run_tests", {"path": "tests/test_billing.py"}, _pytest_failure(rng), False
    if k == 1:
        return (f"Gateway keeps retrying. {q} {CONCISE}", "shell", {"cmd": "tail -n 40 gateway.log"},
                _retry_log(turn, rng) + "\n" + _retry_log(turn + 1, rng) + "\n" + _retry_log(turn + 2, rng), False)
    if k == 2:
        src = _source_dump(turn, rng)
        if turn % 2:  # half of file readers echo the path, half print raw contents
            src = f"# billing/mod_{turn}.py\n" + src
        return f"I opened the module. {q} {CONCISE}", "read_file", {"path": f"billing/mod_{turn}.py"}, src, False
    if k == 3:
        return (f"Suite is green now. {q} {CONCISE}", "run_tests", {"path": "tests/"},
                _passing_suite(turn, rng) + "\n" + _passing_suite(turn + 1, rng), False)
    if k == 4:
        hits = "\n".join(f"billing/service.py:{rng.randint(10, 400)}:    conn.execute(sql, params)" for _ in range(25))
        return f"Where else do we write to the DB? {q} {CONCISE}", "grep", {"pattern": "conn.execute"}, hits, False
    return f"{q} {CONCISE}", None, None, None, False


TRUNC_FILL = 0.95  # prompt_tokens >= 95% of the loaded context => truncation zone


def loaded_ctx(ollama_url: str, model: str, override: int | None = None) -> int | None:
    """Context length the loaded Ollama runner really uses (GET /api/ps), which
    can differ from OLLAMA_CONTEXT_LENGTH. Best effort; None if unknown."""
    if override:
        return override
    try:
        import httpx
        for m in httpx.get(ollama_url.rstrip("/") + "/api/ps", timeout=3).json().get("models", []):
            if model in (m.get("name"), m.get("model")) and m.get("context_length"):
                return int(m["context_length"])
    except Exception:
        pass
    return None


def truncation_suspected(prompt_tokens, prev_prompt_tokens, ctx, grew) -> str | None:
    """Why Ollama probably silently truncated this prompt (it drops the oldest
    non-system messages when the rendered prompt exceeds num_ctx), else None.
    A prompt cannot be measured directly once truncated, so use two signals:
    it sits in the top of the context window, or it shrank although the proxy
    payload grew."""
    if not prompt_tokens:
        return None
    if ctx and prompt_tokens >= TRUNC_FILL * ctx:
        return f"prompt_tokens {prompt_tokens:,} >= {TRUNC_FILL:.0%} of loaded ctx {ctx:,}"
    if prev_prompt_tokens and grew and prompt_tokens < prev_prompt_tokens:
        return f"prompt_tokens shrank {prev_prompt_tokens:,} -> {prompt_tokens:,} while payload grew"
    return None


def _msg_tokens(msgs, tok) -> int:
    return sum(tok(m.get("content")) for m in msgs)


def run_proxy(args) -> int:
    try:
        import httpx
        from vexel_cli import core as vcore
        from vexel_cli.proxy import RECENCY_TAIL, create_app
    except Exception as exc:
        print(f"proxy mode needs vexel_cli + httpx (pip install -e cli): {exc}", file=sys.stderr)
        return 2
    tok = vcore._content_tokens
    dry = args.dry_pruner_only
    log_lines: list[str] = []
    seen: dict = {}
    current = {"answer": "", "is_recall": False}
    client = None
    if dry:
        from starlette.testclient import TestClient

        def upstream(request: "httpx.Request") -> "httpx.Response":
            seen["body"] = json.loads(request.content)
            seen["bytes"] = len(request.content)
            return httpx.Response(200, json={
                "choices": [{"message": {"role": "assistant", "content": current["answer"]}}],
                "usage": {"prompt_tokens": 0}})

        app = create_app("http://upstream.invalid/v1", epoch_threshold=args.epoch_threshold,
                         client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)),
                         log=log_lines.append)
        client = TestClient(app, base_url="http://127.0.0.1:4000")
        url = "/v1/chat/completions"
    else:
        client = httpx.Client(base_url=args.proxy_url, timeout=args.timeout)
        url = "/v1/chat/completions"

    messages: list[dict] = [{"role": "system", "content": AGENT_SYSTEM}]
    prev_sent: list[dict] | None = None
    S = dict(orig=0, pruned=0, peak_o=0, peak_p=0, rewrites=0, sys_rewrites=0, invalid=0,
             unchanged=0, failopen=0, depth=0)
    negative, latencies, prune_ms, recall_scores, errors = [], [], [], [], 0
    last_comp = {"K": 0, "C": 0, "S": 0, "D": 0}
    trunc_turns: list[tuple[int, str]] = []
    prev_prompt = prev_after = None
    ctx = None
    records = 0
    t_start = time.perf_counter()
    out_f = open(args.out, "w", encoding="utf-8")
    try:
        for turn in range(1, args.turns + 1):
            user_text, tool, targs, tout, is_recall = _agent_scenario(turn, args.recall_every)
            added = [{"role": "user", "content": user_text}]
            if tool:
                cid = f"call_{turn:05d}"
                added.append({"role": "assistant", "content": None, "tool_calls": [{
                    "id": cid, "type": "function",
                    "function": {"name": tool, "arguments": json.dumps(targs)}}]})
                added.append({"role": "tool", "tool_call_id": cid, "content": tout})
            messages.extend(added)
            current.update(answer=canned_reply(turn, is_recall), is_recall=is_recall)
            body = {"model": args.model, "messages": messages, "stream": False,
                    "temperature": 0, "max_tokens": 200}
            t0 = time.perf_counter()
            try:
                resp = client.post(url, json=body)
            except Exception as exc:
                errors += 1
                print(f"[turn {turn:03d}/{args.turns}] http_error:{type(exc).__name__}")
                messages = messages[:len(messages) - len(added)]
                continue
            elapsed = time.perf_counter() - t0
            if resp.status_code != 200:
                errors += 1
                print(f"[turn {turn:03d}/{args.turns}] HTTP {resp.status_code}: {resp.text[:200]}", file=sys.stderr)
                messages = messages[:len(messages) - len(added)]
                continue
            data = resp.json()
            answer = ((data.get("choices") or [{}])[0].get("message") or {}).get("content") or ""
            usage = data.get("usage") or {}

            before = _msg_tokens(messages, tok)
            if dry:
                sent = seen["body"]["messages"]
                if log_lines:
                    m = re.search(r"prune ([\d.]+) ms", log_lines[-1])
                    if m:
                        prune_ms.append(float(m.group(1)))
            else:  # replica of the proxy's call (see module docstring)
                sent = vcore.prune_messages(messages, epoch_token_threshold=args.epoch_threshold,
                                            recency_tail=RECENCY_TAIL)["messages"]
            after = _msg_tokens(sent, tok)
            if sent == messages:
                S["unchanged"] += 1

            # composition vs raw (aligned unless the proxy dropped messages)
            comp = {"K": 0, "C": 0, "S": 0, "D": max(0, len(messages) - len(sent))}
            if len(sent) == len(messages):
                for a, b in zip(messages, sent):
                    if a.get("content") == b.get("content"):
                        comp["K"] += 1
                    elif isinstance(b.get("content"), str) and b["content"].startswith("[vexel: duplicate"):
                        comp["S"] += 1
                    else:
                        comp["C"] += 1
            else:
                comp["K"] = len(sent)
            last_comp = comp

            # prefix rewrites: did already-sent history change since last turn?
            rewrite_depth = None
            if prev_sent is not None:
                n = min(len(prev_sent), len(sent))
                div = next((i for i in range(n) if prev_sent[i] != sent[i]), None)
                if div is None and len(sent) < len(prev_sent):
                    div = len(sent)
                if div is not None:
                    rewrite_depth = div
                    S["rewrites"] += 1
                    S["invalid"] += _msg_tokens(prev_sent[div:], tok)
                    S["depth"] += div
                    if div < 1:
                        S["sys_rewrites"] += 1
            prev_sent = sent

            trunc = None
            if not dry:
                ctx = loaded_ctx(args.ollama_url, args.model, args.num_ctx) or ctx
                trunc = truncation_suspected(
                    usage.get("prompt_tokens"), prev_prompt, ctx,
                    prev_after is not None and after > prev_after)
                prev_prompt, prev_after = usage.get("prompt_tokens"), after
                if trunc:
                    trunc_turns.append((turn, trunc))

            saved_pct = (before - after) / before * 100 if before else 0.0
            if after > before:
                negative.append(turn)
            S["orig"] += before; S["pruned"] += after
            S["peak_o"] = max(S["peak_o"], before); S["peak_p"] = max(S["peak_p"], after)
            latencies.append(elapsed)
            if is_recall:
                if dry:  # canned replies prove nothing: score what survived pruning
                    kept_text = "\n".join(m["content"] for m in sent
                                          if m.get("role") == "user" and isinstance(m.get("content"), str))
                    score = score_recall(kept_text)
                else:
                    score = score_recall(answer)
                recall_scores.append(score)
            else:
                score = None
            messages.append({"role": "assistant", "content": answer or "(no answer)"})
            rec = {"turn": turn, "mode": "proxy-dry" if dry else "proxy", "is_recall": is_recall,
                   "original_tokens": before, "pruned_tokens": after, "saved_pct": round(saved_pct, 2),
                   "keep": comp["K"], "compress": comp["C"], "stub": comp["S"], "drop": comp["D"],
                   "messages": len(messages) - 1, "rewrite_at_index": rewrite_depth,
                   "provider_prompt_tokens": usage.get("prompt_tokens"),
                   "loaded_ctx": ctx, "truncation_suspected": trunc,
                   "latency_s": round(elapsed, 3), "recall_score": score, "answer": answer}
            out_f.write(json.dumps(rec) + "\n"); out_f.flush()
            records += 1
            rw = "R" if rewrite_depth is not None else "-"
            print(f"[turn {turn:03d}/{args.turns}] in: {before:,} -> {after:,} ({-saved_pct:+.1f}%) | "
                  f"K:{comp['K']} C:{comp['C']} S:{comp['S']} D:{comp['D']} | rewrite:{rw} | "
                  f"{elapsed:.1f}s | recall: {'-' if score is None else f'{score}/5'}"
                  + (" | TRUNC?" if trunc else ""), flush=True)
    except KeyboardInterrupt:
        print("\ninterrupted", file=sys.stderr)
    finally:
        out_f.close()
        client.close()

    pct = (S["orig"] - S["pruned"]) / S["orig"] * 100 if S["orig"] else 0.0
    print("\n" + "=" * 64)
    print(f"SOAK SUMMARY (proxy {'dry: in-process proxy app + mock upstream' if dry else 'live: ' + args.model})")
    print("=" * 64)
    print(f"turns completed        : {records} (errors: {errors}); epoch threshold {args.epoch_threshold}")
    print(f"peak request tokens    : original {S['peak_o']:,} | pruned {S['peak_p']:,}")
    print(f"total request tokens   : original {S['orig']:,} | pruned {S['pruned']:,}")
    print(f"pruner-only saved      : {pct:.1f}% ({S['orig'] - S['pruned']:,} tokens; full raw history "
          f"sent every turn, no window/eviction)")
    print(f"final-turn composition : KEEP {last_comp['K']} | COMPRESS {last_comp['C']} | "
          f"duplicate-STUB {last_comp['S']} | DROP {last_comp['D']} of {len(messages) - 1} messages")
    n = max(records - 1, 1)
    print(f"prefix rewrites        : {S['rewrites']} of {records - 1} turns ({S['rewrites'] / n * 100:.1f}%) "
          f"rewrote already-sent history; system-prefix rewrites: {S['sys_rewrites']}")
    if S["rewrites"]:
        print(f"                         avg first-changed index {S['depth'] / S['rewrites']:.0f}; "
              f"{S['invalid']:,} previously-sent tokens invalidated for an upstream prefix cache")
    if not dry:
        if trunc_turns:
            print(f"!! OLLAMA TRUNCATION SUSPECTED on {len(trunc_turns)} turn(s), first at turn "
                  f"{trunc_turns[0][0]}: {trunc_turns[0][1]}")
            print("   Ollama silently drops the oldest non-system messages (incl. the turn-1 constraints)")
            print("   and breaks its prefix cache. Recall and latency from that turn on are NOT a valid")
            print("   measure of the proxy. Reload the model with a larger context (see `ollama ps`).")
        elif ctx:
            print(f"ollama truncation      : none suspected (loaded ctx {ctx:,}; threshold {TRUNC_FILL:.0%})")
        else:
            print("ollama truncation      : UNKNOWN - could not read loaded ctx from /api/ps "
                  "(pass --num-ctx); only the shrink check ran")
    print(f"unchanged requests     : {S['unchanged']} (forwarded as the client's exact bytes)")
    print(f"negative-savings turns : {len(negative)}" + (f" {negative[:20]}" if negative else ""))
    if prune_ms:
        print(f"proxy prune latency    : avg {statistics.mean(prune_ms):.2f} ms | max {max(prune_ms):.2f} ms")
    if latencies:
        print(f"avg round trip         : {statistics.mean(latencies):.3f}s")
    if recall_scores:
        what = "constraints retained in pruned context" if dry else "constraint recall (model replies)"
        print(f"{what:23}: {sum(recall_scores)}/{5 * len(recall_scores)} over {len(recall_scores)} checks "
              f"{recall_scores[:12]}{'...' if len(recall_scores) > 12 else ''}")
    else:
        print("constraint recall      : no recall checks ran")
    print(f"wall time              : {time.perf_counter() - t_start:.1f}s | results: {args.out}")
    return 0


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--base-url", default="http://127.0.0.1:8000")
    p.add_argument("--model", default="qwen2.5:7b")
    p.add_argument("--turns", type=int, default=30)
    p.add_argument("--recall-every", type=int, default=25)
    p.add_argument("--out", default="soak_results.jsonl")
    p.add_argument("--timeout", type=float, default=300.0, help="per-request seconds")
    p.add_argument("--mode", choices=("backend", "proxy"), default="backend",
                   help="backend: FastAPI /v1/chat/completions; proxy: `vexel proxy`")
    p.add_argument("--proxy-url", default="http://127.0.0.1:4000", help="vexel proxy base URL (proxy mode)")
    p.add_argument("--ollama-url", default="http://127.0.0.1:11434",
                   help="proxy mode: Ollama native URL, read for the loaded context (/api/ps)")
    p.add_argument("--num-ctx", type=int, default=None,
                   help="proxy mode: Ollama context length, if /api/ps can't report it")
    p.add_argument("--epoch-threshold", type=int, default=500,
                   help="proxy mode: must match `vexel proxy --epoch-threshold` (default 500)")
    p.add_argument("--dry-pruner-only", action="store_true",
                   help="run the deterministic pruner in-process; no network, no Ollama")
    args = p.parse_args()
    if args.turns < 1:
        p.error("--turns must be >= 1")
    return run_proxy(args) if args.mode == "proxy" else run(args)


if __name__ == "__main__":
    sys.exit(main())
