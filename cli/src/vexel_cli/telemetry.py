"""Live proxy telemetry: the API's exact token usage, cache hit rate, cache breaks
and what Vexel saved, served at `GET /vexel/stats` and persisted to the stats store
(`~/.vexel/stats.json`) when a proxy session ends.

Everything here is token counts and hashes; no content and no prices.

`tokens` are the API's own numbers. `vexel.saved_*_tokens` are estimates: see
`savings.py` for how each forwarded prompt is credited.

Requests of a message thread carry only their new messages; what the API held
before them is remembered by response id, as hashes, so that they are accounted
like any other turn.

Claude Code names the subagent a request belongs to, so every counter is also kept
for the main thread and for each subagent. It can also say (`x-claude-code-compaction`
and `x-claude-code-context-compacted`) that a request writes the summary of a
compaction, or is the first one after it: the history was replaced on purpose, so
nothing cached before it is expected to be read again. A compaction counts once the new
history is used; a summary that is thrown away is only a request.
"""

from __future__ import annotations

import contextlib
import json
import os
import re
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping

from vexel_cli.core import cache_breakpoint
from vexel_cli.forensics import (
    BreakEvent, CacheForensics, Fingerprint, _digest, fingerprint, format_break, with_reply,
)
from vexel_cli.savings import SAVED_KEYS, SavingsLedger
from vexel_cli.storage import update_json
from vexel_cli.threads import MAX_THREADS, previous_message_id, resumes_a_turn, thread_type
from vexel_cli.usage import USAGE_KEYS, usage_from_tap

DEFAULT_STATS_PATH = Path.home() / ".vexel" / "stats.json"
MAX_RECENT_BREAKS = 50
MAX_READ_BACK_IDS = 4096
MAX_CLAUDE_SESSIONS = 32
MAX_AGENTS = 1024  # subagents (and user prompts) remembered one by one ...
MAX_LISTED = 50  # ... and how many of them, latest first, a snapshot lists
_CC = "x-claude-code-"
# Request headers the accounting looks at; never logged or written to disk.
TELEMETRY_HEADERS = ("anthropic-beta", *(_CC + name for name in (
    "session-id", "agent-id", "parent-agent-id", "prompt-id", "compaction", "context-compacted")))
COMPACTION_TRIGGERS = ("auto", "manual", "reactive")
MAX_RECENT_SESSIONS = 20


class Share:
    """The token counters of one part of the traffic: the main thread, a subagent, a prompt."""

    def __init__(self, parent: str | None = None) -> None:
        self.parent = parent
        self.requests = 0
        self.usage = dict.fromkeys(USAGE_KEYS, 0)
        self.breaks = 0
        self.wasted_write_tokens = 0
        self.saved = dict.fromkeys(SAVED_KEYS, 0)

    def add(self, usage: dict[str, int] | None, saved: dict[str, int], event: BreakEvent | None) -> None:
        self.requests += 1
        for k in USAGE_KEYS if usage is not None else ():
            self.usage[k] += usage[k]
        for k in SAVED_KEYS:
            self.saved[k] += saved[k]
        if event is not None:
            self.breaks += 1
            self.wasted_write_tokens += event.rewritten_tokens

    def snapshot(self) -> dict[str, Any]:
        u = self.usage
        return {
            "requests": self.requests, "cache_read": u["cache_read"], "cache_write": u["cache_write"],
            "output": u["output"], "uncached": u["input"], "cache_hit_rate": _hit_rate(u),
            "breaks": self.breaks, "wasted_cache_write": self.wasted_write_tokens,
            **{f"saved_{k}": v for k, v in self.saved.items()},
        }


# The keys of `Share.snapshot` that add up.
SHARE_COUNTERS = ("requests", "cache_read", "cache_write", "output", "uncached", "breaks", "wasted_cache_write",
                  *(f"saved_{k}" for k in SAVED_KEYS))


class Totals:
    """One bucket of counters (the whole proxy, or one Claude Code session)."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.expired_threads = 0  # a 404 the client answers with the whole conversation: not an error
        self.models: Counter[str] = Counter()
        self.usage = dict.fromkeys(USAGE_KEYS, 0)
        self.breaks = 0
        self.wasted_write_tokens = 0
        self.break_tokens = 0
        self.by_cause: dict[str, dict[str, int]] = {}
        self.recent_breaks: list[dict[str, Any]] = []
        self.tokens_pruned = 0
        self.offloaded_blocks = 0
        self.filtered_blocks = 0
        self.offload_reads = 0
        self.offload_readback_tokens = 0
        self.saved = dict.fromkeys(SAVED_KEYS, 0)
        self.main, self.subagents = Share(), Share()
        self.subagent_count = self.prompt_count = 0
        self.by_agent: OrderedDict[tuple[str | None, str], Share] = OrderedDict()  # (session, agent id)
        self.by_prompt: OrderedDict[tuple[str | None, str], Share] = OrderedDict()
        self.compactions: Counter[str] = Counter()  # by trigger

    def shares(self, session: str | None, agent: str | None, parent: str | None, prompt: str | None) -> list[Share]:
        """Everything one request counts towards."""
        shares = [self.main if agent is None else self.subagents]
        if agent is not None:
            self.subagent_count += (session, agent) not in self.by_agent
            shares.append(_slot(self.by_agent, (session, agent), parent))
        if prompt is not None:
            self.prompt_count += (session, prompt) not in self.by_prompt
            shares.append(_slot(self.by_prompt, (session, prompt)))
        return shares

    def add_break(self, event: BreakEvent) -> None:
        self.breaks += 1
        self.break_tokens += event.missed_tokens
        self.wasted_write_tokens += event.rewritten_tokens
        slot = self.by_cause.setdefault(event.cause, {"count": 0, "wasted_write_tokens": 0, "tokens": 0})
        slot["count"] += 1
        slot["wasted_write_tokens"] += event.rewritten_tokens
        slot["tokens"] += event.missed_tokens
        self.recent_breaks.append(event.to_dict())
        del self.recent_breaks[:-MAX_RECENT_BREAKS]

    def snapshot(self) -> dict[str, Any]:
        u = self.usage
        causes = sorted(self.by_cause.items(), key=lambda kv: (-kv[1]["tokens"], -kv[1]["count"]))
        return {
            "requests": self.requests,
            "errors": self.errors,
            "expired_threads": self.expired_threads,
            "models": dict(self.models.most_common()),
            "primary_model": self.models.most_common(1)[0][0] if self.models else None,
            "tokens": dict(u),
            "cache_hit_rate": _hit_rate(u),
            "agents": {
                "main": self.main.snapshot(),
                "subagents": {"count": self.subagent_count, **self.subagents.snapshot()},
                "by_id": [{"id": key[1], "parent": share.parent, **share.snapshot()}
                          for key, share in _latest(self.by_agent)],
            },
            "prompts": {
                "count": self.prompt_count,
                "recent": [{"id": key[1], **share.snapshot()} for key, share in _latest(self.by_prompt)],
            },
            "compactions": {"count": sum(self.compactions.values()), "by_trigger": dict(self.compactions)},
            "cache_breaks": {
                "count": self.breaks,
                "wasted_write_tokens": self.wasted_write_tokens,
                "tokens": self.break_tokens,
                "by_cause": {c: dict(v) for c, v in causes},
                "recent": list(self.recent_breaks),
            },
            "vexel": {
                "tokens_pruned": self.tokens_pruned,
                "offloaded_blocks": self.offloaded_blocks,
                "filtered_blocks": self.filtered_blocks,
                "offload_files": self.offloaded_blocks,
                "offload_reads": self.offload_reads,
                "offload_readback_tokens": self.offload_readback_tokens,
                **{f"saved_{k}_tokens": v for k, v in self.saved.items()},
                "token_counter": "approximate",
            },
        }


def _hit_rate(usage: dict[str, int]) -> float | None:
    prompt = usage["input"] + usage["cache_read"] + usage["cache_write"]
    return round(usage["cache_read"] / prompt, 4) if prompt else None


def _slot(shares: OrderedDict[Any, Share], key: Any, parent: str | None = None) -> Share:
    share = shares.get(key)
    if share is None:
        share = shares[key] = Share(parent)
        while len(shares) > MAX_AGENTS:
            shares.popitem(last=False)
    share.parent = share.parent or parent
    shares.move_to_end(key)
    return share


def _latest(shares: OrderedDict[Any, Share]) -> list[tuple[Any, Share]]:
    return list(reversed(shares.items()))[:MAX_LISTED]


def _claude_session(body: dict[str, Any]) -> str | None:
    """Claude Code's session id from `metadata.user_id`, if present. Current versions
    send JSON (`{"device_id": ..., "session_id": "<uuid>"}`), older ones
    `user_<hash>_account_<uuid>_session_<uuid>`."""
    metadata = body.get("metadata")
    user = metadata.get("user_id") if isinstance(metadata, dict) else None
    if not isinstance(user, str):
        return None
    if user.lstrip().startswith("{"):
        try:
            sid = json.loads(user).get("session_id")
        except (ValueError, RecursionError):
            return None
        return sid.strip()[:64] or None if isinstance(sid, str) else None
    match = re.search(r"(?:^|_)session_([\w-]+)$", user.strip())
    return match.group(1)[:64] if match else None


def client_session(body: dict[str, Any], headers: Mapping[str, str]) -> tuple[str | None, str | None]:
    """(Claude Code's session id, the id of the subagent), None where not given."""
    return _claude_session(body) or _claude_code(headers, "session-id"), _claude_code(headers, "agent-id")


def _claude_code(headers: Mapping[str, str], name: str) -> str | None:
    return str(headers.get(_CC + name) or "").strip()[:64] or None


def _trigger(headers: Mapping[str, str], name: str) -> str | None:
    """What started a compaction, None if the header is not there."""
    value = (_claude_code(headers, name) or "").lower()
    return value if value in COMPACTION_TRIGGERS else "other" if value else None


class ProxyStats:
    """Thread-safe aggregate of every request the proxy forwarded."""

    def __init__(self, *, clock: Callable[[], float] = time.time, offload: Any = None,
                 forensics: CacheForensics | None = None) -> None:
        self._clock = clock
        self.started_at = clock()
        self.offload = offload
        self.forensics = forensics or CacheForensics(clock=clock)
        self.total = Totals()
        self.sessions: OrderedDict[str, Totals] = OrderedDict()
        self.ledger = SavingsLedger()
        self._read_back: OrderedDict[tuple[Any, ...], None] = OrderedDict()  # results already counted
        self._threads: OrderedDict[str, tuple[Fingerprint, str | None]] = OrderedDict()  # response id -> held, parent
        self._threaded: OrderedDict[tuple[str | None, str | None], None] = OrderedDict()  # who has used threads
        # (session, agent) -> the trigger of a compaction its next successful request completes
        self._compacting: OrderedDict[tuple[str | None, str | None], str] = OrderedDict()
        self._lock = threading.Lock()

    # ---- recording -------------------------------------------------------

    def _buckets(self, session: str | None) -> list[Totals]:
        if session is None:
            return [self.total]
        bucket = self.sessions.get(session)
        if bucket is None:
            bucket = self.sessions[session] = Totals()
            while len(self.sessions) > MAX_CLAUDE_SESSIONS:
                self.sessions.popitem(last=False)
        self.sessions.move_to_end(session)
        return [self.total, bucket]

    def record(
        self,
        *,
        body: dict[str, Any] | None,
        result: dict[str, Any],
        status: int | str,
        usage: dict[str, int] | None,
        model: str | None = None,
        anthropic: bool = True,
        conversation: str | None = None,
        headers: Mapping[str, str] | None = None,
        started: float | None = None,
        reply: dict[str, Any] | None = None,
    ) -> list[str]:
        """Account one finished request. `body` is what went upstream (for the
        forensics fingerprint); `usage` is the proxy's tap dict (in/out/...);
        `headers` are the client's `TELEMETRY_HEADERS` (in any case) and
        `started` is when the request arrived; `reply` is the complete assistant
        message a message thread was answered with.
        Returns extra log lines (cache breaks)."""
        body = body if isinstance(body, dict) else {}
        model = model or (body.get("model") if isinstance(body.get("model"), str) else None)
        ok = isinstance(status, int) and status < 400
        norm = usage_from_tap(usage, anthropic=anthropic) if usage else None
        lines: list[str] = []
        event = None
        fp = None
        headers = {name.lower(): value for name, value in (headers or {}).items()}
        session, agent = client_session(body, headers)
        with self._lock:
            compacted, fresh = self._compaction(headers, session, agent, ok)
        thread = thread_type(body) if anthropic else None
        orphan = False  # continues a response this proxy did not see: nothing to compare with
        if anthropic and ok and (body.get("messages") or thread):
            with contextlib.suppress(Exception), self._lock:  # forensics must never fail a request
                parent, _ = self._threads.get(previous_message_id(body) or "", (None, None))
                orphan = thread == "continue" and parent is None
                if thread:
                    self._threaded[session, agent] = None
                    self._threaded.move_to_end((session, agent))
                    while len(self._threaded) > MAX_THREADS:
                        self._threaded.popitem(last=False)
                fp = fingerprint(body, headers, parent=parent if thread == "continue" else None,
                                 by_reply=(session, agent) in self._threaded)
                if thread and reply:
                    self._remember_thread(reply, fp, previous_message_id(body))
                if fresh:
                    self.ledger.forget(self.forensics.forget(session, agent))
                event = self.forensics.observe(body, norm, fp=fp, session=session, started=started, agent=agent,
                                               check=not (orphan or fresh or resumes_a_turn(body)
                                                          or _trigger(headers, "compaction")))
            if event is not None:
                lines.append(format_break(event))
        pruned, offloaded, filtered = _pruned(result)
        with self._lock:
            saved = dict.fromkeys(SAVED_KEYS, 0)
            if ok and (norm is not None or not anthropic):
                # Most chat streams carry no usage: what was trimmed was still not sent.
                saved = self.ledger.credit(
                    result, norm or dict.fromkeys(USAGE_KEYS, 0), anthropic=anthropic, model=model or "",
                    # Without the start of the thread, the positions of its blocks are not those of `fp`.
                    chains=fp.messages if fp is not None and not (orphan and result.get("held_messages")) else (),
                    breakpoint=(result.get("cache_breakpoint") if thread == "continue" else cache_breakpoint(body))
                    if anthropic else None,
                )
            reads, readback_tokens = self._new_read_backs(
                result, body, session or result.get("conversation") or conversation)
            for bucket in self._buckets(session):
                bucket.requests += 1
                if result.get("thread_expired"):
                    bucket.expired_threads += 1
                elif not ok:
                    bucket.errors += 1
                if model:
                    bucket.models[model] += 1
                bucket.tokens_pruned += pruned
                bucket.offloaded_blocks += offloaded
                bucket.filtered_blocks += filtered
                bucket.offload_reads += reads
                bucket.offload_readback_tokens += readback_tokens
                if norm is not None:
                    for k in USAGE_KEYS:
                        bucket.usage[k] += norm[k]
                for k in SAVED_KEYS:
                    bucket.saved[k] += saved[k]
                if event is not None:
                    bucket.add_break(event)
                if compacted:
                    bucket.compactions[compacted] += 1
                for share in bucket.shares(session, agent, _claude_code(headers, "parent-agent-id"),
                                           _claude_code(headers, "prompt-id")):
                    share.add(norm, saved, event)
        return lines

    def _compaction(self, headers: Mapping[str, str], session: str | None, agent: str | None,
                    ok: bool) -> tuple[str | None, bool]:
        """(the trigger of a compaction to count, whether this request starts afresh after one).

        A compaction counts with the first successful request that uses the compacted
        history. The main thread announces that request (a retry of it may not be
        announced again); a subagent does not, so there it is the next one after the summary."""
        who = (session, agent)
        summary, after = _trigger(headers, "compaction"), _trigger(headers, "context-compacted")
        if summary:
            if ok and agent is not None:
                self._compacting[who] = summary
        elif after or who in self._compacting:
            trigger = after or self._compacting[who]
            if ok:
                self._compacting.pop(who, None)
                return trigger, True
            self._compacting[who] = trigger
        while len(self._compacting) > MAX_AGENTS:
            self._compacting.popitem(last=False)
        return None, False

    def _remember_thread(self, reply: dict[str, Any], fp: Fingerprint, parent: str | None) -> None:
        self._threads[reply["id"]] = (with_reply(fp, reply), parent)
        _, before = self._threads.get(parent or "", (None, None))
        if before:  # was continued by `parent`, so it cannot be continued again
            self._threads.pop(before, None)
        while len(self._threads) > MAX_THREADS:
            self._threads.popitem(last=False)

    def _new_read_backs(self, result: dict[str, Any], body: dict[str, Any], owner: str | None) -> tuple[int, int]:
        """(calls in this request that returned offloaded output, its tokens), without
        those counted before: stateless pruning decides about the same call on every
        turn, and a compaction can keep recent messages at another position. `owner`:
        the session, or the conversation of a client that names none."""
        new: dict[tuple[Any, ...], int] = {}  # a result can have several text blocks
        for d in result.get("decisions") or []:
            call_id = d.get("read_back")
            if not isinstance(call_id, str):
                continue
            key = (owner, call_id, *_result_identity(
                body.get("messages") or [], int(d.get("message_index", 0)) - int(result.get("held_messages") or 0),
                call_id))
            if key not in self._read_back:
                new[key] = new.get(key, 0) + int(d.get("resulting_tokens", 0))
        for key in new:
            self._read_back[key] = None
            while len(self._read_back) > MAX_READ_BACK_IDS:
                self._read_back.popitem(last=False)
        return len(new), sum(new.values())

    # ---- reading ---------------------------------------------------------

    def snapshot(self, session: str | None = None) -> dict[str, Any]:
        with self._lock:
            data = self.total.snapshot()
            data["uptime_seconds"] = round(self._clock() - self.started_at, 1)
            data["started_at"] = self.started_at
            if self.offload is not None and hasattr(self.offload, "count"):
                data["vexel"]["offload_writes"] = self.offload.count
                data["vexel"]["offload_files"] = len(getattr(self.offload, "files", ()))
                data["vexel"]["offload_dir"] = str(getattr(self.offload, "directory", ""))
            data["vexel"]["savings_label"] = "estimated tokens kept out of prompts actually sent"
            data["sessions_seen"] = len(self.sessions)
            if session is not None:
                bucket = self.sessions.get(session)
                data["session"] = bucket.snapshot() if bucket is not None else None
            return data

    # ---- persistence -----------------------------------------------------

    def persist(self, path: str | os.PathLike[str] | None = None) -> bool:
        """Fold this proxy session into the stats store. Returns False if there
        was nothing to save or the write failed (never raises)."""
        snap = self.snapshot()
        if not snap["requests"]:
            return False
        target = Path(path) if path else DEFAULT_STATS_PATH

        def change(data: dict[str, Any]) -> None:
            proxy = data.get("proxy")
            if not isinstance(proxy, dict):
                proxy = data["proxy"] = {}
            merge_session(proxy, snap, ended_at=self._clock())

        try:
            return update_json(target, change)
        except Exception:  # noqa: BLE001 - stats must never crash shutdown
            return False


def _section(data: dict[str, Any], key: str) -> dict[str, Any]:
    if not isinstance(data.get(key), dict):
        data[key] = {}
    return data[key]


def _add_all(data: dict[str, Any], values: Mapping[str, float]) -> None:
    for key, value in values.items():
        current = data.get(key, 0)
        data[key] = (current if isinstance(current, (int, float)) else 0) + value


def merge_session(proxy: dict[str, Any], snap: dict[str, Any], *, ended_at: float) -> None:
    """Add one session snapshot to the cumulative `proxy` section of stats.json.
    Keys this version does not know (the dollar totals of v0.4.0 / v0.4.1) are left
    in the file as they are."""

    def add(key: str, value: float) -> None:
        _add_all(proxy, {key: value})

    add("sessions", 1)
    add("requests", snap["requests"])
    add("cache_read_tokens", snap["tokens"]["cache_read"])
    add("cache_write_tokens", snap["tokens"]["cache_write"])
    add("input_tokens", snap["tokens"]["input"])
    add("output_tokens", snap["tokens"]["output"])
    add("cache_breaks", snap["cache_breaks"]["count"])
    add("wasted_write_tokens", snap["cache_breaks"]["wasted_write_tokens"])
    add("tokens_pruned", snap["vexel"]["tokens_pruned"])
    for key in (*(f"saved_{k}_tokens" for k in SAVED_KEYS), "offload_files", "offload_reads",
                "offload_readback_tokens"):
        add(key, snap["vexel"][key])
    agents, compactions = snap["agents"], snap["compactions"]
    stored = _section(proxy, "agents")
    for name, keys in (("main", SHARE_COUNTERS), ("subagents", ("count", *SHARE_COUNTERS))):
        _add_all(_section(stored, name), {k: agents[name][k] for k in keys})
    stored = _section(proxy, "compactions")
    _add_all(stored, {"count": compactions["count"]})
    _add_all(_section(stored, "by_trigger"), compactions["by_trigger"])
    recent = proxy.get("recent_sessions") if isinstance(proxy.get("recent_sessions"), list) else []
    recent.append({
        "ended_at": round(ended_at),
        "duration_seconds": snap["uptime_seconds"],
        "requests": snap["requests"],
        "primary_model": snap["primary_model"],
        "tokens": {k: snap["tokens"][k] for k in ("cache_read", "cache_write", "output", "input")},
        "cache_hit_rate": snap["cache_hit_rate"],
        "cache_breaks": snap["cache_breaks"]["count"],
        "wasted_write_tokens": snap["cache_breaks"]["wasted_write_tokens"],
        "top_cause": next(iter(snap["cache_breaks"]["by_cause"]), None),
        "tokens_pruned": snap["vexel"]["tokens_pruned"],
        **{f"saved_{k}_tokens": snap["vexel"][f"saved_{k}_tokens"] for k in SAVED_KEYS},
        "offload_reads": snap["vexel"]["offload_reads"],
        "offload_readback_tokens": snap["vexel"]["offload_readback_tokens"],
        "subagents": agents["subagents"]["count"],
        "compactions": compactions["count"],
    })
    proxy["recent_sessions"] = recent[-MAX_RECENT_SESSIONS:]


def _result_identity(messages: list[Any], index: int, call_id: str) -> tuple[str | None, int]:
    """What tells the result of `call_id` in message `index` from others with that id (some
    servers reuse ids), wherever it is in the history: a hash of it, and how many
    results before it are the same."""
    def results(message: Any) -> list[dict[str, Any]]:
        content = message.get("content") if isinstance(message, dict) else None
        blocks = [message, *(content if isinstance(content, list) else ())]
        return [b for b in blocks if isinstance(b, dict) and call_id in (b.get("tool_use_id"), b.get("tool_call_id"))]

    found = results(messages[index]) if 0 <= index < len(messages) else []
    if not found:
        return None, 0
    digest = _digest(found[0])
    return digest, sum(_digest(b) == digest for m in messages[:index] for b in results(m))


def _pruned(result: dict[str, Any]) -> tuple[int, int, int]:
    """(tokens newly trimmed by this request, blocks offloaded, blocks filtered).
    Stateless pruning keeps no record, so there it is everything not sent."""
    decisions = result.get("decisions") or []
    offloaded = sum(1 for d in decisions if d.get("reason") == "offloaded")
    filtered = sum(1 for d in decisions if d.get("filter"))
    before, after = ("tail_before_tokens", "tail_after_tokens") if result.get("mode") in (
        "tail", "new", "thread", "resumption") else (
        "before_tokens", "after_tokens")
    return max(0, int(result.get(before, 0)) - int(result.get(after, 0))), offloaded, filtered
