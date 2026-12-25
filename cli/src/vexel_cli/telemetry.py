"""Live proxy telemetry: the API's exact token usage, cache hit rate, cache breaks
and what Vexel saved, served at `GET /vexel/stats` and persisted to the stats store
(`~/.vexel/stats.json`) when a proxy session ends.

Everything here is token counts and hashes; no content and no prices.

`tokens` are the API's own numbers. `vexel.saved_*_tokens` are estimates: see
`savings.py` for how each forwarded prompt is credited.
"""

from __future__ import annotations

import contextlib
import json
import os
import tempfile
import threading
import time
from collections import Counter, OrderedDict
from pathlib import Path
from typing import Any, Callable, Mapping

from vexel_cli.core import cache_breakpoint
from vexel_cli.forensics import BreakEvent, CacheForensics, fingerprint, format_break
from vexel_cli.savings import SAVED_KEYS, SavingsLedger
from vexel_cli.usage import USAGE_KEYS, usage_from_tap

DEFAULT_STATS_PATH = Path.home() / ".vexel" / "stats.json"
MAX_RECENT_BREAKS = 50
MAX_READ_BACK_IDS = 4096
MAX_CLAUDE_SESSIONS = 32
# Request headers the accounting looks at; never logged or stored.
TELEMETRY_HEADERS = ("anthropic-beta", "x-claude-code-session-id", "x-claude-code-agent-id")
MAX_RECENT_SESSIONS = 20


class Totals:
    """One bucket of counters (the whole proxy, or one Claude Code session)."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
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
        self.saved = dict.fromkeys(SAVED_KEYS, 0)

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
        prompt = u["input"] + u["cache_read"] + u["cache_write"]
        causes = sorted(self.by_cause.items(), key=lambda kv: (-kv[1]["tokens"], -kv[1]["count"]))
        return {
            "requests": self.requests,
            "errors": self.errors,
            "models": dict(self.models.most_common()),
            "primary_model": self.models.most_common(1)[0][0] if self.models else None,
            "tokens": dict(u),
            "cache_hit_rate": round(u["cache_read"] / prompt, 4) if prompt else None,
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
                **{f"saved_{k}_tokens": v for k, v in self.saved.items()},
                "token_counter": "approximate",
            },
        }


def _claude_session(body: dict[str, Any]) -> str | None:
    """Claude Code's session id from `metadata.user_id` (`..._session_<uuid>`), if present."""
    metadata = body.get("metadata")
    user = metadata.get("user_id") if isinstance(metadata, dict) else None
    if not isinstance(user, str):
        return None
    marker = user.rfind("session_")
    if marker < 0:
        return None
    sid = user[marker + len("session_"):].strip("\"'}{ ")
    return sid[:64] or None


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
        self._read_back: OrderedDict[tuple[str | None, str], None] = OrderedDict()  # calls already counted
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
    ) -> list[str]:
        """Account one finished request. `body` is what went upstream (for the
        forensics fingerprint); `usage` is the proxy's tap dict (in/out/...);
        `headers` are the client's `TELEMETRY_HEADERS` (lower-case names) and
        `started` is when the request arrived.
        Returns extra log lines (cache breaks)."""
        body = body if isinstance(body, dict) else {}
        model = model or (body.get("model") if isinstance(body.get("model"), str) else None)
        ok = isinstance(status, int) and status < 400
        norm = usage_from_tap(usage, anthropic=anthropic) if usage else None
        lines: list[str] = []
        event = None
        fp = None
        headers = headers or {}
        session = _claude_session(body) or headers.get("x-claude-code-session-id")
        if anthropic and ok and norm is not None and body.get("messages"):
            with contextlib.suppress(Exception), self._lock:  # forensics must never fail a request
                fp = fingerprint(body, headers)
                event = self.forensics.observe(body, norm, fp=fp, session=session, started=started,
                                               agent=headers.get("x-claude-code-agent-id"))
            if event is not None:
                lines.append(format_break(event))
        pruned, offloaded, filtered = _pruned(result)
        with self._lock:
            saved = dict.fromkeys(SAVED_KEYS, 0)
            if ok and norm is not None:
                saved = self.ledger.credit(
                    result, norm, anthropic=anthropic, model=model or "",
                    chains=fp.messages if fp is not None else (),
                    breakpoint=cache_breakpoint(body) if anthropic else None,
                )
            reads = self._new_read_backs(result, conversation)
            for bucket in self._buckets(session):
                bucket.requests += 1
                if not ok:
                    bucket.errors += 1
                if model:
                    bucket.models[model] += 1
                bucket.tokens_pruned += pruned
                bucket.offloaded_blocks += offloaded
                bucket.filtered_blocks += filtered
                bucket.offload_reads += reads
                if norm is not None:
                    for k in USAGE_KEYS:
                        bucket.usage[k] += norm[k]
                    for k in SAVED_KEYS:
                        bucket.saved[k] += saved[k]
                if event is not None:
                    bucket.add_break(event)
        return lines

    def _new_read_backs(self, result: dict[str, Any], conversation: str | None) -> int:
        """Calls in this request that read an offloaded file and were not counted
        before (stateless pruning decides about the same call on every turn)."""
        new = 0
        for d in result.get("decisions") or []:
            call_id = d.get("read_back")
            key = (conversation, call_id)
            if not isinstance(call_id, str) or key in self._read_back:
                continue
            self._read_back[key] = None
            new += 1
            while len(self._read_back) > MAX_READ_BACK_IDS:
                self._read_back.popitem(last=False)
        return new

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
        try:
            data = json.loads(target.read_text(encoding="utf-8")) if target.exists() else {}
            if not isinstance(data, dict):
                data = {}
        except (OSError, ValueError):
            data = {}
        proxy = data.get("proxy") if isinstance(data.get("proxy"), dict) else {}
        merge_session(proxy, snap, ended_at=self._clock())
        data["proxy"] = proxy
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            fd, tmp = tempfile.mkstemp(prefix=".stats.", suffix=".tmp", dir=target.parent)
            try:
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    json.dump(data, fh, indent=2)
                    fh.write("\n")
                os.replace(tmp, target)
            except BaseException:
                with contextlib.suppress(OSError):
                    os.unlink(tmp)
                raise
        except Exception:  # noqa: BLE001 - stats must never crash shutdown
            return False
        return True


def merge_session(proxy: dict[str, Any], snap: dict[str, Any], *, ended_at: float) -> None:
    """Add one session snapshot to the cumulative `proxy` section of stats.json.
    Keys this version does not know (the dollar totals of v0.4.0 / v0.4.1) are left
    in the file as they are."""

    def add(key: str, value: float) -> None:
        current = proxy.get(key, 0)
        proxy[key] = (current if isinstance(current, (int, float)) else 0) + value

    add("sessions", 1)
    add("requests", snap["requests"])
    add("cache_read_tokens", snap["tokens"]["cache_read"])
    add("cache_write_tokens", snap["tokens"]["cache_write"])
    add("input_tokens", snap["tokens"]["input"])
    add("output_tokens", snap["tokens"]["output"])
    add("cache_breaks", snap["cache_breaks"]["count"])
    add("wasted_write_tokens", snap["cache_breaks"]["wasted_write_tokens"])
    add("tokens_pruned", snap["vexel"]["tokens_pruned"])
    for key in (*(f"saved_{k}_tokens" for k in SAVED_KEYS), "offload_files", "offload_reads"):
        add(key, snap["vexel"][key])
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
    })
    proxy["recent_sessions"] = recent[-MAX_RECENT_SESSIONS:]


def _pruned(result: dict[str, Any]) -> tuple[int, int, int]:
    """(tokens newly trimmed by this request, blocks offloaded, blocks filtered).
    Stateless pruning keeps no record, so there it is everything not sent."""
    decisions = result.get("decisions") or []
    offloaded = sum(1 for d in decisions if d.get("reason") == "offloaded")
    filtered = sum(1 for d in decisions if d.get("filter"))
    before, after = ("tail_before_tokens", "tail_after_tokens") if result.get("mode") in ("tail", "new") else (
        "before_tokens", "after_tokens")
    return max(0, int(result.get(before, 0)) - int(result.get(after, 0))), offloaded, filtered
