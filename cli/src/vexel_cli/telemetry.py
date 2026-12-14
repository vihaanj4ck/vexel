"""Live proxy telemetry: API-equivalent cost, cache hit rate, cache breaks and
Vexel's savings, served at `GET /vexel/stats` and persisted to the stats store
(`~/.vexel/stats.json`) when a proxy session ends.

Everything here is token counts, dollar figures and hashes; no content.

Estimated savings: tokens Vexel pruned from a conversation's new tail would
otherwise have been written to the cache once (at this request's write rate)
and read back on every later request of that conversation (at the cache-read
rate). Pruned-token counts use Vexel's approximate counter, so the figure is an
estimate, labelled as such.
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
from typing import Any, Callable

from vexel_cli.forensics import BreakEvent, CacheForensics, format_break
from vexel_cli.pricing import COST_KEYS, ModelPrice, cost, price_for, usage_from_tap, write_rate

DEFAULT_STATS_PATH = Path.home() / ".vexel" / "stats.json"
MAX_RECENT_BREAKS = 50
MAX_TRACKED_CONVERSATIONS = 256
MAX_CLAUDE_SESSIONS = 32
MAX_RECENT_SESSIONS = 20
USAGE_KEYS = ("input", "output", "cache_read", "cache_write", "cache_write_5m", "cache_write_1h")


class Totals:
    """One bucket of counters (the whole proxy, or one Claude Code session)."""

    def __init__(self) -> None:
        self.requests = 0
        self.errors = 0
        self.unpriced_requests = 0
        self.models: Counter[str] = Counter()
        self.usage = dict.fromkeys(USAGE_KEYS, 0)
        self.cost = dict.fromkeys(COST_KEYS, 0.0)
        self.breaks = 0
        self.wasted_usd = 0.0
        self.break_tokens = 0
        self.by_cause: dict[str, dict[str, float]] = {}
        self.recent_breaks: list[dict[str, Any]] = []
        self.tokens_pruned = 0
        self.offloaded_blocks = 0
        self.filtered_blocks = 0
        self.savings_usd = 0.0

    def add_break(self, event: BreakEvent) -> None:
        self.breaks += 1
        self.break_tokens += event.missed_tokens
        self.wasted_usd += event.penalty_usd or 0.0
        slot = self.by_cause.setdefault(event.cause, {"count": 0, "usd": 0.0, "tokens": 0})
        slot["count"] += 1
        slot["usd"] += event.penalty_usd or 0.0
        slot["tokens"] += event.missed_tokens
        self.recent_breaks.append(event.to_dict())
        del self.recent_breaks[:-MAX_RECENT_BREAKS]

    def snapshot(self) -> dict[str, Any]:
        u = self.usage
        prompt = u["input"] + u["cache_read"] + u["cache_write"]
        causes = sorted(self.by_cause.items(), key=lambda kv: (-kv[1]["usd"], -kv[1]["count"]))
        return {
            "requests": self.requests,
            "errors": self.errors,
            "unpriced_requests": self.unpriced_requests,
            "models": dict(self.models.most_common()),
            "primary_model": self.models.most_common(1)[0][0] if self.models else None,
            "tokens": dict(u),
            "cost_usd": {k: round(v, 6) for k, v in self.cost.items()},
            "cache_hit_rate": round(u["cache_read"] / prompt, 4) if prompt else None,
            "cache_breaks": {
                "count": self.breaks,
                "wasted_usd": round(self.wasted_usd, 6),
                "tokens": self.break_tokens,
                "by_cause": {c: {"count": int(v["count"]), "usd": round(v["usd"], 6), "tokens": int(v["tokens"])}
                             for c, v in causes},
                "recent": list(self.recent_breaks),
            },
            "vexel": {
                "tokens_pruned": self.tokens_pruned,
                "offloaded_blocks": self.offloaded_blocks,
                "filtered_blocks": self.filtered_blocks,
                "est_savings_usd": round(self.savings_usd, 6),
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
        self._live_pruned: OrderedDict[str, int] = OrderedDict()  # conversation -> tokens pruned so far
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
    ) -> list[str]:
        """Account one finished request. `body` is what went upstream (for the
        forensics fingerprint); `usage` is the proxy's tap dict (in/out/...).
        Returns extra log lines (cache breaks)."""
        body = body if isinstance(body, dict) else {}
        model = model or (body.get("model") if isinstance(body.get("model"), str) else None)
        ok = isinstance(status, int) and status < 400
        norm = usage_from_tap(usage) if usage else None
        if norm is not None and not anthropic:
            # OpenAI: prompt_tokens includes cached tokens.
            norm["input"] = max(0, norm["input"] - norm["cache_read"])
        priced = price_for(model) if anthropic else None
        price = priced[1] if priced else None
        lines: list[str] = []
        event = None
        if anthropic and ok and norm is not None and body.get("messages"):
            with contextlib.suppress(Exception):  # forensics must never fail a request
                event = self.forensics.observe(body, norm, price)
            if event is not None:
                lines.append(format_break(event))
        pruned, new_pruned, offloaded, filtered = _pruned(result)
        with self._lock:
            live = 0
            if conversation is not None:
                live = self._live_pruned.get(conversation, 0)
            for bucket in self._buckets(_claude_session(body)):
                bucket.requests += 1
                if not ok:
                    bucket.errors += 1
                if model:
                    bucket.models[model] += 1
                bucket.tokens_pruned += pruned
                bucket.offloaded_blocks += offloaded
                bucket.filtered_blocks += filtered
                if norm is not None:
                    for k in USAGE_KEYS:
                        bucket.usage[k] += norm[k]
                    if price is not None:
                        for k, v in cost(norm, price).items():
                            bucket.cost[k] += v
                        bucket.savings_usd += _savings(norm, price, live, new_pruned, pruned)
                    elif norm["input"] or norm["output"] or norm["cache_read"]:
                        bucket.unpriced_requests += 1
                if event is not None:
                    bucket.add_break(event)
            if conversation is not None and new_pruned and ok:
                self._live_pruned[conversation] = live + new_pruned
                self._live_pruned.move_to_end(conversation)
                while len(self._live_pruned) > MAX_TRACKED_CONVERSATIONS:
                    self._live_pruned.popitem(last=False)
        return lines

    # ---- reading ---------------------------------------------------------

    def snapshot(self, session: str | None = None) -> dict[str, Any]:
        with self._lock:
            data = self.total.snapshot()
            data["uptime_seconds"] = round(self._clock() - self.started_at, 1)
            data["started_at"] = self.started_at
            if self.offload is not None and hasattr(self.offload, "count"):
                data["vexel"]["offload_writes"] = self.offload.count
                data["vexel"]["offload_dir"] = str(getattr(self.offload, "directory", ""))
            data["vexel"]["savings_label"] = "API-equivalent, estimated"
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
    """Add one session snapshot to the cumulative `proxy` section of stats.json."""

    def add(key: str, value: float) -> None:
        current = proxy.get(key, 0)
        proxy[key] = (current if isinstance(current, (int, float)) else 0) + value

    add("sessions", 1)
    add("requests", snap["requests"])
    add("cost_usd", snap["cost_usd"]["total"])
    add("output_usd", snap["cost_usd"]["output"])
    add("cache_read_usd", snap["cost_usd"]["cache_read"])
    add("cache_write_usd", snap["cost_usd"]["cache_write"])
    add("input_usd", snap["cost_usd"]["input"])
    add("cache_read_tokens", snap["tokens"]["cache_read"])
    add("cache_write_tokens", snap["tokens"]["cache_write"])
    add("input_tokens", snap["tokens"]["input"])
    add("output_tokens", snap["tokens"]["output"])
    add("cache_breaks", snap["cache_breaks"]["count"])
    add("wasted_usd", snap["cache_breaks"]["wasted_usd"])
    add("tokens_pruned", snap["vexel"]["tokens_pruned"])
    add("est_savings_usd", snap["vexel"]["est_savings_usd"])
    recent = proxy.get("recent_sessions") if isinstance(proxy.get("recent_sessions"), list) else []
    recent.append({
        "ended_at": round(ended_at),
        "duration_seconds": snap["uptime_seconds"],
        "requests": snap["requests"],
        "primary_model": snap["primary_model"],
        "cost_usd": snap["cost_usd"]["total"],
        "cache_hit_rate": snap["cache_hit_rate"],
        "cache_breaks": snap["cache_breaks"]["count"],
        "wasted_usd": snap["cache_breaks"]["wasted_usd"],
        "top_cause": next(iter(snap["cache_breaks"]["by_cause"]), None),
        "tokens_pruned": snap["vexel"]["tokens_pruned"],
        "est_savings_usd": snap["vexel"]["est_savings_usd"],
    })
    proxy["recent_sessions"] = recent[-MAX_RECENT_SESSIONS:]


def _pruned(result: dict[str, Any]) -> tuple[int, int, int, int]:
    """(tokens not sent this request, of which newly pruned tail tokens,
    blocks offloaded this request, blocks filtered this request)."""
    decisions = result.get("decisions") or []
    offloaded = sum(1 for d in decisions if d.get("reason") == "offloaded")
    filtered = sum(1 for d in decisions if d.get("filter"))
    if result.get("mode") in ("tail", "new"):
        new = max(0, int(result.get("tail_before_tokens", 0)) - int(result.get("tail_after_tokens", 0)))
        return new, new, offloaded, filtered
    saved = max(0, int(result.get("before_tokens", 0)) - int(result.get("after_tokens", 0)))
    return saved, 0, offloaded, filtered


def _savings(usage: dict[str, int], price: ModelPrice, live: int, new_pruned: int, pruned: int) -> float:
    """USD this request did not spend because of Vexel (estimate)."""
    per = price.input / 1_000_000
    if new_pruned or live:
        # Earlier pruned tail would be a cache read now; the new pruned tail a cache write.
        read = live * per * price.read if usage["cache_read"] else live * per
        return read + new_pruned * per * write_rate(usage, price)
    return pruned * per  # stateless pruning: billed as plain input
