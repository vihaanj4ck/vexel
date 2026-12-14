"""Wire-level cache-break forensics for Anthropic /v1/messages (CLI proxy only).

Anthropic's prompt cache is a byte prefix over `tools` -> `system` ->
`messages`. After every successful turn the proxy remembers, per
conversation, a fingerprint of what it put on the wire (hashes of `tools`,
`system` and every message, chained) and how many tokens that turn left in
the cache (`cache_read_input_tokens + cache_creation_input_tokens`).

On the next turn of the same conversation, the tokens that were in the cache
but were not read back are the cache miss:

    missed = previous turn's cached tokens - this turn's cache_read_input_tokens

Normally that is zero: an append-only conversation reads back everything it
wrote. A miss of at least `MIN_BREAK_TOKENS` is a cache break, and the
fingerprint diff names the cause:

* `tools_changed`   tool definitions changed (an MCP server connected, ...)
* `system_changed`  the system prompt changed (CLAUDE.md edited, ...)
* `message_edited_at_<i>`  message i was mutated (edit, compaction, rewrite)
* `ttl_or_upstream_eviction`  the wire prefix was byte-identical, so the
  entry expired (TTL) or was evicted on Anthropic's side

The dollar penalty is what the miss cost compared with reading those tokens
from cache: tokens rewritten as cache writes at the write rate, plus tokens
billed as uncached input, minus the cache-read price of all of them.

Only hashes and token counts are kept in memory; no content is stored.
`cache_control` markers are ignored when hashing (they move every turn).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable

from vexel_cli.pricing import ModelPrice, fmt_tokens, fmt_usd, write_rate

# Anthropic's smallest cacheable prefix is 1,024 tokens: smaller misses are noise.
MIN_BREAK_TOKENS = 1024
MAX_SESSIONS = 64
MAX_CANDIDATES = 4  # distinct (tools, system) shapes remembered per conversation
TTL_5M_SECONDS = 300

CAUSE_LABELS = {
    "tools_changed": "tools",
    "system_changed": "system",
    "ttl_or_upstream_eviction": "ttl",
}


def cause_label(cause: str) -> str:
    """Short label for a cause, as the status line shows it."""
    if cause.startswith("message_edited_at_"):
        return "edit"
    return CAUSE_LABELS.get(cause, cause)


def _strip(value: Any) -> Any:
    if isinstance(value, dict):
        return {k: _strip(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [_strip(v) for v in value]
    return value


def _digest(value: Any) -> str:
    blob = json.dumps(_strip(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()[:32]


@dataclass(frozen=True)
class Fingerprint:
    model: str
    tools: str
    system: str
    messages: tuple[str, ...]  # chained: messages[i] identifies messages 0..i


def fingerprint(body: dict[str, Any]) -> Fingerprint:
    chains: list[str] = []
    prev = ""
    for msg in body.get("messages") or []:
        prev = hashlib.sha256((prev + _digest(msg)).encode("ascii")).hexdigest()[:32]
        chains.append(prev)
    return Fingerprint(
        model=str(body.get("model") or ""),
        tools=_digest(body.get("tools") or []),
        system=_digest(body.get("system") or ""),
        messages=tuple(chains),
    )


def conversation_id(body: dict[str, Any]) -> str:
    """Conversation identity: model + first message (a side request on another
    model, or another conversation, never looks like a break)."""
    messages = body.get("messages") or [None]
    return _digest({"model": body.get("model"), "first": messages[0]})


def classify(prev: Fingerprint, cur: Fingerprint) -> tuple[str | None, int | None]:
    """(cause, message index) of the first divergence of `cur` from `prev`;
    (None, None) if `cur` only appends to `prev`, ("rewind", n) if it is a
    strict prefix of it (a user rewind: the shared part is still cached)."""
    if prev.tools != cur.tools:
        return "tools_changed", None
    if prev.system != cur.system:
        return "system_changed", None
    for i, (a, b) in enumerate(zip(prev.messages, cur.messages)):
        if a != b:
            return f"message_edited_at_{i}", i
    if len(cur.messages) < len(prev.messages):
        return "rewind", len(cur.messages)
    return None, None


def _shared(prev: Fingerprint, cur: Fingerprint) -> tuple[int, int, int]:
    """Sort key: how much of `prev` the current request still shares."""
    n = 0
    if prev.tools == cur.tools and prev.system == cur.system:
        for a, b in zip(prev.messages, cur.messages):
            if a != b:
                break
            n += 1
    return int(prev.tools == cur.tools), int(prev.tools == cur.tools and prev.system == cur.system), n


@dataclass
class _Turn:
    fp: Fingerprint
    cached: int  # tokens this turn left in the cache (read + written)
    at: float  # wall clock


@dataclass
class BreakEvent:
    at: float
    conversation: str
    model: str
    cause: str
    message_index: int | None
    missed_tokens: int  # cached last turn, not read back this turn
    rewritten_tokens: int  # ... re-sent as cache writes
    uncached_tokens: int  # ... re-sent as uncached input
    penalty_usd: float | None  # None: model not priced
    idle_seconds: float
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def label(self) -> str:
        return cause_label(self.cause)

    def to_dict(self) -> dict[str, Any]:
        return {
            "at": dt.datetime.fromtimestamp(self.at, dt.timezone.utc).replace(microsecond=0)
            .isoformat().replace("+00:00", "Z"),
            "conversation": self.conversation[:12],
            "model": self.model,
            "cause": self.cause,
            "label": self.label,
            "message_index": self.message_index,
            "missed_tokens": self.missed_tokens,
            "rewritten_tokens": self.rewritten_tokens,
            "uncached_tokens": self.uncached_tokens,
            "penalty_usd": None if self.penalty_usd is None else round(self.penalty_usd, 6),
            "idle_seconds": round(self.idle_seconds, 1),
        }


def penalty(rewritten: int, uncached: int, usage: dict[str, int], price: ModelPrice) -> float:
    """USD lost versus reading `rewritten + uncached` tokens from cache."""
    per = price.input / 1_000_000
    paid = rewritten * per * write_rate(usage, price) + uncached * per
    would = (rewritten + uncached) * per * price.read
    return max(0.0, paid - would)


def _idle(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def format_break(event: BreakEvent) -> str:
    cost = f"-{fmt_usd(event.penalty_usd)}" if event.penalty_usd is not None else "cost n/a"
    line = (f"CACHE BREAK: {cost} | cause={event.cause} | "
            f"{fmt_tokens(event.missed_tokens)} tokens rewritten")
    if event.idle_seconds >= 1:
        line += f" | idle {_idle(event.idle_seconds)}"
        if event.cause == "ttl_or_upstream_eviction" and event.idle_seconds > TTL_5M_SECONDS:
            line += " (past the 5-min TTL)"
    return line


class CacheForensics:
    """Per-conversation fingerprints of the previous successful turn, bounded (LRU)."""

    def __init__(self, *, max_sessions: int = MAX_SESSIONS, min_break_tokens: int = MIN_BREAK_TOKENS,
                 clock: Callable[[], float] = time.time) -> None:
        self.max_sessions = max_sessions
        self.min_break_tokens = min_break_tokens
        self._clock = clock
        self._turns: OrderedDict[str, list[_Turn]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._turns)

    def observe(
        self,
        body: dict[str, Any],
        usage: dict[str, int] | None,
        price: ModelPrice | None,
        *,
        fp: Fingerprint | None = None,
    ) -> BreakEvent | None:
        """Compare this turn (the body as sent upstream, plus its normalized
        usage) with the conversation's previous turn. Only turns with usage
        (successful responses) become the new baseline."""
        if usage is None:
            return None
        fp = fp or fingerprint(body)
        key = conversation_id(body)
        now = self._clock()
        history = self._turns.get(key, [])
        event = None
        if history:
            # Interleaved requests with another system prompt or tool set (side
            # queries) keep their own baseline: compare with the closest one.
            prev = max(reversed(history), key=lambda t: _shared(t.fp, fp))
            event = self._check(key, prev, fp, usage, price, now)
        turn = _Turn(fp, usage["cache_read"] + usage["cache_write"], now)
        history = [t for t in history if (t.fp.tools, t.fp.system) != (fp.tools, fp.system)]
        history.append(turn)
        self._turns[key] = history[-MAX_CANDIDATES:]
        self._turns.move_to_end(key)
        while len(self._turns) > self.max_sessions:
            self._turns.popitem(last=False)
        return event

    def _check(self, key: str, prev: _Turn, fp: Fingerprint, usage: dict[str, int],
               price: ModelPrice | None, now: float) -> BreakEvent | None:
        if prev.cached <= 0:
            return None
        cause, index = classify(prev.fp, fp)
        if cause == "rewind":
            return None  # a user rewind: the shared prefix is read, the rest was never needed
        missed = max(0, prev.cached - usage["cache_read"])
        if missed < self.min_break_tokens:
            return None
        rewritten = min(usage["cache_write"], missed)
        uncached = min(usage["input"], missed - rewritten)
        return BreakEvent(
            at=now,
            conversation=key,
            model=fp.model,
            cause=cause or "ttl_or_upstream_eviction",
            message_index=index,
            missed_tokens=missed,
            rewritten_tokens=rewritten,
            uncached_tokens=uncached,
            penalty_usd=None if price is None else penalty(rewritten, uncached, usage, price),
            idle_seconds=max(0.0, now - prev.at),
        )
