"""Tail-only prefix tracking for Anthropic /v1/messages (CLI proxy only).

Claude Code sends the whole conversation on every turn, either with top-level
(automatic) `cache_control` or with a breakpoint on the newest message. Applied
statelessly, Vexel would have to freeze the entire history to keep Anthropic's
cache-read discount, so nothing would ever be pruned.

The `PrefixTracker` remembers, per conversation, what it last sent upstream for
every message. On the next turn, the longest prefix of the incoming messages that
matches what was sent before is rebuilt with exactly the same content (so
Anthropic's prefix lookup still hits), and only the newly appended, uncached
tail is pruned. Tail pruning is itself prefix-pure, so losing the tracker's
memory (restart, eviction) costs time, not cache hits.

* Matching ignores `cache_control` markers, because clients move the
  breakpoint every turn. The markers in the forwarded request are always the
  client's current ones; only text content is replayed from memory.
* Messages are chained: message i matches only if every message before it
  matched too, so a rewind, edit or branch replays just the shared part.
* Memory is bounded: at most `max_conversations` (LRU) with a TTL, and at most
  `max_entries` recorded messages per conversation. Nothing is written to disk
  and nothing here is imported by `backend/`.
"""

from __future__ import annotations

import hashlib
import json
import time
from collections import OrderedDict
from typing import Any, Callable

from vexel_cli.core import (
    Patch,
    message_patch,
    prune_anthropic,
    prune_anthropic_tail,
    uses_message_caching,
)

DEFAULT_MAX_CONVERSATIONS = 128
DEFAULT_TTL_SECONDS = 3600.0  # Anthropic's longest cache TTL is 1 hour
DEFAULT_MAX_ENTRIES = 8192


def strip_cache_control(value: Any) -> Any:
    """A copy of `value` without any `cache_control` keys, at any depth."""
    if isinstance(value, dict):
        return {k: strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [strip_cache_control(v) for v in value]
    return value


def _digest(value: Any) -> str:
    blob = json.dumps(strip_cache_control(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()


def conversation_key(body: dict[str, Any]) -> str:
    """Stable id of a conversation: its tools, system prompt and first message."""
    messages = body.get("messages") or [None]
    return _digest({"tools": body.get("tools"), "system": body.get("system"), "first": messages[0]})


def chain_hashes(key: str, messages: list[dict[str, Any]]) -> list[str]:
    """chain[i] identifies messages[0..i] in this conversation; equal chain
    hashes mean an identical history up to and including message i."""
    chains: list[str] = []
    prev = key
    for msg in messages:
        prev = hashlib.sha256((prev + _digest(msg)).encode("ascii")).hexdigest()
        chains.append(prev)
    return chains


class _Conversation:
    __slots__ = ("patches", "last_used")

    def __init__(self, now: float) -> None:
        self.patches: dict[str, Patch] = {}
        self.last_used = now


class PrefixTracker:
    """Bounded in-memory map of what the proxy already sent, per conversation."""

    def __init__(
        self,
        max_conversations: int = DEFAULT_MAX_CONVERSATIONS,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if max_conversations < 1:
            raise ValueError("max_conversations must be >= 1")
        self.max_conversations = max_conversations
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self._clock = clock
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()

    def __len__(self) -> int:
        return len(self._conversations)

    def stats(self) -> dict[str, int]:
        return {
            "conversations": len(self._conversations),
            "entries": sum(len(c.patches) for c in self._conversations.values()),
        }

    def _evict(self, now: float) -> None:
        # Least recently used first, so expired entries sit at the front.
        while self._conversations:
            oldest = next(iter(self._conversations.values()))
            if now - oldest.last_used <= self.ttl_seconds:
                break
            self._conversations.popitem(last=False)
        while len(self._conversations) > self.max_conversations:
            self._conversations.popitem(last=False)

    def match(self, body: dict[str, Any]) -> tuple[str, list[str], list[Patch]]:
        """(conversation key, chain hashes, recorded patches of the longest
        matching prefix). Read-only apart from LRU / TTL bookkeeping."""
        now = self._clock()
        self._evict(now)
        messages = body["messages"]
        key = conversation_key(body)
        chains = chain_hashes(key, messages)
        conv = self._conversations.get(key)
        replay: list[Patch] = []
        if conv is not None:
            self._conversations.move_to_end(key)
            conv.last_used = now
            for chain in chains:
                patch = conv.patches.get(chain)
                if patch is None:
                    break
                replay.append(patch)
        return key, chains, replay

    def record(self, key: str, chains: list[str], raw: list[dict[str, Any]], sent: list[dict[str, Any]]) -> None:
        """Remember how each message was sent upstream this turn."""
        now = self._clock()
        conv = self._conversations.get(key)
        if conv is None:
            conv = self._conversations[key] = _Conversation(now)
        self._conversations.move_to_end(key)
        conv.last_used = now
        for chain, raw_msg, sent_msg in zip(chains, raw, sent):
            patch = message_patch(raw_msg, sent_msg)
            if patch is None:  # cannot be replayed faithfully: stop the chain here
                break
            conv.patches[chain] = patch
        if len(conv.patches) > self.max_entries:
            # Drop stale branches (rewinds, edits); keep the live history.
            live = set(chains)
            conv.patches = {c: p for c, p in conv.patches.items() if c in live}
        self._evict(now)

    def prune(
        self,
        body: dict[str, Any],
        *,
        epoch_token_threshold: int = 0,
        recency_tail: int = 0,
        offload: Any = None,
        dedup_min_tokens: int = 40,
    ) -> dict[str, Any]:
        """Prune an Anthropic request body, replaying the known prefix.

        Requests that cache no message (no top-level or message-level
        `cache_control`) go through the stateless `prune_anthropic` and are not
        tracked. Every cached request goes through `prune_anthropic_tail`: with
        the recorded prefix when one matches, and with an empty one on a miss
        (first turn, proxy restart, TTL expiry, changed `tools` / `system`, or
        a conversation first seen mid-session). Tail pruning is prefix-pure, so
        a miss sends the same history the proxy sent before it lost track, and
        never re-inflates it to raw for the rest of the session.
        """
        messages = body["messages"]
        if not uses_message_caching(body) or not messages:
            result = prune_anthropic(
                body, epoch_token_threshold=epoch_token_threshold, recency_tail=recency_tail,
                offload=offload, dedup_min_tokens=dedup_min_tokens,
            )
            result.update(mode="stateless", prefix_replayed=0)
            return result

        key, chains, replay = self.match(body)
        result = prune_anthropic_tail(body, replay, offload=offload, dedup_min_tokens=dedup_min_tokens)
        if not replay:
            result["mode"] = "new"
        self.record(key, chains, messages, result["messages"])
        return result
