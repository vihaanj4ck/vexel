"""Tail-only prefix tracking for Anthropic /v1/messages (CLI proxy only).

Claude Code sends the whole conversation on every turn, either with top-level
(automatic) `cache_control` or with a breakpoint on the newest message. Applied
statelessly, Vexel would have to freeze the entire history to keep Anthropic's
cache-read discount, so nothing would ever be pruned.

The `PrefixTracker` remembers, per conversation, what it last sent upstream for
every message. On the next turn, the longest prefix of the incoming messages that
matches what was sent before is rebuilt with exactly the same content (so
Anthropic's prefix lookup still hits, and `thinking` blocks stay bound to an
unchanged history), and only the newly appended, uncached tail is pruned.

* Already-sent history is never rewritten. A conversation the tracker has no
  record of that already has history (a proxy restart without saved state, a
  `claude --continue` of a session the proxy never saw, an expired record) is
  passed through byte-identical, and recorded as sent, so only messages
  appended after that point are pruned.
* With a `state_dir`, every record is also saved to disk (atomic write, one
  file per conversation, bounded by count and age), so a restarted proxy
  replays the exact bytes it sent before the restart. Each record stores the
  `pruner_version` and offload configuration it was written with; a prefix is
  replayed as recorded even when either has changed since. Records are kept for
  30 days; one that could not be written is written on the next turn.
* Matching ignores `cache_control` markers, because clients move the
  breakpoint every turn. The markers in the forwarded request are always the
  client's current ones; only text content is replayed from the record.
* Messages are chained: message i matches only if every message before it
  matched too, so a rewind, edit or branch replays just the shared part.
* Memory is bounded: at most `max_conversations` (LRU) with a TTL, and at most
  `max_entries` recorded messages per conversation. Nothing here is imported
  by `backend/`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from vexel_cli.core import (
    PRUNER_VERSION,
    Patch,
    _prefix_length,
    chat_has_history,
    message_patch,
    prune_anthropic,
    prune_anthropic_tail,
    prune_chat_tail,
    uses_message_caching,
)
from vexel_cli.offload import offload_fingerprint
from vexel_cli.storage import write_atomic

DEFAULT_MAX_CONVERSATIONS = 128
DEFAULT_TTL_SECONDS = 3600.0  # in memory; Anthropic's longest cache TTL is 1 hour
DEFAULT_MAX_ENTRIES = 8192
DEFAULT_STATE_DIR = Path.home() / ".vexel" / "sessions"
DEFAULT_STATE_TTL_SECONDS = 30 * 24 * 3600.0  # on disk: as long as Claude Code keeps a session to resume
DEFAULT_MAX_STATE_FILES = 4096  # a month of sessions, each subagent being a conversation of its own
STATE_FORMAT = 1
_SWEEP_EVERY = 64  # writes between two cleanups of the state directory
_TMP_GRACE_SECONDS = 3600.0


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
    """Stable id of a conversation: its first message.

    `tools` and `system` are deliberately not part of it. Claude Code changes
    them mid-session (an MCP server connecting, a mode switch), and the history
    sent before such a change must still be replayed exactly as it was sent.
    Recorded rewrites depend only on the messages, so sharing them is safe."""
    messages = body.get("messages") or [None]
    return _digest({"first": messages[0]})


def chat_conversation_key(messages: list[dict[str, Any]]) -> str:
    """Stable id of an OpenAI chat conversation: its leading system / developer
    messages plus the first message after them (a shared system prompt alone
    would merge unrelated conversations; chained hashes keep that safe anyway)."""
    return _digest({"chat": messages[: _prefix_length(messages) + 1]})


def chain_hashes(key: str, messages: list[dict[str, Any]]) -> list[str]:
    """chain[i] identifies messages[0..i] in this conversation; equal chain
    hashes mean an identical history up to and including message i."""
    chains: list[str] = []
    prev = key
    for msg in messages:
        prev = hashlib.sha256((prev + _digest(msg)).encode("ascii")).hexdigest()
        chains.append(prev)
    return chains


def has_history(messages: list[dict[str, Any]]) -> bool:
    """True if a request already carries earlier turns: more than one message,
    or any assistant turn / tool_result (e.g. resumed with `claude --continue`)."""
    if len(messages) > 1:
        return True
    for msg in messages:
        if msg.get("role") == "assistant":
            return True
        content = msg.get("content")
        if isinstance(content, list) and any(
            isinstance(b, dict) and b.get("type") == "tool_result" for b in content
        ):
            return True
    return False


class _Conversation:
    __slots__ = ("patches", "last_used", "pruner_version", "created_pruner_version", "offload", "source", "unsaved")

    def __init__(self, now: float, pruner_version: str, offload: str, source: str = "memory") -> None:
        self.patches: dict[str, Patch] = {}
        self.last_used = now
        self.pruner_version = pruner_version
        self.created_pruner_version = pruner_version
        self.offload = offload
        self.source = source
        self.unsaved = False  # changed since it was last written to disk


def _decode_patch(raw: Any) -> Patch | None:
    if not isinstance(raw, list):
        return None
    out = []
    for item in raw:
        if not (isinstance(item, list) and len(item) == 3):
            return None
        block, sub, text = item
        if not (isinstance(block, int) and (sub is None or isinstance(sub, int)) and isinstance(text, str)):
            return None
        out.append((block, sub, text))
    return tuple(out)


class PrefixTracker:
    """Bounded map of what the proxy already sent, per conversation; in memory,
    and on disk when `state_dir` is set."""

    def __init__(
        self,
        max_conversations: int = DEFAULT_MAX_CONVERSATIONS,
        ttl_seconds: float = DEFAULT_TTL_SECONDS,
        max_entries: int = DEFAULT_MAX_ENTRIES,
        clock: Callable[[], float] = time.monotonic,
        *,
        state_dir: str | os.PathLike[str] | None = None,
        state_ttl_seconds: float = DEFAULT_STATE_TTL_SECONDS,
        max_state_files: int = DEFAULT_MAX_STATE_FILES,
        pruner_version: str = PRUNER_VERSION,
        wall_clock: Callable[[], float] = time.time,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        if max_conversations < 1:
            raise ValueError("max_conversations must be >= 1")
        self.max_conversations = max_conversations
        self.ttl_seconds = ttl_seconds
        self.max_entries = max_entries
        self.state_dir = Path(state_dir).expanduser().resolve() if state_dir else None
        self.state_ttl_seconds = state_ttl_seconds
        self.max_state_files = max_state_files
        self.pruner_version = pruner_version
        self.persist_failed = False
        self._clock = clock
        self._wall = wall_clock
        self._warn = warn or (lambda m: print(m, file=sys.stderr, flush=True))
        self._writes = 0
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
        # Evicted records stay on disk (if persisted) and are reloaded on demand.
        while self._conversations:
            oldest = next(iter(self._conversations.values()))
            if now - oldest.last_used <= self.ttl_seconds:
                break
            self._conversations.popitem(last=False)
        while len(self._conversations) > self.max_conversations:
            self._conversations.popitem(last=False)

    # ---- disk persistence ----------------------------------------------

    def _path(self, key: str) -> Path:
        assert self.state_dir is not None
        return self.state_dir / f"{key}.json"

    def _load(self, key: str, now: float) -> _Conversation | None:
        if self.state_dir is None:
            return None
        path = self._path(key)
        try:
            data = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return None
        except (OSError, ValueError):
            return None  # unreadable / corrupt: treated as unknown (history passes through)
        try:
            if data.get("format") != STATE_FORMAT or data.get("key") != key:
                return None
            if self._wall() - float(data["updated_at"]) > self.state_ttl_seconds:
                with contextlib.suppress(OSError):
                    path.unlink()
                return None
            conv = _Conversation(now, str(data["pruner_version"]), str(data["offload"]), source="disk")
            conv.created_pruner_version = str(data.get("created_pruner_version", conv.pruner_version))
            for chain, raw in data["patches"].items():
                patch = _decode_patch(raw)
                if patch is None:
                    return None
                conv.patches[chain] = patch
        except (AttributeError, KeyError, TypeError, ValueError):
            return None
        return conv

    def _save(self, key: str, conv: _Conversation) -> None:
        """Write a record to disk. If that fails the record stays `unsaved` and
        is written on the conversation's next turn."""
        if self.state_dir is None:
            return
        record = {
            "format": STATE_FORMAT,
            "key": key,
            "pruner_version": conv.pruner_version,
            "created_pruner_version": conv.created_pruner_version,
            "offload": conv.offload,
            "updated_at": self._wall(),
            # Only rewritten text is stored; an unchanged message is just its chain hash.
            "patches": {chain: [list(edit) for edit in patch] for chain, patch in conv.patches.items()},
        }
        try:
            write_atomic(self._path(key), json.dumps(record, separators=(",", ":")))  # ASCII: lone surrogates survive
        except Exception as exc:  # noqa: BLE001 - never fail a request on bookkeeping
            if not self.persist_failed:  # once per outage
                self._warn(
                    f"vexel: cannot save prefix state to {self.state_dir} ({type(exc).__name__}); tracking continues "
                    "in memory and saving is retried every turn. Until it works, a restart passes already-sent "
                    "history through unpruned"
                )
            self.persist_failed = True
            return
        conv.unsaved = False
        if self.persist_failed:
            self.persist_failed = False
            self._warn(f"vexel: prefix state is being saved to {self.state_dir} again")
        self._writes += 1
        if self._writes % _SWEEP_EVERY == 1:
            self.sweep()

    def sweep(self) -> int:
        """Delete expired state files, then the oldest ones past
        `max_state_files`, plus temp files left by a crash. Returns files removed."""
        if self.state_dir is None or not self.state_dir.is_dir():
            return 0
        removed = 0
        now = self._wall()
        records: list[tuple[float, Path]] = []
        with contextlib.suppress(OSError):
            for entry in os.scandir(self.state_dir):  # its stat() is free on Windows
                try:
                    mtime = entry.stat().st_mtime
                except OSError:
                    continue
                path = Path(entry.path)
                if path.suffix == ".tmp":
                    if now - mtime > _TMP_GRACE_SECONDS:
                        with contextlib.suppress(OSError):
                            path.unlink()
                            removed += 1
                elif path.suffix == ".json":
                    if now - mtime > self.state_ttl_seconds:
                        with contextlib.suppress(OSError):
                            path.unlink()
                            removed += 1
                    else:
                        records.append((mtime, path))
        records.sort()
        for _, path in records[: max(0, len(records) - self.max_state_files)]:
            with contextlib.suppress(OSError):
                path.unlink()
                removed += 1
        return removed

    # ---- matching / recording -------------------------------------------

    def _lookup(self, key: str, now: float) -> _Conversation | None:
        conv = self._conversations.get(key)
        if conv is None:
            conv = self._load(key, now)
            if conv is not None:
                self._conversations[key] = conv
        if conv is not None:
            self._conversations.move_to_end(key)
            conv.last_used = now
        return conv

    def match(self, body: dict[str, Any]) -> tuple[str, list[str], list[Patch]]:
        """(conversation key, chain hashes, recorded patches of the longest
        matching prefix). Read-only apart from LRU / TTL bookkeeping and
        loading a saved record from disk."""
        return self._match(conversation_key(body), body["messages"])

    def _match(self, key: str, messages: list[dict[str, Any]]) -> tuple[str, list[str], list[Patch]]:
        now = self._clock()
        self._evict(now)
        chains = chain_hashes(key, messages)
        conv = self._lookup(key, now)
        replay: list[Patch] = []
        if conv is not None:
            for chain in chains:
                patch = conv.patches.get(chain)
                if patch is None:
                    break
                replay.append(patch)
        return key, chains, replay

    def record(
        self,
        key: str,
        chains: list[str],
        raw: list[dict[str, Any]],
        sent: list[dict[str, Any]],
        offload: Any = None,
    ) -> None:
        """Remember how each message was sent upstream this turn (and save it)."""
        now = self._clock()
        conv = self._conversations.get(key)
        fingerprint = offload_fingerprint(offload)
        if conv is None:
            conv = self._conversations[key] = _Conversation(now, self.pruner_version, fingerprint)
        self._conversations.move_to_end(key)
        conv.last_used = now
        changed = conv.pruner_version != self.pruner_version or conv.offload != fingerprint
        for chain, raw_msg, sent_msg in zip(chains, raw, sent):
            patch = message_patch(raw_msg, sent_msg)
            if patch is None:  # cannot be replayed faithfully: stop the chain here
                break
            if conv.patches.get(chain) != patch:
                conv.patches[chain] = patch
                changed = True
        if len(conv.patches) > self.max_entries:
            # Drop stale branches (rewinds, edits); keep the live history.
            live = set(chains)
            conv.patches = {c: p for c, p in conv.patches.items() if c in live}
            changed = True
        conv.pruner_version = self.pruner_version
        conv.offload = fingerprint
        conv.source = "memory"  # loaded from disk at most once per process
        conv.unsaved = conv.unsaved or changed
        if conv.unsaved:
            self._save(key, conv)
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
        tracked. A cached request either:

        * replays its recorded prefix byte-identical and prunes only the new
          tail (`mode="tail"`), whatever pruner version / offload settings
          produced the record;
        * is a new conversation with no history yet (`mode="new"`): nothing has
          been sent, so its messages are tail-pruned and recorded; or
        * already has history the tracker never saw (`mode="join"`): it is
          forwarded untouched and recorded as sent, so retroactive pruning can
          never rewrite turns the upstream already has.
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
        conv = self._conversations.get(key)
        if not replay and has_history(messages):
            # Mid-session join: every message is replayed as an unchanged patch.
            result = prune_anthropic_tail(body, [()] * len(messages), dedup_min_tokens=dedup_min_tokens)
            result.update(mode="join", prefix_replayed=0, joined_messages=len(messages))
            self.record(key, chains, messages, messages, offload)
            return result

        result = prune_anthropic_tail(body, replay, offload=offload, dedup_min_tokens=dedup_min_tokens)
        if replay:
            assert conv is not None
            result["prefix_source"] = conv.source
            result["recorded_pruner_version"] = conv.pruner_version
        else:
            result["mode"] = "new"
        self.record(key, chains, messages, result["messages"], offload)
        return result

    def prune_chat(
        self,
        messages: list[dict[str, Any]],
        *,
        offload: Any = None,
        dedup_min_tokens: int = 40,
    ) -> dict[str, Any]:
        """Tail-only pruning for /v1/chat/completions, with the same guarantees
        as `prune`: a prefix sent before is replayed byte-identical (so the
        upstream's automatic prefix cache / KV reuse keeps hitting), only new
        messages are pruned, and a conversation that arrives with history the
        tracker never saw is forwarded untouched (`mode="join"`)."""
        if not messages:
            result = prune_chat_tail(messages, [])
            result.update(mode="new", prefix_replayed=0)
            return result
        key, chains, replay = self._match(chat_conversation_key(messages), messages)
        conv = self._conversations.get(key)
        if not replay and chat_has_history(messages):
            result = prune_chat_tail(messages, [()] * len(messages), dedup_min_tokens=dedup_min_tokens)
            result.update(mode="join", prefix_replayed=0, joined_messages=len(messages))
            self.record(key, chains, messages, messages, offload)
            return result
        result = prune_chat_tail(messages, replay, offload=offload, dedup_min_tokens=dedup_min_tokens)
        if replay:
            assert conv is not None
            result["prefix_source"] = conv.source
            result["recorded_pruner_version"] = conv.pruner_version
        else:
            result["mode"] = "new"
        self.record(key, chains, messages, result["messages"], offload)
        return result
