"""Tail-only prefix tracking for Anthropic /v1/messages (CLI proxy only).

Clients send the whole conversation on every turn. What the API has already seen
must not change: it would lose the prompt cache, and on Claude Opus 5.6 / Sonnet
5.6 every `thinking` block is signed over the `system`, the `tools` and all
messages before it, so a changed history is refused with HTTP 400. That holds
whether or not the client uses prompt caching.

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
* Every message up to the last assistant message has been sent, by Vexel or not
  (`claude --continue` between two `vexel claude` runs). It is replayed as
  recorded, or left as received if there is no record of it.
* With a `state_dir`, every record is also saved to disk (atomic write, one
  file per conversation, bounded by count and age), so a restarted proxy
  replays the exact bytes it sent before the restart. Each record stores the
  `pruner_version` and offload configuration it was written with; a prefix is
  replayed as recorded even when either has changed since. Records are kept for
  30 days; one that could not be written is written on the next turn.
* Matching ignores `cache_control` markers, because clients move the
  breakpoint every turn, and treats a string as the one text block it stands
  for, because clients send the same message in both forms. The markers and the
  form in the forwarded request are always the client's current ones; only text
  content is replayed from the record. Records of v0.5.0 and older, which told
  the two forms apart, are still found (`_legacy_replay`).
* Messages are chained: message i matches only if every message before it
  matched too, so a rewind, edit or branch replays just the shared part.
* A message thread (`threads.py`) sends only its new messages. They are pruned
  with the context the thread had, and how each tool result was sent is added to
  the conversation's record. When the thread ends, the client sends the whole
  history again, with Claude's replies in the client's own form, so there the
  results are recognized one by one and replayed as they were sent.
* A request that resumes a paused response (`resumption` with a token) replays
  what is on record and leaves every other message as received.
* Memory is bounded: at most `max_conversations` (LRU) with a TTL, and at most
  `max_entries` recorded messages per conversation. Nothing here is imported
  by `backend/`.
"""

from __future__ import annotations

import contextlib
import hashlib
import json
import os
import re
import sys
import time
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

from vexel_cli.core import (
    PRUNER_VERSION,
    Patch,
    TailContext,
    _is_trimmed_text,
    _prefix_length,
    apply_patch,
    cache_breakpoint,
    chat_has_history,
    message_patch,
    prune_anthropic_tail,
    prune_chat_tail,
    uses_message_caching,
)
from vexel_cli.forensics import canonical
from vexel_cli.offload import offload_fingerprint
from vexel_cli.savings import trimmed_blocks
from vexel_cli.storage import write_atomic
from vexel_cli.threads import ThreadBook, ThreadState, previous_message_id, resumes_a_turn, thread_type
from vexel_cli.tools import reads_offload

DEFAULT_MAX_CONVERSATIONS = 128
DEFAULT_TTL_SECONDS = 3600.0  # in memory; Anthropic's longest cache TTL is 1 hour
DEFAULT_MAX_ENTRIES = 8192
DEFAULT_STATE_DIR = Path.home() / ".vexel" / "sessions"
DEFAULT_STATE_TTL_SECONDS = 30 * 24 * 3600.0  # on disk: as long as Claude Code keeps a session to resume
DEFAULT_MAX_STATE_FILES = 4096  # a month of sessions, each subagent being a conversation of its own
STATE_FORMAT = 1
_SWEEP_EVERY = 64  # writes between two cleanups of the state directory
_TMP_GRACE_SECONDS = 3600.0
_MAX_UNATTRIBUTED = 4096
_MAX_UNRECORDED_WARNINGS = 20
_RISK = ("Claude Opus 5.6 / Sonnet 5.6 refuse a request with HTTP 400 if messages before a `thinking` block are not "
         "exactly what was sent before")
_RESULT = "result:"  # prefix of the record entries that belong to one tool result, not to a chain
_STUB_SOURCE = re.compile(r"\[vexel: duplicate of earlier tool_result ([^\s\]]+)")


def strip_cache_control(value: Any) -> Any:
    """A copy of `value` without any `cache_control` keys, at any depth."""
    if isinstance(value, dict):
        return {k: strip_cache_control(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(value, list):
        return [strip_cache_control(v) for v in value]
    return value


def _sha(value: Any) -> str:
    blob = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()


def _digest(value: Any) -> str:
    return _sha(canonical(value))


def _as_strings(value: Any) -> Any:
    """`value` with the content of a message or tool result as a string wherever it is one text block."""
    if isinstance(value, list):
        return [_as_strings(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: _as_strings(v) for k, v in value.items()}
    if "role" in out or out.get("type") == "tool_result":
        match out.get("content"):
            case [{"type": "text", "text": str(text), **rest}] if not rest:
                out["content"] = text
    return out


def _legacy_digests(value: Any) -> list[str]:
    """What v0.5.0 and older may have recorded for `value`: they hashed it in the form
    the client used that time, which need not be the one it uses now."""
    received = strip_cache_control(value)
    return list(dict.fromkeys(map(_sha, (received, _as_strings(received), canonical(received)))))


def _first(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"first": messages[0] if messages else None}


def _chat_first(messages: list[dict[str, Any]]) -> dict[str, Any]:
    return {"chat": messages[: _prefix_length(messages) + 1]}


def conversation_key(body: dict[str, Any]) -> str:
    """Stable id of a conversation: its first message.

    `tools` and `system` are deliberately not part of it. Claude Code changes
    them mid-session (an MCP server connecting, a mode switch), and the history
    sent before such a change must still be replayed exactly as it was sent.
    Recorded rewrites depend only on the messages, so sharing them is safe."""
    return _digest(_first(body.get("messages") or []))


def _unknown_thread_key(session: str | None) -> str:
    """Where results sent on a thread this proxy does not know are recorded."""
    return _digest({"unknown thread": session})


def chat_conversation_key(messages: list[dict[str, Any]]) -> str:
    """Stable id of an OpenAI chat conversation: its leading system / developer
    messages plus the first message after them (a shared system prompt alone
    would merge unrelated conversations; chained hashes keep that safe anyway)."""
    return _digest(_chat_first(messages))


def _link(previous: str, digest: str) -> str:
    return hashlib.sha256((previous + digest).encode("ascii")).hexdigest()


def chain_hashes(key: str, messages: list[dict[str, Any]]) -> list[str]:
    """chain[i] identifies messages[0..i] in this conversation; equal chain
    hashes mean an identical history up to and including message i."""
    chains: list[str] = []
    prev = key
    for msg in messages:
        prev = _link(prev, _digest(msg))
        chains.append(prev)
    return chains


def _walk_legacy(key: str, messages: list[dict[str, Any]], patches: dict[str, Patch]) -> list[Patch]:
    """The recorded prefix of `messages` in `patches`, as v0.5.0 and older chained it from `key`."""
    replay: list[Patch] = []
    for msg in messages:
        found = next((link for d in _legacy_digests(msg) if (link := _link(key, d)) in patches), None)
        if found is None:
            break
        replay.append(patches[found])
        key = found
    return replay


def unrecorded(messages: list[dict[str, Any]], recorded: int) -> int:
    """How many messages after the first `recorded` ones the API has seen without Vexel
    having a record of them. An assistant message answers everything before it, so those
    were sent; 0 if the only ones are replies to what is on record."""
    answered = next((i for i in range(len(messages), 0, -1) if messages[i - 1].get("role") == "assistant"), 0)
    return answered - recorded if any(
        m.get("role") != "assistant" for m in messages[recorded:answered]) else 0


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


def _tool_results(msg: dict[str, Any]) -> list[tuple[int, dict[str, Any]]]:
    content = msg.get("content")
    return [(j, b) for j, b in enumerate(content if isinstance(content, list) else ())
            if isinstance(b, dict) and b.get("type") == "tool_result"]


def _result_keys(block: dict[str, Any]) -> list[str]:
    """The key of a tool result, then those v0.5.0 may have recorded it under."""
    def identity(form: dict[str, Any]) -> list[Any]:
        return [form.get("tool_use_id"), form.get("content"), bool(form.get("is_error"))]

    received = strip_cache_control(block)
    return list(dict.fromkeys(
        _RESULT + _sha(identity(form)) for form in (canonical(received), received, _as_strings(received))))


def _result_key(block: dict[str, Any]) -> str:
    return _result_keys(block)[0]


def _result_text(block: dict[str, Any]) -> str:
    content = block.get("content")
    if isinstance(content, list):
        return "".join(str(b.get("text") or "") for b in content if isinstance(b, dict))
    return content if isinstance(content, str) else ""


def sent_on_thread(messages: list[dict[str, Any]], earlier: set[Any], records: list[dict[str, Patch]]) -> list[Patch]:
    """How `messages` were sent, as far as the tool results in them are on record.
    Only tool results are ever rewritten, so any other message is sent as it is.
    Stops before a result that is new or was changed, and before a duplicate stub
    whose source is no longer in the history (`earlier`: the ids of the tool results
    before `messages`)."""
    out: list[Patch] = []
    pending: list[Patch] = []  # messages without results; they count once a known result follows
    sources = set(earlier)
    for msg in messages:
        patch: list[tuple[int, int | None, str]] = []
        results = _tool_results(msg)
        for j, block in results:
            entry = next((r[key] for key in _result_keys(block) for r in records if key in r), None)
            if entry is None:
                return out
            for _, sub, text in entry:
                stub = _STUB_SOURCE.match(text)
                if stub and stub.group(1) not in sources:
                    return out
                patch.append((j, sub, text))
            sources.add(block.get("tool_use_id"))
        pending.append(tuple(patch))
        if results:
            out += pending
            pending = []
    return out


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
        self._unrecorded_warnings = 0
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        self.threads = ThreadBook()
        # Results that came in on a thread this proxy did not know, so without their call.
        self._unattributed: OrderedDict[str, None] = OrderedDict()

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
                    "in memory and saving is retried every turn. If the proxy stops before it works, what was trimmed "
                    f"since is lost and the session may not go on: {_RISK}"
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

    def match(self, body: dict[str, Any], session: str | None = None) -> tuple[str, list[str], list[Patch]]:
        """(conversation key, chain hashes, recorded patches of the longest
        matching prefix). Read-only apart from LRU / TTL bookkeeping and
        loading a saved record from disk."""
        key, chains, replay = self._match(_first(body["messages"]), body["messages"])
        if replay and len(replay) < len(chains):
            # Sent on a thread since: by a known one, or by one this proxy did not know.
            found = (self._conversations.get(key), self._lookup(_unknown_thread_key(session), self._clock()))
            earlier = {b.get("tool_use_id") for m in body["messages"][: len(replay)] for _, b in _tool_results(m)}
            replay += sent_on_thread(body["messages"][len(replay):], earlier,
                                     [c.patches for c in found if c is not None])
        return key, chains, replay

    def replay(self, body: dict[str, Any], session: str | None = None) -> dict[str, Any]:
        """`body` with the messages on record as they were sent, and nothing else changed:
        nothing new is trimmed and nothing is recorded. For requests that carry a
        conversation without being a turn of it (`count_tokens`)."""
        messages = body["messages"]
        if not messages or thread_type(body) == "continue":
            return body
        _, _, patches = self.match(body, session)
        if not any(patches):
            return body
        sent = [apply_patch(msg, patch) for msg, patch in zip(messages, patches)]
        return {**body, "messages": sent + messages[len(sent):]}

    def _match(self, first: dict[str, Any], messages: list[dict[str, Any]]) -> tuple[str, list[str], list[Patch]]:
        key = _digest(first)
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
        if unrecorded(messages, len(replay)):
            replay = self._legacy_replay(key, first, messages, replay, now)
        return key, chains, replay

    def _legacy_replay(self, key: str, first: dict[str, Any], messages: list[dict[str, Any]],
                       replay: list[Patch], now: float) -> list[Patch]:
        """`replay`, or the longer prefix that v0.5.0 or older recorded. What is found joins
        the conversation, so the next turn has it under today's hashes. The old file
        stays (it expires like any other), for a proxy of that version."""
        conv = self._conversations.get(key)
        records = [conv] if conv is not None else []
        starts = _legacy_digests(first)
        records += [old for start in starts if start != key and (old := self._load(start, now)) is not None]
        source = None
        for record in records:
            for start in starts:
                found = _walk_legacy(start, messages, record.patches)
                if len(found) > len(replay):
                    replay, source = found, record
        if source is not None and source is not conv:
            if conv is None:
                self._conversations[key] = source
            else:
                for chain, patch in source.patches.items():
                    conv.patches.setdefault(chain, patch)
        return replay

    def record(
        self,
        key: str,
        chains: list[str],
        raw: list[dict[str, Any]],
        sent: list[dict[str, Any]],
        offload: Any = None,
        *,
        save: bool = True,
    ) -> None:
        """Remember how each message was sent upstream this turn. `save`: on disk too
        (else with the conversation's next turn)."""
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
        if conv.unsaved and save:
            self._save(key, conv)
        self._evict(now)

    def _warn_unrecorded(self, messages: int, joined: bool) -> None:
        """A session that has already started is not, or not all, on record."""
        self._unrecorded_warnings += 1
        if self._unrecorded_warnings > _MAX_UNRECORDED_WARNINGS:
            return
        what = (f"no saved record of a session that has already started ({messages} messages)" if joined else
                f"{messages} messages of this session were sent outside Vexel, or their record was lost")
        self._warn(f"vexel: warning: {what}; they are forwarded untouched. If Vexel trimmed anything in this session "
                   f"before, the API may refuse it now: {_RISK}. If that happens, start a new session")
        if self._unrecorded_warnings == _MAX_UNRECORDED_WARNINGS:
            self._warn("vexel: further sessions without a record will not be reported")

    def _record_results(self, key: str, raw: list[dict[str, Any]], sent: list[dict[str, Any]], offload: Any) -> None:
        """Remember how each tool result of a thread's new messages was sent."""
        now = self._clock()
        conv = self._lookup(key, now)
        if conv is None:
            conv = self._conversations[key] = _Conversation(now, self.pruner_version, offload_fingerprint(offload))
        for raw_msg, sent_msg in zip(raw, sent):
            patch = message_patch(raw_msg, sent_msg) or ()
            for j, block in _tool_results(raw_msg):
                entry = tuple((0, sub, text) for at, sub, text in patch if at == j)
                if conv.patches.get(_result_key(block)) != entry:
                    conv.patches[_result_key(block)] = entry
                    conv.unsaved = True
        if len(conv.patches) > 2 * self.max_entries:
            results = [k for k in conv.patches if k.startswith(_RESULT)]
            for k in results[: len(conv.patches) - 2 * self.max_entries]:
                del conv.patches[k]
        if conv.unsaved:
            self._save(key, conv)
        self._evict(now)

    def note_reply(self, result: dict[str, Any], reply: dict[str, Any]) -> None:
        """The request `prune` returned `result` for was answered with `reply`: its id
        can now be continued."""
        state = result.get("thread")
        if isinstance(state, ThreadState):
            self.threads.add(state, reply, self._clock())

    def _mark_read_backs(self, result: dict[str, Any], messages: list[dict[str, Any]], first_new: int,
                         context: TailContext, offload: Any) -> None:
        """Mark the read-backs among the messages from `first_new` on: they are sent as
        received, like a replayed prefix, but were not in a request before. A result
        whose call is unknown is one if its text is that of an offload file; if not, it is
        looked at again once a request carries the call."""
        for decision in result["decisions"]:
            if decision["reason"] != "prefix_replay" or decision["role"] != "tool":
                continue
            index = decision["message_index"]
            if index < first_new and not self._unattributed:
                continue
            block = messages[index]["content"][decision["block_index"]]
            key, call, text = _result_key(block), context.calls.get(block.get("tool_use_id")), _result_text(block)
            if index < first_new and key not in self._unattributed:
                continue
            if call is not None:
                self._unattributed.pop(key, None)
                found = reads_offload(call, getattr(offload, "directory", None)) or _is_trimmed_text(
                    context.trimmed, text, call)
            else:
                holds = getattr(offload, "holds", None)
                found = holds is not None and holds(text)
                if not found:
                    self._unattributed[key] = None
                    while len(self._unattributed) > _MAX_UNATTRIBUTED:
                        self._unattributed.popitem(last=False)
            if found:
                decision["read_back"] = block.get("tool_use_id")

    def _prune_continue(self, body: dict[str, Any], session: str | None, offload: Any,
                        dedup_min_tokens: int) -> dict[str, Any]:
        """The new messages of a thread. The API holds what came before them, so they
        are all there is to prune, whether or not they carry a breakpoint."""
        messages = body["messages"]
        previous = previous_message_id(body)
        parent = self.threads.get(previous, self._clock())
        key = parent.key if parent is not None else _unknown_thread_key(session)
        context = parent.context.copy() if parent is not None else TailContext()
        replay: list[Patch] = []
        conv = self._lookup(key, self._clock())
        if conv is not None:  # the same request again, after a lost response
            replay = sent_on_thread(messages, {source.id for source in context.seen.values()}, [conv.patches])
        recorded = len(replay)
        if parent is None or resumes_a_turn(body):
            replay += [()] * (len(messages) - recorded)
        result = prune_anthropic_tail(body, replay, offload=offload, dedup_min_tokens=dedup_min_tokens,
                                      context=context)
        self._record_results(key, messages, result["messages"], offload)
        self._mark_read_backs(result, messages, recorded, context, offload)

        held = parent.messages if parent is not None else 0
        for decision in result["decisions"]:
            decision["message_index"] += held
        blocks = parent.trimmed if parent is not None else ()
        result.update(mode="thread", held_messages=held, held_blocks=blocks, thread_known=parent is not None,
                      conversation=key)
        at = cache_breakpoint(body)
        if body.get("cache_control") is not None:
            at = (held + len(messages) - 1, 1 << 30)
        elif at is not None:
            at = (held + at[0], at[1])
        elif parent is not None:
            at = parent.breakpoint
        result["cache_breakpoint"] = at
        result["thread"] = ThreadState(
            key, held + len(messages), context, tuple(b[:3] for b in trimmed_blocks(result)), at, previous)
        return result

    def prune(
        self,
        body: dict[str, Any],
        *,
        session: str | None = None,
        offload: Any = None,
        dedup_min_tokens: int = 40,
    ) -> dict[str, Any]:
        """Prune an Anthropic request body, replaying the known prefix. Whether the
        client uses prompt caching makes no difference. A request either:

        * replays its recorded prefix byte-identical and prunes only the new
          tail (`mode="tail"`), whatever pruner version / offload settings
          produced the record. Messages between the two that were answered but
          are not on record (`unrecorded_messages`) are left as received;
        * is a new conversation with no history yet (`mode="new"`): nothing has
          been sent, so its messages are tail-pruned and recorded; or
        * already has history the tracker never saw (`mode="join"`): it is
          forwarded untouched and recorded as sent, so retroactive pruning can
          never rewrite turns the upstream already has.

        A request that resumes a paused response replays what is on record and
        forwards the rest as received (`mode="resumption"`); one that only enables
        resumption is handled like any other. On a message thread only the new
        messages are in the request (`mode="thread"`). `session`: any name for the client's
        session, to find what was sent on a thread the proxy did not know.
        """
        messages = body["messages"]
        thread, resumed = thread_type(body), resumes_a_turn(body)
        if thread == "continue":
            return self._prune_continue(body, session, offload, dedup_min_tokens)
        if not messages:
            result = prune_anthropic_tail(body, [])
            result.update(mode="new", prefix_replayed=0)
            return result

        key, chains, replay = self.match(body, session)
        conv = self._conversations.get(key)
        context = TailContext()
        join = not replay and has_history(messages)
        recorded = len(replay)
        missing = unrecorded(messages, recorded)
        # A thread's messages without a tool result are not recorded, and never changed.
        if missing and (not thread or any(map(_tool_results, messages[recorded: recorded + missing]))):
            self._warn_unrecorded(missing if recorded else len(messages), not recorded)
        # Sent as received (an unchanged patch): what the API has answered, everything on a
        # mid-session join, and on a paused turn every message that is not on record.
        replay = replay + [()] * (len(messages) - recorded if join or resumed else missing)
        result = prune_anthropic_tail(body, replay, offload=offload, dedup_min_tokens=dedup_min_tokens,
                                      context=context)
        # Read-backs in turns sent outside Vexel are not this proxy's.
        first_new = len(messages) if join else recorded if thread or resumed else recorded + missing
        self._mark_read_backs(result, messages, first_new, context, offload)
        if thread:
            result["thread"] = ThreadState(key, len(messages), context, tuple(b[:3] for b in trimmed_blocks(result)),
                                           cache_breakpoint(body))
        if resumed:
            result.update(mode="resumption", prefix_replayed=recorded)
        elif join:
            result.update(mode="join", prefix_replayed=0, joined_messages=len(messages))
        elif replay:
            assert conv is not None
            result.update(prefix_source=conv.source, recorded_pruner_version=conv.pruner_version,
                          prefix_replayed=recorded, unrecorded_messages=missing)
        else:
            result["mode"] = "new"
        # A single uncached request (a title, a summary) leaves no file behind.
        self.record(key, chains, messages, result["messages"], offload,
                    save=has_history(messages) or bool(thread) or uses_message_caching(body))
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
        key, chains, replay = self._match(_chat_first(messages), messages)
        conv = self._conversations.get(key)
        if not replay and chat_has_history(messages):
            result = prune_chat_tail(messages, [()] * len(messages), dedup_min_tokens=dedup_min_tokens)
            result.update(mode="join", prefix_replayed=0, joined_messages=len(messages))
            self.record(key, chains, messages, messages, offload)
            return result
        recorded = len(replay)
        missing = unrecorded(messages, recorded)
        result = prune_chat_tail(messages, replay + [()] * missing, offload=offload, dedup_min_tokens=dedup_min_tokens)
        if replay:
            assert conv is not None
            result.update(prefix_source=conv.source, recorded_pruner_version=conv.pruner_version,
                          prefix_replayed=recorded, unrecorded_messages=missing)
        else:
            result["mode"] = "new"
        self.record(key, chains, messages, result["messages"], offload)
        return result
