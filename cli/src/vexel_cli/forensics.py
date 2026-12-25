"""Wire-level cache-break forensics for Anthropic /v1/messages (CLI proxy only).

Anthropic's prompt cache is a byte prefix over `tools` -> `system` ->
`messages`. After every successful turn the proxy remembers, per conversation,
a fingerprint of what it put on the wire (hashes only) and how many tokens that
turn left in the cache (`cache_read_input_tokens + cache_creation_input_tokens`).

A conversation is a tree, not a line: a rewind, a forked agent or a side
question continues from an earlier message while the main thread goes on. So
several branches are kept (`MAX_BRANCHES`, least recently used dropped first). A
new request is compared with the branch it shares most messages with, and only
the part it really shares is expected in the cache:

    missed = tokens cached up to the last shared turn - this turn's cache_read

Normally that is zero. A miss of at least `MIN_BREAK_TOKENS` is a cache break:

* `ttl_expired`     the cached entry was idle for longer than its TTL
* `model_changed`, `tools_changed`, `system_changed`, `speed_changed`,
  `tool_choice_changed`, `thinking_changed`, `effort_changed`,
  `params_changed`  that part of the request is different
* `message_edited_at_<i>`  message i was changed in place, with later history kept
  (0: the first message)
* `cache_ttl_changed`, `beta_header_changed`  nothing else differs but these
* `upstream_eviction`  everything matched and the TTL had not passed, so the
  entry was dropped on Anthropic's side

The cost of a break is reported in tokens: how many had to be written to the
cache again (wasted `cache_write` tokens), and how many were re-sent as plain
uncached input instead.

Hashes ignore `cache_control` markers (they move every turn) and treat a string
as the one text block it is shorthand for (Claude Code sends the same message
in both forms). No content is stored.

A message thread sends only its new messages. Its fingerprint goes on from the one
of the response it continues, with that request's `system` and `tools`. Claude's
replies are then identified by their tool calls (or their text), because the API's
form of a reply is not byte for byte the one the client sends back later.
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import time
from collections import OrderedDict
from dataclasses import dataclass, field, replace
from typing import Any, Callable, Mapping

from vexel_cli.usage import fmt_tokens

# Anthropic's smallest cacheable prefix is about 1,024 tokens: smaller misses are noise.
MIN_BREAK_TOKENS = 1024
MAX_SESSIONS = 64
MAX_BRANCHES = 32  # per conversation
TTL_5M_SECONDS = 300
TTL_1H_SECONDS = 3600

# Request settings that decide which cache a prompt can hit, most invalidating first.
_SETTINGS = ("model", "tools", "system", "speed", "tool_choice", "thinking", "effort", "params")
# Changes that need not invalidate anything: only blamed when nothing else explains the miss.
_WEAK_SETTINGS = ("cache_ttl", "beta_header")

CAUSE_LABELS = {
    "ttl_expired": "ttl",
    "upstream_eviction": "evicted",
    "cache_ttl_changed": "ttl setting",
    "beta_header_changed": "beta header",
}


def cause_label(cause: str) -> str:
    """Short label for a cause, as the status line shows it."""
    if cause.startswith("message_edited_at_"):
        return "edit"
    return CAUSE_LABELS.get(cause) or cause.removesuffix("_changed").replace("_", " ")


def canonical(value: Any) -> Any:
    """`value` as the API sees it: no `cache_control` markers, and the content of a message
    or tool result as a list of blocks even if it was sent as a string."""
    if isinstance(value, dict):
        out = {k: canonical(v) for k, v in value.items() if k != "cache_control"}
        if "content" in out and ("role" in out or out.get("type") == "tool_result"):
            out["content"] = _blocks(out["content"])
        return out
    if isinstance(value, list):
        return [canonical(v) for v in value]
    return value


def _blocks(content: Any) -> Any:
    return [{"type": "text", "text": content}] if isinstance(content, str) else content


def _digest(value: Any) -> str:
    blob = json.dumps(canonical(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()[:32]


def _message_digest(message: Any, by_reply: bool) -> str:
    if not by_reply or not isinstance(message, dict) or message.get("role") != "assistant":
        return _digest(message)
    blocks = [b for b in _blocks(message.get("content")) or () if isinstance(b, dict)]
    calls = [b.get("id") for b in blocks if b.get("type") == "tool_use"]
    text = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
    return _digest(["reply", calls or "".join(text.split())])


@dataclass(frozen=True)
class Fingerprint:
    settings: tuple[tuple[str, str], ...]  # name -> value or hash, for _SETTINGS + _WEAK_SETTINGS
    messages: tuple[str, ...]  # chained: messages[i] identifies messages 0..i
    each: tuple[str, ...]  # each message on its own
    replies: tuple[int, ...]  # indexes of the assistant messages
    cached_messages: int  # messages up to and including the last cache breakpoint
    ttl: int  # seconds, of the entry written at that breakpoint

    @property
    def model(self) -> str:
        return dict(self.settings)["model"]


def _breakpoints(body: dict[str, Any]) -> tuple[int, str]:
    """(messages covered by the last cache breakpoint, its TTL)."""
    messages = body.get("messages") or []
    top = body.get("cache_control")
    if isinstance(top, dict):
        return len(messages), str(top.get("ttl") or "5m")
    for i in range(len(messages) - 1, -1, -1):
        content = messages[i].get("content") if isinstance(messages[i], dict) else None
        for block in reversed(content if isinstance(content, list) else []):
            if not isinstance(block, dict):
                continue
            inner = block.get("content")
            for candidate in (block, *(reversed(inner) if isinstance(inner, list) else ())):
                marker = candidate.get("cache_control") if isinstance(candidate, dict) else None
                if isinstance(marker, dict):
                    return i + 1, str(marker.get("ttl") or "5m")
    for part in (body.get("system"), body.get("tools")):  # only these are cached: no message is
        for block in reversed(part if isinstance(part, list) else []):
            marker = block.get("cache_control") if isinstance(block, dict) else None
            if isinstance(marker, dict):
                return 0, str(marker.get("ttl") or "5m")
    return 0, "5m"


def _chain(prev: str, digest: str) -> str:
    return hashlib.sha256((prev + digest).encode("ascii")).hexdigest()[:32]


def _settings(body: dict[str, Any], headers: Mapping[str, str], ttl: str) -> dict[str, str]:
    output = body.get("output_config") if isinstance(body.get("output_config"), dict) else {}
    thinking = body.get("thinking")
    if isinstance(thinking, dict):  # `display` only changes what is shown, not the prompt
        thinking = {k: v for k, v in thinking.items() if k != "display"}
    betas = {b.strip() for b in str(headers.get("anthropic-beta") or "").split(",")} - {""}
    other = {k: body[k] for k in ("context_management", "mcp_servers", "container", "output_format") if k in body}
    other["output_config"] = {k: v for k, v in output.items() if k not in ("effort", "task_budget")}
    return {
        "model": str(body.get("model") or ""),
        "tools": _digest(body.get("tools") or []),
        "system": _digest(_blocks(body.get("system") or [])),
        "speed": str(body.get("speed") or "standard"),
        "tool_choice": _digest(body.get("tool_choice") or {"type": "auto"}),
        "thinking": _digest(thinking),
        "effort": str(output.get("effort") or ""),
        "params": _digest(other),
        "cache_ttl": ttl,
        "beta_header": _digest(sorted(betas)),
    }


def fingerprint(body: dict[str, Any], headers: Mapping[str, str] | None = None, *,
                parent: Fingerprint | None = None, by_reply: bool = False) -> Fingerprint:
    """`headers`: the request's headers, lower-case names (`anthropic-beta` is used).
    `parent`: what a message thread held before this request (see `with_reply`).
    `by_reply`: identify Claude's replies as on a thread."""
    messages = body.get("messages") or []
    held = len(parent.messages) if parent is not None else 0
    each = tuple(_message_digest(m, by_reply) for m in messages)
    chains: list[str] = []
    prev = parent.messages[-1] if held else ""
    for digest in each:
        prev = _chain(prev, digest)
        chains.append(prev)
    covered, ttl = _breakpoints(body)
    covered += held
    if parent is None:
        settings = _settings(body, headers or {}, ttl)
    else:
        before = dict(parent.settings)
        if covered == held and not isinstance(body.get("cache_control"), dict):
            covered, ttl = parent.cached_messages, before["cache_ttl"]  # the API keeps the breakpoints it was sent
        settings = {**_settings(body, headers or {}, ttl), "tools": before["tools"], "system": before["system"]}
    return Fingerprint(
        settings=tuple(settings.items()),
        messages=(parent.messages if parent is not None else ()) + tuple(chains),
        each=(parent.each if parent is not None else ()) + each,
        replies=(parent.replies if parent is not None else ()) + tuple(
            held + i for i, m in enumerate(messages) if isinstance(m, dict) and m.get("role") == "assistant"),
        cached_messages=covered,
        ttl=TTL_1H_SECONDS if ttl == "1h" else TTL_5M_SECONDS,
    )


def with_reply(fp: Fingerprint, reply: dict[str, Any]) -> Fingerprint:
    """`fp` once the API has added its reply to the thread."""
    digest = _message_digest(reply, True)
    return replace(fp, messages=(*fp.messages, _chain(fp.messages[-1] if fp.messages else "", digest)),
                   each=(*fp.each, digest), replies=(*fp.replies, len(fp.messages)))


def changed_settings(prev: Fingerprint, cur: Fingerprint) -> list[str]:
    """Names of the settings that differ, most invalidating first."""
    before, after = dict(prev.settings), dict(cur.settings)
    return [name for name in (*_SETTINGS, *_WEAK_SETTINGS) if before[name] != after[name]]


def shared_messages(prev: Fingerprint, cur: Fingerprint) -> int:
    """How many leading messages two requests have in common."""
    lo, hi = 0, min(len(prev.messages), len(cur.messages))
    while lo < hi:  # chained hashes: equal at i means equal everywhere before i
        mid = (lo + hi + 1) // 2
        if prev.messages[mid - 1] == cur.messages[mid - 1]:
            lo = mid
        else:
            hi = mid - 1
    return lo


def edited_message(prev: Fingerprint, cur: Fingerprint) -> int | None:
    """Index of a message of `prev` that `cur` changed in place, or None if
    `cur` appends to `prev`, or branches off it (a rewind, a fork, another
    reply to the same prompt)."""
    i = shared_messages(prev, cur)
    if i >= len(prev.messages) or i >= len(cur.messages):
        return None
    if i == 0:
        # Nothing in common: another conversation (a title, a summary, after /compact),
        # unless the rest of the history is there and grew, or this answers a prompt that
        # was never sent in this form under the very same settings.
        rest = prev.each[1:]
        if len(cur.each) <= len(prev.each) or cur.each[1:len(prev.each)] != rest:
            return None
        return 0 if rest or (cur.replies[:1] == (1,) and not changed_settings(prev, cur)) else None
    if any(a == b for a, b in zip(prev.each[i + 1:], cur.each[i + 1:])):
        return i  # what followed it is still there
    # The last message of `prev` was answered, but reads differently now. Had it been
    # replaced by a new prompt, that prompt would have been sent (and seen) first.
    if i == len(prev.messages) - 1 and i not in cur.replies and any(r > i for r in cur.replies):
        return i
    return None


@dataclass
class _Checkpoint:
    messages: int  # the cache holds this many messages ...
    tokens: int  # ... which, with tools and system, are this many tokens
    at: float  # start of the last request that wrote or read this entry
    ttl: int


@dataclass
class _Branch:
    fp: Fingerprint
    checkpoints: list[_Checkpoint]  # by length; entries are shared with the branches forked from it

    def checkpoint(self, messages: int) -> _Checkpoint | None:
        """The longest cached entry within the first `messages` messages."""
        return next((c for c in reversed(self.checkpoints) if c.messages <= messages), None)


@dataclass
class _Conversation:
    branches: list[_Branch] = field(default_factory=list)  # least recently used first


@dataclass
class BreakEvent:
    at: float
    conversation: str
    model: str
    cause: str
    message_index: int | None
    missed_tokens: int  # cached earlier, not read back this turn
    rewritten_tokens: int  # ... written to the cache again: the wasted cache_write tokens
    uncached_tokens: int  # ... re-sent as uncached input
    idle_seconds: float  # how long the missed entry had not been used
    ttl_seconds: int = TTL_5M_SECONDS
    changed: list[str] = field(default_factory=list)  # every setting that differs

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
            "idle_seconds": round(self.idle_seconds, 1),
            "ttl_seconds": self.ttl_seconds,
            "changed": list(self.changed),
        }


def _idle(seconds: float) -> str:
    seconds = int(seconds)
    if seconds < 60:
        return f"{seconds}s"
    if seconds < 3600:
        return f"{seconds // 60}m{seconds % 60:02d}s"
    return f"{seconds // 3600}h{seconds % 3600 // 60:02d}m"


def format_break(event: BreakEvent) -> str:
    line = f"CACHE BREAK: {fmt_tokens(event.rewritten_tokens)} wasted cache-write tokens"
    if event.uncached_tokens:
        line += f" + {fmt_tokens(event.uncached_tokens)} re-sent uncached"
    line += f" | cause={event.cause}"
    also = [name for name in event.changed if f"{name}_changed" != event.cause]
    if also:
        line += f" (also changed: {', '.join(also)})"
    if event.idle_seconds >= 1:
        line += f" | idle {_idle(event.idle_seconds)}"
        if event.cause == "ttl_expired":
            line += f" (past the {'1-hour' if event.ttl_seconds >= TTL_1H_SECONDS else '5-min'} TTL)"
    return line


class CacheForensics:
    """What each conversation left in the cache, bounded in conversations and branches."""

    def __init__(self, *, max_sessions: int = MAX_SESSIONS, max_branches: int = MAX_BRANCHES,
                 min_break_tokens: int = MIN_BREAK_TOKENS, clock: Callable[[], float] = time.time) -> None:
        self.max_sessions = max_sessions
        self.max_branches = max_branches
        self.min_break_tokens = min_break_tokens
        self._clock = clock
        self._conversations: OrderedDict[str, _Conversation] = OrderedDict()
        self._aliases: OrderedDict[str, str] = OrderedDict()

    def __len__(self) -> int:
        return len(self._conversations)

    def branch_count(self) -> int:
        return sum(len(c.branches) for c in self._conversations.values())

    def _key(self, fp: Fingerprint, session: str | None, agent: str | None) -> str:
        """Claude Code names its session and agent. For other clients a
        conversation is known by its first message, or, if that was edited, by
        the two messages after it."""
        if session:
            return _digest(["session", session, agent])
        first = _digest(["first", fp.each[:1], agent])
        if len(fp.each) < 3:
            return first
        alias = _digest(["next", fp.each[1:3], agent])
        key = first if first in self._conversations else self._aliases.get(alias, first)
        self._aliases[alias] = key
        self._aliases.move_to_end(alias)
        while len(self._aliases) > 4 * self.max_sessions:
            self._aliases.popitem(last=False)
        return key

    def forget(self, session: str | None, agent: str | None = None) -> set[str]:
        """The client compacted this conversation: nothing it had cached will be read
        again on purpose. Returns the (chained) message hashes it was made of."""
        conv = self._conversations.pop(_digest(["session", session, agent]), None) if session else None
        return {chain for branch in conv.branches for chain in branch.fp.messages} if conv is not None else set()

    def observe(
        self,
        body: dict[str, Any],
        usage: dict[str, int] | None,
        *,
        fp: Fingerprint | None = None,
        headers: Mapping[str, str] | None = None,
        session: str | None = None,
        agent: str | None = None,
        started: float | None = None,
        check: bool = True,
    ) -> BreakEvent | None:
        """Compare this turn (the body as sent upstream, plus its normalized
        usage) with what its conversation left in the cache, then remember it.
        Only turns with usage (successful responses) count. `started`: when the
        request was sent (a TTL runs from the start of a request). `check` False:
        only remember it, for a request whose cache reads say nothing about a break."""
        if usage is None:
            return None
        fp = fp or fingerprint(body, headers)
        if not fp.messages:
            return None
        now = self._clock() if started is None else started
        key = self._key(fp, session, agent)
        conv = self._conversations.setdefault(key, _Conversation())
        self._conversations.move_to_end(key)
        while len(self._conversations) > self.max_sessions:
            self._conversations.popitem(last=False)

        best = own = None  # closest branch; closest branch with the same settings
        for branch in conv.branches:
            n = shared_messages(branch.fp, fp)
            same = not changed_settings(branch.fp, fp)
            if best is None or (n, same) >= best[1:]:
                best = (branch, n, same)
            if same and (own is None or n >= own[1]):
                own = (branch, n)
        event = self._check(key, best[0], best[1], own, fp, usage, now) if check and best is not None else None
        parent = own
        if own is None and best is not None and best[0].fp.model == fp.model:
            # A changed setting that turned out not to matter: the cache was read all the same.
            entry = best[0].checkpoint(best[1])
            if entry is not None and entry.messages and entry.tokens - usage["cache_read"] < self.min_break_tokens:
                parent = (best[0], best[1])
        self._remember(conv, parent, fp, usage, now)
        return event

    def _check(self, key: str, best: _Branch, shared: int, own: tuple[_Branch, int] | None, fp: Fingerprint,
               usage: dict[str, int], now: float) -> BreakEvent | None:
        if not fp.replies:
            return None  # the first prompt of a conversation has nothing to break
        read = usage["cache_read"]
        edited = edited_message(best.fp, fp)
        if not shared and edited is None:
            return None  # another prompt of the same session (a title, a summary, after /compact)
        entry = best.checkpoint(len(best.fp.messages) if edited is not None else shared)
        if entry is None:
            return None
        missed = entry.tokens - read
        if missed < self.min_break_tokens:
            return None
        changed = changed_settings(best.fp, fp)
        if changed and own is not None:
            # Interleaved requests with other settings (side questions) have a cache of
            # their own: no break if this one read back what its own line had cached.
            mine = own[0].checkpoint(own[1])
            if own[1] < len(own[0].fp.messages) and (mine is None or mine.tokens - read < self.min_break_tokens):
                return None  # branches off its own line, like every question asked on the side
            if mine is not None and mine.tokens - read < self.min_break_tokens and mine.tokens * 2 >= entry.tokens:
                return None
        idle = max(0.0, now - entry.at)
        strong = [name for name in changed if name in _SETTINGS]
        index = None
        if idle > entry.ttl:
            cause = "ttl_expired"  # gone whatever else changed
        elif strong:
            cause = f"{strong[0]}_changed"
        elif edited is not None:
            cause, index = f"message_edited_at_{edited}", edited
        elif changed:
            cause = f"{changed[0]}_changed"
        else:
            cause = "upstream_eviction"
        rewritten = min(usage["cache_write"], missed)
        return BreakEvent(
            at=now, conversation=key, model=fp.model, cause=cause, message_index=index, missed_tokens=missed,
            rewritten_tokens=rewritten, uncached_tokens=min(usage["input"], missed - rewritten),
            idle_seconds=idle, ttl_seconds=entry.ttl, changed=changed,
        )

    def _remember(self, conv: _Conversation, parent: tuple[_Branch, int] | None, fp: Fingerprint,
                  usage: dict[str, int], now: float) -> None:
        """Record this turn as the continuation of `parent` (a branch and how many
        messages of it are shared), or as a new branch."""
        branch, shared = parent if parent is not None else (None, 0)
        checkpoints = [c for c in branch.checkpoints if c.messages <= shared] if branch is not None else []
        read, cached = usage["cache_read"], usage["cache_read"] + usage["cache_write"]
        for entry in reversed(checkpoints):
            if entry.tokens <= read + 64:  # the entry this request read, which restarts its TTL
                entry.at = now
                break
        if cached:
            checkpoints = [c for c in checkpoints if c.messages != fp.cached_messages]
            checkpoints.append(_Checkpoint(fp.cached_messages, cached, now, fp.ttl))
            checkpoints.sort(key=lambda c: c.messages)
        if branch is not None and shared:
            # Same strings as the parent's, so a long fork costs one pointer per message.
            same_line = shared == len(branch.fp.messages) and not changed_settings(branch.fp, fp)
            fp = replace(fp, messages=branch.fp.messages[:shared] + fp.messages[shared:],
                         each=branch.fp.each[:shared] + fp.each[shared:])
            if same_line:
                conv.branches.remove(branch)  # this request continues it
        conv.branches.append(_Branch(fp, checkpoints))
        del conv.branches[: -self.max_branches]
