"""Pure deterministic pruning logic — Python standard library only.

Ported from backend/optimizer.py without
FastAPI, Pydantic, tiktoken, or any third-party import.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any, Callable, NamedTuple

from vexel_cli.tools import (
    ToolCall,
    anthropic_tool_calls,
    chat_tool_calls,
    describe,
    reads_offload,
    references_offload,
    same_call,
    trimmable,
)

# Version of the pruning rules. The proxy's PrefixTracker stores it next to every
# recorded prefix: a prefix sent by an older pruner is still replayed exactly as
# it was sent; only messages appended afterwards are pruned with the new rules.
# Not read from the package metadata, which is stale in an editable install; a test
# compares it with pyproject.toml.
PRUNER_VERSION = "0.5.1"

SECRET = re.compile(
    r"(?i)(\b(?:api[_-]?key|token|password|secret|authorization)\b\s*[:=]\s*)"
    r"(?:bearer\s+)?[^\s,;]+|\b(?:AIza[\w-]{20,}|sk-[\w-]{16,})\b"
)
PATH_RE = re.compile(
    r"(?:^|\s)(?:[./~][\w./-]+|[\w.-]+/[\w./-]+\.(?:py|js|ts|json|yaml|yml))(?=\s|:|$)"
)
# What marks a line as an error or failure (`is_error_text`). backend/optimizer.py has a
# copy: keep the two in step. Every alternative must run in linear time, and a count of
# zero (`0 failures`, `Failures: 0`) is not a failure.
# The words, in lower case: matching a lower-cased text is several times faster than (?i).
ERROR_WORDS_RE = re.compile(
    r"\b(?:traceback|exception|error|failed|failure|crash(?:ed)?|assertion|stack trace|fatal|panic(?:ked)?|aborted"
    # shell and system
    r"|segmentation fault|segfault|core dumped|out of memory|cannot allocate memory|no space left on device"
    r"|no such file or directory|command not found|is not recognized as|denied|undefined (?:reference|symbol)"
    r"|connection (?:refused|reset)|address already in use"
    r"|timed[ -]?out|deadline exceeded|time-?out (?:after|expired|exceeded|reached|waiting|of \d)"
    r"|(?:exceeded|connection|connect|read|request|gateway|operation|wait) time-?out(?! ?[:=] ?\d)"
    # counts and codes: `2 errors generated`, `Failures: 1`, `exited with code 137`
    r"|[1-9]\d* (?:errors|failures|failing)|(?:failures|errors)[:=] ?[1-9]\d*"
    r"|exit(?:ed)?(?: with)?(?: exit)? (?:code|status):? [1-9]\d*|non-zero code"
    # containers
    r"|crashloopbackoff|imagepullbackoff|errimagepull|oomkilled)\b"
)
# What only counts as it is written, or is not made of words.
ERROR_RE = re.compile(
    r"\bmake(?:\[\d+\])?: \*\*\*|\bnpm ERR!|\bERR_[A-Z]|\bE(?:TIMEDOUT|CONNREFUSED|CONNRESET|NOENT|ACCES|ADDRINUSE)\b"
    r"|\bKilled\b|\b(?:CRITICAL|SEVERE|FAILURES|ERRORS)\b|\[(?:remote )?rejected\]"
    r"|^[ \t]*not ok\b|^\d+\) \S+::\S"  # TAP; a failure listed by PHPUnit
    # CamelCase exception names (KeyError, RuntimeException) have no word boundary
    # before "Error"; one character before it is enough (and linear).
    r"|[^\W\d]\d*(?:Error|Exception)\b", re.M
)
# Every match of the two contains one of these. Most lines of a log contain none, and
# looking for them is about ten times faster than running the patterns.
_ERROR_STEMS = (
    "error", "fail", "exception", "traceback", "assertion", "crash", "fatal", "panic", "abort", "stack trace", "kill",
    "segmentation", "segfault", "core dumped", "memory", "no space", "no such", "not found", "not recognized", "denied",
    "undefined", "refused", "reset", "in use", "timed", "time out", "time-out", "timeout", "deadline", "exit", "non-zero",
    "backoff", "errimage", "make", "npm err", "err_", "enoent", "eacces", "econn", "eaddr", "critical", "severe",
    "rejected", "not ok", "::",
)
# Terminal colours, hyperlinks and charset switches. `\x1b[31mERROR` has no word boundary
# before "ERROR", so patterns only ever see text without them. What is sent keeps them.
ANSI_RE = re.compile(r"\x1b(?:\[[0-9;?]*[ -/]*[@-~]|\][^\x07\x1b]*(?:\x07|\x1b\\)?|[()][0-9A-Z])")
CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:must|never|do not|requirement|constraint|invariant|expected|acceptance)\b"
)
# Longer lines (minified bundles, base64, one-line JSON) are matched on their first
# and last this many characters only, so no line can stall the proxy's event loop.
LINE_EDGE_CHARS = 2_000


def clip_line(line: str) -> str:
    """What the patterns see of a line: no terminal codes, and only the two ends of a very
    long one. For matching only: what is sent is never changed by this."""
    if "\x1b" in line:
        line = ANSI_RE.sub("", line)
    if len(line) <= 2 * LINE_EDGE_CHARS:
        return line
    return f"{line[:LINE_EDGE_CHARS]} … {line[-LINE_EDGE_CHARS:]}"


def clip_lines(text: str) -> str:
    """`clip_line` applied to every line of `text`."""
    if len(text) <= 2 * LINE_EDGE_CHARS:
        return clip_line(text)
    lines = text.split("\n")
    if "\x1b" not in text and max(map(len, lines)) <= 2 * LINE_EDGE_CHARS:
        return text
    return "\n".join(map(clip_line, lines))


# Pure per-string helpers are memoized: a proxy re-sends the same history
# every turn, so only new messages pay the regex cost.
_CACHE_SIZE = 8192


@lru_cache(maxsize=_CACHE_SIZE)
def _approx_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


@lru_cache(maxsize=_CACHE_SIZE)
def _redact(text: str) -> str:
    """Mask credentials. For log / telemetry lines only: pruned content is never
    redacted, because that would corrupt source code (`password = hash(raw)`)."""
    return SECRET.sub(
        lambda m: f"{m.group(1)}[REDACTED]" if m.group(1) else "[REDACTED]",
        text,
    )


def is_error_text(text: str) -> bool:
    """Does `text`, as `clip_line` returns it, say that something failed?"""
    if len(text) < 5:  # shorter than any match: most often a blank line
        return False
    lower = text.lower()
    for stem in _ERROR_STEMS:
        if stem in lower:
            return bool(ERROR_WORDS_RE.search(lower) or ERROR_RE.search(text))
    return False


def _has_error(text: str) -> bool:
    return is_error_text(clip_lines(text))


def _has_path(text: str) -> bool:
    return bool(PATH_RE.search(clip_lines(text)))


def _has_constraint(text: str) -> bool:
    return bool(CONSTRAINT_RE.search(clip_lines(text)))


@lru_cache(maxsize=_CACHE_SIZE)
def _is_protected(role: str, kind: str | None, text: str) -> bool:
    if role in ("system", "developer", "user"):
        return True
    if kind == "constraint" or _has_constraint(text):
        return True
    if kind == "error" or _has_error(text):
        return True
    if kind == "file" or _has_path(text):
        return True
    return False


# ---------------------------------------------------------------------------
# prune_text: standalone text pruning (for files / stdout / tool output)
# ---------------------------------------------------------------------------

_FRAME_LINE = re.compile(r'^\s*File "[^"]+", line \d+')
_TRACEBACK_START = re.compile(r"^\s*Traceback \(most recent call last\):")
_EXIT_CODE = re.compile(r"(?:exit(?:ed)?|return(?:ed)?|code)[:\s]+\d+", re.I)


def _omitted(n: int) -> str:
    return f"[... {n} lines omitted ...]\n"


def _collapse_runs(lines: list[str]) -> tuple[list[str], int]:
    """A run of identical consecutive non-blank lines becomes its first line
    tagged `[×N]`. Lines must match exactly (only the line ending is ignored)."""
    out: list[str] = []
    collapsed = 0
    i = 0
    while i < len(lines):
        body = lines[i].rstrip("\r\n")
        j = i + 1
        if body.strip():
            while j < len(lines) and lines[j].rstrip("\r\n") == body:
                j += 1
        run = j - i
        if run > 1:
            collapsed += run - 1
            out.append(f"{body} [×{run}]" + lines[j - 1][len(body):])
        else:
            out.append(lines[i])
        i = j
    return out, collapsed


def _indented(line: str) -> bool:
    return clip_line(line).startswith((" ", "\t"))


def _dedup_frames(lines: list[str]) -> tuple[list[str], int]:
    """Drop a Python stack frame that exactly repeats an earlier frame of the
    same traceback (recursion), leaving a marker. Frame memory resets at every
    `Traceback` header and at the first unindented non-frame line, so separate
    and chained tracebacks are always kept whole."""
    out: list[str] = []
    seen: set[str] = set()
    removed = pending = 0
    i = 0
    while i < len(lines):
        line = lines[i]
        if not _FRAME_LINE.match(clip_line(line)):
            if pending:
                out.append(f"  [... {pending} repeated frame lines omitted ...]\n")
                pending = 0
            if _TRACEBACK_START.match(clip_line(line)) or not _indented(line):
                seen.clear()
            out.append(line)
            i += 1
            continue
        j = i + 1  # the frame's indented continuation (code line, carets)
        while j < len(lines) and not _FRAME_LINE.match(clip_line(lines[j])) and _indented(lines[j]) and lines[j].strip():
            j += 1
        block = "".join(lines[i:j])
        if block in seen:
            removed += 1
            pending += j - i
        else:
            seen.add(block)
            out.extend(lines[i:j])
        i = j
    if pending:
        out.append(f"  [... {pending} repeated frame lines omitted ...]\n")
    return out, removed


def _error_lines(lines: list[str]) -> set[int]:
    """Indexes of the first occurrence of every distinct error line: lines that
    match `is_error_text`, plus every line of a Python traceback (header, frames, code
    lines, and the exception line that closes it)."""
    keep: set[int] = set()
    seen: set[str] = set()
    in_traceback = False
    for i, line in enumerate(lines):
        body = line.rstrip("\r\n")
        if _TRACEBACK_START.match(clip_line(body)):
            in_traceback = True
            hit = True
        elif in_traceback and (_indented(body) or not body.strip()):
            hit = bool(body.strip())
        elif in_traceback:
            in_traceback = False  # the unindented exception line ends the traceback
            hit = True
        else:
            hit = _has_error(body)
        if hit and body not in seen:
            seen.add(body)
            keep.add(i)
    return keep


def _trim(
    kept: list[str], max_lines: int, *, protect_errors: bool = False, protect: Callable[[str], bool] | None = None,
    max_errors: int | None = None,
) -> list[str]:
    """At most `max_lines` lines, markers included. Up to half the budget goes
    to head lines (errors / exit codes before paths), the rest to the most
    recent lines, so a log where every line has a path still ends with its
    summary. Every gap gets a `[... N lines omitted ...]` marker.

    `protect_errors`: every distinct error / traceback line is kept even past
    the budget; only non-error noise is trimmed. Callers turn it off only once
    the untrimmed original is recoverable (offloaded to disk). `max_errors` bounds
    them: past it only the first and the last ones are kept, half each.

    `protect`: every line for which it returns True is also kept past the
    budget (the command-aware filters pass `filters.is_diagnostic`)."""
    n = len(kept)
    if not n > max_lines > 0:
        return kept
    indexes = _trim_indexes(kept, max_lines)
    if protect_errors:
        errors = sorted(_error_lines(kept))
        if max_errors is not None and len(errors) > max_errors:
            errors = errors[: max_errors // 2] + errors[len(errors) - (max_errors - max_errors // 2):]
        indexes = sorted({*indexes, *errors})
    if protect is not None:
        indexes = sorted(set(indexes) | {i for i, line in enumerate(kept) if protect(line)})
    out: list[str] = []
    prev = -1
    for i in indexes:
        if i > prev + 1:
            out.append(_omitted(i - prev - 1))
        out.append(kept[i])
        prev = i
    if prev < n - 1:
        out.append(_omitted(n - 1 - prev))
    return out


def _trim_indexes(kept: list[str], max_lines: int) -> list[int]:
    """The line indexes `_trim` keeps within the `max_lines` budget."""
    n = len(kept)
    head_cap = max(1, max_lines // 2)
    reserve_start = n - (max_lines - head_cap)
    critical = [i for i in range(reserve_start) if _has_error(kept[i]) or _EXIT_CODE.search(clip_line(kept[i]))]
    critical_set = set(critical)
    candidates = critical + [i for i in range(reserve_start) if i not in critical_set and _has_path(kept[i])]
    while True:
        head = sorted(candidates[:head_cap])
        gaps = sum(1 for prev, cur in zip([-1, *head], head) if cur > prev + 1)
        tail_len = max_lines - len(head) - gaps - 1  # one marker before the tail
        if tail_len >= 1 or head_cap == 0:
            break
        head_cap -= 1
    tail_start = max(n - max(tail_len, 0), head[-1] + 1 if head else 0)
    return [*head, *range(tail_start, n)]


def prune_text(
    text: str, *, max_lines: int = 80, protect_errors: bool = True, protect: Callable[[str], bool] | None = None,
    max_errors: int | None = None,
) -> dict[str, Any]:
    """Log-style pruning. Every elision is marked in the output: `[×N]` for a
    collapsed run of identical lines, `[... N repeated frame lines omitted ...]`
    inside a traceback, `[... N lines omitted ...]` where the log was trimmed to
    `max_lines` (0 or less: no trimming). Content is never redacted.

    With `protect_errors` (the default) trimming never drops a distinct error or
    traceback line, so the output can exceed `max_lines` (by at most `max_errors`
    lines, if given). Pass False, or a `max_errors`, only when the original is
    recoverable, e.g. after it was offloaded to disk."""
    before_tokens = _approx_tokens(text)
    lines, consecutive_collapsed = _collapse_runs(text.splitlines(keepends=True))
    lines, frames_collapsed = _dedup_frames(lines)
    pruned = "".join(_trim(lines, max_lines, protect_errors=protect_errors, protect=protect, max_errors=max_errors))
    after_tokens = _approx_tokens(pruned)
    saved = round((1 - after_tokens / before_tokens) * 100, 1) if before_tokens else 0.0

    return {
        "pruned": pruned,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "saved_pct": saved,
        "dropped_blocks": consecutive_collapsed + frames_collapsed,
    }


# ---------------------------------------------------------------------------
# prune_messages: conversation-level KEEP / COMPRESS / DROP
# ---------------------------------------------------------------------------

PREFIX_ROLES = ("system", "developer")
DUPLICATE_STUB = "[vexel: duplicate of an earlier tool result]"
ASSISTANT_DUPLICATE_STUB = "[vexel: duplicate of an earlier assistant message]"


def duplicate_stub(source_id: Any = None, role: str = "tool") -> str:
    """Stub for a block that repeats an earlier one byte for byte; names the
    earlier tool call when its id is known."""
    if role == "assistant":
        return ASSISTANT_DUPLICATE_STUB
    if isinstance(source_id, str) and source_id:
        return f"[vexel: duplicate of earlier tool_result {source_id}]"
    return DUPLICATE_STUB


class _Source(NamedTuple):
    """Where a tool result text first appeared: its call's id, the call itself,
    and the pointer to the full text if that first copy was trimmed."""

    id: Any = None
    call: ToolCall | None = None
    pointer: str | None = None


def _is_trimmed_text(trimmed: dict[str, ToolCall | None], text: str, call: ToolCall | None) -> bool:
    """Is `text` the original of a result that was trimmed (`trimmed`: stripped
    text -> its call), now returned by a different call? Then that call may be
    reading the offload file without naming it (`cat $F`, a background task's
    output), so its result is sent whole. The same call run again is a repeat."""
    key = text.strip()
    return key in trimmed and not same_call(trimmed[key], call)


def _is_read_back(reason: str, call: ToolCall | None, offload_dir: Any) -> bool:
    """Did this tool result, new in the request, return offloaded output to the model?"""
    return reason == "offload_content" or (reason == "offload_read" and reads_offload(call, offload_dir))


def _source_stub(source: _Source, tokens: int, role: str = "tool") -> str:
    """Stub for a repeat (`tokens` long) of `source`. Names the earlier call in
    words too, and the file holding the full text if the first copy was
    trimmed, unless that would make the stub more than half as long as the
    block it replaces."""
    plain = duplicate_stub(source.id, role)
    if role == "assistant" or plain == DUPLICATE_STUB:
        return plain
    label = describe(source.call)
    detail = f" ({label})" if label else ""
    if source.pointer:
        detail += f"; full output: {source.pointer.rpartition(' -> ')[2].rstrip(']')}"
    full = f"{plain[:-1]}{detail}]"
    return full if _approx_tokens(full) * 2 <= tokens else plain


def _content_tokens(content: Any) -> int:
    """Approximate tokens for a string or OpenAI content-part list."""
    if isinstance(content, str):
        return _approx_tokens(content)
    if isinstance(content, list):
        return sum(
            _approx_tokens(part.get("text", ""))
            for part in content
            if isinstance(part, dict) and isinstance(part.get("text"), str)
        )
    return 0


def _prefix_length(messages: list[dict[str, Any]]) -> int:
    """Leading run of system/developer turns and pinned constraints: the
    immutable prefix zone, kept byte-identical so provider caches stay warm."""
    count = 0
    for msg in messages:
        if msg.get("role") not in PREFIX_ROLES and msg.get("kind") != "constraint":
            break
        count += 1
    return count


def _epoch_count_from_sizes(sizes: list[int], threshold: int) -> int:
    """Leading items eligible for triage. Stateless: the boundary is the last
    multiple of `threshold` tail tokens, so for an append-only history it only
    advances when the tail has grown by another `threshold` tokens."""
    if threshold <= 0:
        return len(sizes)
    limit = (sum(sizes) // threshold) * threshold
    running = count = 0
    for size in sizes:
        running += size
        if running > limit:
            break
        count += 1
    return count


def _epoch_triage_count(tail: list[dict[str, Any]], threshold: int) -> int:
    return _epoch_count_from_sizes([_content_tokens(m.get("content")) for m in tail], threshold)


class _Triager:
    """KEEP / COMPRESS / DROP decisions for one text block, shared by the OpenAI
    and Anthropic paths. Stateful: remembers what it has seen to catch duplicates.

    Content is never rewritten lossily. The only changes are:
    * an exact repeat (>= `dedup_min_tokens`) is dropped or replaced by a
      shorter stub naming its source; a block that differs by a single
      character (`>` vs `>=`, `failures=3` vs `failures=2`, indentation) is new;
    * with offloading on, a long unprotected shell result outside the recency
      tail becomes a pointer to its verbatim copy on disk (`offload_candidate`;
      if the write fails the block is kept as is).

    A result read back from the offload directory (`offload_read`), or equal to
    the original of a trimmed one (`offload_content`), is never changed at all."""

    def __init__(
        self, *, triage_end: int, recency_tail: int, dedup_min_tokens: int, offload_enabled: bool = False
    ) -> None:
        self.triage_end = triage_end
        self.recency_tail = recency_tail
        self.dedup_min_tokens = dedup_min_tokens
        self.offload_enabled = offload_enabled
        self.seen: dict[str, _Source] = {}  # exact text -> the tool call that first produced it
        self.duplicate_of = _Source()  # source of the last duplicate found
        self.trimmed: dict[str, ToolCall | None] = {}  # see _is_trimmed_text

    def decide(
        self,
        idx: int,
        role: str,
        kind: str | None,
        content: str,
        *,
        can_drop: bool,
        source: _Source = _Source(),
        offload_read: bool = False,
    ) -> tuple[str, str]:
        tokens = _approx_tokens(content)
        repeat = bool(content.strip()) and content in self.seen
        duplicate = repeat and tokens >= self.dedup_min_tokens
        self.duplicate_of = self.seen[content] if duplicate else _Source()
        if content.strip() and not repeat:
            self.seen[content] = source
        is_protected = _is_protected(role, kind, content)
        action, reason = "KEEP", "protected" if is_protected else "conservative_keep"

        if offload_read:
            reason = "offload_read"
        elif role == "tool" and _is_trimmed_text(self.trimmed, content, source.call):
            reason = "offload_content"
        elif idx >= self.triage_end:
            reason = "epoch_pending"
        elif role in ("assistant", "tool"):
            if duplicate:
                if can_drop:
                    action, reason = "DROP", "exact_duplicate"
                elif _approx_tokens(_source_stub(self.duplicate_of, tokens, role)) < tokens:
                    action, reason = "COMPRESS", "duplicate_stubbed"
                # else: the stub would not be shorter than the block itself
            elif (
                self.offload_enabled
                and role == "tool"
                and trimmable(source.call)
                and not is_protected
                and idx < self.triage_end - self.recency_tail
                and len(content.strip()) > 200
            ):
                action, reason = "COMPRESS", "offload_candidate"
        return action, reason

    def render(self, action: str, reason: str, role: str, content: str) -> str:
        if reason == "duplicate_stubbed":
            return _source_stub(self.duplicate_of, _approx_tokens(content), role)
        return content  # offload candidates are swapped for a pointer by _apply_offload


def _apply_offload(
    offload: Any, action: str, reason: str, rendered: str, content: str, tokens: int
) -> tuple[str, str, str, str | None]:
    """Persist an offload candidate and swap in its pointer; if it is too small
    or the write fails it is kept unchanged. Duplicates keep their stub (or stay
    dropped): the text is already in the conversation, and naming its source
    says more than a generic pointer. Returns (action, reason, rendered,
    pointer_or_None)."""
    if offload is None or reason != "offload_candidate":
        return action, reason, rendered, None
    pointer = offload.offload(content, tokens)
    if pointer is None:
        return "KEEP", "conservative_keep", content, None
    return "COMPRESS", "offloaded", pointer, pointer


def _summarize(
    decisions: list[dict[str, Any]], before: int, after: int, prefix_ok: bool, tail_mutated: bool, epoch_threshold: int
) -> dict[str, Any]:
    return {
        "decisions": decisions,
        "before_tokens": before,
        "after_tokens": after,
        "saved_pct": round((1 - after / before) * 100, 1) if before else 0.0,
        "cache_safe": prefix_ok and (epoch_threshold > 0 or not tail_mutated),
        "offloaded_blocks": sum(1 for d in decisions if d["reason"] == "offloaded"),
    }


def _chat_call(msg: dict[str, Any], calls: dict[str, ToolCall]) -> ToolCall | None:
    """The call behind a chat `tool` message (its own `name` if the call is absent)."""
    if msg.get("role") != "tool":
        return None
    call_id = msg.get("tool_call_id")
    call = calls.get(call_id) if isinstance(call_id, str) else None
    name = msg.get("name")
    return call or (ToolCall(name, None) if isinstance(name, str) else None)


def prune_messages(
    messages: list[dict[str, Any]],
    *,
    epoch_token_threshold: int = 0,
    dedup_min_tokens: int = 40,
    recency_tail: int = 0,
    offload: Any = None,
) -> dict[str, Any]:
    """Cache-aware KEEP / COMPRESS / DROP over a message array.

    Accepts Vexel items and OpenAI chat messages. Never breaks the OpenAI tool
    protocol or role alternation: assistant messages are never removed (a
    duplicate is stubbed), assistant `tool_calls` turns are always kept, and a
    duplicate `tool` result with a `tool_call_id` is stubbed rather than removed.

    `cache_safe` is True only when nothing after the immutable prefix changed:
    epoch compaction rewrites history the upstream may already have cached, so
    a pruned request is reported as `prefix_preserved` but not cache-safe.

    Without `offload` the only changes are exact-duplicate stubs / drops; no
    block is ever truncated. With `offload` (an `Offloader`), long unprotected
    shell results outside the recency tail are written to disk verbatim and
    replaced by a one-line pointer. The tool is looked up by `tool_call_id`, or
    taken from the message's own `name`.
    """
    output: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    before_tokens = 0
    after_tokens = 0

    n_prefix = _prefix_length(messages)
    triage_end = n_prefix + _epoch_triage_count(messages[n_prefix:], epoch_token_threshold)
    triager = _Triager(triage_end=triage_end, recency_tail=recency_tail, dedup_min_tokens=dedup_min_tokens,
                       offload_enabled=offload is not None)
    calls: dict[str, ToolCall] = {}  # the latest call with each id
    offload_dir = getattr(offload, "directory", None)

    for idx, msg in enumerate(messages):
        calls.update(chat_tool_calls(msg))
        role = msg.get("role", "")
        kind = msg.get("kind") if isinstance(msg.get("kind"), str) else None
        content = msg.get("content")
        original_tokens = _content_tokens(content)
        before_tokens += original_tokens

        action = "KEEP"
        result_content = content
        pointer = None
        call = None

        if not isinstance(content, str):
            # Multimodal parts / null content: forwarded untouched.
            reason = "non_text_content"
        elif idx < n_prefix:
            reason = "immutable_prefix"
        elif msg.get("tool_calls"):
            reason = "tool_call"
        else:
            call_id = msg.get("tool_call_id")
            call = _chat_call(msg, calls)
            action, reason = triager.decide(
                idx, role, kind, content, can_drop=role != "assistant" and not call_id,
                source=_Source(call_id, call), offload_read=references_offload(call, offload_dir),
            )
            result_content = triager.render(action, reason, role, content)
            action, reason, result_content, pointer = _apply_offload(
                offload, action, reason, result_content, content, original_tokens
            )
            if pointer:
                triager.seen[content] = _Source(call_id, call, pointer)
                triager.trimmed[content.strip()] = call

        result_tokens = _content_tokens(result_content) if action != "DROP" else 0
        after_tokens += result_tokens

        if action != "DROP":
            out_msg = dict(msg)
            out_msg["content"] = result_content
            output.append(out_msg)

        decision = {
            "role": role,
            "action": action,
            "reason": reason,
            "original_tokens": original_tokens,
            "resulting_tokens": result_tokens,
            "message_index": idx,
            "block_index": 0,
        }
        if pointer:
            decision["pointer"] = pointer
        if _is_read_back(reason, call, offload_dir):
            decision["read_back"] = msg.get("tool_call_id")
        decisions.append(decision)

    prefix_preserved = all(d["action"] == "KEEP" for d in decisions[:n_prefix]) and all(
        out == src for out, src in zip(output[:n_prefix], messages[:n_prefix])
    )
    tail_mutated = any(d["action"] != "KEEP" for d in decisions[n_prefix:])
    return {
        "messages": output,
        # Epoch threshold 0: an epoch only bounds how often history is rewritten,
        # it never makes a rewrite of already-sent messages cache-safe.
        **_summarize(decisions, before_tokens, after_tokens, prefix_preserved, tail_mutated, 0),
        "prefix_items": n_prefix,
        "prefix_preserved": prefix_preserved,
        "epoch_pending_items": len(messages) - triage_end,
    }


# ---------------------------------------------------------------------------
# Anthropic /v1/messages: cache_control-aware pruning
# ---------------------------------------------------------------------------


def _has_cache_control(block: Any) -> bool:
    """True if a content block, or a block nested in its `content`, carries a
    cache_control breakpoint."""
    if not isinstance(block, dict):
        return False
    if block.get("cache_control") is not None:
        return True
    inner = block.get("content")
    return isinstance(inner, list) and any(_has_cache_control(b) for b in inner)


def cache_breakpoint(body: dict[str, Any]) -> tuple[int, int] | None:
    """Position (message index, block index) of the LAST `cache_control`
    breakpoint inside `messages`; everything at or before it is part of
    Anthropic's cached prefix and must be forwarded byte-for-byte.

    Breakpoints on `tools` / `system` precede every message, so they freeze no
    message (those fields are never pruned). A top-level `cache_control`
    (automatic caching) is placed by Anthropic on the last block, so the whole
    message list counts as frozen. None means no message is frozen.
    """
    messages = body.get("messages")
    if not isinstance(messages, list) or not messages:
        return None
    if body.get("cache_control") is not None:
        return len(messages) - 1, 1 << 30
    found: tuple[int, int] | None = None
    for i, msg in enumerate(messages):
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for j, block in enumerate(content):
                if _has_cache_control(block):
                    found = (i, j)
    return found


def is_anthropic_body(body: Any) -> bool:
    """Heuristic for `vexel prune`: does this look like a /v1/messages request?"""
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return False
    for msg in body["messages"]:
        content = msg.get("content") if isinstance(msg, dict) else None
        if isinstance(content, list):
            for block in content:
                if isinstance(block, dict) and (
                    block.get("type") in ("tool_use", "tool_result") or "cache_control" in block
                ):
                    return True
    return False


def _anthropic_units(msg: dict[str, Any]) -> list[tuple[int, int | None, str, str | None, str]]:
    """Prunable text inside one message as (block, sub_block, role, kind, text).
    tool_use / thinking / image / document blocks are never touched."""
    role = msg.get("role", "")
    content = msg.get("content")
    units: list[tuple[int, int | None, str, str | None, str]] = []
    if isinstance(content, str):
        units.append((0, None, role, None, content))
    elif isinstance(content, list):
        for j, block in enumerate(content):
            if not isinstance(block, dict):
                continue
            btype = block.get("type")
            if btype == "text" and isinstance(block.get("text"), str):
                units.append((j, None, role, None, block["text"]))
            elif btype == "tool_result":
                kind = "error" if block.get("is_error") else None
                inner = block.get("content")
                if isinstance(inner, str):
                    units.append((j, None, "tool", kind, inner))
                elif isinstance(inner, list):
                    for k, sub in enumerate(inner):
                        if isinstance(sub, dict) and sub.get("type") == "text" and isinstance(sub.get("text"), str):
                            units.append((j, k, "tool", kind, sub["text"]))
    return units


def _opaque_tokens(data: str) -> int:
    """Rough size of base64 / encrypted payloads, which the word counter would
    see as a handful of giant words: about 4 characters per token."""
    return (len(data) + 3) // 4


def _anthropic_fixed_tokens(msg: dict[str, Any]) -> int:
    """Approximate tokens of the blocks in a message that are never pruned but
    still count toward its size: `tool_use` inputs, `thinking` text and
    `redacted_thinking` data. Counted equally before and after pruning, so
    savings percentages are relative to the whole conversation."""
    content = msg.get("content")
    if not isinstance(content, list):
        return 0
    total = 0
    for block in content:
        if not isinstance(block, dict):
            continue
        btype = block.get("type")
        if btype in ("tool_use", "server_tool_use"):
            total += _approx_tokens(json.dumps(block.get("input"), sort_keys=True, ensure_ascii=False))
        elif btype == "thinking" and isinstance(block.get("thinking"), str):
            total += _approx_tokens(block["thinking"])
        elif btype == "redacted_thinking" and isinstance(block.get("data"), str):
            total += _opaque_tokens(block["data"])
    return total


def _anthropic_system_tokens(system: Any) -> int:
    if isinstance(system, str):
        return _approx_tokens(system)
    if isinstance(system, list):
        return sum(
            _approx_tokens(b["text"]) for b in system if isinstance(b, dict) and isinstance(b.get("text"), str)
        )
    return 0


def _tool_use_id(msg: dict[str, Any], block: int) -> Any:
    content = msg.get("content")
    if isinstance(content, list) and isinstance(content[block], dict):
        return content[block].get("tool_use_id")
    return None


def _tool_source(msg: dict[str, Any], block: int, calls: dict[str, ToolCall]) -> _Source:
    call_id = _tool_use_id(msg, block)
    return _Source(call_id, calls.get(call_id) if isinstance(call_id, str) else None)


def _sent_pointer(raw: str, sent: str) -> str | None:
    """The offload pointer Vexel appended to `raw` when it trimmed it to `sent`."""
    last = sent.rstrip("\n").rpartition("\n")[2]
    return last if sent != raw and last.startswith("[Vexel offloaded ") else None


def _with_text(msg: dict[str, Any], block: int, sub: int | None, new_text: str) -> None:
    """Replace one text unit inside `msg` (already a private shallow copy). A recorded
    rewrite may come from the other form of the content (a string, or the one text block
    it stands for), so the position is read against the form `msg` has now."""
    if isinstance(msg["content"], str):
        msg["content"] = new_text
        return
    blocks = list(msg["content"])
    target = dict(blocks[block])
    if target.get("type") == "tool_result":
        if isinstance(target.get("content"), str):
            sub = None
        elif sub is None:
            sub = 0
    if sub is not None:
        inner = list(target["content"])
        inner[sub] = {**inner[sub], "text": new_text}
        target["content"] = inner
    elif target.get("type") == "tool_result":
        target["content"] = new_text
    else:
        target["text"] = new_text
    blocks[block] = target
    msg["content"] = blocks


def prune_anthropic(
    body: dict[str, Any],
    *,
    epoch_token_threshold: int = 0,
    dedup_min_tokens: int = 40,
    recency_tail: int = 0,
    offload: Any = None,
) -> dict[str, Any]:
    """Cache-aware pruning of an Anthropic /v1/messages request body.

    * `tools` and `system` are forwarded untouched.
    * Nothing at or before the last `cache_control` breakpoint is mutated, so
      Anthropic's cache-read discount survives (see `cache_breakpoint`).
    * Messages are never removed (Anthropic needs a valid user/assistant
      alternation and tool_use/tool_result pairing): exact duplicates become
      stubs, and with `offload` long shell results become pointers to their
      on-disk original. Nothing is truncated, and `tool_use`, `thinking` and
      non-text blocks pass through unchanged.

    Returns the same telemetry shape as `prune_messages` plus `body`.
    """
    messages: list[dict[str, Any]] = body["messages"]
    bp = cache_breakpoint(body)

    # Whole messages inside the cached prefix. The breakpoint message itself is
    # part of the tail unless the breakpoint is on its final block.
    n_frozen = 0
    if bp is not None:
        bp_msg, bp_block = bp
        last_block = (
            len(messages[bp_msg]["content"]) - 1 if isinstance(messages[bp_msg].get("content"), list) else 0
        )
        n_frozen = bp_msg + 1 if bp_block >= last_block else bp_msg

    all_units = [_anthropic_units(m) for m in messages]
    sizes = [sum(_approx_tokens(u[4]) for u in units) for units in all_units[n_frozen:]]
    triage_end = n_frozen + _epoch_count_from_sizes(sizes, epoch_token_threshold)
    triager = _Triager(triage_end=triage_end, recency_tail=recency_tail, dedup_min_tokens=dedup_min_tokens,
                       offload_enabled=offload is not None)
    calls: dict[str, ToolCall] = {}  # the latest call with each id
    offload_dir = getattr(offload, "directory", None)

    system_tokens = _anthropic_system_tokens(body.get("system"))
    before_tokens = after_tokens = system_tokens
    decisions: list[dict[str, Any]] = []
    output: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        calls.update(anthropic_tool_calls(msg))
        fixed = _anthropic_fixed_tokens(msg)
        before_tokens += fixed
        after_tokens += fixed
        out_msg = msg
        for block, sub, role, kind, text in all_units[i]:
            tokens = _approx_tokens(text)
            before_tokens += tokens
            pointer = None
            source = _tool_source(msg, block, calls) if role == "tool" else _Source()
            if bp is not None and (i, block) <= bp:
                action, reason, rendered = "KEEP", "cache_breakpoint_prefix", text
            else:
                action, reason = triager.decide(
                    i, role, kind, text, can_drop=False, source=source,
                    offload_read=references_offload(source.call, offload_dir),
                )
                rendered = triager.render(action, reason, role, text)
                action, reason, rendered, pointer = _apply_offload(offload, action, reason, rendered, text, tokens)
                if pointer:
                    triager.seen[text] = source._replace(pointer=pointer)
                    triager.trimmed[text.strip()] = source.call
                if rendered != text:
                    if out_msg is msg:
                        out_msg = dict(msg)
                    _with_text(out_msg, block, sub, rendered)
            result_tokens = _approx_tokens(rendered)
            after_tokens += result_tokens
            decision = {
                "role": role,
                "action": action,
                "reason": reason,
                "original_tokens": tokens,
                "resulting_tokens": result_tokens,
                "message_index": i,
                "block_index": block,
            }
            if pointer:
                decision["pointer"] = pointer
            if role == "tool" and (_is_read_back(reason, source.call, offload_dir)
                                   or reads_offload(source.call, offload_dir)):
                decision["read_back"] = source.id
            decisions.append(decision)
        output.append(out_msg)

    prefix_preserved = output[:n_frozen] == messages[:n_frozen] and all(
        d["action"] == "KEEP" for d in decisions if bp is not None and (d["message_index"], d["block_index"]) <= bp
    )
    tail_mutated = any(d["action"] != "KEEP" for d in decisions)
    return {
        "body": {**body, "messages": output},
        "messages": output,
        **_summarize(decisions, before_tokens, after_tokens, prefix_preserved, tail_mutated, epoch_token_threshold),
        "prefix_items": n_frozen,
        "prefix_preserved": prefix_preserved,
        "epoch_pending_items": len(messages) - triage_end,
        "cache_breakpoint": list(bp) if bp is not None else None,
    }


# ---------------------------------------------------------------------------
# Anthropic tail-only pruning (used by the proxy's prefix tracker)
# ---------------------------------------------------------------------------

# A tool_result text block must be at least this large to be log-pruned in the tail.
TAIL_MIN_TOKENS = 400
# Line budget for lossy trimming of a tail block; applied only when the original
# is offloaded (recoverable). Without offloading, only near-lossless steps run.
TAIL_MAX_LINES = 80
# Error lines kept past that budget in a log that is not an error result: enough for any
# diagnosis, and a log of nothing but errors is still trimmed.
TAIL_MAX_ERRORS = 200
# Rewrite a tail block only if that saves at least this share of its tokens.
TAIL_MIN_SAVING = 0.10
_NO_LINE_LIMIT = 1 << 30

# One recorded rewrite of a message: ((block, sub_block, new_text), ...).
# Empty means "sent unchanged".
Patch = tuple[tuple[int, "int | None", str], ...]


def uses_message_caching(body: dict[str, Any]) -> bool:
    """True if the request caches part of `messages`: top-level (automatic)
    cache_control or a breakpoint on any message block. Breakpoints on
    `tools` / `system` alone do not count: they never cover a message."""
    return body.get("cache_control") is not None or cache_breakpoint(body) is not None


def message_patch(raw: dict[str, Any], sent: dict[str, Any]) -> Patch | None:
    """The text rewrites that turn `raw` into `sent`, or None if the two do not
    line up block for block (then the message cannot be replayed)."""
    raw_units, sent_units = _anthropic_units(raw), _anthropic_units(sent)
    if len(raw_units) != len(sent_units):
        return None
    patch = []
    for (block, sub, _, _, text), (s_block, s_sub, _, _, s_text) in zip(raw_units, sent_units):
        if (block, sub) != (s_block, s_sub):
            return None
        if text != s_text:
            patch.append((block, sub, s_text))
    return tuple(patch)


def apply_patch(msg: dict[str, Any], patch: Patch) -> dict[str, Any]:
    """Re-apply recorded rewrites to the current copy of a message. Everything
    the patch does not name (cache_control markers, tool_use, thinking, images)
    is taken from `msg` as the client sent it this turn."""
    if not patch:
        return msg
    out = dict(msg)
    for block, sub, text in patch:
        _with_text(out, block, sub, text)
    return out


# Above the pointer of a trimmed failing test run (filters.failing_test_run).
TEST_ORDER_NOTE = (
    "[vexel: failing test run trimmed; the full execution order (every test, in run order) "
    "is in the offloaded file below - search it with Grep]"
)


def _offload_rewrite(
    text: str, tokens: int, offload: Any, *, error: bool, max_lines: int, is_error: bool = False
) -> tuple[str, str, str | None] | None:
    """Lossy rewrite of one tail tool result, applied only once the verbatim
    original is written to `offload`: (rendered text ending with the pointer,
    pointer, filter name or None). None: not worth it, or the write failed.

    A command-aware filter (pytest, jest/vitest, go test, unittest, cargo,
    tsc / npm builds) runs first when it recognizes the output, then the rest is
    trimmed to `max_lines`; every diagnostic line (`filters.is_diagnostic`:
    errors, frames, assertion diffs, file:line pointers) is kept past that
    budget. An unrecognized error result (`error`) and linter output
    (`filters.has_findings`) get the same diagnostic-keeping trim. Either
    rewrite must save >= 15% and >= 120 tokens, so short error messages always
    stay raw. Any other log is trimmed to `max_lines` plus its error lines, at most
    `TAIL_MAX_ERRORS` of them (it must save >= 10%).

    A failing test run, recognized from its text or from `is_error` (the tool
    result's own error flag), must save >= `filters.MIN_ERROR_TEST_SAVING_TOKENS`
    (4,000) by either route, so its execution order is sent verbatim unless
    trimming pays off a lot; when it is trimmed, `TEST_ORDER_NOTE` precedes the
    pointer."""
    from vexel_cli import filters  # local import: filters imports this module

    body: str | None = None
    name: str | None = None
    result = filters.filter_output(text)
    kind = result.kind if result is not None else None
    failing = filters.failing_test_run(text, kind, is_error=is_error)
    findings = filters.has_findings(text)
    careful = error or failing or findings  # never fall through to the plain line budget
    floor = filters.MIN_ERROR_TEST_SAVING_TOKENS if failing else filters.MIN_SAVING_TOKENS
    protect = filters.protector(findings)
    if result is not None:
        lines = result.text.splitlines(keepends=True)
        candidate = "".join(_trim(lines, max_lines, protect_errors=failing, protect=protect))
        if filters.worthwhile(tokens, _approx_tokens(candidate), tokens=floor):
            body, name = candidate, kind
    if body is None and careful:
        trimmed = prune_text(text, max_lines=max_lines, protect_errors=True, protect=protect)
        if filters.worthwhile(tokens, trimmed["after_tokens"], tokens=floor):
            body, name = trimmed["pruned"], "error_trim"
    elif body is None:
        trimmed = prune_text(text, max_lines=max_lines, max_errors=TAIL_MAX_ERRORS)
        if trimmed["after_tokens"] <= tokens * (1 - TAIL_MIN_SAVING):
            body = trimmed["pruned"]
    if body is None:
        return None
    pointer = offload.offload(text, tokens)  # trim only once the original is safely on disk
    if not pointer:
        return None
    if failing:
        body = body.rstrip("\n") + "\n" + TEST_ORDER_NOTE
    return body.rstrip("\n") + "\n" + pointer, pointer, name


@dataclass
class TailContext:
    """What the decision for a message depends on from the messages before it."""

    seen: dict[str, _Source] = field(default_factory=dict)  # non-error tool result text -> the call that first returned it
    trimmed: dict[str, ToolCall | None] = field(default_factory=dict)  # see _is_trimmed_text
    calls: dict[str, ToolCall] = field(default_factory=dict)  # the latest call with each id

    def copy(self) -> TailContext:
        return TailContext(dict(self.seen), dict(self.trimmed), dict(self.calls))


def passthrough_anthropic(body: dict[str, Any], *, offload_dir: Any = None) -> dict[str, Any]:
    """`body` unchanged, with the same telemetry shape as `prune_anthropic_tail`: what the
    proxy does with /v1/messages when nothing is remembered that would make a change safe."""
    context = TailContext()
    result = prune_anthropic_tail(body, [()] * len(body["messages"]), context=context)
    for decision in result["decisions"]:
        if decision["role"] == "tool":
            call_id = _tool_use_id(body["messages"][decision["message_index"]], decision["block_index"])
            if isinstance(call_id, str) and reads_offload(context.calls.get(call_id), offload_dir):
                decision["read_back"] = call_id
    result.update(body=body, messages=body["messages"], mode="passthrough", prefix_replayed=0)
    return result


def prune_anthropic_tail(
    body: dict[str, Any],
    replay: list[Patch],
    *,
    offload: Any = None,
    dedup_min_tokens: int = 40,
    tail_min_tokens: int = TAIL_MIN_TOKENS,
    tail_max_lines: int = TAIL_MAX_LINES,
    context: TailContext | None = None,
) -> dict[str, Any]:
    """Replay a known prefix exactly as it was sent before; prune only the tail.

    The first `len(replay)` messages are the prefix the proxy already sent
    upstream on an earlier turn; each is rebuilt from the client's current copy
    plus the recorded rewrites, so its content is identical to last turn's
    request and Anthropic's cache lookup hits. Messages after it are new and
    uncached, and are pruned once, here, whatever `cache_control` they carry:

    * a non-error `tool_result` text (of any tool) that repeats an earlier
      non-error tool result byte for byte becomes a stub naming the earlier
      `tool_use_id` and call;
    * a result read back from the offload directory is never changed, nor is the
      original of a trimmed result when another call returns it;
    * everything below applies to `tools.trimmable` calls only: shell tools, unless the
      command just prints files or a diff (`cat`, `git show`); that, `Read`, `Grep`,
      `WebFetch`, `Glob`, MCP and unknown tools are sent whole;
    * a large non-error `tool_result` text (>= `tail_min_tokens`) is log-pruned
      with `prune_text`: repeated lines and stack frames collapse, with
      markers. Trimming to `tail_max_lines` (plus recognized error lines),
      or a command-aware filter, only happens once the original was
      written to `offload`, whose pointer is appended, so nothing is lost; if
      the write fails the block is sent untrimmed;
    * an `is_error` `tool_result` is changed only with `offload`, and only once
      its original is written: a command-aware filter or an error-keeping
      trim (every recognized error / traceback line stays), when that saves >= 15% and
      >= 120 tokens. Without offloading, or if the write fails, it is sent
      exactly as received.

    The decision for a message depends only on the raw messages up to it, so
    pruning is prefix-pure: `prune_anthropic_tail(body, [])` (a cold start, e.g.
    after a proxy restart) sends the same history a warm tracker replays.

    User and assistant text, `tool_use`, `thinking`, images, `tools` and
    `system` are never changed, and `cache_control` fields stay on the blocks
    that carry them.

    `context`: what came before `messages` when the request does not carry it (a
    message thread). It is updated with these messages.
    """
    messages: list[dict[str, Any]] = body["messages"]
    n_replay = min(len(replay), len(messages))
    system_tokens = _anthropic_system_tokens(body.get("system"))
    before_tokens = after_tokens = system_tokens
    tail_before = tail_after = 0
    context = TailContext() if context is None else context
    seen, trimmed, calls = context.seen, context.trimmed, context.calls
    offload_dir = getattr(offload, "directory", None)
    decisions: list[dict[str, Any]] = []
    output: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        calls.update(anthropic_tool_calls(msg))
        units = _anthropic_units(msg)
        fixed = _anthropic_fixed_tokens(msg)
        before_tokens += fixed
        after_tokens += fixed
        if i < n_replay:
            out_msg = apply_patch(msg, replay[i])
            for (block, _, role, kind, text), out_unit in zip(units, _anthropic_units(out_msg)):
                tokens, result_tokens = _approx_tokens(text), _approx_tokens(out_unit[4])
                before_tokens += tokens
                after_tokens += result_tokens
                if role == "tool" and text.strip():  # exactly as the tail branch
                    source = _tool_source(msg, block, calls)
                    pointer = _sent_pointer(text, out_unit[4])
                    if pointer:
                        trimmed.setdefault(text.strip(), source.call)
                    if kind != "error":
                        seen.setdefault(text, source._replace(pointer=pointer))
                decisions.append({
                    "role": role, "action": "KEEP", "reason": "prefix_replay",
                    "original_tokens": tokens, "resulting_tokens": result_tokens,
                    "message_index": i, "block_index": block,
                })
            output.append(out_msg)
            continue

        out_msg = msg
        for block, sub, role, kind, text in units:
            tokens = _approx_tokens(text)
            action, reason, rendered, pointer, used_filter = "KEEP", "tail_keep", text, None, None
            source = _tool_source(msg, block, calls) if role == "tool" else _Source()
            if role == "tool" and references_offload(source.call, offload_dir):
                reason = "offload_read"
                if kind != "error" and text.strip():
                    seen.setdefault(text, source)
            elif role == "tool" and _is_trimmed_text(trimmed, text, source.call):
                reason = "offload_content"
            elif role == "tool" and kind != "error" and text.strip():
                min_after = tokens * (1 - TAIL_MIN_SAVING)
                if tokens >= dedup_min_tokens and text in seen:
                    action, reason, rendered = "COMPRESS", "duplicate_stubbed", _source_stub(seen[text], tokens)
                elif tokens >= tail_min_tokens and trimmable(source.call):
                    if offload is not None:
                        # Lossy, kept only if the verbatim original is written first.
                        rewrite = _offload_rewrite(text, tokens, offload, error=False, max_lines=tail_max_lines,
                                                   is_error=False)
                        if rewrite is not None:
                            rendered, pointer, used_filter = rewrite
                            action, reason = "COMPRESS", "offloaded"
                    if pointer is None:
                        lossless = prune_text(text, max_lines=_NO_LINE_LIMIT)
                        if lossless["after_tokens"] <= min_after:
                            action, reason, rendered = "COMPRESS", "tail_log_prune", lossless["pruned"]
                seen.setdefault(text, source._replace(pointer=pointer))
            elif role == "tool" and kind == "error" and offload is not None and text.strip() and trimmable(source.call):
                # is_error: only with a recoverable original; otherwise sent as received.
                rewrite = _offload_rewrite(text, tokens, offload, error=True, max_lines=tail_max_lines,
                                           is_error=True)  # the block's own is_error flag
                if rewrite is not None:
                    rendered, pointer, used_filter = rewrite
                    action, reason = "COMPRESS", "offloaded"
            if pointer:
                trimmed.setdefault(text.strip(), source.call)
            if rendered != text:
                if out_msg is msg:
                    out_msg = dict(msg)
                _with_text(out_msg, block, sub, rendered)
            result_tokens = _approx_tokens(rendered)
            before_tokens += tokens
            after_tokens += result_tokens
            tail_before += tokens
            tail_after += result_tokens
            decision = {
                "role": role, "action": action, "reason": reason,
                "original_tokens": tokens, "resulting_tokens": result_tokens,
                "message_index": i, "block_index": block,
            }
            if pointer:
                decision["pointer"] = pointer
            if used_filter:
                decision["filter"] = used_filter
            if _is_read_back(reason, source.call, offload_dir):
                decision["read_back"] = source.id
            decisions.append(decision)
        output.append(out_msg)

    bp = cache_breakpoint(body)
    return {
        "body": {**body, "messages": output},
        "messages": output,
        **_summarize(decisions, before_tokens, after_tokens, True, False, 1),
        "prefix_items": n_replay,
        "prefix_preserved": True,
        "epoch_pending_items": 0,
        "cache_breakpoint": list(bp) if bp is not None else None,
        "mode": "tail",
        "prefix_replayed": n_replay,
        "tail_messages": len(messages) - n_replay,
        "tail_before_tokens": tail_before,
        "tail_after_tokens": tail_after,
    }


# ---------------------------------------------------------------------------
# OpenAI-compatible /v1/chat/completions tail-only pruning
# ---------------------------------------------------------------------------


def chat_has_history(messages: list[dict[str, Any]]) -> bool:
    """True if a chat request already carries earlier turns past its leading
    system / developer prefix (more than one message, or an assistant / tool turn)."""
    rest = messages[_prefix_length(messages):]
    return len(rest) > 1 or any(m.get("role") in ("assistant", "tool") for m in rest)


def _chat_fixed_tokens(msg: dict[str, Any]) -> int:
    calls = msg.get("tool_calls")
    return _approx_tokens(json.dumps(calls, sort_keys=True, ensure_ascii=False)) if calls else 0


def prune_chat_tail(
    messages: list[dict[str, Any]],
    replay: list[Patch],
    *,
    offload: Any = None,
    dedup_min_tokens: int = 40,
    tail_min_tokens: int = TAIL_MIN_TOKENS,
    tail_max_lines: int = TAIL_MAX_LINES,
) -> dict[str, Any]:
    """Tail-only pruning of an OpenAI chat message list (the chat route's
    counterpart of `prune_anthropic_tail`).

    The first `len(replay)` messages were sent on an earlier turn and are
    rebuilt from the recorded rewrites, byte-identical to what the upstream
    already has (and may have prefix-cached). Only newly appended `tool`
    messages are pruned, once:

    * an exact repeat of an earlier tool output (>= `dedup_min_tokens`) becomes
      a stub naming the earlier `tool_call_id` and call;
    * output read back from the offload directory is never changed (nor is the
      original of a trimmed output when another call returns it), and output that is not `tools.trimmable` is never trimmed;
    * a large shell output (>= `tail_min_tokens`) is trimmed only after its
      original is offloaded (command-aware filter, or a trim to
      `tail_max_lines`; output that contains error lines keeps all of them);
      without offloading only near-lossless collapsing runs, and output with
      error lines is left alone.

    System / developer / user / assistant messages and `tool_calls` are never
    changed or removed.
    """
    n_replay = min(len(replay), len(messages))
    before_tokens = after_tokens = tail_before = tail_after = 0
    seen: dict[str, _Source] = {}
    trimmed: dict[str, ToolCall | None] = {}  # see _is_trimmed_text
    calls: dict[str, ToolCall] = {}  # the latest call with each id
    offload_dir = getattr(offload, "directory", None)
    decisions: list[dict[str, Any]] = []
    output: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        calls.update(chat_tool_calls(msg))
        units = _anthropic_units(msg)
        fixed = _chat_fixed_tokens(msg)
        before_tokens += fixed
        after_tokens += fixed
        source = _Source(msg.get("tool_call_id"), _chat_call(msg, calls))
        if i < n_replay:
            out_msg = apply_patch(msg, replay[i])
            for (block, _, role, _, text), out_unit in zip(units, _anthropic_units(out_msg)):
                tokens, result_tokens = _approx_tokens(text), _approx_tokens(out_unit[4])
                before_tokens += tokens
                after_tokens += result_tokens
                if role == "tool" and text.strip():
                    pointer = _sent_pointer(text, out_unit[4])
                    if pointer:
                        trimmed.setdefault(text.strip(), source.call)
                    seen.setdefault(text, source._replace(pointer=pointer))
                decisions.append({
                    "role": role, "action": "KEEP", "reason": "prefix_replay",
                    "original_tokens": tokens, "resulting_tokens": result_tokens,
                    "message_index": i, "block_index": block,
                })
            output.append(out_msg)
            continue

        out_msg = msg
        for block, sub, role, _, text in units:
            tokens = _approx_tokens(text)
            action, reason, rendered, pointer, used_filter = "KEEP", "tail_keep", text, None, None
            if role == "tool" and references_offload(source.call, offload_dir):
                reason = "offload_read"
                if text.strip():
                    seen.setdefault(text, source)
            elif role == "tool" and _is_trimmed_text(trimmed, text, source.call):
                reason = "offload_content"
            elif role == "tool" and text.strip():
                error, shell = _has_error(text), trimmable(source.call)
                if tokens >= dedup_min_tokens and text in seen:
                    action, reason, rendered = "COMPRESS", "duplicate_stubbed", _source_stub(seen[text], tokens)
                elif shell and offload is not None and (error or tokens >= tail_min_tokens):
                    # Chat `tool` messages carry no error flag: error lines in the text stand in for it.
                    rewrite = _offload_rewrite(text, tokens, offload, error=error, max_lines=tail_max_lines)
                    if rewrite is not None:
                        rendered, pointer, used_filter = rewrite
                        action, reason = "COMPRESS", "offloaded"
                if shell and pointer is None and action == "KEEP" and not error and tokens >= tail_min_tokens:
                    lossless = prune_text(text, max_lines=_NO_LINE_LIMIT)
                    if lossless["after_tokens"] <= tokens * (1 - TAIL_MIN_SAVING):
                        action, reason, rendered = "COMPRESS", "tail_log_prune", lossless["pruned"]
                seen.setdefault(text, source._replace(pointer=pointer))
            if pointer:
                trimmed.setdefault(text.strip(), source.call)
            if rendered != text:
                if out_msg is msg:
                    out_msg = dict(msg)
                _with_text(out_msg, block, sub, rendered)
            result_tokens = _approx_tokens(rendered)
            before_tokens += tokens
            after_tokens += result_tokens
            tail_before += tokens
            tail_after += result_tokens
            decision = {
                "role": role, "action": action, "reason": reason,
                "original_tokens": tokens, "resulting_tokens": result_tokens,
                "message_index": i, "block_index": block,
            }
            if pointer:
                decision["pointer"] = pointer
            if used_filter:
                decision["filter"] = used_filter
            if _is_read_back(reason, source.call, offload_dir):
                decision["read_back"] = source.id
            decisions.append(decision)
        output.append(out_msg)

    return {
        "messages": output,
        **_summarize(decisions, before_tokens, after_tokens, True, False, 1),
        "prefix_items": n_replay,
        "prefix_preserved": True,
        "epoch_pending_items": 0,
        "mode": "tail",
        "prefix_replayed": n_replay,
        "tail_messages": len(messages) - n_replay,
        "tail_before_tokens": tail_before,
        "tail_after_tokens": tail_after,
    }
