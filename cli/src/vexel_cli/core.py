"""Pure deterministic pruning logic — Python standard library only.

Ported from backend/optimizer.py without
FastAPI, Pydantic, tiktoken, or any third-party import.
"""

from __future__ import annotations

import re
from functools import lru_cache
from typing import Any

SECRET = re.compile(
    r"(?i)(\b(?:api[_-]?key|token|password|secret|authorization)\b\s*[:=]\s*)"
    r"(?:bearer\s+)?[^\s,;]+|\b(?:AIza[\w-]{20,}|sk-[\w-]{16,})\b"
)
PATH_RE = re.compile(
    r"(?:^|\s)(?:[./~][\w./-]+|[\w.-]+/[\w./-]+\.(?:py|js|ts|json|yaml|yml))(?=\s|:|$)"
)
ERROR_RE = re.compile(
    r"(?i)\b(?:traceback|exception|error|failed|failure|crash|assertion|stack trace)\b"
)
CONSTRAINT_RE = re.compile(
    r"(?i)\b(?:must|never|do not|requirement|constraint|invariant|expected|acceptance)\b"
)
WORDS = re.compile(r"[a-z0-9]+")
_TOOL_SIG_HEX = re.compile(r"\b0x[0-9a-f]+\b", re.I)
_TOOL_SIG_DIGITS = re.compile(r"\d+")
_TOOL_SIGNATURE_MIN_CHARS = 120
# Pure per-string helpers are memoized: a proxy re-sends the same history
# every turn, so only new messages pay the regex cost.
_CACHE_SIZE = 8192


@lru_cache(maxsize=_CACHE_SIZE)
def _approx_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


@lru_cache(maxsize=_CACHE_SIZE)
def _redact(text: str) -> str:
    return SECRET.sub(
        lambda m: f"{m.group(1)}[REDACTED]" if m.group(1) else "[REDACTED]",
        text,
    )


@lru_cache(maxsize=_CACHE_SIZE)
def _normalize(text: str) -> str:
    return " ".join(WORDS.findall(_redact(text).lower()))


@lru_cache(maxsize=_CACHE_SIZE)
def _compress_text(text: str) -> str:
    clean = _redact(text)
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    return sentences[0][:400].strip() if sentences else clean[:400]


_CODE_BLOCK = re.compile(r"```[^\n]*\n(.*?)```", re.S)
_PY_FRAME = re.compile(r'File "([^"]+)", line (\d+)')
_FILE_LINE = re.compile(r"([\w./\\-]+\.[A-Za-z]{1,5}):(\d+)(?::(\d+))?")
_EXCEPTION = re.compile(
    r"\b((?:[A-Za-z_][\w.]*)?(?:Error|Exception|Exit|Interrupt|Fault))\b[:(]\s*([^\n]*)"
)


def _structural_anchors(text: str) -> list[str]:
    """Unmasked file:line frames, exception type+message and code-block bodies,
    so digit masking never collapses two genuinely different traces/snippets."""
    anchors: list[str] = []
    for path, line in _PY_FRAME.findall(text):
        anchors.append(f"{path}:{line}")
    for path, line, col in _FILE_LINE.findall(text):
        anchors.append(f"{path}:{line}:{col}" if col else f"{path}:{line}")
    for kind, message in _EXCEPTION.findall(text):
        anchors.append(f"{kind}:{' '.join(message.split())}")
    for body in _CODE_BLOCK.findall(text):
        anchors.append("code:" + " ".join(body.split()))
    return list(dict.fromkeys(anchors))


@lru_cache(maxsize=_CACHE_SIZE)
def _tool_signature(text: str) -> str:
    clean = _redact(text)
    if len(clean.strip()) < _TOOL_SIGNATURE_MIN_CHARS:
        return ""
    masked = _TOOL_SIG_HEX.sub("#", clean.lower())
    masked = _TOOL_SIG_DIGITS.sub("#", masked)
    signature = " ".join(WORDS.findall(masked))
    anchors = _structural_anchors(clean)
    return signature + ("\x00" + "\x1f".join(anchors) if anchors else "")


def _has_error(text: str) -> bool:
    return bool(ERROR_RE.search(text))


def _has_path(text: str) -> bool:
    return bool(PATH_RE.search(text))


def _has_constraint(text: str) -> bool:
    return bool(CONSTRAINT_RE.search(text))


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

_CONSECUTIVE_DUP = re.compile(r"^(.+?)(\n\1)+$", re.MULTILINE)
_FRAME_LINE = re.compile(
    r"^\s*File \"[^\"]+\", line \d+",
)
_EXIT_CODE = re.compile(r"(?:exit(?:ed)?|return(?:ed)?|code)[:\s]+\d+", re.I)


def prune_text(text: str, *, max_lines: int = 80) -> dict[str, Any]:
    before_tokens = _approx_tokens(text)
    lines = text.splitlines(keepends=True)

    # 1. Collapse consecutive duplicate lines.
    seen_consecutive: str | None = None
    deduped: list[str] = []
    consecutive_collapsed = 0
    for line in lines:
        stripped = line.rstrip()
        if stripped == seen_consecutive and stripped:
            consecutive_collapsed += 1
            continue
        seen_consecutive = stripped
        deduped.append(line)

    # 2. Deduplicate repeated stack-trace frames.
    frame_groups: dict[str, int] = {}
    kept: list[str] = []
    frames_collapsed = 0
    i = 0
    while i < len(deduped):
        line = deduped[i]
        if _FRAME_LINE.match(line):
            block_lines = [line]
            j = i + 1
            # Collect indented continuation (the code line under "File ...").
            while j < len(deduped) and not _FRAME_LINE.match(deduped[j]) and deduped[j].startswith((" ", "\t")) and deduped[j].strip():
                block_lines.append(deduped[j])
                j += 1
            sig = _normalize("".join(block_lines))
            if sig in frame_groups:
                frames_collapsed += 1
                i = j
                continue
            frame_groups[sig] = 1
            kept.extend(block_lines)
            i = j
        else:
            kept.append(line)
            i += 1

    # 3. Preserve error headers, exit codes, file paths — always keep those lines.
    # 4. Trim to max_lines from the tail (most recent), keeping the head error/exit/path lines.
    if len(kept) > max_lines:
        head_keep: list[int] = []
        for idx, line in enumerate(kept):
            if _has_error(line) or _EXIT_CODE.search(line) or _has_path(line):
                head_keep.append(idx)
        tail_start = max(0, len(kept) - max_lines)
        preserved_head = [kept[idx] for idx in head_keep if idx < tail_start]
        budget = max_lines - len(preserved_head)
        tail = kept[-budget:] if budget > 0 else []
        kept = preserved_head + tail

    pruned = _redact("".join(kept))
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
    and Anthropic paths. Stateful: remembers what it has seen to catch duplicates."""

    def __init__(self, *, triage_end: int, recency_tail: int, dedup_min_tokens: int) -> None:
        self.triage_end = triage_end
        self.recency_tail = recency_tail
        self.dedup_min_tokens = dedup_min_tokens
        self.seen: set[str] = set()
        self.seen_tool_sigs: set[str] = set()

    def decide(self, idx: int, role: str, kind: str | None, content: str, *, can_drop: bool) -> tuple[str, str]:
        normalized = _normalize(content)
        duplicate = bool(normalized) and normalized in self.seen
        self.seen.add(normalized)

        tool_sig = (
            _tool_signature(content)
            if role == "tool" and _approx_tokens(content) >= self.dedup_min_tokens
            else ""
        )
        retry_dup = role == "tool" and bool(tool_sig) and tool_sig in self.seen_tool_sigs and not duplicate
        is_protected = _is_protected(role, kind, content)
        action, reason = "KEEP", "protected" if is_protected else "conservative_keep"

        if idx >= self.triage_end:
            reason = "epoch_pending"
        elif role in ("assistant", "tool"):
            if duplicate or retry_dup:
                if can_drop:
                    action, reason = "DROP", "exact_duplicate"
                else:
                    action, reason = "COMPRESS", "duplicate_stubbed"
            elif not is_protected and idx < self.triage_end - self.recency_tail:
                redacted = _redact(content)
                if role == "tool" and len(content.strip()) > 200 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                    action, reason = "COMPRESS", "deterministic_compress"
                elif role == "assistant" and _approx_tokens(redacted) >= 100 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                    action, reason = "COMPRESS", "deterministic_compress"

        if action != "DROP" and tool_sig:
            self.seen_tool_sigs.add(tool_sig)
        return action, reason


def _render(action: str, reason: str, content: str) -> str:
    if reason == "duplicate_stubbed":
        return DUPLICATE_STUB
    if action == "COMPRESS":
        return _compress_text(content)
    return content


def _apply_offload(
    offload: Any, action: str, reason: str, rendered: str, content: str, tokens: int
) -> tuple[str, str, str, str | None]:
    """If a DROP/COMPRESS block is large enough, persist the original and swap
    in the pointer. A DROP becomes a COMPRESS-to-pointer so the original stays
    recoverable. Returns (action, reason, rendered, pointer_or_None)."""
    if offload is None or action not in ("DROP", "COMPRESS"):
        return action, reason, rendered, None
    pointer = offload.offload(content, tokens)
    if pointer is None:
        return action, reason, rendered, None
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
    protocol: assistant `tool_calls` turns are always kept, and a duplicate
    `tool` result with a `tool_call_id` is stubbed rather than removed.

    `offload` (an `Offloader`) is opt-in: large pruned blocks are written to
    disk and replaced by a one-line pointer.
    """
    output: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    before_tokens = 0
    after_tokens = 0

    n_prefix = _prefix_length(messages)
    triage_end = n_prefix + _epoch_triage_count(messages[n_prefix:], epoch_token_threshold)
    triager = _Triager(triage_end=triage_end, recency_tail=recency_tail, dedup_min_tokens=dedup_min_tokens)

    for idx, msg in enumerate(messages):
        role = msg.get("role", "")
        kind = msg.get("kind") if isinstance(msg.get("kind"), str) else None
        content = msg.get("content")
        original_tokens = _content_tokens(content)
        before_tokens += original_tokens

        action = "KEEP"
        result_content = content
        pointer = None

        if not isinstance(content, str):
            # Multimodal parts / null content: forwarded untouched.
            reason = "non_text_content"
        elif idx < n_prefix:
            reason = "immutable_prefix"
        elif msg.get("tool_calls"):
            reason = "tool_call"
        else:
            action, reason = triager.decide(idx, role, kind, content, can_drop=not msg.get("tool_call_id"))
            result_content = _render(action, reason, content)
            action, reason, result_content, pointer = _apply_offload(
                offload, action, reason, result_content, content, original_tokens
            )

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
        }
        if pointer:
            decision["pointer"] = pointer
        decisions.append(decision)

    prefix_preserved = all(d["action"] == "KEEP" for d in decisions[:n_prefix]) and all(
        out == src for out, src in zip(output[:n_prefix], messages[:n_prefix])
    )
    tail_mutated = any(d["action"] != "KEEP" for d in decisions[n_prefix:])
    return {
        "messages": output,
        **_summarize(decisions, before_tokens, after_tokens, prefix_preserved, tail_mutated, epoch_token_threshold),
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


def _anthropic_system_tokens(system: Any) -> int:
    if isinstance(system, str):
        return _approx_tokens(system)
    if isinstance(system, list):
        return sum(
            _approx_tokens(b["text"]) for b in system if isinstance(b, dict) and isinstance(b.get("text"), str)
        )
    return 0


def _with_text(msg: dict[str, Any], block: int, sub: int | None, new_text: str) -> None:
    """Replace one text unit inside `msg` (already a private shallow copy)."""
    if isinstance(msg["content"], str):
        msg["content"] = new_text
        return
    blocks = list(msg["content"])
    target = dict(blocks[block])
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
      alternation and tool_use/tool_result pairing): duplicates become stubs,
      long tool results / assistant prose are compressed, and `tool_use`,
      `thinking` and non-text blocks pass through unchanged.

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
    triager = _Triager(triage_end=triage_end, recency_tail=recency_tail, dedup_min_tokens=dedup_min_tokens)

    system_tokens = _anthropic_system_tokens(body.get("system"))
    before_tokens = after_tokens = system_tokens
    decisions: list[dict[str, Any]] = []
    output: list[dict[str, Any]] = []

    for i, msg in enumerate(messages):
        out_msg = msg
        for block, sub, role, kind, text in all_units[i]:
            tokens = _approx_tokens(text)
            before_tokens += tokens
            pointer = None
            if bp is not None and (i, block) <= bp:
                action, reason, rendered = "KEEP", "cache_breakpoint_prefix", text
            else:
                action, reason = triager.decide(i, role, kind, text, can_drop=False)
                rendered = _render(action, reason, text)
                action, reason, rendered, pointer = _apply_offload(offload, action, reason, rendered, text, tokens)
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
