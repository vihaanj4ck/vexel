"""Pure deterministic pruning logic — Python standard library only.

Ported from build_memora_context_management_system/backend/optimizer.py without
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


def _epoch_triage_count(tail: list[dict[str, Any]], threshold: int) -> int:
    """Leading tail messages eligible for triage. Stateless: the boundary is the
    last multiple of `threshold` tail tokens, so for an append-only history it
    only advances when the tail has grown by another `threshold` tokens."""
    if threshold <= 0:
        return len(tail)
    sizes = [_content_tokens(m.get("content")) for m in tail]
    limit = (sum(sizes) // threshold) * threshold
    running = count = 0
    for size in sizes:
        running += size
        if running > limit:
            break
        count += 1
    return count


def prune_messages(
    messages: list[dict[str, Any]],
    *,
    epoch_token_threshold: int = 0,
    dedup_min_tokens: int = 40,
    recency_tail: int = 0,
) -> dict[str, Any]:
    """Cache-aware KEEP / COMPRESS / DROP over a message array.

    Accepts Vexel items and OpenAI chat messages. Never breaks the OpenAI tool
    protocol: assistant `tool_calls` turns are always kept, and a duplicate
    `tool` result with a `tool_call_id` is stubbed rather than removed.
    """
    seen: set[str] = set()
    seen_tool_sigs: set[str] = set()
    output: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    before_tokens = 0
    after_tokens = 0

    n_prefix = _prefix_length(messages)
    triage_end = n_prefix + _epoch_triage_count(messages[n_prefix:], epoch_token_threshold)

    for idx, msg in enumerate(messages):
        role = msg.get("role", "")
        kind = msg.get("kind") if isinstance(msg.get("kind"), str) else None
        content = msg.get("content")
        original_tokens = _content_tokens(content)
        before_tokens += original_tokens

        action = "KEEP"
        result_content = content

        if not isinstance(content, str):
            # Multimodal parts / null content: forwarded untouched.
            reason = "non_text_content"
        elif idx < n_prefix:
            reason = "immutable_prefix"
        elif msg.get("tool_calls"):
            reason = "tool_call"
        else:
            normalized = _normalize(content)
            duplicate = bool(normalized) and normalized in seen
            seen.add(normalized)

            tool_sig = (
                _tool_signature(content)
                if role == "tool" and _approx_tokens(content) >= dedup_min_tokens
                else ""
            )
            retry_dup = role == "tool" and bool(tool_sig) and tool_sig in seen_tool_sigs and not duplicate
            is_protected = _is_protected(role, kind, content)
            reason = "protected" if is_protected else "conservative_keep"

            if idx >= triage_end:
                reason = "epoch_pending"
            elif role in ("assistant", "tool"):
                if duplicate or retry_dup:
                    if msg.get("tool_call_id"):
                        action, reason = "COMPRESS", "duplicate_stubbed"
                    else:
                        action, reason = "DROP", "exact_duplicate"
                elif not is_protected and idx < triage_end - recency_tail:
                    redacted = _redact(content)
                    if role == "tool" and len(content.strip()) > 200 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                        action, reason = "COMPRESS", "deterministic_compress"
                    elif role == "assistant" and _approx_tokens(redacted) >= 100 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                        action, reason = "COMPRESS", "deterministic_compress"

            if action != "DROP" and tool_sig:
                seen_tool_sigs.add(tool_sig)

            if reason == "duplicate_stubbed":
                result_content = DUPLICATE_STUB
            elif action == "COMPRESS":
                result_content = _compress_text(content)

        result_tokens = _content_tokens(result_content) if action != "DROP" else 0
        after_tokens += result_tokens

        if action != "DROP":
            out_msg = dict(msg)
            out_msg["content"] = result_content
            output.append(out_msg)

        decisions.append({
            "role": role,
            "action": action,
            "reason": reason,
            "original_tokens": original_tokens,
            "resulting_tokens": result_tokens,
        })

    prefix_preserved = all(d["action"] == "KEEP" for d in decisions[:n_prefix]) and all(
        out == src for out, src in zip(output[:n_prefix], messages[:n_prefix])
    )
    tail_mutated = any(d["action"] != "KEEP" for d in decisions[n_prefix:])
    saved = round((1 - after_tokens / before_tokens) * 100, 1) if before_tokens else 0.0
    return {
        "messages": output,
        "decisions": decisions,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "saved_pct": saved,
        "prefix_items": n_prefix,
        "prefix_preserved": prefix_preserved,
        # Mutations are deterministic and confined to epoch boundaries.
        "cache_safe": prefix_preserved and (epoch_token_threshold > 0 or not tail_mutated),
        "epoch_pending_items": len(messages) - triage_end,
    }
