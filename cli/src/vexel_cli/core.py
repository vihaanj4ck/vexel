"""Pure deterministic pruning logic — Python standard library only.

Ported from build_memora_context_management_system/backend/optimizer.py without
FastAPI, Pydantic, tiktoken, or any third-party import.
"""

from __future__ import annotations

import re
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


def _approx_tokens(text: str) -> int:
    return len(re.findall(r"\w+|[^\w\s]", text))


def _redact(text: str) -> str:
    return SECRET.sub(
        lambda m: f"{m.group(1)}[REDACTED]" if m.group(1) else "[REDACTED]",
        text,
    )


def _normalize(text: str) -> str:
    return " ".join(WORDS.findall(_redact(text).lower()))


def _compress_text(text: str) -> str:
    clean = _redact(text)
    sentences = re.split(r"(?<=[.!?])\s+", clean)
    return sentences[0][:400].strip() if sentences else clean[:400]


def _tool_signature(text: str) -> str:
    clean = _redact(text)
    if len(clean.strip()) < _TOOL_SIGNATURE_MIN_CHARS:
        return ""
    masked = _TOOL_SIG_HEX.sub("#", clean.lower())
    masked = _TOOL_SIG_DIGITS.sub("#", masked)
    return " ".join(WORDS.findall(masked))


def _has_error(text: str) -> bool:
    return bool(ERROR_RE.search(text))


def _has_path(text: str) -> bool:
    return bool(PATH_RE.search(text))


def _has_constraint(text: str) -> bool:
    return bool(CONSTRAINT_RE.search(text))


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

def prune_messages(messages: list[dict[str, Any]]) -> dict[str, Any]:
    seen: set[str] = set()
    seen_tool_sigs: set[str] = set()
    output: list[dict[str, Any]] = []
    decisions: list[dict[str, Any]] = []
    before_tokens = 0
    after_tokens = 0

    for msg in messages:
        role = msg.get("role", "")
        kind = msg.get("kind")
        content = msg.get("content", "")
        original_tokens = _approx_tokens(content)
        before_tokens += original_tokens

        normalized = _normalize(content)
        duplicate = bool(normalized) and normalized in seen
        seen.add(normalized)

        tool_sig = _tool_signature(content) if role == "tool" else ""
        retry_dup = role == "tool" and bool(tool_sig) and tool_sig in seen_tool_sigs and not duplicate

        is_protected = _is_protected(role, kind, content)

        action = "KEEP"
        reason = "protected" if is_protected else "conservative_keep"

        if role in ("assistant", "tool"):
            if duplicate or retry_dup:
                action, reason = "DROP", "exact_duplicate"
            elif not is_protected:
                redacted = _redact(content)
                if role == "tool" and len(content.strip()) > 200 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                    action, reason = "COMPRESS", "deterministic_compress"
                elif role == "assistant" and _approx_tokens(redacted) >= 100 and _approx_tokens(_compress_text(content)) < _approx_tokens(redacted):
                    action, reason = "COMPRESS", "deterministic_compress"

        if action != "DROP" and tool_sig:
            seen_tool_sigs.add(tool_sig)

        result_content = content
        if action == "COMPRESS":
            result_content = _compress_text(content)
        elif action == "DROP":
            result_content = ""

        result_tokens = _approx_tokens(result_content) if action != "DROP" else 0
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

    saved = round((1 - after_tokens / before_tokens) * 100, 1) if before_tokens else 0.0
    return {
        "messages": output,
        "decisions": decisions,
        "before_tokens": before_tokens,
        "after_tokens": after_tokens,
        "saved_pct": saved,
    }
