"""Opt-in reversible local offloading (CLI only).

When enabled (`--offload-dir` / `VEXEL_OFFLOAD_DIR`), a large block that Vexel
prunes is first written verbatim to `<dir>/<sha256[:12]>.txt` and the pruned
block becomes a one-line pointer, so a coding agent can read the original back
instead of re-running the command.

Files are content-addressed (identical text -> identical path, written once),
so pointers are deterministic across turns and never break provider caches.
Payloads stay on the local disk: this module is never imported by `backend/`.
"""

from __future__ import annotations

import hashlib
import os
import re
from pathlib import Path

OFFLOAD_MIN_TOKENS = 200

_POINTER = re.compile(r"^\[Vexel offloaded (\d+) tokens -> (.+)\]$")


class Offloader:
    def __init__(self, directory: str | os.PathLike[str], min_tokens: int = OFFLOAD_MIN_TOKENS) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.min_tokens = min_tokens
        self.count = 0
        self.tokens = 0

    def offload(self, text: str, tokens: int) -> str | None:
        """Persist `text` and return its pointer line, or None if it is too small
        or cannot be written (callers then fall back to ordinary pruning)."""
        if tokens < self.min_tokens:
            return None
        digest = hashlib.sha256(text.encode("utf-8", errors="replace")).hexdigest()[:12]
        path = self.directory / f"{digest}.txt"
        try:
            if not path.exists():
                self.directory.mkdir(parents=True, exist_ok=True)
                tmp = path.with_name(f".{path.name}.{os.getpid()}.tmp")
                tmp.write_bytes(text.encode("utf-8", errors="replace"))
                try:
                    tmp.chmod(0o600)  # best effort; a no-op on some platforms
                except OSError:
                    pass
                os.replace(tmp, path)
        except OSError:
            return None
        self.count += 1
        self.tokens += tokens
        return f"[Vexel offloaded {tokens} tokens -> {path}]"


def find_pointers(text: str) -> list[str]:
    """Every pointer line inside `text` (e.g. a log-pruned block that ends
    with the pointer to its original)."""
    return [line.strip() for line in text.splitlines() if _POINTER.match(line.strip())]


def read_pointer(pointer: str) -> str | None:
    """Recover the original text behind a pointer line (None if it is not one,
    or the file is gone)."""
    match = _POINTER.match(pointer.strip())
    if not match:
        return None
    try:
        return Path(match.group(2)).read_bytes().decode("utf-8", errors="replace")
    except OSError:
        return None
