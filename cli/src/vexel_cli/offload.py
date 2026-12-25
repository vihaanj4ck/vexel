"""Reversible local offloading (CLI only).

When enabled, a large block that Vexel prunes is first written verbatim to
`<dir>/<sha256[:12]>.txt` and the pruned block becomes a one-line pointer, so a
coding agent can read the original back instead of re-running the command.
`vexel proxy` enables it by default in `<cwd>/.vexel/offload` (inside the
project, so an agent can read pointers without an out-of-workspace prompt);
`vexel prune` / `wrap` enable it with `--offload-dir` / `VEXEL_OFFLOAD_DIR`.

Files are content-addressed (identical text -> identical path, written once),
so pointers are deterministic across turns and never break provider caches.
Payloads stay on the local disk: this module is never imported by `backend/`.

A directory Vexel creates gets a `.gitignore` of `*`, so offloaded tool output
is never committed by accident. Files are written through an exclusive,
owner-only temp file and renamed into place, so a planted symlink is replaced,
never written through.
"""

from __future__ import annotations

import contextlib
import hashlib
import os
import re
import sys
import tempfile
from pathlib import Path
from typing import Callable

OFFLOAD_MIN_TOKENS = 200
# `vexel proxy`'s default offload directory, relative to the working directory.
PROJECT_OFFLOAD_DIR = Path(".vexel") / "offload"

_POINTER = re.compile(r"^\[Vexel offloaded (\d+) tokens -> (.+)\]$")


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


class Offloader:
    def __init__(
        self,
        directory: str | os.PathLike[str],
        min_tokens: int = OFFLOAD_MIN_TOKENS,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.directory = Path(directory).expanduser().resolve()
        self.min_tokens = min_tokens
        self.count = 0
        self.tokens = 0
        self.files: set[str] = set()  # names of the distinct files behind those pointers
        self.failed = False  # True once a write has failed
        self._warn = warn or _stderr
        self._ready = False

    def _prepare(self) -> None:
        if self._ready:
            return
        if not self.directory.exists():
            self.directory.mkdir(mode=0o700, parents=True, exist_ok=True)
            # Only in a directory Vexel created: never hide a user's own folder from git.
            with contextlib.suppress(FileExistsError):
                fd = os.open(self.directory / ".gitignore", os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o644)
                with os.fdopen(fd, "w", encoding="utf-8") as fh:
                    fh.write("*\n")
        self._ready = True

    def _write(self, path: Path, data: bytes) -> None:
        if path.is_file() and not path.is_symlink():
            return  # content-addressed: already written
        fd, tmp = tempfile.mkstemp(prefix=f".{path.stem}.", suffix=".tmp", dir=self.directory)
        try:
            with os.fdopen(fd, "wb") as fh:
                fh.write(data)
            os.replace(tmp, path)
        except BaseException:
            with contextlib.suppress(OSError):
                os.unlink(tmp)
            raise

    def offload(self, text: str, tokens: int) -> str | None:
        """Persist `text` and return its pointer line, or None if it is too small
        or cannot be written (callers then keep the block untrimmed). The first
        failed write emits one warning."""
        if tokens < self.min_tokens:
            return None
        data = text.encode("utf-8", errors="replace")
        path = self.directory / f"{hashlib.sha256(data).hexdigest()[:12]}.txt"
        try:
            self._prepare()
            self._write(path, data)
        except Exception as exc:  # noqa: BLE001 - any failure: keep the block untrimmed
            if not self.failed:
                self._warn(
                    f"vexel: cannot write offload files to {self.directory} ({type(exc).__name__}); "
                    "pruning continues without offloading and nothing is trimmed that cannot be recovered"
                )
            self.failed = True
            return None
        self.count += 1
        self.tokens += tokens
        self.files.add(path.name)
        return f"[Vexel offloaded {tokens} tokens -> {path}]"

    def fingerprint(self) -> str:
        """What determines the pointers this offloader writes."""
        return f"{self.directory}|min={self.min_tokens}"


def offload_fingerprint(offload: Offloader | None) -> str:
    """Offload configuration as recorded next to a tracked prefix ("off" when disabled)."""
    fingerprint = getattr(offload, "fingerprint", None)
    return fingerprint() if callable(fingerprint) else "off" if offload is None else type(offload).__name__


def outside(directory: str | os.PathLike[str], root: str | os.PathLike[str]) -> bool:
    """True if `directory` resolves outside `root` (where an agent reading a
    pointer would hit an out-of-workspace permission prompt)."""
    try:
        Path(directory).expanduser().resolve().relative_to(Path(root).resolve())
    except ValueError:
        return True
    return False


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
