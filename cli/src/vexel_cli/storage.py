"""Small-file persistence shared by the prefix state and the stats store
(standard library only)."""

from __future__ import annotations

import contextlib
import os
import tempfile
import time
from pathlib import Path

# On Windows a rename fails while another process (a second proxy, a virus
# scanner, an indexer) has the target open; that lasts milliseconds.
_REPLACE_ATTEMPTS = 6
_REPLACE_DELAY_SECONDS = 0.005


def replace_with_retry(source: str | os.PathLike[str], target: str | os.PathLike[str]) -> None:
    """`os.replace`, retried for up to ~150 ms when access is denied."""
    for attempt in range(_REPLACE_ATTEMPTS):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt == _REPLACE_ATTEMPTS - 1:
                raise
            time.sleep(_REPLACE_DELAY_SECONDS * 2**attempt)


def write_atomic(path: Path, text: str) -> None:
    """Write `text` to `path` so that readers see the old or the new content,
    never a part of it. Creates the directory (private) if needed."""
    if not path.parent.exists():
        path.parent.mkdir(mode=0o700, parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name[:12]}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        replace_with_retry(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            os.unlink(tmp)
        raise
