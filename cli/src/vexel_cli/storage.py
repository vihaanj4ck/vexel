"""Small-file persistence shared by the prefix state and the stats store
(standard library only)."""

from __future__ import annotations

import contextlib
import errno
import json
import os
import sys
import tempfile
import time
from pathlib import Path
from typing import Any, Callable, Iterator

if os.name == "nt":
    import msvcrt

    def _lock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_NBLCK, 1)

    def _unlock(fd: int) -> None:
        os.lseek(fd, 0, os.SEEK_SET)
        msvcrt.locking(fd, msvcrt.LK_UNLCK, 1)
else:
    import fcntl

    def _lock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)

    def _unlock(fd: int) -> None:
        fcntl.flock(fd, fcntl.LOCK_UN)

LOCK_TIMEOUT_SECONDS = 10.0
_LOCK_BUSY = {errno.EACCES, errno.EAGAIN, errno.EWOULDBLOCK, errno.EDEADLK}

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


# ---- a JSON file several processes add to --------------------------------------


@contextlib.contextmanager
def file_lock(path: Path, timeout: float = LOCK_TIMEOUT_SECONDS) -> Iterator[None]:
    """Exclusive lock on `path` across processes and threads. The operating system
    releases it when its holder exits, however it exits, so it is never stale.
    Raises TimeoutError. A file system without locks is used unlocked."""
    path.parent.mkdir(parents=True, exist_ok=True)
    deadline = time.monotonic() + timeout
    fd = os.open(path, os.O_RDWR | os.O_CREAT, 0o600)
    try:
        while True:
            try:
                _lock(fd)
                locked = True
                break
            except OSError as exc:
                if exc.errno not in _LOCK_BUSY:
                    locked = False
                    break
                if time.monotonic() >= deadline:
                    raise TimeoutError(f"{path} is still locked after {timeout:g}s") from exc
                time.sleep(0.01)
        try:
            yield
        finally:
            if locked:
                with contextlib.suppress(OSError):
                    _unlock(fd)
    finally:
        os.close(fd)


def read_json_object(path: Path) -> dict[str, Any] | None:
    """The JSON object in `path`, {} if there is no such file (or it is empty),
    None if its content is not a JSON object. Raises OSError if unreadable."""
    try:
        raw = path.read_bytes()
    except FileNotFoundError:
        return {}
    if not raw.strip():
        return {}
    try:
        data = json.loads(raw.decode("utf-8-sig"))
    except (ValueError, RecursionError):
        return None
    return data if isinstance(data, dict) else None


def _set_aside(path: Path) -> Path:
    stamp = time.strftime("%Y%m%d-%H%M%S")
    for n in range(1000):
        backup = path.with_name(f"{path.name}.corrupt-{stamp}{f'-{n}' if n else ''}")
        if not backup.exists():
            replace_with_retry(path, backup)
            return backup
    raise FileExistsError(path)


def update_json(path: Path, change: Callable[[dict[str, Any]], None], *,
                warn: Callable[[str], None] | None = None) -> bool:
    """Read the JSON object in `path`, let `change` modify it, write it back: as
    one step for every process that does this. A file that is not a JSON object is
    renamed to `<name>.corrupt-<time>` first. False if that failed (never raises
    OSError); the file is then as it was."""
    warn = warn or (lambda message: print(message, file=sys.stderr, flush=True))
    try:
        with file_lock(path.with_name(path.name + ".lock")):
            data = read_json_object(path)
            if data is None:
                backup = _set_aside(path)
                warn(f"vexel: {path} was not valid JSON; it was kept as {backup.name} and the totals start again")
                data = {}
            change(data)
            write_atomic(path, json.dumps(data, indent=2) + "\n")
    except OSError as exc:
        warn(f"vexel: could not update {path} ({type(exc).__name__}); this run is not in the totals")
        return False
    return True
