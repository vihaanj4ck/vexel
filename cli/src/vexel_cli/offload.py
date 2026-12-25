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

Files are removed by `vexel clean`, and by a proxy when it starts: those in a
`.vexel/offload` directory that nothing has used for `VEXEL_OFFLOAD_TTL_DAYS` days
(30; 0: never). Both keep files that a recently used conversation points to (`vexel
clean --all` does not), only ever delete regular files named like an offload file, and
follow no links: neither a file nor a `.vexel` or `offload` directory that is one.
"""

from __future__ import annotations

import contextlib
import hashlib
import math
import os
import re
import stat
import sys
import tempfile
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Collection, Iterator

OFFLOAD_MIN_TOKENS = 200
# `vexel proxy`'s default offload directory, relative to the working directory.
PROJECT_OFFLOAD_DIR = Path(".vexel") / "offload"

CLEAN_DAYS = 14.0  # `vexel clean`
GC_TTL_DAYS = 30.0  # the proxy; $VEXEL_OFFLOAD_TTL_DAYS
GC_MAX_FILES = 5_000  # per start
GC_SECONDS = 20.0
_DAY = 86_400.0

_NAME = re.compile(r"[0-9a-f]{12}\.txt")
_POINTER = re.compile(r"^\[Vexel offloaded (\d+) tokens -> (.+)\]$")


def _stderr(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def _file_name(data: bytes) -> str:
    return f"{hashlib.sha256(data).hexdigest()[:12]}.txt"


class Offloader:
    def __init__(
        self,
        directory: str | os.PathLike[str],
        min_tokens: int = OFFLOAD_MIN_TOKENS,
        warn: Callable[[str], None] | None = None,
    ) -> None:
        self.given = Path(directory).expanduser().absolute()  # links not resolved: see `collect`
        self.directory = self.given.resolve()
        self.min_tokens = min_tokens
        self.count = 0
        self.tokens = 0
        self.files: set[str] = set()  # names of the distinct files behind those pointers
        self.failed = False  # True once a write has failed
        self._warn = warn or _stderr
        self._ready = False
        self.lock = threading.Lock()  # a file is not collected while it is being offloaded again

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
            with contextlib.suppress(OSError):
                os.utime(path)  # content-addressed: already written. Its age is the time since its last use
            return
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
        path = self.directory / _file_name(data)
        try:
            with self.lock:
                self._prepare()
                self._write(path, data)
                self.files.add(path.name)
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
        return f"[Vexel offloaded {tokens} tokens -> {path}]"

    def holds(self, text: str) -> bool:
        """True if `text` (or the same with another end of line at its end) was offloaded."""
        bare = text.rstrip()
        return bool(bare) and any((self.directory / _file_name(t.encode("utf-8", errors="replace"))).is_file()
                                  for t in {text, bare, bare + "\n"})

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


# ---- removing old files -----------------------------------------------------------


@dataclass
class Cleaned:
    files: int = 0
    bytes: int = 0
    failed: int = 0  # in use, or not ours to delete
    kept: int = 0  # old enough, but a recent conversation points to it


def is_link(path: str | os.PathLike[str]) -> bool:
    """True for a symbolic link and for a Windows junction."""
    try:
        info = os.lstat(path)
    except OSError:
        return False
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) == getattr(
        stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)


def _linked_part(path: Path) -> Path | None:
    """The `.vexel` or `offload` directory of `<project>/.vexel/offload`, if it is a link."""
    return next((part for part in (path.parent, path) if is_link(part)), None)


def offload_dir_of(directory: str | os.PathLike[str]) -> Path:
    """The offload directory of a project (or `directory`, if it is one itself).
    Raises ValueError if it is reached through a link: its files are elsewhere."""
    path = Path(directory).expanduser()
    if path.absolute().parts[-2:] != PROJECT_OFFLOAD_DIR.parts:
        path = path / PROJECT_OFFLOAD_DIR
    linked = _linked_part(path)
    if linked is not None:
        raise ValueError(f"{linked} is a link; nothing was removed")
    return path


def _offload_files(directory: Path, cutoff: float | None) -> Iterator[tuple[Path, int]]:
    """(path, size) of the offload files last used at `cutoff` or before (None: all)."""
    with contextlib.suppress(OSError), os.scandir(directory) as entries:
        for entry in entries:
            if not _NAME.fullmatch(entry.name):
                continue
            with contextlib.suppress(OSError):
                info = entry.stat(follow_symlinks=False)
                if stat.S_ISREG(info.st_mode) and (cutoff is None or info.st_mtime <= cutoff):
                    yield Path(entry.path), info.st_size


def clean(directory: Path, older_than_days: float | None = CLEAN_DAYS, *, dry_run: bool = False,
          keep: Collection[str] = ()) -> Cleaned:
    """Remove the offload files in `directory` not used for that many days (None:
    all of them), except those named in `keep`. Anything else in there is left alone."""
    done = Cleaned()
    cutoff = None if older_than_days is None else time.time() - older_than_days * _DAY
    for path, size in list(_offload_files(directory, cutoff)):
        if path.name in keep:
            done.kept += 1
            continue
        try:
            if not dry_run:
                path.unlink()
        except FileNotFoundError:
            continue
        except OSError:
            done.failed += 1
            continue
        done.files += 1
        done.bytes += size
    return done


def referenced(state_dir: str | os.PathLike[str] | None, cutoff: float,
               deadline: float = math.inf) -> set[str] | None:
    """Names of the offload files that conversations used since `cutoff` point to, or
    None if that could not be found out (in time)."""
    names: set[str] = set()
    if not state_dir:
        return names
    pattern = re.compile(_NAME.pattern.encode())
    try:
        with os.scandir(Path(state_dir).expanduser()) as entries:
            for entry in entries:
                if time.monotonic() > deadline:
                    return None
                if entry.name.endswith(".json"):
                    with contextlib.suppress(FileNotFoundError):  # expired just now
                        if entry.stat().st_mtime <= cutoff:
                            continue
                        names.update(m.decode() for m in pattern.findall(Path(entry.path).read_bytes()))
    except FileNotFoundError:
        return names
    except OSError:
        return None
    return names


def ttl_days(warn: Callable[[str], None] = _stderr) -> float:
    """$VEXEL_OFFLOAD_TTL_DAYS; a value that makes no sense removes nothing."""
    raw = os.environ.get("VEXEL_OFFLOAD_TTL_DAYS", "").strip()
    if not raw:
        return GC_TTL_DAYS
    with contextlib.suppress(ValueError):
        days = float(raw)
        if math.isfinite(days) and days >= 0:
            return days
    warn(f"vexel: VEXEL_OFFLOAD_TTL_DAYS={raw!r} is not a number of days; old offload files are kept")
    return 0.0


def collect(offload: Offloader, days: float, state_dir: str | os.PathLike[str] | None = None) -> Cleaned:
    """Remove files not used for `days` days from a `.vexel/offload` directory, except
    those offloaded by this process or named in a conversation used since then. Never raises OSError."""
    done = Cleaned()
    deadline = time.monotonic() + GC_SECONDS
    if days <= 0 or any(p.parts[-2:] != PROJECT_OFFLOAD_DIR.parts for p in (offload.given, offload.directory)):
        return done  # a directory the user chose: only the user empties it
    if _linked_part(offload.given) is not None:
        return done
    cutoff = time.time() - days * _DAY
    old = [entry for entry, _ in zip(_offload_files(offload.directory, cutoff), range(GC_MAX_FILES))]
    keep = referenced(state_dir, cutoff, deadline) if old else None
    if keep is None:
        return done
    for path, size in old:
        if time.monotonic() > deadline:
            break
        with offload.lock:
            if path.name in keep or path.name in offload.files:
                continue
            try:
                if path.lstat().st_mtime > cutoff:
                    continue  # used again since
                path.unlink()
            except OSError:  # in use, or already gone: next time
                done.failed += 1
                continue
        done.files += 1
        done.bytes += size
    return done


def start_collecting(offload: Offloader | None, state_dir: str | os.PathLike[str] | None = None,
                     log: Callable[[str], None] = _stderr) -> threading.Thread | None:
    """`collect` in the background, so that a proxy starts as fast as without it."""
    days = ttl_days(log) if offload is not None else 0.0
    if offload is None or not days:
        return None

    def run() -> None:
        with contextlib.suppress(Exception):
            done = collect(offload, days, state_dir)
            if done.files:
                log(f"vexel: {describe(done, days, offload.directory)}")

    thread = threading.Thread(target=run, name="vexel-offload-gc", daemon=True)
    thread.start()
    return thread


def _size(n: float) -> str:
    for unit in ("B", "KB", "MB"):
        if n < 1000:
            return f"{n:.0f} {unit}" if unit == "B" else f"{n:.1f} {unit}"
        n /= 1000
    return f"{n:.1f} GB"


def describe(done: Cleaned, days: float | None, directory: Path, *, dry_run: bool = False) -> str:
    """`Removed 18 offload files (4.2 MB) older than 14 days from .vexel/offload`"""
    with contextlib.suppress(ValueError):
        directory = directory.absolute().relative_to(Path.cwd())
    age = "" if days is None else f" older than {days:g} day{'' if days == 1 else 's'}"
    failed = f"; {done.failed} could not be removed" if done.failed else ""
    if done.kept:
        failed += f"; {done.kept} kept for a recent conversation"
    if not done.files:
        return f"No offload files{age} in {directory.as_posix()}{failed}"
    files = f"{done.files} offload file{'' if done.files == 1 else 's'} ({_size(done.bytes)}){age}"
    return f"{'Would remove' if dry_run else 'Removed'} {files} from {directory.as_posix()}{failed}"
