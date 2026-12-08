"""Isolation and hard limits for outbound provider traffic.

Calls to model providers, BYOK key probes and caller-supplied ("custom")
endpoints are blocking httpx work. Three controls keep a slow or hostile
upstream from hurting anything else:

* **Own thread pool.** ``run_outbound`` runs that work on a bounded executor
  that is separate from asyncio's default pool, which serves storage calls
  and the ``/v1/health`` probe. Saturating the outbound pool queues further
  outbound calls only; it cannot starve health checks or session reads.
* **Overall deadline.** httpx timeouts apply per network operation, so a
  server that drips one byte at a time never trips them. ``Deadline`` bounds
  the whole call (all attempts, retry sleeps and body download) in wall-clock
  time, and every per-attempt timeout is clamped to the time that is left.
* **Response size cap.** ``capped_response_hook`` makes the body stream
  abort past a byte limit (and at the deadline) while httpx reads it, so an
  endpoint cannot exhaust the worker's memory.

Limits come from the environment (read once, at first use):
``VEXEL_OUTBOUND_WORKERS`` (default 8), ``VEXEL_UPSTREAM_DEADLINE_MS``
(default 120000) and ``VEXEL_UPSTREAM_MAX_BYTES`` (default 8 MiB).
"""

from __future__ import annotations

import asyncio
import contextvars
import functools
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from typing import Any, Callable, TypeVar

import httpx

T = TypeVar("T")

DEFAULT_OUTBOUND_WORKERS = 8
DEFAULT_DEADLINE_MS = 120_000
DEFAULT_MAX_RESPONSE_BYTES = 8 * 1024 * 1024


class UpstreamDeadlineExceeded(TimeoutError):
    """The overall wall-clock budget for an upstream call ran out."""


class UpstreamResponseTooLarge(ValueError):
    """The upstream response body exceeded the configured byte cap."""


def _env_int(name: str, default: int, minimum: int, maximum: int) -> int:
    # Imported lazily: backend.config imports provider_catalog, which imports
    # this module, so a top-level import would be circular.
    from backend.config import env_int

    return env_int(name, default, minimum, maximum)


def deadline_ms() -> int:
    return _env_int("VEXEL_UPSTREAM_DEADLINE_MS", DEFAULT_DEADLINE_MS, 5_000, 600_000)


def max_response_bytes() -> int:
    return _env_int(
        "VEXEL_UPSTREAM_MAX_BYTES", DEFAULT_MAX_RESPONSE_BYTES, 65_536, 64 * 1024 * 1024
    )


class Deadline:
    """A wall-clock budget shared by every step of one upstream call."""

    def __init__(self, seconds: float, clock: Callable[[], float] = time.monotonic):
        self._clock = clock
        self.expires_at = clock() + seconds

    def remaining(self) -> float:
        return self.expires_at - self._clock()

    def check(self) -> None:
        if self.remaining() <= 0:
            raise UpstreamDeadlineExceeded("upstream deadline exceeded")

    def timeout(self, per_operation: float) -> httpx.Timeout:
        """Per-operation timeout clamped to what is left of the budget."""
        self.check()
        return httpx.Timeout(max(0.001, min(per_operation, self.remaining())))

    def sleep(self, seconds: float) -> None:
        """Back off, but never past the deadline."""
        self.check()
        time.sleep(max(0.0, min(seconds, self.remaining())))
        self.check()


class _CappedStream(httpx.SyncByteStream):
    def __init__(self, inner: httpx.SyncByteStream, limit: int, deadline: Deadline | None):
        self._inner = inner
        self._limit = limit
        self._deadline = deadline

    def __iter__(self):
        size = 0
        for chunk in self._inner:
            size += len(chunk)
            if size > self._limit:
                raise UpstreamResponseTooLarge("upstream response too large")
            if self._deadline is not None:
                self._deadline.check()
            yield chunk

    def close(self) -> None:
        self._inner.close()


def capped_response_hook(limit: int, deadline: Deadline | None = None) -> Callable[[httpx.Response], None]:
    """httpx ``response`` event hook: runs once headers arrive, before the body
    is read, and makes the body refuse more than ``limit`` bytes or reading
    past ``deadline``. Works with plain ``client.post`` (non-streaming) calls."""

    def hook(response: httpx.Response) -> None:
        declared = response.headers.get("content-length", "")
        if declared.isdigit() and int(declared) > limit:
            response.close()
            raise UpstreamResponseTooLarge("upstream response too large")
        if deadline is not None:
            deadline.check()
        response.stream = _CappedStream(response.stream, limit, deadline)

    return hook


_executor: ThreadPoolExecutor | None = None
_executor_lock = threading.Lock()


def outbound_executor() -> ThreadPoolExecutor:
    global _executor
    with _executor_lock:
        if _executor is None:
            workers = _env_int("VEXEL_OUTBOUND_WORKERS", DEFAULT_OUTBOUND_WORKERS, 1, 64)
            _executor = ThreadPoolExecutor(max_workers=workers, thread_name_prefix="vexel-outbound")
        return _executor


async def run_outbound(fn: Callable[..., T], /, *args: Any, **kwargs: Any) -> T:
    """Like ``asyncio.to_thread`` but on the dedicated outbound pool."""
    loop = asyncio.get_running_loop()
    context = contextvars.copy_context()
    call = functools.partial(context.run, fn, *args, **kwargs)
    return await loop.run_in_executor(outbound_executor(), call)
