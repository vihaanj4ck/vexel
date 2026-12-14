"""Local proxy that prunes `messages` before forwarding.

Routes:
  POST /v1/chat/completions  OpenAI-compatible, forwarded to `--target`
  POST /v1/messages          native Anthropic, forwarded to `--upstream`
                             (cache_control-aware: the cached prefix is never touched;
                             with prefix tracking, a prefix sent on an earlier turn is
                             replayed exactly and only the new tail is pruned; history
                             the tracker never saw is passed through untouched)
  everything else under /v1  relayed unchanged and streamed as it arrives
                             (Anthropic-looking requests go to `--upstream`, the rest
                             to `--target`)

Query strings (`?beta=true`, `?api-version=...`) are forwarded as received. A
request Vexel did not change is forwarded as the client's exact bytes.

Privacy: request headers are forwarded to the upstream only and are never
logged or persisted. The single log line per request carries token counts,
prune latency, cache safety and the upstream's cache usage, nothing else.
Pruned originals are offloaded to a local directory (default
`<cwd>/.vexel/offload`), and the prefix tracker's records (only the rewritten
text plus hashes) to `~/.vexel/sessions`; both stay on the local disk.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
from pathlib import Path
from typing import Any, AsyncIterator, Callable

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from vexel_cli.core import prune_anthropic, prune_messages
from vexel_cli.prefix_cache import DEFAULT_MAX_CONVERSATIONS, DEFAULT_TTL_SECONDS, PrefixTracker

DEFAULT_EPOCH_THRESHOLD = 500
DEFAULT_ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
RECENCY_TAIL = 4

# Only these request headers reach the upstream (lower-case).
FORWARD_HEADERS = (
    "authorization",
    "content-type",
    "accept",
    "openai-organization",
    "openai-project",
    "openai-beta",
    "http-referer",  # OpenRouter attribution
    "x-title",
    "api-key",  # Azure OpenAI
)
ANTHROPIC_FORWARD_HEADERS = (
    "x-api-key",
    "authorization",  # OAuth / gateway bearer tokens
    "content-type",
    "accept",
    "user-agent",  # client identity (e.g. claude-cli/...), not python-httpx
    "x-app",
)
# Plus every header with one of these prefixes (anthropic-version, anthropic-beta, ...).
ANTHROPIC_FORWARD_PREFIXES = ("anthropic-",)
# Hop-by-hop / length headers that must not be copied back to the client.
_DROP_RESPONSE_HEADERS = {
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}
_EMPTY_RESULT: dict[str, Any] = {
    "before_tokens": 0, "after_tokens": 0, "saved_pct": 0.0, "cache_safe": True, "offloaded_blocks": 0,
}


def _upstream_headers(
    request: Request, allowed: tuple[str, ...] = FORWARD_HEADERS, prefixes: tuple[str, ...] = ()
) -> dict[str, str]:
    headers = {
        k: v for k, v in request.headers.items() if k.lower() in allowed or k.lower().startswith(prefixes)
    }
    # Ask for identity so streamed bytes can be relayed exactly as received.
    headers["accept-encoding"] = "identity"
    return headers


def _anthropic_headers(request: Request) -> dict[str, str]:
    return _upstream_headers(request, ANTHROPIC_FORWARD_HEADERS, ANTHROPIC_FORWARD_PREFIXES)


def _with_query(url: str, request: Request) -> str:
    query = request.url.query
    return f"{url}?{query}" if query else url


def _encode_json(body: dict[str, Any]) -> bytes:
    """Serialize a pruned body. Falls back to ASCII escapes when the body holds
    a lone UTF-16 surrogate (valid JSON, but not encodable as UTF-8)."""
    try:
        return json.dumps(body, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    except UnicodeEncodeError:
        return json.dumps(body, separators=(",", ":")).encode("ascii")


def _response_headers(resp: httpx.Response, *, raw: bool = False) -> dict[str, str]:
    """Headers to copy back to the client. `raw`: the body is relayed as the
    upstream's undecoded bytes, so its content-encoding still applies."""
    drop = _DROP_RESPONSE_HEADERS - {"content-encoding"} if raw else _DROP_RESPONSE_HEADERS
    return {k: v for k, v in resp.headers.items() if k.lower() not in drop}


async def _once(data: bytes) -> AsyncIterator[bytes]:
    yield data


async def _relay_raw(resp: httpx.Response, on_chunk: Callable[[bytes], None] | None = None,
                     on_end: Callable[[], None] | None = None) -> AsyncIterator[bytes]:
    """Yield the upstream body chunk by chunk, exactly as received, and always
    close the upstream response (normal end, client disconnect or error)."""
    try:
        # A response whose body is already in memory (httpx pre-reads fixed
        # byte bodies) cannot be iterated raw again: relay the stored bytes.
        chunks = resp.aiter_raw() if not resp.is_stream_consumed else _once(resp.content)
        async for chunk in chunks:
            if on_chunk is not None:
                on_chunk(chunk)
            yield chunk
    finally:
        try:
            if on_end is not None:
                on_end()
        finally:
            await resp.aclose()


def _int(value: Any) -> int | None:
    return value if isinstance(value, int) and not isinstance(value, bool) else None


def extract_usage(obj: Any) -> dict[str, int]:
    """Normalized token usage from an Anthropic or OpenAI response / SSE event.

    Keys (when present): in, out, cache_read, cache_write.
    Anthropic: `in` is input_tokens, which EXCLUDES cached tokens;
    cache_read / cache_write come from cache_read_input_tokens /
    cache_creation_input_tokens. OpenAI: `in` is prompt_tokens (all input)
    and cache_read is prompt_tokens_details.cached_tokens.
    """
    if not isinstance(obj, dict):
        return {}
    message = obj.get("message")  # Anthropic `message_start` event
    for raw in (obj.get("usage"), message.get("usage") if isinstance(message, dict) else None):
        if not isinstance(raw, dict):
            continue
        if "prompt_tokens" in raw or "completion_tokens" in raw:
            details = raw.get("prompt_tokens_details")
            found = {
                "in": _int(raw.get("prompt_tokens")),
                "out": _int(raw.get("completion_tokens")),
                "cache_read": _int(details.get("cached_tokens")) if isinstance(details, dict) else None,
            }
        else:
            details = raw.get("input_tokens_details")  # OpenAI Responses-style
            found = {
                "in": _int(raw.get("input_tokens")),
                "out": _int(raw.get("output_tokens")),
                "cache_read": _int(raw.get("cache_read_input_tokens"))
                if "cache_read_input_tokens" in raw
                else (_int(details.get("cached_tokens")) if isinstance(details, dict) else None),
                "cache_write": _int(raw.get("cache_creation_input_tokens")),
            }
        found = {k: v for k, v in found.items() if v is not None}
        if found:
            return found
    return {}


class UsageTap:
    """Reads usage out of an SSE stream without altering a single byte of it."""

    _MAX_LINE = 1 << 20

    def __init__(self) -> None:
        self.usage: dict[str, int] = {}
        self._buf = b""

    def feed(self, chunk: bytes) -> None:
        *lines, self._buf = (self._buf + chunk).split(b"\n")
        if len(self._buf) > self._MAX_LINE:
            self._buf = b""
        for line in lines:
            self._line(line)

    def finish(self) -> None:
        self._line(self._buf)
        self._buf = b""

    def _line(self, line: bytes) -> None:
        line = line.strip()
        if not line.startswith(b"data:") or b"usage" not in line:
            return
        try:
            self.usage.update(extract_usage(json.loads(line[5:])))
        except ValueError:
            pass


def format_log_line(
    result: dict[str, Any],
    prune_ms: float,
    status: int | str,
    stream: bool,
    usage: dict[str, int] | None = None,
) -> str:
    saved = result["before_tokens"] - result["after_tokens"]
    extras = ""
    mode = result.get("mode")
    if mode == "tail":
        source = ", restored from disk" if result.get("prefix_source") == "disk" else ""
        extras += (
            f"prefix kept={result['prefix_replayed']} msg (byte-identical{source})  "
            f"tail {result['tail_messages']} msg {result['tail_before_tokens']:,} -> "
            f"{result['tail_after_tokens']:,} tok  "
        )
    elif mode == "new":
        extras += "prefix new  "
    elif mode == "join":
        extras += f"prefix join: {result['joined_messages']} msg of untracked history passed through untouched  "
    if result.get("offloaded_blocks"):
        extras += f"offloaded={result['offloaded_blocks']}  "
    if usage:
        shown = " ".join(f"{k}={usage[k]:,}" for k in ("in", "out", "cache_read", "cache_write") if k in usage)
        extras += f"usage {shown}  "
    # prefix-only: the system prefix is intact but already-sent history was rewritten.
    safe = "yes" if result["cache_safe"] else "prefix-only" if result.get("prefix_preserved") else "no"
    return (
        f"vexel  {result['before_tokens']:,} -> {result['after_tokens']:,} tok "
        f"({result['saved_pct']}% saved, -{saved:,})  "
        f"prune {prune_ms:.2f} ms  "
        f"cache_safe={safe}  "
        f"{extras}"
        f"{'stream' if stream else 'json'} -> {status}"
    )


def _error(message: str, status: int, anthropic: bool) -> JSONResponse:
    if anthropic:
        payload = {"type": "error", "error": {"type": "api_error", "message": message}}
    else:
        payload = {"error": {"message": message}}
    return JSONResponse(payload, status_code=status)


def _anthropic_base(upstream: str) -> str:
    base = upstream.rstrip("/")
    return base[: -len("/v1")] if base.endswith("/v1") else base


def create_app(
    target: str | None = None,
    *,
    upstream: str = DEFAULT_ANTHROPIC_UPSTREAM,
    epoch_threshold: int = DEFAULT_EPOCH_THRESHOLD,
    offload: Any = None,
    client: httpx.AsyncClient | None = None,
    log: Callable[[str], None] | None = None,
    prefix_tracker: PrefixTracker | None | bool = True,
) -> Starlette:
    """`prefix_tracker`: True (default) for a fresh in-memory `PrefixTracker`,
    a tracker instance to share one, or False / None for stateless pruning."""
    base = target.rstrip("/") if target else None
    if prefix_tracker is True:
        prefix_tracker = PrefixTracker()
    tracker = prefix_tracker if isinstance(prefix_tracker, PrefixTracker) else None
    anthropic_base = _anthropic_base(upstream)
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
    emit = log or (lambda line: print(line, file=sys.stderr, flush=True))

    async def read_body(request: Request, anthropic: bool) -> tuple[dict[str, Any], bytes] | JSONResponse:
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return _error("invalid JSON body", 400, anthropic)
        if not isinstance(body, dict):
            return _error("body must be a JSON object", 400, anthropic)
        return body, raw

    async def forward(
        url: str,
        payload: bytes,
        stream: bool,
        headers: dict[str, str],
        result: dict[str, Any],
        prune_ms: float,
        anthropic: bool,
    ) -> Response:
        headers.setdefault("content-type", "application/json")
        try:
            if stream:
                resp = await http.send(
                    http.build_request("POST", url, content=payload, headers=headers),
                    stream=True,
                )
            else:
                resp = await http.post(url, content=payload, headers=headers)
        except httpx.HTTPError as exc:
            emit(format_log_line(result, prune_ms, f"upstream error ({type(exc).__name__})", stream))
            return _error(f"vexel proxy could not reach upstream: {type(exc).__name__}", 502, anthropic)

        if not stream:
            usage: dict[str, int] = {}
            if resp.status_code < 400:
                with contextlib.suppress(ValueError):
                    usage = extract_usage(resp.json())
            emit(format_log_line(result, prune_ms, resp.status_code, False, usage))
            return Response(resp.content, status_code=resp.status_code, headers=_response_headers(resp))

        tap = UsageTap()

        def finished() -> None:
            # Runs on normal end, client disconnect and errors alike.
            tap.finish()
            emit(format_log_line(result, prune_ms, resp.status_code, True, tap.usage))

        return StreamingResponse(
            _relay_raw(resp, tap.feed, finished),  # relayed exactly as received
            status_code=resp.status_code,
            headers=_response_headers(resp, raw=True),
            # Also covers a response whose body iterator never started.
            background=BackgroundTask(resp.aclose),
        )

    def prune(body: dict[str, Any], raw: bytes, anthropic: bool) -> tuple[bytes, dict[str, Any], float]:
        """(bytes to forward, telemetry, prune ms). A body Vexel did not change
        is forwarded as the client's exact bytes. Fails open: a body Vexel
        cannot parse is forwarded untouched rather than rejected."""
        pruned, result, prune_ms = _prune(body, anthropic)
        if pruned is body or pruned == body:
            return raw, result, prune_ms
        return _encode_json(pruned), result, prune_ms

    def _prune(body: dict[str, Any], anthropic: bool) -> tuple[dict[str, Any], dict[str, Any], float]:
        messages = body.get("messages")
        if not (isinstance(messages, list) and all(isinstance(m, dict) for m in messages)):
            return body, dict(_EMPTY_RESULT), 0.0
        start = time.perf_counter()
        try:
            if anthropic:
                options = {"epoch_token_threshold": epoch_threshold, "recency_tail": RECENCY_TAIL, "offload": offload}
                if tracker is not None:
                    result = tracker.prune(body, **options)
                else:
                    result = prune_anthropic(body, **options)
                pruned = result["body"]
            else:
                result = prune_messages(
                    messages, epoch_token_threshold=epoch_threshold, recency_tail=RECENCY_TAIL, offload=offload
                )
                pruned = {**body, "messages": result["messages"]}
        except Exception:  # noqa: BLE001 - never block a request on a pruning bug
            return body, dict(_EMPTY_RESULT), 0.0
        return pruned, result, (time.perf_counter() - start) * 1000

    async def chat_completions(request: Request) -> Response:
        if base is None:
            return _error("vexel proxy has no --target configured for /v1/chat/completions", 404, False)
        parsed = await read_body(request, False)
        if isinstance(parsed, JSONResponse):
            return parsed
        body, raw = parsed
        payload, result, prune_ms = prune(body, raw, False)
        url = _with_query(f"{base}/chat/completions", request)
        stream = bool(body.get("stream"))
        return await forward(url, payload, stream, _upstream_headers(request), result, prune_ms, False)

    async def anthropic_messages(request: Request) -> Response:
        parsed = await read_body(request, True)
        if isinstance(parsed, JSONResponse):
            return parsed
        body, raw = parsed
        payload, result, prune_ms = prune(body, raw, True)
        url = _with_query(f"{anthropic_base}/v1/messages", request)
        stream = bool(body.get("stream"))
        return await forward(url, payload, stream, _anthropic_headers(request), result, prune_ms, True)

    async def passthrough(request: Request) -> Response:
        """Other /v1 routes (e.g. /v1/models, /v1/messages/count_tokens, OpenAI
        /v1/responses) are relayed without pruning. The response is streamed
        chunk by chunk as it arrives, never buffered, so streamed completions
        on these routes (Codex CLI's /v1/responses) reach the client live."""
        path = request.path_params["path"]
        anthropic = path == "messages" or path.startswith("messages/") or "anthropic-version" in request.headers
        if anthropic:
            url, headers = f"{anthropic_base}/v1/{path}", _anthropic_headers(request)
        elif base is None:
            return _error("vexel proxy has no --target configured", 404, False)
        else:
            url, headers = f"{base}/{path}", _upstream_headers(request)
        try:
            resp = await http.send(
                http.build_request(request.method, _with_query(url, request), content=await request.body(),
                                   headers=headers),
                stream=True,
            )
        except httpx.HTTPError as exc:
            return _error(f"vexel proxy could not reach upstream: {type(exc).__name__}", 502, anthropic)
        return StreamingResponse(
            _relay_raw(resp),
            status_code=resp.status_code,
            headers=_response_headers(resp, raw=True),
            background=BackgroundTask(resp.aclose),
        )

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        yield
        if client is None:  # only close the client we created
            await http.aclose()

    return Starlette(
        routes=[
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/messages", anthropic_messages, methods=["POST"]),
            Route("/v1/{path:path}", passthrough, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )


def serve(
    target: str | None,
    port: int,
    host: str,
    epoch_threshold: int,
    upstream: str = DEFAULT_ANTHROPIC_UPSTREAM,
    offload_dir: str | None = None,
    prefix_cache: int = DEFAULT_MAX_CONVERSATIONS,
    prefix_ttl: float = DEFAULT_TTL_SECONDS,
    state_dir: str | None = None,
) -> None:
    """`offload_dir` / `state_dir`: None or "" disables offloading / saving
    prefix state to disk."""
    import uvicorn

    from vexel_cli.offload import Offloader, outside

    offload = Offloader(offload_dir) if offload_dir else None
    if offload is not None and outside(offload.directory, Path.cwd()):
        print(
            f"vexel: warning: offload dir {offload.directory} is outside the working directory {Path.cwd()}; "
            "agents such as Claude Code may stop for a permission prompt when they read a pointer there",
            file=sys.stderr,
            flush=True,
        )
    tracker = (
        PrefixTracker(max_conversations=prefix_cache, ttl_seconds=prefix_ttl, state_dir=state_dir or None)
        if prefix_cache > 0
        else None
    )
    if tracker is not None:
        tracker.sweep()
    routes = []
    if target:
        routes.append(f"chat/completions -> {target.rstrip('/')}")
    routes.append(f"messages -> {_anthropic_base(upstream)}")
    tracking = "prefix_tracking=off"
    if tracker is not None:
        saved = f"state_dir={tracker.state_dir}" if tracker.state_dir else "memory only"
        tracking = f"prefix_tracking={prefix_cache} conv / {prefix_ttl:g}s ({saved})"
    print(
        f"vexel proxy  http://{host}:{port}/v1  ({'; '.join(routes)})  "
        f"epoch_threshold={epoch_threshold}  {tracking}  "
        + (f"offload_dir={offload.directory}" if offload else "offload=off"),
        file=sys.stderr,
        flush=True,
    )
    uvicorn.run(
        create_app(
            target, upstream=upstream, epoch_threshold=epoch_threshold, offload=offload,
            prefix_tracker=tracker if tracker is not None else False,
        ),
        host=host,
        port=port,
        access_log=False,  # one Vexel line per request instead
        log_level="warning",
    )
