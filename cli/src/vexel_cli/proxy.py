"""Local proxy that prunes `messages` before forwarding.

Routes:
  POST /v1/chat/completions  OpenAI-compatible, forwarded to `--target`
  POST /v1/messages          native Anthropic, forwarded to `--upstream`
                             (cache_control-aware: the cached prefix is never touched;
                             with prefix tracking, a prefix sent on an earlier turn is
                             replayed exactly and only the new tail is pruned)
  everything else under /v1  relayed unchanged (Anthropic-looking requests go
                             to `--upstream`, the rest to `--target`)

Privacy: request headers are forwarded to the upstream only and are never
logged or persisted. The single log line per request carries token counts,
prune latency, cache safety and the upstream's cache usage, nothing else.
With `--offload-dir`, pruned payloads are written to that local directory only.
"""

from __future__ import annotations

import contextlib
import json
import sys
import time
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
)
ANTHROPIC_FORWARD_HEADERS = (
    "x-api-key",
    "authorization",  # OAuth / gateway bearer tokens
    "anthropic-version",
    "anthropic-beta",
    "anthropic-dangerous-direct-browser-access",
    "content-type",
    "accept",
)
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


def _upstream_headers(request: Request, allowed: tuple[str, ...] = FORWARD_HEADERS) -> dict[str, str]:
    headers = {k: v for k, v in request.headers.items() if k.lower() in allowed}
    # Ask for identity so streamed bytes can be relayed exactly as received.
    headers["accept-encoding"] = "identity"
    return headers


def _response_headers(resp: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_RESPONSE_HEADERS}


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
        extras += (
            f"prefix kept={result['prefix_replayed']} msg (byte-identical)  "
            f"tail {result['tail_messages']} msg {result['tail_before_tokens']:,} -> "
            f"{result['tail_after_tokens']:,} tok  "
        )
    elif mode == "new":
        extras += "prefix new  "
    if result.get("offloaded_blocks"):
        extras += f"offloaded={result['offloaded_blocks']}  "
    if usage:
        shown = " ".join(f"{k}={usage[k]:,}" for k in ("in", "out", "cache_read", "cache_write") if k in usage)
        extras += f"usage {shown}  "
    return (
        f"vexel  {result['before_tokens']:,} -> {result['after_tokens']:,} tok "
        f"({result['saved_pct']}% saved, -{saved:,})  "
        f"prune {prune_ms:.2f} ms  "
        f"cache_safe={'yes' if result['cache_safe'] else 'no'}  "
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

    async def read_body(request: Request, anthropic: bool) -> dict[str, Any] | JSONResponse:
        try:
            body = await request.json()
        except ValueError:
            return _error("invalid JSON body", 400, anthropic)
        if not isinstance(body, dict):
            return _error("body must be a JSON object", 400, anthropic)
        return body

    async def forward(
        url: str,
        body: dict[str, Any],
        headers: dict[str, str],
        result: dict[str, Any],
        prune_ms: float,
        anthropic: bool,
    ) -> Response:
        stream = bool(body.get("stream"))
        try:
            if stream:
                resp = await http.send(
                    http.build_request("POST", url, json=body, headers=headers),
                    stream=True,
                )
            else:
                resp = await http.post(url, json=body, headers=headers)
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

        async def relay() -> AsyncIterator[bytes]:
            tap = UsageTap()
            try:
                async for chunk in resp.aiter_raw():
                    tap.feed(chunk)
                    yield chunk  # relayed exactly as received
            finally:
                tap.finish()
                emit(format_log_line(result, prune_ms, resp.status_code, True, tap.usage))

        return StreamingResponse(
            relay(),
            status_code=resp.status_code,
            headers=_response_headers(resp),
            background=BackgroundTask(resp.aclose),
        )

    def prune(body: dict[str, Any], anthropic: bool) -> tuple[dict[str, Any], dict[str, Any], float]:
        """(possibly pruned body, telemetry, prune ms). Fails open: a body Vexel
        cannot parse is forwarded untouched rather than rejected."""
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
        body = await read_body(request, False)
        if isinstance(body, JSONResponse):
            return body
        body, result, prune_ms = prune(body, False)
        return await forward(f"{base}/chat/completions", body, _upstream_headers(request), result, prune_ms, False)

    async def anthropic_messages(request: Request) -> Response:
        body = await read_body(request, True)
        if isinstance(body, JSONResponse):
            return body
        body, result, prune_ms = prune(body, True)
        headers = _upstream_headers(request, ANTHROPIC_FORWARD_HEADERS)
        return await forward(f"{anthropic_base}/v1/messages", body, headers, result, prune_ms, True)

    async def passthrough(request: Request) -> Response:
        """Other /v1 routes (e.g. /v1/models, /v1/messages/count_tokens) are relayed without pruning."""
        path = request.path_params["path"]
        anthropic = path == "messages" or path.startswith("messages/") or "anthropic-version" in request.headers
        if anthropic:
            url, allowed = f"{anthropic_base}/v1/{path}", ANTHROPIC_FORWARD_HEADERS
        elif base is None:
            return _error("vexel proxy has no --target configured", 404, False)
        else:
            url, allowed = f"{base}/{path}", FORWARD_HEADERS
        try:
            resp = await http.request(
                request.method,
                url,
                params=request.query_params,
                content=await request.body(),
                headers=_upstream_headers(request, allowed),
            )
        except httpx.HTTPError as exc:
            return _error(f"vexel proxy could not reach upstream: {type(exc).__name__}", 502, anthropic)
        return Response(resp.content, status_code=resp.status_code, headers=_response_headers(resp))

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
) -> None:
    import uvicorn

    from vexel_cli.offload import Offloader

    offload = Offloader(offload_dir) if offload_dir else None
    tracker = PrefixTracker(max_conversations=prefix_cache, ttl_seconds=prefix_ttl) if prefix_cache > 0 else None
    routes = []
    if target:
        routes.append(f"chat/completions -> {target.rstrip('/')}")
    routes.append(f"messages -> {_anthropic_base(upstream)}")
    print(
        f"vexel proxy  http://{host}:{port}/v1  ({'; '.join(routes)})  "
        f"epoch_threshold={epoch_threshold}  "
        + (f"prefix_tracking={prefix_cache} conv / {prefix_ttl:g}s" if tracker is not None else "prefix_tracking=off")
        + (f"  offload_dir={offload.directory}" if offload else ""),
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
