"""OpenAI-compatible local proxy that prunes `messages` before forwarding.

Requires the optional extra: `uv tool install "vexel-cli[proxy]"`.

Privacy: request headers are forwarded to the upstream only and are never
logged or persisted. The single log line per request carries token counts,
prune latency and cache safety, nothing else.
"""

from __future__ import annotations

import contextlib
import sys
import time
from typing import Any, AsyncIterator, Callable

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from vexel_cli.core import prune_messages

DEFAULT_EPOCH_THRESHOLD = 500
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
# Hop-by-hop / length headers that must not be copied back to the client.
_DROP_RESPONSE_HEADERS = {
    "content-length",
    "content-encoding",
    "transfer-encoding",
    "connection",
    "keep-alive",
}


def _upstream_headers(request: Request) -> dict[str, str]:
    headers = {k: v for k, v in request.headers.items() if k.lower() in FORWARD_HEADERS}
    # Ask for identity so streamed bytes can be relayed exactly as received.
    headers["accept-encoding"] = "identity"
    return headers


def _response_headers(resp: httpx.Response) -> dict[str, str]:
    return {k: v for k, v in resp.headers.items() if k.lower() not in _DROP_RESPONSE_HEADERS}


def format_log_line(result: dict[str, Any], prune_ms: float, status: int | str, stream: bool) -> str:
    saved = result["before_tokens"] - result["after_tokens"]
    return (
        f"vexel  {result['before_tokens']:,} -> {result['after_tokens']:,} tok "
        f"({result['saved_pct']}% saved, -{saved:,})  "
        f"prune {prune_ms:.2f} ms  "
        f"cache_safe={'yes' if result['cache_safe'] else 'no'}  "
        f"{'stream' if stream else 'json'} -> {status}"
    )


def create_app(
    target: str,
    *,
    epoch_threshold: int = DEFAULT_EPOCH_THRESHOLD,
    client: httpx.AsyncClient | None = None,
    log: Callable[[str], None] | None = None,
) -> Starlette:
    base = target.rstrip("/")
    http = client or httpx.AsyncClient(timeout=httpx.Timeout(600.0, connect=10.0))
    emit = log or (lambda line: print(line, file=sys.stderr, flush=True))

    async def chat_completions(request: Request) -> Response:
        try:
            body = await request.json()
        except ValueError:
            return JSONResponse({"error": {"message": "invalid JSON body"}}, status_code=400)
        if not isinstance(body, dict):
            return JSONResponse({"error": {"message": "body must be a JSON object"}}, status_code=400)

        messages = body.get("messages")
        result: dict[str, Any] = {
            "before_tokens": 0, "after_tokens": 0, "saved_pct": 0.0, "cache_safe": True,
        }
        prune_ms = 0.0
        if isinstance(messages, list) and all(isinstance(m, dict) for m in messages):
            start = time.perf_counter()
            result = prune_messages(
                messages,
                epoch_token_threshold=epoch_threshold,
                recency_tail=RECENCY_TAIL,
            )
            prune_ms = (time.perf_counter() - start) * 1000
            body = {**body, "messages": result["messages"]}

        stream = bool(body.get("stream"))
        url = f"{base}/chat/completions"
        headers = _upstream_headers(request)
        try:
            if stream:
                upstream = await http.send(
                    http.build_request("POST", url, json=body, headers=headers),
                    stream=True,
                )
                emit(format_log_line(result, prune_ms, upstream.status_code, True))
                return StreamingResponse(
                    upstream.aiter_raw(),
                    status_code=upstream.status_code,
                    headers=_response_headers(upstream),
                    background=BackgroundTask(upstream.aclose),
                )
            upstream = await http.post(url, json=body, headers=headers)
        except httpx.HTTPError as exc:
            emit(format_log_line(result, prune_ms, f"upstream error ({type(exc).__name__})", stream))
            return JSONResponse(
                {"error": {"message": f"vexel proxy could not reach upstream: {type(exc).__name__}"}},
                status_code=502,
            )
        emit(format_log_line(result, prune_ms, upstream.status_code, False))
        return Response(
            upstream.content,
            status_code=upstream.status_code,
            headers=_response_headers(upstream),
        )

    async def passthrough(request: Request) -> Response:
        """Other /v1 routes (e.g. /v1/models) are relayed without pruning."""
        path = request.path_params["path"]
        try:
            upstream = await http.request(
                request.method,
                f"{base}/{path}",
                params=request.query_params,
                content=await request.body(),
                headers=_upstream_headers(request),
            )
        except httpx.HTTPError as exc:
            return JSONResponse(
                {"error": {"message": f"vexel proxy could not reach upstream: {type(exc).__name__}"}},
                status_code=502,
            )
        return Response(upstream.content, status_code=upstream.status_code, headers=_response_headers(upstream))

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        yield
        if client is None:  # only close the client we created
            await http.aclose()

    return Starlette(
        routes=[
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/{path:path}", passthrough, methods=["GET", "POST", "DELETE"]),
        ],
        lifespan=lifespan,
    )


def serve(target: str, port: int, host: str, epoch_threshold: int) -> None:
    import uvicorn

    print(
        f"vexel proxy  http://{host}:{port}/v1  ->  {target.rstrip('/')}  "
        f"(epoch_threshold={epoch_threshold})",
        file=sys.stderr,
        flush=True,
    )
    uvicorn.run(
        create_app(target, epoch_threshold=epoch_threshold),
        host=host,
        port=port,
        access_log=False,  # one Vexel line per request instead
        log_level="warning",
    )
