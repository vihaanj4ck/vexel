"""Local proxy that prunes `messages` before forwarding.

Routes:
  POST /v1/chat/completions  OpenAI-compatible, forwarded to `--target`
                             (with prefix tracking, tail-only like /v1/messages: a
                             prefix sent before is replayed byte-identical)
  POST /v1/messages          native Anthropic, forwarded to `--upstream`
                             (a prefix sent on an earlier turn is replayed exactly and
                             only the new tail is pruned; history the tracker never saw
                             is passed through untouched; without prefix tracking every
                             request is forwarded unchanged).
                             Message threads and Resumable Messages: see threads.py
  POST /v1/messages/count_tokens
                             the same history as /v1/messages sent, nothing else changed
  everything else under /v1  relayed unchanged and streamed as it arrives
                             (Anthropic-looking requests go to `--upstream`, the rest
                             to `--target`)
  GET /health                readiness probe
  GET /vexel/stats           live JSON: exact API token usage, cache hit rate, cache
                             breaks with causes and wasted cache-write tokens, tokens saved

Query strings (`?beta=true`, `?api-version=...`) are forwarded as received. A
request Vexel did not change is forwarded as the client's exact bytes. So is one
with a `Content-Encoding`: Vexel does not look into compressed bodies.

Only requests addressed to this machine are answered (`LocalOnly`): a web page the
user has open must not be able to use a local model server or read the stats.

Privacy: request headers are forwarded to the upstream only and are never
logged or persisted. The log lines carry token counts, prune latency, cache
safety, the upstream's usage and cache-break causes, nothing else. Pruned originals are offloaded to a local directory (default
`<cwd>/.vexel/offload`), the prefix tracker's records (only the rewritten
text plus hashes) to `~/.vexel/sessions`, and session totals to
`~/.vexel/stats.json`; all stay on the local disk.
"""

from __future__ import annotations

import contextlib
import ipaddress
import json
import re
import sys
import time
from http import cookiejar
from pathlib import Path
from typing import Any, AsyncIterator, Callable, Iterable

import httpx
from starlette.applications import Starlette
from starlette.background import BackgroundTask
from starlette.datastructures import Headers
from starlette.middleware import Middleware
from starlette.requests import Request
from starlette.responses import JSONResponse, Response, StreamingResponse
from starlette.routing import Route

from vexel_cli import __version__
from vexel_cli.core import passthrough_anthropic, prune_messages
from vexel_cli.prefix_cache import (
    DEFAULT_MAX_CONVERSATIONS,
    DEFAULT_TTL_SECONDS,
    PrefixTracker,
    chat_conversation_key,
    conversation_key,
)
from vexel_cli.system import LOCAL_HOSTS
from vexel_cli.telemetry import TELEMETRY_HEADERS, ProxyStats, client_session
from vexel_cli.threads import StreamedReply, reply_message, thread_expired, thread_type
from vexel_cli.usage import fmt_tokens

DEFAULT_EPOCH_THRESHOLD = 500
DEFAULT_ANTHROPIC_UPSTREAM = "https://api.anthropic.com"
RECENCY_TAIL = 4
# Running a tool or reading a reply takes longer than httpx's default of 5 seconds, after
# which every turn would pay for a new TLS handshake. Much longer, and a router may have
# silently dropped the connection by the time it is used again.
KEEPALIVE_SECONDS = 60.0

# Only these request headers reach the upstream (lower-case).
FORWARD_HEADERS = (
    "authorization",
    "content-type",
    "content-encoding",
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
    "content-encoding",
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
_HOST = re.compile(r"(\[[0-9a-fA-F:.]+\]|[^\[\]:/@\s]+)(?::\d{1,5})?")


def _host_name(value: str) -> str | None:
    """The host in a `Host` header or the authority of an origin, without its port."""
    match = _HOST.fullmatch(value.strip())
    return match.group(1).strip("[]").lower() if match else None


class LocalOnly:
    """Answers only requests that were addressed to this machine, else 403.

    A web page can point its own domain name at 127.0.0.1 (DNS rebinding) and so read
    what a local server returns; its requests still carry that name as `Host`. And it can
    send requests to 127.0.0.1 directly, which carry its `Origin`. Neither may reach a
    local model server through `--target`, or the stats.

    `hosts`: further names to accept. A proxy that was bound to another address than
    loopback (`bind`) is meant to be reached from outside, so it also accepts any IP
    address as `Host`: rebinding needs a name."""

    def __init__(self, app: Any, hosts: Iterable[str] = (), bind: str = "127.0.0.1") -> None:
        self.app = app
        self.hosts = LOCAL_HOSTS | {h.strip("[]").lower() for h in hosts}
        self.any_address = bind.strip("[]").lower() not in LOCAL_HOSTS
        if self.any_address:
            self.hosts |= {bind.strip("[]").lower()}

    def _known(self, authority: str) -> bool:
        name = _host_name(authority)
        if name is None or name in self.hosts:
            return name is not None
        if self.any_address:
            with contextlib.suppress(ValueError):
                return bool(ipaddress.ip_address(name))
        return False

    def _refusal(self, headers: Headers) -> str | None:
        for host in headers.getlist("host"):
            if not self._known(host):
                return "this Host"
        for origin in headers.getlist("origin"):
            scheme, _, authority = origin.partition("://")
            if scheme not in ("http", "https") or not self._known(authority):
                return "this Origin"
        return None

    async def __call__(self, scope: Any, receive: Any, send: Any) -> None:
        if scope["type"] == "http" and (what := self._refusal(Headers(scope=scope))) is not None:
            message = (f"vexel proxy only answers local requests, and {what} is not local. If it is yours, start the "
                       "proxy with `vexel proxy --allow-host NAME`")
            await _error(message, 403, scope["path"].startswith("/v1/messages"))(scope, receive, send)
            return
        await self.app(scope, receive, send)


def upstream_client() -> httpx.AsyncClient:
    return httpx.AsyncClient(
        timeout=httpx.Timeout(600.0, connect=10.0),
        limits=httpx.Limits(max_connections=100, max_keepalive_connections=20, keepalive_expiry=KEEPALIVE_SECONDS),
    )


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


def _with_headers(response: Response, resp: httpx.Response, *, raw: bool = False) -> Response:
    """`response` with the upstream's headers, one by one: a header that is there several
    times (`Set-Cookie`) stays so. `raw`: the body is relayed as the upstream's undecoded
    bytes, so its content-encoding still applies."""
    drop = _DROP_RESPONSE_HEADERS - {"content-encoding"} if raw else _DROP_RESPONSE_HEADERS
    response.raw_headers += [(name.lower(), value) for name, value in resp.headers.raw
                             if name.decode("latin-1").lower() not in drop]
    return response


def _encoded(request: Request) -> bool:
    """Is the request body compressed?"""
    return request.headers.get("content-encoding", "").strip().lower() not in ("", "identity")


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

    Keys (when present): in, out, cache_read, cache_write, and the write tiers
    cache_write_5m / cache_write_1h (Anthropic `usage.cache_creation`).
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
            tiers = raw.get("cache_creation")
            if isinstance(tiers, dict):
                found["cache_write_5m"] = _int(tiers.get("ephemeral_5m_input_tokens"))
                found["cache_write_1h"] = _int(tiers.get("ephemeral_1h_input_tokens"))
        found = {k: v for k, v in found.items() if v is not None}
        if found:
            return found
    return {}


def extract_model(obj: Any) -> str | None:
    """`model` of a JSON response or an Anthropic `message_start` event."""
    if not isinstance(obj, dict):
        return None
    message = obj.get("message")
    for source in (obj, message if isinstance(message, dict) else {}):
        model = source.get("model")
        if isinstance(model, str) and model:
            return model
    return None


class UsageTap:
    """Reads usage (and the model) out of an SSE stream as it is relayed, line
    by line, without buffering, delaying or altering a single byte of it.
    Anthropic sends input / cache usage in `message_start` and the final
    output count in `message_delta`; later values update earlier ones.

    `on_reply`: also put the assistant message together, and pass it on as soon as
    it is complete (before the client sees its end, and can continue its thread)."""

    _MAX_LINE = 1 << 20

    def __init__(self, on_reply: Callable[[dict[str, Any]], None] | None = None) -> None:
        self.usage: dict[str, int] = {}
        self.model: str | None = None
        self.reply: dict[str, Any] | None = None
        self._on_reply = on_reply
        self._streamed = StreamedReply() if on_reply is not None else None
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
        if not line.startswith(b"data:"):
            return
        if self._streamed is None and b"usage" not in line and b"message_start" not in line:
            return
        try:
            event = json.loads(line[5:])
        except (ValueError, RecursionError):
            return
        self.usage.update(extract_usage(event))
        if self.model is None:
            self.model = extract_model(event)
        if self._streamed is not None and self.reply is None:
            with contextlib.suppress(Exception):  # an unexpected event must not stop the stream
                self._streamed.feed(event)
                self.reply = self._streamed.message()
                if self.reply is not None:
                    self._on_reply(self.reply)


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
        if result.get("unrecorded_messages"):
            extras += f"{result['unrecorded_messages']} msg not on record passed through untouched  "
    elif mode == "passthrough":
        extras += "tracking off: forwarded unchanged  "
    elif mode == "thread" and result["thread_known"]:
        extras += (
            f"thread {result['held_messages']} msg held by the API  "
            f"tail {len(result['messages'])} msg {result['tail_before_tokens']:,} -> {result['tail_after_tokens']:,} tok  "
        )
    elif mode == "thread":
        extras += "thread not seen before: passed through untouched  "
    elif mode == "resumption":
        extras += f"resumed turn: {result['prefix_replayed']} msg as sent before, nothing trimmed  "
    elif mode == "new":
        extras += "prefix new  "
    elif mode == "join":
        extras += f"prefix join: {result['joined_messages']} msg of untracked history passed through untouched  "
    if result.get("thread_expired"):
        extras += "thread expired  "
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
    chat_prefix_tracking: bool = True,
    stats: ProxyStats | None | bool = True,
    allow_hosts: Iterable[str] = (),
    bind: str = "127.0.0.1",
) -> Starlette:
    """`prefix_tracker`: True (default) for a fresh in-memory `PrefixTracker`,
    a tracker instance to share one, or False / None for none: then /v1/messages is
    forwarded unchanged and /v1/chat/completions is pruned statelessly.
    `chat_prefix_tracking`: also use it for /v1/chat/completions (tail-only;
    False restores v0.3's stateless chat pruning). `stats`: True for a fresh
    `ProxyStats`, an instance to share one, False / None to keep none.
    `allow_hosts`, `bind`: see `LocalOnly`."""
    base = target.rstrip("/") if target else None
    if prefix_tracker is True:
        prefix_tracker = PrefixTracker()
    tracker = prefix_tracker if isinstance(prefix_tracker, PrefixTracker) else None
    if stats is True:
        stats = ProxyStats(offload=offload)
    telemetry = stats if isinstance(stats, ProxyStats) else None
    anthropic_base = _anthropic_base(upstream)
    http = client or upstream_client()
    # The client is shared by everyone who uses this proxy, so it must not remember cookies:
    # one API key's session cookie would go out with another's requests.
    http.cookies = cookiejar.CookieJar(cookiejar.DefaultCookiePolicy(allowed_domains=[]))
    emit = log or (lambda line: print(line, file=sys.stderr, flush=True))

    async def read_body(request: Request, anthropic: bool) -> tuple[dict[str, Any], bytes] | JSONResponse:
        raw = await request.body()
        try:
            body = json.loads(raw)
        except ValueError:
            return _error("invalid JSON body", 400, anthropic)
        except RecursionError:
            return _error("the JSON body is nested too deeply", 400, anthropic)
        if not isinstance(body, dict):
            return _error("body must be a JSON object", 400, anthropic)
        return body, raw

    def done(
        sent: dict[str, Any],
        result: dict[str, Any],
        prune_ms: float,
        status: int | str,
        stream: bool,
        usage: dict[str, int],
        model: str | None,
        anthropic: bool,
        origin: dict[str, Any],
        reply: dict[str, Any] | None = None,
    ) -> None:
        """One request finished (or failed): log it and account it. Never raises."""
        extra: list[str] = []
        try:
            model = model or (sent.get("model") if isinstance(sent.get("model"), str) else None)
            if telemetry is not None:
                messages = sent.get("messages")
                key = None
                if isinstance(messages, list) and messages:
                    key = conversation_key(sent) if anthropic else chat_conversation_key(messages)
                extra = telemetry.record(body=sent, result=result, status=status, usage=usage or None,
                                         model=model, anthropic=anthropic, conversation=key, reply=reply,
                                         **origin)
        except Exception:  # noqa: BLE001 - accounting must never break a request
            extra = []
        emit(format_log_line(result, prune_ms, status, stream, usage))
        for line in extra:
            emit(line)

    async def forward(
        url: str,
        payload: bytes,
        stream: bool,
        headers: dict[str, str],
        result: dict[str, Any],
        prune_ms: float,
        anthropic: bool,
        sent: dict[str, Any],
        origin: dict[str, Any],
    ) -> Response:
        headers.setdefault("content-type", "application/json")
        threaded = anthropic and thread_type(sent) is not None

        def answered(reply: dict[str, Any]) -> None:
            if tracker is not None:
                tracker.note_reply(result, reply)

        try:
            if stream:
                resp = await http.send(
                    http.build_request("POST", url, content=payload, headers=headers),
                    stream=True,
                )
                if resp.status_code == 404 and thread_type(sent) == "continue":
                    await resp.aread()  # a short error, not a stream: see what it says
                    stream = False
            else:
                resp = await http.post(url, content=payload, headers=headers)
        except httpx.HTTPError as exc:
            done(sent, result, prune_ms, f"upstream error ({type(exc).__name__})", stream, {}, None, anthropic, origin)
            return _error(f"vexel proxy could not reach upstream: {type(exc).__name__}", 502, anthropic)

        if not stream:
            usage: dict[str, int] = {}
            model = reply = None
            if resp.status_code < 400:
                with contextlib.suppress(ValueError, RecursionError):
                    data = resp.json()
                    usage, model = extract_usage(data), extract_model(data)
                    reply = reply_message(data) if threaded else None
            elif resp.status_code == 404 and threaded:
                with contextlib.suppress(ValueError, RecursionError):
                    result["thread_expired"] = thread_expired(resp.json())
            if reply is not None:
                with contextlib.suppress(Exception):
                    answered(reply)
            done(sent, result, prune_ms, resp.status_code, False, usage, model, anthropic, origin, reply)
            return _with_headers(Response(resp.content, status_code=resp.status_code), resp)

        tap = UsageTap(answered if threaded and resp.status_code < 400 else None)

        def finished() -> None:
            # Runs on normal end, client disconnect and errors alike.
            tap.finish()
            done(sent, result, prune_ms, resp.status_code, True, tap.usage, tap.model, anthropic, origin,
                 tap.reply)

        return _with_headers(StreamingResponse(
            _relay_raw(resp, tap.feed, finished),  # relayed exactly as received, chunk by chunk
            status_code=resp.status_code,
            # Also covers a response whose body iterator never started.
            background=BackgroundTask(resp.aclose),
        ), resp, raw=True)

    def prune(body: dict[str, Any], raw: bytes, anthropic: bool,
              session: str | None = None) -> tuple[bytes, dict[str, Any], float, dict[str, Any]]:
        """(bytes to forward, telemetry, prune ms, body forwarded). A body Vexel
        did not change is forwarded as the client's exact bytes. Fails open: a
        body Vexel cannot parse is forwarded untouched rather than rejected."""
        pruned, result, prune_ms = _prune(body, anthropic, session)
        if pruned is body or pruned == body:
            return raw, result, prune_ms, body
        return _encode_json(pruned), result, prune_ms, pruned

    def _prune(body: dict[str, Any], anthropic: bool,
               session: str | None) -> tuple[dict[str, Any], dict[str, Any], float]:
        messages = body.get("messages")
        if not (isinstance(messages, list) and all(isinstance(m, dict) for m in messages)):
            return body, dict(_EMPTY_RESULT), 0.0
        start = time.perf_counter()
        try:
            if anthropic:
                if tracker is not None:
                    result = tracker.prune(body, session=session, offload=offload)
                else:
                    result = passthrough_anthropic(body, offload_dir=getattr(offload, "directory", None))
                pruned = result["body"]
            elif tracker is not None and chat_prefix_tracking:
                result = tracker.prune_chat(messages, offload=offload)
                pruned = {**body, "messages": result["messages"]}
            else:
                result = prune_messages(
                    messages, epoch_token_threshold=epoch_threshold, recency_tail=RECENCY_TAIL, offload=offload
                )
                pruned = {**body, "messages": result["messages"]}
        except Exception:  # noqa: BLE001 - never block a request on a pruning bug
            return (replay(body, session) if anthropic else body), dict(_EMPTY_RESULT), 0.0
        return pruned, result, (time.perf_counter() - start) * 1000

    def replay(body: Any, session: str | None) -> Any:
        """`body` with the history as /v1/messages sent it; unchanged if there is no record."""
        if tracker is not None:
            with contextlib.suppress(Exception):
                return tracker.replay(body, session)
        return body

    def origin_of(request: Request) -> dict[str, Any]:
        """When a request arrived and the few headers its accounting needs."""
        headers = {name: request.headers[name] for name in TELEMETRY_HEADERS if name in request.headers}
        return {"headers": headers, "started": time.time()}

    async def chat_completions(request: Request) -> Response:
        if base is None:
            return _error("vexel proxy has no --target configured for /v1/chat/completions", 404, False)
        if _encoded(request):
            return await relay_encoded(request, "chat/completions")
        origin = origin_of(request)
        parsed = await read_body(request, False)
        if isinstance(parsed, JSONResponse):
            return parsed
        body, raw = parsed
        payload, result, prune_ms, sent = prune(body, raw, False)
        url = _with_query(f"{base}/chat/completions", request)
        stream = bool(body.get("stream"))
        return await forward(url, payload, stream, _upstream_headers(request), result, prune_ms, False, sent, origin)

    async def relay_encoded(request: Request, path: str) -> Response:
        """A compressed body goes out as it came in: not read, so not trimmed or counted."""
        emit(f"vexel  /v1/{path}: compressed request forwarded unchanged, not trimmed or counted")
        return await relay(request, path, await request.body())

    async def anthropic_messages(request: Request) -> Response:
        if _encoded(request):
            return await relay_encoded(request, "messages")
        origin = origin_of(request)
        parsed = await read_body(request, True)
        if isinstance(parsed, JSONResponse):
            return parsed
        body, raw = parsed
        session = json.dumps(client_session(body, origin["headers"]))
        payload, result, prune_ms, sent = prune(body, raw, True, session)
        url = _with_query(f"{anthropic_base}/v1/messages", request)
        stream = bool(body.get("stream"))
        return await forward(url, payload, stream, _anthropic_headers(request), result, prune_ms, True, sent, origin)

    async def count_tokens(request: Request) -> Response:
        """The history must be what /v1/messages sent: its `thinking` blocks are checked
        here too, and the count is of the prompt that will be used. Not a turn, so nothing
        is trimmed, recorded or counted."""
        raw = await request.body()
        with contextlib.suppress(ValueError, RecursionError):
            body = json.loads(raw) if not _encoded(request) else None
            if isinstance(body, dict):
                sent = replay(body, json.dumps(client_session(body, origin_of(request)["headers"])))
                if sent is not body:
                    raw = _encode_json(sent)
        return await relay(request, "messages/count_tokens", raw)

    async def passthrough(request: Request) -> Response:
        return await relay(request, request.path_params["path"], await request.body())

    async def relay(request: Request, path: str, payload: bytes) -> Response:
        """Other /v1 routes (e.g. /v1/models, /v1/messages/batches, OpenAI
        /v1/responses) are relayed without pruning. The response is streamed
        chunk by chunk as it arrives, never buffered, so streamed completions
        on these routes (Codex CLI's /v1/responses) reach the client live."""
        anthropic = path == "messages" or path.startswith("messages/") or "anthropic-version" in request.headers
        if anthropic:
            url, headers = f"{anthropic_base}/v1/{path}", _anthropic_headers(request)
        elif base is None:
            return _error("vexel proxy has no --target configured", 404, False)
        else:
            url, headers = f"{base}/{path}", _upstream_headers(request)
        try:
            resp = await http.send(
                http.build_request(request.method, _with_query(url, request), content=payload, headers=headers),
                stream=True,
            )
        except httpx.HTTPError as exc:
            return _error(f"vexel proxy could not reach upstream: {type(exc).__name__}", 502, anthropic)
        return _with_headers(StreamingResponse(
            _relay_raw(resp),
            status_code=resp.status_code,
            background=BackgroundTask(resp.aclose),
        ), resp, raw=True)

    async def health(_request: Request) -> Response:
        return JSONResponse({"ok": True, "service": "vexel-proxy", "version": __version__})

    async def vexel_stats(request: Request) -> Response:
        if telemetry is None:
            return JSONResponse({"error": "stats are disabled"}, status_code=404)
        session = request.query_params.get("session") or None
        data = telemetry.snapshot(session)
        data["version"] = __version__
        return JSONResponse(data)

    @contextlib.asynccontextmanager
    async def lifespan(_app: Starlette) -> AsyncIterator[None]:
        yield
        if client is None:  # only close the client we created
            await http.aclose()

    app = Starlette(
        routes=[
            Route("/health", health, methods=["GET"]),
            Route("/vexel/stats", vexel_stats, methods=["GET"]),
            Route("/v1/chat/completions", chat_completions, methods=["POST"]),
            Route("/v1/messages", anthropic_messages, methods=["POST"]),
            Route("/v1/messages/count_tokens", count_tokens, methods=["POST"]),
            Route("/v1/{path:path}", passthrough, methods=["GET", "POST", "DELETE"]),
        ],
        middleware=[Middleware(LocalOnly, hosts=tuple(allow_hosts), bind=bind)],
        lifespan=lifespan,
    )
    app.state.vexel_stats = telemetry
    return app


def build_proxy(
    target: str | None,
    epoch_threshold: int = DEFAULT_EPOCH_THRESHOLD,
    upstream: str = DEFAULT_ANTHROPIC_UPSTREAM,
    offload_dir: str | None = None,
    prefix_cache: int = DEFAULT_MAX_CONVERSATIONS,
    prefix_ttl: float = DEFAULT_TTL_SECONDS,
    state_dir: str | None = None,
    *,
    chat_prefix_tracking: bool = True,
    log: Callable[[str], None] | None = None,
    allow_hosts: Iterable[str] = (),
    bind: str = "127.0.0.1",
) -> tuple[Starlette, ProxyStats, dict[str, Any]]:
    """The app `vexel proxy` / `vexel claude` serve, its live stats, and a
    description of its configuration (for the start-up banner)."""
    from vexel_cli.offload import Offloader

    offload = Offloader(offload_dir, warn=log) if offload_dir else None
    tracker = (
        PrefixTracker(max_conversations=prefix_cache, ttl_seconds=prefix_ttl, state_dir=state_dir or None, warn=log)
        if prefix_cache > 0
        else None
    )
    if tracker is not None:
        tracker.sweep()
    stats = ProxyStats(offload=offload)
    app = create_app(
        target, upstream=upstream, epoch_threshold=epoch_threshold, offload=offload,
        prefix_tracker=tracker if tracker is not None else False, chat_prefix_tracking=chat_prefix_tracking,
        stats=stats, log=log, allow_hosts=allow_hosts, bind=bind,
    )
    info = {"offload": offload, "tracker": tracker, "prefix_cache": prefix_cache, "prefix_ttl": prefix_ttl}
    return app, stats, info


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
    *,
    chat_prefix_tracking: bool = True,
    stats_path: str | None = None,
    allow_hosts: Iterable[str] = (),
) -> None:
    """`offload_dir` / `state_dir`: None or "" disables offloading / saving
    prefix state to disk. On shutdown the session's totals are folded into
    the stats store (`stats_path`, default ~/.vexel/stats.json)."""
    import uvicorn

    from vexel_cli.offload import outside, start_collecting

    app, stats, info = build_proxy(
        target, epoch_threshold, upstream, offload_dir, prefix_cache, prefix_ttl, state_dir,
        chat_prefix_tracking=chat_prefix_tracking, allow_hosts=allow_hosts, bind=host,
    )
    offload, tracker = info["offload"], info["tracker"]
    if offload is not None and outside(offload.directory, Path.cwd()):
        print(
            f"vexel: warning: offload dir {offload.directory} is outside the working directory {Path.cwd()}; "
            "agents such as Claude Code may stop for a permission prompt when they read a pointer there",
            file=sys.stderr,
            flush=True,
        )
    start_collecting(offload, state_dir)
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
        + (f"offload_dir={offload.directory}" if offload else "offload=off")
        + f"  stats=http://{host}:{port}/vexel/stats",
        file=sys.stderr,
        flush=True,
    )
    try:
        uvicorn.run(
            app,
            host=host,
            port=port,
            access_log=False,  # one Vexel line per request instead
            log_level="warning",
        )
    finally:
        if stats.persist(stats_path):
            snap = stats.snapshot()
            print(
                f"vexel: session saved to stats ({snap['requests']} requests, "
                f"{fmt_tokens(snap['tokens']['cache_read'])} cache read, "
                f"{fmt_tokens(snap['tokens']['cache_write'])} cache write); see `vexel stats`",
                file=sys.stderr,
                flush=True,
            )
