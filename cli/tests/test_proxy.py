"""`vexel proxy` against a mocked upstream (no real network)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli.proxy import DEFAULT_EPOCH_THRESHOLD, create_app  # noqa: E402

API_KEY = "sk-test-SECRET-abcdefghijklmnop1234"
UPSTREAM = "https://upstream.test/v1"


def _listing(n: int) -> str:
    return f"Listing workspace batch {n}. " + f"entry alpha beta gamma delta {n}. " * 30


def _body(stream: bool) -> dict:
    messages = [
        {"role": "system", "content": "You are a coding agent."},
        {"role": "user", "content": "Explore the workspace."},
    ]
    for n in range(6):
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": "Bash", "arguments": "{}"}}]})
        # Listings repeat exactly (n % 3): repeats are stubbed, nothing else is rewritten.
        messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": _listing(n % 3)})
    return {"model": "gpt-test", "stream": stream, "messages": messages}


SSE_CHUNKS = [
    b'data: {"choices":[{"delta":{"content":"Hel"}}]}\n\n',
    b'data: {"choices":[{"delta":{"content":"lo"}}]}\n\n',
    b"data: [DONE]\n\n",
]


class Upstream:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/models"):
            return httpx.Response(200, json={"data": [{"id": "gpt-test"}]})
        body = json.loads(request.content)
        if body.get("stream"):
            async def sse():
                for chunk in SSE_CHUNKS:
                    yield chunk
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse())
        return httpx.Response(200, json={"id": "cmpl-1", "choices": [{"message": {"content": "Hello"}}]})


@pytest.fixture
def proxy():
    upstream = Upstream()
    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    # v0.3's stateless chat pruning: a first request that already carries history
    # is pruned. (With chat prefix tracking, the v0.4 default, it is passed through
    # untouched as a mid-session join; see test_chat_prefix_tracking.py.)
    app = create_app(UPSTREAM, epoch_threshold=100, client=client, log=lines.append, chat_prefix_tracking=False)
    with TestClient(app) as tc:
        yield tc, upstream, lines


HEADERS = {"Authorization": f"Bearer {API_KEY}", "X-Internal-Secret": "do-not-forward"}


def _assert_forwarded_pruned(upstream: Upstream, original: dict) -> dict:
    assert len(upstream.requests) == 1
    req = upstream.requests[0]
    assert str(req.url) == f"{UPSTREAM}/chat/completions"
    assert req.headers["authorization"] == f"Bearer {API_KEY}"
    assert "x-internal-secret" not in req.headers
    sent = json.loads(req.content)
    assert sent["model"] == original["model"]
    assert sent["messages"][0] == original["messages"][0]  # immutable prefix
    sent_size = sum(len(m["content"] or "") for m in sent["messages"])
    orig_size = sum(len(m["content"] or "") for m in original["messages"])
    assert sent_size < orig_size
    return sent


def _assert_log(lines: list[str]) -> None:
    assert len(lines) == 1
    line = lines[0]
    assert "->" in line and "% saved" in line and " ms" in line
    # History was rewritten: the chat route never claims cache_safe=yes for that (X7).
    assert "cache_safe=prefix-only" in line
    assert API_KEY not in line and "Bearer" not in line


def test_non_streaming_json(proxy):
    tc, upstream, lines = proxy
    body = _body(stream=False)
    resp = tc.post("/v1/chat/completions", json=body, headers=HEADERS)
    assert resp.status_code == 200
    assert resp.json()["choices"][0]["message"]["content"] == "Hello"
    _assert_forwarded_pruned(upstream, body)
    _assert_log(lines)
    assert lines[0].endswith("json -> 200")


def test_streaming_sse_is_relayed_byte_for_byte(proxy):
    tc, upstream, lines = proxy
    body = _body(stream=True)
    with tc.stream("POST", "/v1/chat/completions", json=body, headers=HEADERS) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        received = b"".join(resp.iter_raw())
    assert received == b"".join(SSE_CHUNKS)
    _assert_forwarded_pruned(upstream, body)
    _assert_log(lines)
    assert lines[0].endswith("stream -> 200")


def test_upstream_unreachable_returns_502_without_leaking_key():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    with TestClient(create_app(UPSTREAM, client=client, log=lines.append)) as tc:
        resp = tc.post("/v1/chat/completions", json=_body(False), headers=HEADERS)
    assert resp.status_code == 502
    assert API_KEY not in resp.text and all(API_KEY not in line for line in lines)


def test_other_v1_routes_pass_through(proxy):
    tc, upstream, lines = proxy
    resp = tc.get("/v1/models", headers=HEADERS)
    assert resp.status_code == 200 and resp.json()["data"][0]["id"] == "gpt-test"
    assert str(upstream.requests[0].url) == f"{UPSTREAM}/models"
    assert lines == []


RESPONSES_CHUNKS = [b'event: response.created\ndata: {"type":"response.created"}\n\n',
                    b'event: response.output_text.delta\ndata: {"delta":"Hel"}\n\n']


def test_unpruned_routes_stream_chunk_by_chunk_without_buffering():
    """OpenAI /v1/responses (Codex CLI) is relayed, not pruned, and must reach
    the client as it arrives. The upstream below sends its second event only
    after the client has received the first: a buffering proxy would wait for
    the whole body and time out."""
    import asyncio

    async def scenario() -> tuple[list[dict], list[httpx.Request], list[bool]]:
        delivered = asyncio.Event()
        closed: list[bool] = []
        seen: list[httpx.Request] = []

        class Stream(httpx.AsyncByteStream):
            async def __aiter__(self):
                yield RESPONSES_CHUNKS[0]
                await asyncio.wait_for(delivered.wait(), timeout=5)  # times out if the proxy buffers
                yield RESPONSES_CHUNKS[1]

            async def aclose(self) -> None:
                closed.append(True)

        def handler(request: httpx.Request) -> httpx.Response:
            seen.append(request)
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())

        app = create_app(UPSTREAM, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)),
                         log=lambda _l: None)
        requested = False

        async def receive() -> dict:
            nonlocal requested
            if not requested:
                requested = True
                return {"type": "http.request", "body": b'{"model":"m","stream":true,"input":"hi"}',
                        "more_body": False}
            await asyncio.Event().wait()  # the client never disconnects
            return {"type": "http.disconnect"}

        messages: list[dict] = []

        async def send(message: dict) -> None:
            messages.append(message)
            if message["type"] == "http.response.body" and message.get("body") == RESPONSES_CHUNKS[0]:
                delivered.set()

        scope = {"type": "http", "asgi": {"version": "3.0"}, "http_version": "1.1", "method": "POST",
                 "scheme": "http", "path": "/v1/responses", "raw_path": b"/v1/responses",
                 "query_string": b"stream=true", "root_path": "", "server": ("127.0.0.1", 4000),
                 "client": ("127.0.0.1", 50000),
                 "headers": [(b"content-type", b"application/json"),
                             (b"authorization", f"Bearer {API_KEY}".encode())]}
        await app(scope, receive, send)
        return messages, seen, closed

    messages, seen, closed = asyncio.run(scenario())
    assert messages[0]["type"] == "http.response.start" and messages[0]["status"] == 200
    bodies = [m["body"] for m in messages if m["type"] == "http.response.body" and m.get("body")]
    assert bodies == RESPONSES_CHUNKS  # one ASGI message per upstream chunk, in order
    assert str(seen[0].url) == f"{UPSTREAM}/responses?stream=true"
    assert seen[0].headers["authorization"] == f"Bearer {API_KEY}"
    assert closed


def test_unpruned_route_failing_mid_stream_is_not_turned_into_a_502():
    """A buffering relay would read the whole body first and answer 502 when
    the upstream dies; the streaming relay has already sent 200 + events."""
    class Stream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield RESPONSES_CHUNKS[0]
            raise httpx.ReadError("upstream reset")

    client = httpx.AsyncClient(transport=httpx.MockTransport(
        lambda request: httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=Stream())))
    with TestClient(create_app(UPSTREAM, client=client, log=lambda _l: None)) as tc:
        with pytest.raises(httpx.ReadError):
            tc.post("/v1/responses", json={"model": "m", "stream": True, "input": "hi"}, headers=HEADERS)


def test_cli_proxy_defaults(monkeypatch):
    import vexel_cli.cli as cli_mod

    captured: dict = {}
    monkeypatch.setattr(cli_mod, "cmd_proxy", lambda args: captured.update(vars(args)))
    cli_mod.main(["proxy", "--target", "http://localhost:11434/v1"])
    assert DEFAULT_EPOCH_THRESHOLD == 500
    assert captured["epoch_threshold"] == 500
    assert captured["port"] == 4000 and captured["host"] == "127.0.0.1"
