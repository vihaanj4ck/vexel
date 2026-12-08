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
            {"id": f"call_{n}", "type": "function", "function": {"name": "ls", "arguments": "{}"}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": _listing(n)})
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
    app = create_app(UPSTREAM, epoch_threshold=100, client=client, log=lines.append)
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


def test_cli_proxy_defaults(monkeypatch):
    import vexel_cli.cli as cli_mod

    captured: dict = {}
    monkeypatch.setattr(cli_mod, "cmd_proxy", lambda args: captured.update(vars(args)))
    cli_mod.main(["proxy", "--target", "http://localhost:11434/v1"])
    assert DEFAULT_EPOCH_THRESHOLD == 500
    assert captured["epoch_threshold"] == 500
    assert captured["port"] == 4000 and captured["host"] == "127.0.0.1"
