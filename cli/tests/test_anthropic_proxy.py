"""Native Anthropic /v1/messages through `vexel proxy` (mocked upstream, no network)."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli.core import cache_breakpoint, prune_anthropic  # noqa: E402
from vexel_cli.offload import Offloader, read_pointer  # noqa: E402
from vexel_cli.proxy import create_app, extract_usage  # noqa: E402

UPSTREAM = "https://anthropic.test"
API_KEY = "sk-ant-api03-SECRET-abcdefghijklmnop1234"
HEADERS = {
    "x-api-key": API_KEY,
    "anthropic-version": "2023-06-01",
    "anthropic-beta": "prompt-caching-2024-07-31,interleaved-thinking-2025-05-14",
    "X-Internal-Secret": "do-not-forward",
}
EPHEMERAL = {"type": "ephemeral"}

USAGE = {
    "input_tokens": 12,
    "output_tokens": 34,
    "cache_read_input_tokens": 4321,
    "cache_creation_input_tokens": 567,
}


def _listing(n: int, reps: int = 30) -> str:
    return f"Listing workspace batch {n}. " + f"entry alpha beta gamma delta {n}. " * reps


def _history(turns: int = 8, *, breakpoint_after: int | None = None, reps: int = 30) -> dict:
    """An agent loop: assistant tool_use -> user tool_result, `turns` times."""
    messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Explore the workspace."}]}]
    for n in range(turns):
        messages.append({"role": "assistant", "content": [
            {"type": "text", "text": f"Listing batch {n}."},
            {"type": "tool_use", "id": f"toolu_{n}", "name": "Bash", "input": {"batch": n}},
        ]})
        result = {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": _listing(n, reps)}
        if n == breakpoint_after:
            result["cache_control"] = EPHEMERAL
        messages.append({"role": "user", "content": [result]})
    return {
        "model": "claude-test",
        "max_tokens": 256,
        "system": [{"type": "text", "text": "You are a coding agent.", "cache_control": EPHEMERAL}],
        "tools": [{"name": "Bash", "description": "list", "input_schema": {"type": "object"},
                   "cache_control": EPHEMERAL}],
        "messages": messages,
    }


SSE_CHUNKS = [
    b"event: message_start\n"
    b'data: {"type":"message_start","message":{"id":"msg_1","usage":'
    b'{"input_tokens":12,"output_tokens":1,"cache_read_input_tokens":4321,'
    b'"cache_creation_input_tokens":567}}}\n\n',
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"Hel"}}\n\n',
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"output_tokens":34}}\n\n',
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n',
]


class Upstream:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": 99})
        body = json.loads(request.content)
        if body.get("stream"):
            # Split mid-line to prove the tap copes with arbitrary chunk boundaries.
            blob = b"".join(SSE_CHUNKS)
            cut = len(SSE_CHUNKS[0]) // 2

            async def sse():
                yield blob[:cut]
                yield blob[cut:]

            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse())
        return httpx.Response(200, json={"id": "msg_1", "type": "message", "usage": USAGE,
                                         "content": [{"type": "text", "text": "Hello"}]})

    @property
    def sent(self) -> dict:
        return json.loads(self.requests[-1].content)


def _client(upstream: Upstream, lines: list[str], **kwargs) -> TestClient:
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    kwargs.setdefault("epoch_threshold", 100)
    app = create_app(None, upstream=UPSTREAM, client=client, log=lines.append, **kwargs)
    return TestClient(app)


@pytest.fixture
def proxy():
    upstream, lines = Upstream(), []
    with _client(upstream, lines) as tc:
        yield tc, upstream, lines


# ---- routing & headers ---------------------------------------------------


def test_messages_route_forwards_to_anthropic_with_headers(proxy):
    tc, upstream, lines = proxy
    body = _history()
    resp = tc.post("/v1/messages", json=body, headers=HEADERS)

    assert resp.status_code == 200 and resp.json()["content"][0]["text"] == "Hello"
    req = upstream.requests[0]
    assert str(req.url) == f"{UPSTREAM}/v1/messages"
    assert req.headers["x-api-key"] == API_KEY
    assert req.headers["anthropic-version"] == "2023-06-01"
    assert req.headers["anthropic-beta"] == HEADERS["anthropic-beta"]
    assert "x-internal-secret" not in req.headers
    # tools / system are never touched
    assert upstream.sent["tools"] == body["tools"] and upstream.sent["system"] == body["system"]
    assert all(API_KEY not in line for line in lines)


def test_upstream_override_with_v1_suffix_and_count_tokens_passthrough():
    upstream, lines = Upstream(), []
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    app = create_app(None, upstream="https://gateway.test/v1/", client=client, log=lines.append)
    with TestClient(app) as tc:
        assert tc.post("/v1/messages", json=_history(2), headers=HEADERS).status_code == 200
        resp = tc.post("/v1/messages/count_tokens", json=_history(2), headers=HEADERS)
    assert str(upstream.requests[0].url) == "https://gateway.test/v1/messages"
    assert str(upstream.requests[1].url) == "https://gateway.test/v1/messages/count_tokens"
    assert upstream.requests[1].headers["x-api-key"] == API_KEY
    assert resp.json() == {"input_tokens": 99}
    assert len(lines) == 1  # count_tokens is relayed without a prune log line


def test_anthropic_errors_use_anthropic_shape_and_never_leak_key():
    def boom(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(boom))
    with TestClient(create_app(None, upstream=UPSTREAM, client=client, log=lines.append)) as tc:
        resp = tc.post("/v1/messages", json=_history(2), headers=HEADERS)
        bad = tc.post("/v1/messages", content=b"not json", headers=HEADERS)
    assert resp.status_code == 502 and resp.json()["type"] == "error"
    assert API_KEY not in resp.text and all(API_KEY not in line for line in lines)
    assert bad.status_code == 400 and bad.json()["error"]["type"] == "api_error"


def test_chat_completions_without_target_is_a_clear_404(proxy):
    tc, _, _ = proxy
    resp = tc.post("/v1/chat/completions", json={"messages": []})
    assert resp.status_code == 404 and "--target" in resp.json()["error"]["message"]


# ---- cache_control awareness --------------------------------------------


def test_cached_prefix_is_forwarded_byte_for_byte_and_only_the_tail_is_pruned(tmp_path):
    # Stateless prune_anthropic (prefix tracking off): freeze up to the breakpoint.
    upstream, lines = Upstream(), []
    body = _history(12, breakpoint_after=4, reps=80)  # tail longer than the recency window
    original = copy.deepcopy(body)
    bp_msg = 2 * 4 + 2  # the user turn that carries cache_control

    with _client(upstream, lines, prefix_tracker=False, offload=Offloader(tmp_path / "off")) as tc:
        assert tc.post("/v1/messages", json=body, headers=HEADERS).status_code == 200
    sent = upstream.sent

    assert len(sent["messages"]) == len(original["messages"])  # nothing removed
    # Everything at or before the breakpoint is identical (json-equal and re-serialised equal).
    frozen = sent["messages"][: bp_msg + 1]
    assert frozen == original["messages"][: bp_msg + 1]
    assert json.dumps(frozen, sort_keys=True) == json.dumps(original["messages"][: bp_msg + 1], sort_keys=True)
    assert frozen[-1]["content"][0]["cache_control"] == EPHEMERAL
    # After it, older tool results became offload pointers.
    tail_before = json.dumps(original["messages"][bp_msg + 1:])
    tail_after = json.dumps(sent["messages"][bp_msg + 1:])
    assert len(tail_after) < len(tail_before)
    # tool_use blocks (protocol) are never rewritten.
    for sent_msg, orig_msg in zip(sent["messages"], original["messages"]):
        uses = [b for b in orig_msg["content"] if b["type"] == "tool_use"]
        assert [b for b in sent_msg["content"] if b["type"] == "tool_use"] == uses


def test_no_pruning_at_all_when_the_breakpoint_is_on_the_last_message():
    body = _history(8)
    body["messages"][-1]["content"][-1]["cache_control"] = EPHEMERAL
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=4)
    assert result["messages"] == body["messages"]
    assert result["after_tokens"] == result["before_tokens"]
    assert result["cache_safe"] is True and result["cache_breakpoint"] == [len(body["messages"]) - 1, 0]


def test_without_any_breakpoint_history_is_pruned_and_not_flagged_frozen(tmp_path):
    body = _history(8, reps=80)
    assert prune_anthropic(body, epoch_token_threshold=100, recency_tail=4)["messages"] == body["messages"]
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=4, offload=Offloader(tmp_path / "o"))
    assert result["cache_breakpoint"] is None and result["prefix_items"] == 0
    assert result["after_tokens"] < result["before_tokens"]
    assert len(result["messages"]) == len(body["messages"])


def test_breakpoints_on_tools_and_system_freeze_no_messages(tmp_path):
    body = _history(8, reps=80)  # cache_control only on system + tools
    assert cache_breakpoint(body) is None
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=4, offload=Offloader(tmp_path / "o"))
    assert result["after_tokens"] < result["before_tokens"]
    assert result["body"]["system"] == body["system"] and result["body"]["tools"] == body["tools"]


def test_last_breakpoint_wins_and_nested_tool_result_blocks_count():
    body = _history(6, breakpoint_after=1)
    nested = body["messages"][2 * 3 + 2]["content"][0]
    nested["content"] = [{"type": "text", "text": _listing(3), "cache_control": EPHEMERAL}]
    assert cache_breakpoint(body) == (2 * 3 + 2, 0)


def test_top_level_automatic_cache_control_freezes_everything():
    body = _history(6)
    body["cache_control"] = EPHEMERAL
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=4)
    assert result["messages"] == body["messages"] and result["after_tokens"] == result["before_tokens"]


def test_errors_and_non_text_blocks_survive_unchanged():
    body = _history(6)
    body["messages"][2]["content"].insert(0, {"type": "thinking", "thinking": "hm", "signature": "sig"})
    body["messages"][2]["content"].append({"type": "image", "source": {"type": "base64", "data": "AAAA"}})
    body["messages"][4]["content"][0].update(
        is_error=True, content="Failed with a unique crash. " + "stack frame detail unique. " * 40
    )
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=4)
    assert result["messages"][2]["content"][0] == {"type": "thinking", "thinking": "hm", "signature": "sig"}
    assert result["messages"][2]["content"][-1]["type"] == "image"
    assert result["messages"][4] == body["messages"][4]  # is_error tool_result is protected


def test_duplicate_tool_results_are_stubbed_not_removed():
    body = _history(2)
    body["messages"].append({"role": "assistant", "content": [{"type": "tool_use", "id": "toolu_x", "name": "Bash", "input": {}}]})
    body["messages"].append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_x", "content": _listing(0)}]})
    body["messages"].append({"role": "user", "content": "go on"})
    result = prune_anthropic(body, epoch_token_threshold=0, recency_tail=0)
    stubbed = result["messages"][-2]["content"][0]
    assert stubbed["tool_use_id"] == "toolu_x" and "duplicate" in stubbed["content"]
    assert len(result["messages"]) == len(body["messages"])


# ---- streaming + telemetry ----------------------------------------------


def test_sse_is_relayed_byte_for_byte_and_cache_usage_is_logged(proxy):
    tc, upstream, lines = proxy
    body = {**_history(8, breakpoint_after=4), "stream": True}
    with tc.stream("POST", "/v1/messages", json=body, headers=HEADERS) as resp:
        assert resp.status_code == 200
        assert resp.headers["content-type"].startswith("text/event-stream")
        received = b"".join(resp.iter_raw())

    assert received == b"".join(SSE_CHUNKS)
    assert len(lines) == 1
    line = lines[0]
    assert "cache_read=4,321" in line and "cache_write=567" in line and "out=34" in line and "in=12" in line
    assert line.endswith("stream -> 200") and "cache_safe=yes" in line
    assert API_KEY not in line


def test_non_streaming_anthropic_usage_is_logged(proxy):
    tc, _, lines = proxy
    tc.post("/v1/messages", json=_history(8, breakpoint_after=4), headers=HEADERS)
    assert len(lines) == 1
    assert "usage in=12 out=34 cache_read=4,321 cache_write=567" in lines[0]
    assert lines[0].endswith("json -> 200")


def test_extract_usage_handles_anthropic_and_openai_shapes():
    assert extract_usage({"usage": USAGE}) == {"in": 12, "out": 34, "cache_read": 4321, "cache_write": 567}
    openai = {"usage": {"prompt_tokens": 1000, "completion_tokens": 5,
                        "prompt_tokens_details": {"cached_tokens": 768}}}
    assert extract_usage(openai) == {"in": 1000, "out": 5, "cache_read": 768}
    assert extract_usage({"usage": {"prompt_tokens": 9, "completion_tokens": 1}}) == {"in": 9, "out": 1}
    assert extract_usage({"choices": []}) == {} and extract_usage("nope") == {}


def test_openai_cached_tokens_are_logged_on_chat_completions():
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"choices": [], "usage": {
            "prompt_tokens": 2000, "completion_tokens": 7, "prompt_tokens_details": {"cached_tokens": 1536}}})

    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(create_app("https://oai.test/v1", client=client, log=lines.append)) as tc:
        tc.post("/v1/chat/completions", json={"messages": [{"role": "user", "content": "hi"}]})
    assert "usage in=2,000 out=7 cache_read=1,536" in lines[0]


def test_openai_stream_usage_chunk_is_logged_without_altering_bytes():
    chunks = [
        b'data: {"choices":[{"delta":{"content":"x"}}]}\n\n',
        b'data: {"choices":[],"usage":{"prompt_tokens":50,"completion_tokens":2,'
        b'"prompt_tokens_details":{"cached_tokens":32}}}\n\n',
        b"data: [DONE]\n\n",
    ]

    def handler(request: httpx.Request) -> httpx.Response:
        async def sse():
            for c in chunks:
                yield c
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse())

    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(create_app("https://oai.test/v1", client=client, log=lines.append)) as tc:
        with tc.stream("POST", "/v1/chat/completions", json={"stream": True, "messages": [
                {"role": "user", "content": "hi"}]}) as resp:
            assert b"".join(resp.iter_raw()) == b"".join(chunks)
    assert "usage in=50 out=2 cache_read=32" in lines[0]


# ---- offloading through the proxy ---------------------------------------


def test_proxy_offloads_large_pruned_blocks_and_originals_are_recoverable(tmp_path):
    upstream, lines = Upstream(), []
    body = _history(8, reps=80)
    original = copy.deepcopy(body)
    with _client(upstream, lines, offload=Offloader(tmp_path / "off")) as tc:
        assert tc.post("/v1/messages", json=body, headers=HEADERS).status_code == 200

    sent = upstream.sent
    pointers = [
        b["content"]
        for m in sent["messages"]
        for b in m["content"]
        if b["type"] == "tool_result" and b["content"].startswith("[Vexel offloaded")
    ]
    assert pointers, "expected at least one offloaded tool result"
    originals = {_listing(n, 80) for n in range(8)}
    for pointer in pointers:
        assert len(pointer.splitlines()) == 1 and "tokens ->" in pointer
        assert read_pointer(pointer) in originals  # round-trips to the exact original
    assert "offloaded=" in lines[0]
    assert len(json.dumps(sent)) < len(json.dumps(original))
    files = sorted(p.name for p in (tmp_path / "off").iterdir())
    assert files[0] == ".gitignore" and all(name.endswith(".txt") for name in files[1:])


def test_cached_prefix_is_never_offloaded(tmp_path):
    body = _history(8, breakpoint_after=4, reps=80)
    off = Offloader(tmp_path / "off")
    result = prune_anthropic(body, epoch_token_threshold=100, recency_tail=0, offload=off)
    bp_msg = 2 * 4 + 2
    assert result["messages"][: bp_msg + 1] == body["messages"][: bp_msg + 1]
    offloaded = [d for d in result["decisions"] if d["reason"] == "offloaded"]
    assert offloaded and all(d["message_index"] > bp_msg for d in offloaded)
    # The listings differ only by a digit: compressed on their own merit, never stubbed as duplicates.
    assert not any(d["reason"] == "duplicate_stubbed" for d in result["decisions"])


def test_offload_is_off_by_default_in_the_proxy(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    upstream, lines = Upstream(), []
    with _client(upstream, lines) as tc:
        tc.post("/v1/messages", json=_history(8, reps=80), headers=HEADERS)
    assert "[Vexel offloaded" not in json.dumps(upstream.sent)
    assert list(tmp_path.iterdir()) == []
