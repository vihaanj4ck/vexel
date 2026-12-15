"""v0.4.0: tail-only prefix tracking on /v1/chat/completions.

Each request's already-sent prefix must reach the upstream byte-identical to
what was sent last turn (so OpenAI-style automatic prefix caching / local KV
reuse keeps hitting), only the new tail is pruned, and a conversation that
arrives with history the proxy never saw is passed through untouched."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli.offload import Offloader  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402

UPSTREAM = "https://upstream.test/v1"

NOISY = "\n".join(
    # 600 passing lines: a failing run must save >= 4,000 tokens to be trimmed (v0.4.1).
    [f"tests/test_mod_{i}.py::test_case_{i} PASSED" for i in range(600)]
    + ["FAILED tests/test_core.py::test_flush - AssertionError: assert 3 == 4",
       "  File \"src/core.py\", line 88, in flush", "E   assert 3 == 4",
       "=== 1 failed, 600 passed in 4.20s ==="]
)
LISTING = "Listing src/. " + "module alpha beta gamma delta epsilon. " * 60


class Upstream:
    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "c", "choices": [{"message": {"content": "ok"}}],
                                         "usage": {"prompt_tokens": 100, "completion_tokens": 5}})


@pytest.fixture
def proxy(tmp_path):
    upstream = Upstream()
    lines: list[str] = []
    app = create_app(UPSTREAM, client=httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler)),
                     log=lines.append, offload=Offloader(tmp_path / "offload"),
                     prefix_tracker=PrefixTracker())
    with TestClient(app) as tc:
        yield tc, upstream, lines


def _tool_turn(n: int, content: str) -> list[dict]:
    return [
        {"role": "assistant", "content": None,
         "tool_calls": [{"id": f"call_{n}", "type": "function", "function": {"name": "run", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": f"call_{n}", "content": content},
    ]


def _post(tc, messages):
    resp = tc.post("/v1/chat/completions", json={"model": "local-model", "messages": messages})
    assert resp.status_code == 200
    return resp


def test_multi_turn_chat_never_rewrites_a_sent_prefix(proxy):
    tc, upstream, _ = proxy
    history = [{"role": "system", "content": "You are a coding agent."},
               {"role": "user", "content": "Fix the failing test."}]
    outputs = [LISTING, NOISY, LISTING, "short ok", NOISY.replace("4.20s", "4.31s"), LISTING]
    for n, out in enumerate(outputs):
        history = history + _tool_turn(n, out)
        _post(tc, history)

    rewrites = 0
    for prev, cur in zip(upstream.bodies, upstream.bodies[1:]):
        sent_before = prev["messages"]
        # Every message sent last turn is re-sent byte-identical, in place.
        same = [json.dumps(a, sort_keys=True) == json.dumps(b, sort_keys=True)
                for a, b in zip(sent_before, cur["messages"])]
        rewrites += same.count(False)
    assert rewrites == 0
    # And the tail was actually trimmed: the pytest noise never reached the upstream whole.
    last = upstream.bodies[-1]["messages"]
    sent_text = "\n".join(m["content"] or "" for m in last)
    assert sent_text.count("PASSED") < 600 and "AssertionError: assert 3 == 4" in sent_text
    assert 'File "src/core.py", line 88' in sent_text and "[vexel" in sent_text


def test_trimmed_tool_output_keeps_every_diagnostic_and_a_readable_pointer(proxy, tmp_path):
    tc, upstream, _ = proxy
    history = [{"role": "user", "content": "run the tests"}] + _tool_turn(0, NOISY)
    _post(tc, [history[0]])
    _post(tc, history)
    sent = upstream.bodies[-1]["messages"][-1]["content"]
    for line in NOISY.splitlines()[-4:]:
        assert line in sent
    pointer = next(part for part in sent.split() if (tmp_path / "offload").as_posix() in part.replace("\\", "/")
                   or "offload" in part)
    assert pointer  # the raw output was written to disk before anything was cut
    files = list((tmp_path / "offload").rglob("*"))
    assert any(f.is_file() and f.read_text(encoding="utf-8", errors="replace") == NOISY for f in files)


def test_mid_session_join_is_forwarded_untouched(proxy):
    tc, upstream, lines = proxy
    history = [{"role": "system", "content": "sys"}, {"role": "user", "content": "go"}]
    for n in range(4):
        history += _tool_turn(n, NOISY)
    _post(tc, history)
    assert upstream.bodies[0]["messages"] == history  # history the upstream may already have: untouched
    # The next turn replays that verbatim and only prunes the new tool output.
    nxt = history + _tool_turn(9, NOISY)
    _post(tc, nxt)
    sent = upstream.bodies[1]["messages"]
    assert sent[: len(history)] == history
    assert len(sent[-1]["content"]) < len(NOISY)


def test_prefix_survives_a_proxy_restart(tmp_path):
    state = tmp_path / "state"
    bodies: list[list[dict]] = []
    history = [{"role": "user", "content": "go"}] + _tool_turn(0, NOISY)

    def run(messages):
        up = Upstream()
        app = create_app(UPSTREAM, client=httpx.AsyncClient(transport=httpx.MockTransport(up.handler)),
                         log=lambda _l: None, offload=Offloader(tmp_path / "off"),
                         prefix_tracker=PrefixTracker(state_dir=state))
        with TestClient(app) as tc:
            _post(tc, messages)
        bodies.append(up.bodies[0]["messages"])

    run([history[0]])
    run(history)
    run(history + _tool_turn(1, LISTING))  # fresh process: replays from disk
    assert bodies[2][: len(bodies[1])] == bodies[1]
    # (`vexel proxy --stateless-chat` restores v0.3 behavior; test_proxy.py covers it.)
