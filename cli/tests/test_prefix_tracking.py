"""Tail-only Anthropic prefix tracking in `vexel proxy` (mocked upstream, no network).

Simulates Claude Code traffic: the full history is re-sent every turn, either
with a `cache_control` breakpoint moved onto the newest message or with
top-level (automatic) `cache_control`. Whatever the proxy sent on turn N must
reappear unchanged at the front of turn N+1, and only the new tail is pruned.
"""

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

from vexel_cli import cli as cli_mod  # noqa: E402
from vexel_cli.core import apply_patch, message_patch, prune_text  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, strip_cache_control  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402

UPSTREAM = "https://anthropic.test"
HEADERS = {"x-api-key": "sk-ant-test-key-0123456789abcdef", "anthropic-version": "2023-06-01"}
EPHEMERAL = {"type": "ephemeral"}
SYSTEM = [{"type": "text", "text": "You are Claude Code, a coding agent.", "cache_control": EPHEMERAL}]
TOOLS = [
    {"name": "Bash", "description": "run a shell command", "input_schema": {"type": "object"}},
    {"name": "Read", "description": "read a file", "input_schema": {"type": "object"},
     "cache_control": EPHEMERAL},
]


# ---- realistic tool output ------------------------------------------------


def pytest_log(seed: int, n: int = 600) -> str:
    """A noisy pytest run: every line carries a path, one test fails. Large enough
    that trimming saves the 4,000 tokens a failing run must save."""
    lines = [f"============================= test session starts (run {seed}) =============================",
             "platform linux -- Python 3.11.9, pytest-8.2.0, pluggy-1.5.0",
             f"collected {n} items", ""]
    for i in range(n):
        lines.append(f"tests/unit/test_module_{i % 23}.py::test_case_{seed}_{i} PASSED{' ' * 10}[{(i + 1) * 100 // n:3d}%]")
    lines.append(f"tests/unit/test_parser.py::test_unicode_escape_{seed} FAILED")
    lines.append("=================================== FAILURES ===================================")
    lines.append(f"E       AssertionError: assert '\\\\u00e9' == 'e' (run {seed})")
    lines.append(f"FAILED tests/unit/test_parser.py::test_unicode_escape_{seed} - AssertionError")
    lines.append(f"========================= 1 failed, {n} passed in 4.{seed}2s =========================")
    return "\n".join(lines) + "\n"


def build_log(seed: int, n: int = 120) -> str:
    """A webpack-style build log dominated by a repeated warning line."""
    lines = [f"> app@1.0.0 build (attempt {seed})", "> webpack --mode production", ""]
    lines += ["WARNING in asset size limit: The following asset(s) exceed the recommended size limit (244 KiB)."] * n
    lines += [f"ERROR in ./src/components/Chart{seed}.tsx 42:7",
              "Module not found: Error: Can't resolve 'd3-scale'",
              "webpack compiled with 1 error"]
    return "\n".join(lines) + "\n"


# ---- conversation builder -----------------------------------------------


class Conversation:
    """Raw (client-side) history; renders each turn like Claude Code would."""

    def __init__(self, first: str = "Fix the failing parser test.") -> None:
        self.messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": first}]}]
        self.n = 0
        self.first: dict[str, int] = {}  # output -> the call that first printed it

    def tool_turn(self, output: str, *, name: str = "Bash", is_error: bool = False, extra: list | None = None) -> None:
        self.n += 1
        tool_id = f"toolu_{self.n:02d}"
        self.messages.append({"role": "assistant", "content": [
            *(extra or []),
            {"type": "text", "text": f"Running step {self.n}."},
            {"type": "tool_use", "id": tool_id, "name": name, "input": {
                # a repeated output comes from the same command run again
                "command": f"step {self.first.setdefault(str(output), self.n)}"}},
        ]})
        result = {"type": "tool_result", "tool_use_id": tool_id, "content": output}
        if is_error:
            result["is_error"] = True
        self.messages.append({"role": "user", "content": [result]})

    def user(self, text: str) -> None:
        self.messages.append({"role": "assistant", "content": [{"type": "text", "text": "Done with that."}]})
        self.messages.append({"role": "user", "content": [{"type": "text", "text": text}]})

    def body(self, style: str) -> dict:
        messages = copy.deepcopy(self.messages)
        body = {"model": "claude-test", "max_tokens": 1024, "system": copy.deepcopy(SYSTEM),
                "tools": copy.deepcopy(TOOLS), "messages": messages}
        if style == "trailing":  # Claude Code: breakpoint moves to the newest block every turn
            messages[-1]["content"][-1]["cache_control"] = dict(EPHEMERAL)
        elif style == "auto":  # automatic caching
            body["cache_control"] = dict(EPHEMERAL)
        return body


class Upstream:
    def __init__(self) -> None:
        self.bodies: list[dict] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"id": "msg", "type": "message", "content": [],
                                         "usage": {"input_tokens": 10, "output_tokens": 1}})


def _proxy(upstream: Upstream, lines: list[str], **kwargs) -> TestClient:
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    return TestClient(create_app(None, upstream=UPSTREAM, client=client, log=lines.append, **kwargs))


def _stripped(messages: list[dict]) -> str:
    return json.dumps(strip_cache_control(messages), sort_keys=True)


def _tool_result(message: dict) -> dict:
    return next(b for b in message["content"] if b["type"] == "tool_result")


# ---- the three-turn Claude Code scenario --------------------------------


@pytest.mark.parametrize("style", ["trailing", "auto"])
def test_three_turns_replay_prefix_and_prune_only_the_new_tail(tmp_path, style):
    upstream, lines = Upstream(), []
    convo = Conversation()
    log2, log3 = pytest_log(2), build_log(3)
    with _proxy(upstream, lines, offload=Offloader(tmp_path / "off")) as tc:
        # Turn 1: nothing to replay; with a breakpoint on the newest message nothing is pruned.
        t1 = convo.body(style)
        assert tc.post("/v1/messages", json=t1, headers=HEADERS).status_code == 200
        sent1 = upstream.bodies[-1]
        assert sent1["messages"] == t1["messages"]
        assert "prefix new" in lines[-1]

        # Turn 2: a large pytest log arrives as the newest, breakpoint-carrying block.
        convo.tool_turn(log2)
        t2 = convo.body(style)
        assert tc.post("/v1/messages", json=t2, headers=HEADERS).status_code == 200
        sent2 = upstream.bodies[-1]
        # Turn 1 is replayed unchanged ...
        assert _stripped(sent2["messages"][:1]) == _stripped(sent1["messages"])
        # ... and the new tool_result was pruned + offloaded despite its cache_control.
        new2 = _tool_result(sent2["messages"][-1])
        assert len(new2["content"]) < len(log2) * 0.6
        pointers = find_pointers(new2["content"])
        assert len(pointers) == 1 and read_pointer(pointers[0]) == log2
        assert "FAILED tests/unit/test_parser.py::test_unicode_escape_2" in new2["content"]
        assert "1 failed, 600 passed" in new2["content"]  # the summary line survives trimming
        if style == "trailing":
            assert new2["cache_control"] == EPHEMERAL  # never stripped or moved
        assert "prefix kept=1 msg (byte-identical)" in lines[-1] and "offloaded=1" in lines[-1]

        # Turn 3: another large log. Turn 2's pruned block must come back byte-identical.
        convo.tool_turn(log3)
        t3 = convo.body(style)
        assert tc.post("/v1/messages", json=t3, headers=HEADERS).status_code == 200
        sent3 = upstream.bodies[-1]
        n2 = len(sent2["messages"])
        assert _stripped(sent3["messages"][:n2]) == _stripped(sent2["messages"])
        assert json.dumps(_tool_result(sent3["messages"][n2 - 1])["content"]) == json.dumps(new2["content"])
        new3 = _tool_result(sent3["messages"][-1])
        assert len(new3["content"]) < len(log3) / 4
        assert read_pointer(find_pointers(new3["content"])[0]) == log3
        assert "prefix kept=3 msg" in lines[-1]

    if style == "auto":
        # No per-block markers: the replayed prefix is identical as serialized JSON too.
        assert json.dumps(sent3["messages"][:n2]) == json.dumps(sent2["messages"])
        assert json.dumps(sent2["messages"][:1]) == json.dumps(sent1["messages"])
    else:
        # The client's breakpoint is exactly where it put it this turn, nowhere else.
        marked = [(i, j) for i, m in enumerate(sent3["messages"]) for j, b in enumerate(m["content"])
                  if "cache_control" in b]
        assert marked == [(len(sent3["messages"]) - 1, 0)]
    # tools and system are never touched.
    for sent in (sent1, sent2, sent3):
        assert sent["tools"] == TOOLS and sent["system"] == SYSTEM


def test_without_offload_only_near_lossless_pruning_runs_on_the_tail():
    tracker = PrefixTracker()
    convo = Conversation()
    tracker.prune(convo.body("trailing"))
    convo.tool_turn(build_log(1))  # heavily repeated lines
    tracker.prune(convo.body("trailing"), offload=None)
    convo.tool_turn(pytest_log(1))  # every line unique
    result = tracker.prune(convo.body("trailing"), offload=None)
    assert result["mode"] == "tail"
    build, tests = (_tool_result(m)["content"] for m in result["messages"][2::2])
    assert build.count("WARNING in asset size limit") == 1 and "Can't resolve 'd3-scale'" in build
    assert tests == pytest_log(1)  # no lossy trimming without a recoverable original
    assert "[Vexel offloaded" not in json.dumps(result["messages"])


# ---- cache-bust safety --------------------------------------------------


def test_no_matched_prefix_is_ever_mutated_across_a_long_session(tmp_path):
    tracker = PrefixTracker()
    offload = Offloader(tmp_path / "off")
    convo = Conversation()
    thinking = {"type": "thinking", "thinking": "consider the parser", "signature": "sig-abc"}
    image = {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "iVBORw0KGgo="}}
    steps = [
        lambda: convo.tool_turn(pytest_log(1)),
        lambda: convo.tool_turn("Traceback (most recent call last):\n" + "  boom frame\n" * 300, is_error=True),
        lambda: convo.tool_turn(build_log(2), extra=[thinking]),
        lambda: convo.tool_turn(pytest_log(1)),  # exact repeat of turn 1's output
        lambda: convo.user("Also check the screenshot."),
        lambda: convo.tool_turn([{"type": "text", "text": build_log(5)}, image], name="Read"),
        lambda: convo.tool_turn("short output"),
    ]
    previous: list[dict] | None = None
    for style in ("trailing",):
        for step in [lambda: None, *steps]:
            step()
            body = convo.body(style)
            original = copy.deepcopy(body)
            result = tracker.prune(body, offload=offload)
            sent = result["messages"]
            assert body == original  # the client's request object is never mutated
            if previous is not None:
                assert _stripped(sent[: len(previous)]) == _stripped(previous), "cache bust"
                assert result["mode"] == "tail" and result["prefix_replayed"] == len(previous)
            assert result["body"]["tools"] == body["tools"] and result["body"]["system"] == body["system"]
            for raw_msg, sent_msg in zip(body["messages"], sent):
                for raw_block, sent_block in zip(raw_msg["content"], sent_msg["content"]):
                    if raw_block.get("type") in ("tool_use", "thinking", "image", "text"):
                        assert sent_block == raw_block
                    if raw_block.get("is_error") and sent_block != raw_block:
                        # v0.4: an error result is rewritten only behind a verified offload
                        # pointer, and keeps every distinct line of the original.
                        assert sent_block["is_error"] is True
                        pointers = find_pointers(sent_block["content"])
                        assert len(pointers) == 1 and read_pointer(pointers[0]) == raw_block["content"]
                        for line in set(raw_block["content"].splitlines()):
                            assert line in sent_block["content"]
                    assert sent_block.get("cache_control") == raw_block.get("cache_control")
            previous = sent

    final = {i: _tool_result(m) for i, m in enumerate(previous) if any(b["type"] == "tool_result" for b in m["content"])}
    repeat = final[8]["content"]  # 4th tool turn repeats turn 1's log
    # Named, not turned into a generic pointer; it still says where the full text is.
    assert repeat.startswith("[vexel: duplicate of earlier tool_result toolu_01 (Bash ")
    assert Path(repeat.rpartition("full output: ")[2].rstrip("]")).read_bytes().decode() == pytest_log(1)
    nested = final[12]["content"]
    assert nested[1] == image and nested[0]["text"] == build_log(5)  # Read output is never trimmed


def test_duplicate_tool_result_is_stubbed_without_offload():
    tracker = PrefixTracker()
    convo = Conversation()
    listing = "\n".join(f"src/pkg/module_{i}.py" for i in range(60))
    convo.tool_turn(listing)
    tracker.prune(convo.body("trailing"))
    convo.tool_turn(listing)
    result = tracker.prune(convo.body("trailing"))
    # The stub names the tool call whose identical output is still in the prefix.
    assert _tool_result(result["messages"][-1])["content"] == "[vexel: duplicate of earlier tool_result toolu_01 (Bash step 1)]"
    assert _tool_result(result["messages"][2])["content"] == listing  # the original stays in the prefix


def test_rewind_replays_only_the_shared_prefix():
    tracker = PrefixTracker()
    convo = Conversation()
    tracker.prune(convo.body("trailing"))
    convo.tool_turn(pytest_log(1))
    convo.tool_turn(pytest_log(2))
    tracker.prune(convo.body("trailing"))

    branch = Conversation()  # same first message, different second step (an edit / rewind)
    branch.tool_turn(build_log(9), name="Read")
    result = tracker.prune(branch.body("trailing"))
    assert result["mode"] == "tail" and result["prefix_replayed"] == 1 and result["tail_messages"] == 2


def test_requests_without_message_caching_are_tracked_like_any_other(tmp_path):
    """They have `thinking` blocks too. Until v0.5.1 their history was pruned anew on every turn."""
    sent = {}
    for style in ("none", "auto"):
        tracker, offload, convo = PrefixTracker(), Offloader(tmp_path / "off"), Conversation()
        modes = [tracker.prune(convo.body(style), offload=offload)["mode"]]
        for output in (pytest_log(1), build_log(2), pytest_log(1), "short"):
            convo.tool_turn(output)
            result = tracker.prune(convo.body(style), offload=offload)
            modes.append(result["mode"])
        assert modes == ["new", "tail", "tail", "tail", "tail"] and len(tracker) == 1
        sent[style] = result["messages"]
    assert sent["none"] == sent["auto"] != convo.messages


def test_tracking_disabled_forwards_every_request_unchanged():
    upstream, lines = Upstream(), []
    convo = Conversation()
    with _proxy(upstream, lines, prefix_tracker=False) as tc:
        tc.post("/v1/messages", json=convo.body("trailing"), headers=HEADERS)
        convo.tool_turn(pytest_log(2))
        body = convo.body("trailing")
        tc.post("/v1/messages", json=body, headers=HEADERS)
        assert upstream.bodies[-1] == body
        uncached = convo.body("none")
        tc.post("/v1/messages", json=uncached, headers=HEADERS)
    assert upstream.bodies[-1] == uncached
    assert "tracking off: forwarded unchanged" in lines[-1] and "prefix" not in lines[-1]


# ---- bounded memory -----------------------------------------------------


def test_lru_bound_and_ttl_eviction():
    now = [0.0]
    tracker = PrefixTracker(max_conversations=2, ttl_seconds=60, clock=lambda: now[0])
    convos = [Conversation(f"task {i}") for i in range(3)]
    for c in convos:
        tracker.prune(c.body("auto"))
    assert len(tracker) == 2  # the oldest conversation was evicted

    # Evicted / expired with no saved state: the history is passed through untouched.
    convos[0].tool_turn(pytest_log(1))
    body = convos[0].body("auto")
    result = tracker.prune(body)
    assert result["mode"] == "join" and result["messages"] == body["messages"]
    convos[2].tool_turn(pytest_log(1))
    assert tracker.prune(convos[2].body("auto"))["mode"] == "tail"

    now[0] += 61
    convos[2].tool_turn(pytest_log(2))
    assert tracker.prune(convos[2].body("auto"))["mode"] == "join"
    assert len(tracker) == 1


def test_stale_branches_are_dropped_past_the_entry_cap():
    tracker = PrefixTracker(max_entries=6)
    for i in range(4):
        branch = Conversation()
        branch.tool_turn(f"branch {i} output", name=f"Tool{i}")
        tracker.prune(branch.body("auto"))
    assert tracker.stats()["entries"] <= 6


def test_patch_round_trip_keeps_client_markers():
    raw = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "long text"}]}
    sent = {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "short"}]}
    patch = message_patch(raw, sent)
    assert patch == ((0, None, "short"),)
    marked = copy.deepcopy(raw)
    marked["content"][0]["cache_control"] = EPHEMERAL
    replayed = apply_patch(marked, patch)
    assert replayed["content"][0] == {**sent["content"][0], "cache_control": EPHEMERAL}
    assert marked["content"][0]["content"] == "long text"  # input untouched


def test_prune_text_keeps_the_newest_lines_when_every_line_has_a_path():
    result = prune_text(pytest_log(4, n=300), max_lines=80)
    lines = result["pruned"].splitlines()
    assert len(lines) <= 80
    assert lines[-1].startswith("========================= 1 failed, 300 passed")


def test_proxy_cli_flags():
    parsed: dict = {}
    original = cli_mod.cmd_proxy
    cli_mod.cmd_proxy = lambda args: parsed.update(vars(args))
    try:
        cli_mod.main(["proxy"])
        assert parsed["prefix_cache"] == 128 and parsed["prefix_ttl"] == 3600.0
        cli_mod.main(["proxy", "--prefix-cache", "0", "--prefix-ttl", "300"])
        assert parsed["prefix_cache"] == 0 and parsed["prefix_ttl"] == 300.0
    finally:
        cli_mod.cmd_proxy = original
