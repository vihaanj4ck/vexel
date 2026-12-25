"""v0.3.2: crash-safe, restart-safe prefix tracking for Anthropic /v1/messages.

Thinking blocks on current models are bound to the exact history before them,
so a message Vexel already sent upstream must be re-sent byte-identical on
every later turn: across proxy restarts, pruner upgrades and offload changes.
History the proxy never saw is forwarded untouched.
"""

from __future__ import annotations

import copy
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli import core  # noqa: E402
from vexel_cli import prefix_cache  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, conversation_key, has_history, strip_cache_control  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402

EPHEMERAL = {"type": "ephemeral"}
UPSTREAM = "https://anthropic.test"
HEADERS = {"x-api-key": "sk-ant-test-0123456789abcdef", "anthropic-version": "2023-06-01"}


def noisy_log(seed: int, unique: int = 200) -> str:
    lines = [f"> build attempt {seed}"]
    lines += ["WARNING: asset size limit exceeded for bundle main.js"] * 40
    lines += [f"compiled module chunk_{seed}_{i} in {i % 7} ms" for i in range(unique)]
    lines += ["ERROR in ./src/app.ts 12:4", "webpack compiled with 1 error"]
    return "\n".join(lines) + "\n"


class Convo:
    """Claude Code-style history with signed thinking blocks; the breakpoint
    moves to the newest block every turn."""

    def __init__(self, first: str = "Fix the build.") -> None:
        self.messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": first}]}]
        self.n = 0
        self.first: dict[str, int] = {}  # output -> the call that first printed it

    def tool(self, output, *, is_error: bool = False) -> None:
        self.n += 1
        tid = f"toolu_{self.n:02d}"
        self.messages.append({"role": "assistant", "content": [
            {"type": "thinking", "thinking": f"plan step {self.n}", "signature": f"sig-{self.n}"},
            {"type": "text", "text": f"Step {self.n}."},
            {"type": "tool_use", "id": tid, "name": "Bash", "input": {
                # a repeated output comes from the same command run again
                "command": f"npm run build #{self.first.setdefault(str(output), self.n)}"}},
        ]})
        result = {"type": "tool_result", "tool_use_id": tid, "content": output}
        if is_error:
            result["is_error"] = True
        self.messages.append({"role": "user", "content": [result]})

    def body(self) -> dict:
        messages = copy.deepcopy(self.messages)
        messages[-1]["content"][-1]["cache_control"] = dict(EPHEMERAL)
        return {"model": "claude-test", "max_tokens": 64, "system": "You are a coding agent.",
                "tools": [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}],
                "messages": messages}


def _bytes(messages: list[dict]) -> str:
    """Serialized form, ignoring the client's moving cache_control marker."""
    return json.dumps(strip_cache_control(messages), sort_keys=True, ensure_ascii=False)


def _tool_text(msg: dict) -> str:
    return next(b for b in msg["content"] if b["type"] == "tool_result")["content"]


def _run_turns(tracker: PrefixTracker, convo: Convo, outputs: list[str], offload=None) -> list[dict]:
    sent: list[dict] = []
    tracker.prune(convo.body(), offload=offload)
    for output in outputs:
        convo.tool(output)
        sent = tracker.prune(convo.body(), offload=offload)["messages"]
    return sent


# ---- (a) restart ------------------------------------------------------------


def test_a_prefix_is_replayed_byte_identical_after_a_simulated_restart(tmp_path):
    state, offload = tmp_path / "state", Offloader(tmp_path / "off")
    convo = Convo()
    before = _run_turns(PrefixTracker(state_dir=state), convo, [noisy_log(1), noisy_log(2)], offload)
    assert find_pointers(_tool_text(before[2]))  # turn 1's log was trimmed + offloaded

    restarted = PrefixTracker(state_dir=state)  # new process: empty memory, same state dir
    assert len(restarted) == 0
    convo.tool(noisy_log(3))
    result = restarted.prune(convo.body(), offload=offload)
    assert result["mode"] == "tail" and result["prefix_source"] == "disk"
    assert result["prefix_replayed"] == len(before)
    assert _bytes(result["messages"][: len(before)]) == _bytes(before)
    assert read_pointer(find_pointers(_tool_text(result["messages"][-1]))[0]) == noisy_log(3)  # new tail pruned


def test_a_restart_through_the_proxy_forwards_identical_bytes(tmp_path):
    state = tmp_path / "state"
    bodies: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        bodies.append(json.loads(request.content))
        return httpx.Response(200, json={"type": "message", "content": [], "usage": {"input_tokens": 1}})

    def proxy() -> TestClient:
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        return TestClient(create_app(None, upstream=UPSTREAM, client=client, log=lambda _l: None,
                                     prefix_tracker=PrefixTracker(state_dir=state)))

    convo = Convo()
    with proxy() as tc:
        tc.post("/v1/messages", json=convo.body(), headers=HEADERS)
        convo.tool(noisy_log(1))
        convo.tool(noisy_log(1))  # exact repeat -> stub
        tc.post("/v1/messages", json=convo.body(), headers=HEADERS)
    first = bodies[-1]["messages"]
    convo.tool("short output")
    with proxy() as tc:
        tc.post("/v1/messages", json=convo.body(), headers=HEADERS)
    assert _bytes(bodies[-1]["messages"][: len(first)]) == _bytes(first)
    assert "duplicate of earlier tool_result toolu_01" in _tool_text(first[-1])


# ---- (b) pruner upgrade -------------------------------------------------------


def test_b_prefix_is_replayed_byte_identical_when_pruner_version_bumps(tmp_path, monkeypatch):
    state, offload = tmp_path / "state", Offloader(tmp_path / "off")
    convo = Convo()
    old = PrefixTracker(state_dir=state, pruner_version="0.3.2")
    before = _run_turns(old, convo, [noisy_log(1), noisy_log(2)], offload)

    # "v9": a different pruner (much more aggressive tail rules) and offloading
    # turned off: the offload fingerprint changes too.
    real_tail = core.prune_anthropic_tail

    def aggressive(body, replay, **kwargs):
        return real_tail(body, replay, **{**kwargs, "tail_min_tokens": 1, "dedup_min_tokens": 1})

    monkeypatch.setattr(prefix_cache, "prune_anthropic_tail", aggressive)
    upgraded = PrefixTracker(state_dir=state, pruner_version="9.0.0")
    convo.tool(noisy_log(1))  # an exact repeat: the new tail is pruned by v9 rules
    result = upgraded.prune(convo.body(), offload=None)

    assert result["mode"] == "tail" and result["recorded_pruner_version"] == "0.3.2"
    assert _bytes(result["messages"][: len(before)]) == _bytes(before)  # old pointers kept verbatim
    assert any(find_pointers(_tool_text(m)) for m in result["messages"][2: len(before): 2])
    # Names the earlier call, and the file that holds its full text because v0.3.2 trimmed it.
    stub = _tool_text(result["messages"][-1])
    assert stub.startswith("[vexel: duplicate of earlier tool_result toolu_01 (Bash npm run build #1); full output: ")
    assert Path(stub.rpartition("full output: ")[2].rstrip("]")).read_bytes().decode() == noisy_log(1)

    record = json.loads((state / f"{conversation_key(convo.body())}.json").read_text(encoding="utf-8"))
    assert record["created_pruner_version"] == "0.3.2" and record["pruner_version"] == "9.0.0"
    assert record["offload"] == "off"

    # ... and v9's own tail is replayed unchanged on the next turn.
    convo.tool("next output")
    again = upgraded.prune(convo.body(), offload=None)
    assert _bytes(again["messages"][: len(result["messages"])]) == _bytes(result["messages"])


# ---- (c) mid-session join ------------------------------------------------------


@pytest.mark.parametrize("with_state", [False, True])
def test_c_mid_session_join_passes_history_through_with_zero_rewrites(tmp_path, with_state):
    convo = Convo()
    convo.tool(noisy_log(1))
    convo.tool(noisy_log(1))  # would be stubbed if pruned retroactively
    convo.tool("Traceback (most recent call last):\n  boom\nKeyError: 'x'\n" * 20, is_error=True)
    tracker = PrefixTracker(state_dir=tmp_path / "state" if with_state else None)
    body = convo.body()
    original = copy.deepcopy(body)
    result = tracker.prune(body, offload=Offloader(tmp_path / "off"))

    assert result["mode"] == "join" and result["joined_messages"] == len(body["messages"])
    assert result["messages"] == body["messages"]  # byte-identical, markers included
    assert json.dumps(result["body"]) == json.dumps(body) and body == original
    assert all(d["action"] == "KEEP" for d in result["decisions"])
    assert result["before_tokens"] == result["after_tokens"]
    assert not (tmp_path / "off").exists()  # nothing offloaded, nothing trimmed

    # The joined history is recorded as sent: next turn replays it raw and prunes only the new tail.
    convo.tool(noisy_log(1))
    nxt = tracker.prune(convo.body())
    assert nxt["mode"] == "tail" and nxt["prefix_replayed"] == len(body["messages"])
    assert _bytes(nxt["messages"][: len(body["messages"])]) == _bytes(body["messages"])
    assert _tool_text(nxt["messages"][-1]) == "[vexel: duplicate of earlier tool_result toolu_01 (Bash npm run build #1)]"


def test_c_join_through_the_proxy_forwards_the_exact_client_bytes():
    seen: list[bytes] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={"type": "message", "content": []})

    convo = Convo()
    convo.tool(noisy_log(1))
    convo.tool(noisy_log(1))
    raw = json.dumps(convo.body(), indent=1).encode()  # unusual formatting survives too
    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    with TestClient(create_app(None, upstream=UPSTREAM, client=client, log=lines.append)) as tc:
        tc.post("/v1/messages", content=raw, headers={**HEADERS, "content-type": "application/json"})
    assert seen == [raw]
    assert "prefix join: 5 msg" in lines[-1]


def test_first_turn_is_new_not_a_join():
    assert not has_history([{"role": "user", "content": "hi"}])
    assert has_history([{"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": "x"}]}])
    assert has_history([{"role": "user", "content": "a"}, {"role": "assistant", "content": "b"}])
    assert PrefixTracker().prune(Convo().body())["mode"] == "new"


# ---- persistence mechanics ------------------------------------------------------


def test_state_files_are_atomic_private_and_hold_only_rewrites(tmp_path):
    state = tmp_path / "state"
    convo = Convo()
    _run_turns(PrefixTracker(state_dir=state), convo, [noisy_log(1), "tiny"], Offloader(tmp_path / "off"))
    files = list(state.iterdir())
    assert [p.suffix for p in files] == [".json"]  # no temp files left behind
    record = json.loads(files[0].read_text(encoding="utf-8"))
    assert record["format"] == prefix_cache.STATE_FORMAT and record["pruner_version"] == core.PRUNER_VERSION
    patches = record["patches"]
    assert len(patches) == 5 and sum(1 for p in patches.values() if p) == 1  # only the trimmed log
    assert "tiny" not in files[0].read_text(encoding="utf-8")
    if os.name == "posix":
        assert (files[0].stat().st_mode & 0o777) == 0o600
        assert (state.stat().st_mode & 0o777) == 0o700


def test_corrupt_or_foreign_state_is_treated_as_unknown(tmp_path):
    state = tmp_path / "state"
    convo = Convo()
    _run_turns(PrefixTracker(state_dir=state), convo, [noisy_log(1)])
    path = next(state.iterdir())
    path.write_text("{not json", encoding="utf-8")
    convo.tool(noisy_log(2))
    body = convo.body()
    result = PrefixTracker(state_dir=state).prune(body)
    assert result["mode"] == "join" and result["messages"] == body["messages"]


def test_expired_state_is_ignored_and_sweep_bounds_the_directory(tmp_path):
    state = tmp_path / "state"
    wall = [1_000_000.0]
    tracker = PrefixTracker(state_dir=state, state_ttl_seconds=100, max_state_files=3, wall_clock=lambda: wall[0])
    for i in range(6):
        _run_turns(tracker, Convo(f"task {i}"), [noisy_log(i)])
    assert len(list(state.glob("*.json"))) == 6
    assert tracker.sweep() == 3 and len(list(state.glob("*.json"))) == 3

    convo = Convo("late")
    _run_turns(tracker, convo, [noisy_log(1)])
    wall[0] += 1000  # past the on-disk TTL
    convo.tool(noisy_log(2))
    assert PrefixTracker(state_dir=state, state_ttl_seconds=100, wall_clock=lambda: wall[0]).prune(
        convo.body())["mode"] == "join"


def test_unwritable_state_dir_warns_once_and_keeps_tracking_in_memory(tmp_path):
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    warnings: list[str] = []
    tracker = PrefixTracker(state_dir=blocker / "state", warn=warnings.append)
    convo = Convo()
    _run_turns(tracker, convo, [noisy_log(1), noisy_log(2)])
    convo.tool("more")
    assert tracker.prune(convo.body())["mode"] == "tail"
    assert len(warnings) == 1 and "cannot save prefix state" in warnings[0]


def test_failed_offload_write_aborts_trimming_for_that_block_only(tmp_path, monkeypatch):
    offload = Offloader(tmp_path / "off", warn=lambda _m: None)

    def boom(*_a, **_k):
        raise RuntimeError("disk vanished")  # not an OSError: still handled

    monkeypatch.setattr(offload, "_write", boom)
    convo = Convo()
    sent = _run_turns(PrefixTracker(), convo, [noisy_log(1)], offload)
    text = _tool_text(sent[-1])
    assert not find_pointers(text) and "lines omitted" not in text
    for i in range(200):
        assert f"compiled module chunk_1_{i} " in text  # nothing lost; only exact repeats collapsed
    assert offload.failed
