"""`vexel prune` runs fully offline, including cache-aware message pruning."""

from __future__ import annotations

import io
import json
import socket
import sys
from difflib import SequenceMatcher
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli.cli import main
from vexel_cli.core import prune_messages


@pytest.fixture
def no_network(monkeypatch):
    def refuse(*_a, **_k):
        raise AssertionError("vexel prune attempted a network connection")

    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket.socket, "connect_ex", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)
    monkeypatch.setattr(socket, "getaddrinfo", refuse)


def _listing(n: int) -> str:
    return f"Listing workspace batch {n}. " + f"entry alpha beta gamma delta {n}. " * 30


def _conversation(turns: int) -> list[dict]:
    msgs: list[dict] = [
        {"role": "system", "content": "You are a coding agent. Keep answers short."},
        {"role": "user", "content": "Explore the workspace."},
    ]
    for n in range(turns):
        msgs.append({
            "role": "assistant",
            "content": None,
            "tool_calls": [{"id": f"call_{n}", "type": "function",
                            "function": {"name": "Bash", "arguments": "{}"}}],
        })
        msgs.append({"role": "tool", "tool_call_id": f"call_{n}", "content": _listing(n)})
    return msgs


def _run(argv: list[str], stdin: str, tmp_path: Path) -> str:
    with mock.patch("sys.stdin", io.StringIO(stdin)), \
         mock.patch("sys.stdout", new_callable=io.StringIO) as out, \
         mock.patch("vexel_cli.cli.STATS_PATH", tmp_path / "stats.json"):
        main(argv)
    return out.getvalue()


def test_text_prune_is_offline(no_network, tmp_path):
    out = _run(["prune"], "dup\n" * 50 + "done\n", tmp_path)
    assert out.count("dup") == 1 and "done" in out


def test_message_array_prune_is_offline_and_cache_aware(no_network, tmp_path):
    msgs = _conversation(6)
    # Distinct listings, no offload: nothing may be rewritten (no lossy compression).
    telemetry = json.loads(_run(["prune", "--json", "--epoch-threshold", "100"], json.dumps(msgs), tmp_path))
    assert telemetry["prefix_items"] == 1 and telemetry["prefix_preserved"] is True
    assert telemetry["cache_safe"] is True and telemetry["after_tokens"] == telemetry["before_tokens"]

    # With offload, older listings become pointers: history was rewritten, only the prefix is guaranteed.
    off = ["--offload-dir", str(tmp_path / "off")]
    msgs = [*msgs[:2], *(dict(m, content=m["content"] * 3) if m["role"] == "tool" else m for m in msgs[2:])]
    telemetry = json.loads(_run(["prune", "--json", "--epoch-threshold", "100", *off], json.dumps(msgs), tmp_path))
    assert telemetry["cache_safe"] is False and telemetry["prefix_preserved"] is True
    assert telemetry["after_tokens"] < telemetry["before_tokens"] and telemetry["offloaded_blocks"] > 0

    pruned = json.loads(_run(["prune", "--epoch-threshold", "100", *off], json.dumps(msgs), tmp_path))
    assert pruned[0] == msgs[0]  # immutable prefix, byte-identical
    # Tool protocol intact: every tool_call id still has its tool result.
    call_ids = {c["id"] for m in pruned if m.get("tool_calls") for c in m["tool_calls"]}
    result_ids = {m["tool_call_id"] for m in pruned if m["role"] == "tool"}
    assert call_ids == result_ids
    # The most recent tool result is inside the recency tail: never compressed.
    assert pruned[-1]["content"] == msgs[-1]["content"]


def test_chat_request_body_keeps_its_wrapper(no_network, tmp_path):
    body = {"model": "gpt-x", "stream": True, "messages": _conversation(6)}
    pruned = json.loads(_run(["prune"], json.dumps(body), tmp_path))
    assert pruned["model"] == "gpt-x" and pruned["stream"] is True
    assert isinstance(pruned["messages"], list)


def test_mode_text_forces_text_pruning_of_json(no_network, tmp_path):
    raw = json.dumps([{"role": "user", "content": "hi"}])
    assert _run(["prune", "--mode", "text"], raw, tmp_path) == raw


def test_mode_messages_rejects_plain_text(no_network, tmp_path):
    with mock.patch("sys.stderr", new_callable=io.StringIO), pytest.raises(SystemExit) as exc:
        _run(["prune", "--mode", "messages"], "plain log line\n", tmp_path)
    assert exc.value.code == 2


def test_prefix_byte_stable_across_epoch_compaction():
    history = _conversation(0)
    snapshots = []
    for n in range(10):
        history += _conversation(n + 1)[-2:]
        result = prune_messages(history, epoch_token_threshold=200, recency_tail=4)
        assert result["prefix_preserved"]
        snapshots.append(json.dumps(result["messages"][0], sort_keys=True))
    assert len(set(snapshots)) == 1


def test_duplicate_tool_result_with_call_id_is_stubbed_not_dropped():
    msgs = _conversation(2)
    msgs[-1]["content"] = msgs[3]["content"]  # second tool result duplicates the first
    result = prune_messages(msgs)
    assert len(result["messages"]) == len(msgs)
    assert result["messages"][-1]["content"] == "[vexel: duplicate of earlier tool_result call_0 (Bash)]"
    assert result["decisions"][-1]["reason"] == "duplicate_stubbed"


def test_digit_only_differences_are_never_duplicates():
    def poll(n: int) -> dict:
        return {"role": "tool", "content": (
            f"Polling build job {n}: still queued behind other jobs in the "
            "shared runner pool, waiting for a free slot to open up right now.")}

    decisions = prune_messages([poll(1), poll(2), poll(1)], dedup_min_tokens=0)["decisions"]
    assert [d["action"] for d in decisions] == ["KEEP", "KEEP", "DROP"]  # only the exact repeat
    # Below dedup_min_tokens (default 40) even an exact repeat is kept.
    decisions = prune_messages([poll(1), poll(2), poll(1)])["decisions"]
    assert [d["action"] for d in decisions] == ["KEEP", "KEEP", "KEEP"]


def test_distinct_stack_traces_are_not_collapsed():
    def trace(line: int) -> str:
        return (
            "Running pytest for the payments service integration suite\n"
            "Traceback (most recent call last):\n"
            '  File "src/payments/service.py", line 88, in charge\n'
            "    result = gateway.submit(order)\n"
            f'  File "src/payments/gateway.py", line {line}, in submit\n'
            "    response = self._post(payload)\n"
            "ValueError: amount must be positive\n"
        )

    a, b = trace(140), trace(152)
    assert SequenceMatcher(None, a, b).ratio() >= 0.9
    result = prune_messages([{"role": "tool", "content": a}, {"role": "tool", "content": b}])
    assert [d["action"] for d in result["decisions"]] == ["KEEP", "KEEP"]
