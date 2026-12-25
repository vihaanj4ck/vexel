"""v0.4.2: only shell output is trimmed, offload files are read back whole, and
a repeated result names the call it repeats."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli.core import prune_anthropic, prune_anthropic_tail, prune_chat_tail, prune_messages  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, chain_hashes, conversation_key  # noqa: E402
from vexel_cli.tools import ToolCall, describe, is_shell, references_offload  # noqa: E402

UNTOUCHED = ["Read", "Grep", "WebFetch", "Glob", "mcp__github__get_file", "mcp__shell__bash", "Task", "SomeNewTool"]
SHELLS = ["Bash", "PowerShell"]


def log(seed: int = 1, lines: int = 400) -> str:
    """Large, repetitive, no error lines: every trimming step would fire on it."""
    noise = ["WARNING: asset size limit exceeded for bundle main.js"] * 60
    return "\n".join([f"> build {seed}", *noise, *(f"compiled chunk_{seed}_{i} in {i % 7} ms" for i in range(lines))]) + "\n"


def failing_log() -> str:
    body = [f"tests/test_a.py::test_{i} PASSED" for i in range(900)]
    return "\n".join([*body, "E   AssertionError: assert 3 == 4", "=== 1 failed, 900 passed in 3.0s ==="]) + "\n"


def anthropic(*turns: tuple) -> dict:
    """turns: (tool name, input, output[, is_error])"""
    messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
    for n, (name, args, output, *error) in enumerate(turns, 1):
        messages.append({"role": "assistant", "content": [
            {"type": "tool_use", "id": f"toolu_{n}", "name": name, "input": args}]})
        result = {"type": "tool_result", "tool_use_id": f"toolu_{n}", "content": output}
        if error and error[0]:
            result["is_error"] = True
        messages.append({"role": "user", "content": [result]})
    return {"model": "m", "messages": messages}


def chat(*turns: tuple) -> list[dict]:
    messages: list[dict] = [{"role": "user", "content": "go"}]
    for n, (name, args, output) in enumerate(turns, 1):
        messages.append({"role": "assistant", "content": None, "tool_calls": [
            {"id": f"call_{n}", "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]})
        messages.append({"role": "tool", "tool_call_id": f"call_{n}", "content": output})
    return messages


def sent(result: dict) -> list[str]:
    """Tool result texts, in order, of either route."""
    out = []
    for msg in result["messages"]:
        if msg["role"] == "tool":
            out.append(msg["content"])
        elif isinstance(msg["content"], list):
            out += [b["content"] for b in msg["content"] if b["type"] == "tool_result"]
    return out


# ---- which tools are trimmed ----------------------------------------------


@pytest.mark.parametrize("with_offload", [True, False])
@pytest.mark.parametrize("name", UNTOUCHED)
def test_non_shell_output_is_unchanged_on_both_routes(tmp_path, name, with_offload):
    off = Offloader(tmp_path / "o") if with_offload else None
    args = {"file_path": "build.log"}
    body = anthropic((name, args, log()), (name, args, failing_log(), True))
    for result in (prune_anthropic_tail(body, [], offload=off), prune_anthropic(body, offload=off)):
        assert result["messages"] == body["messages"]
    messages = chat((name, args, log()), (name, args, failing_log()))
    for result in (prune_chat_tail(messages, [], offload=off), prune_messages(messages, offload=off)):
        assert result["messages"] == messages
    assert not (tmp_path / "o").exists()


@pytest.mark.parametrize("name", SHELLS)
def test_shell_output_is_still_trimmed_on_both_routes(tmp_path, name):
    off = Offloader(tmp_path / "o")
    args = {"command": "npm run build"}
    for result in (prune_anthropic_tail(anthropic((name, args, log())), [], offload=off),
                   prune_chat_tail(chat((name, args, log())), [], offload=off)):
        (text,) = sent(result)
        assert len(text) < len(log()) / 3
        assert read_pointer(find_pointers(text)[0]) == log()
    # Without offloading only the marked, near-lossless collapse runs.
    (text,) = sent(prune_anthropic_tail(anthropic((name, args, log())), []))
    assert "[×60]" in text and "chunk_1_399" in text


def test_failing_shell_results_are_trimmed_and_other_tools_errors_are_not(tmp_path):
    off = Offloader(tmp_path / "o")
    body = anthropic(("Bash", {"command": "pytest"}, failing_log(), True), ("Read", {}, failing_log() + "x\n", True))
    shell, read = sent(prune_anthropic_tail(body, [], offload=off))
    assert find_pointers(shell) and read == failing_log() + "x\n"


def test_a_result_whose_call_is_missing_is_not_trimmed(tmp_path):
    body = {"model": "m", "messages": [{"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_gone", "content": log()}]}]}
    assert prune_anthropic_tail(body, [], offload=Offloader(tmp_path / "o"))["messages"] == body["messages"]


def test_parallel_calls_in_one_message_are_told_apart(tmp_path):
    body = {"model": "m", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": [
            {"type": "tool_use", "id": "a", "name": "Read", "input": {"file_path": "x.log"}},
            {"type": "tool_use", "id": "b", "name": "Bash", "input": {"command": "make"}}]},
        {"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": "b", "content": log(2)},
            {"type": "tool_result", "tool_use_id": "a", "content": log(1)}]}]}
    shell, read = sent(prune_anthropic_tail(body, [], offload=Offloader(tmp_path / "o")))
    assert find_pointers(shell) and read == log(1)


def test_shell_names():
    assert all(is_shell(ToolCall(n, None)) for n in ("Bash", "bash", "PowerShell", "run_shell_command", "shell"))
    assert not any(is_shell(ToolCall(n, None)) for n in (*UNTOUCHED, "BashHelper", "ls", ""))
    assert not is_shell(None)


# ---- reading offloaded output back ------------------------------------------

OFFLOAD_READS = [
    ("Read", {"file_path": r"C:\work\.vexel\offload\0123456789ab.txt"}),
    ("Read", {"file_path": "/work/.vexel/offload/0123456789ab.txt", "offset": 10}),
    ("Grep", {"pattern": "FAILED", "path": ".vexel/offload"}),
    ("Bash", {"command": "cat .vexel/offload/0123456789ab.txt"}),
    ("Bash", {"command": "sed -n '1,400p' /c/work/.vexel/offload/0123456789ab.txt"}),
    ("Bash", {"command": "head -500 '.vexel/offload/0123456789ab.txt' | tail -100"}),
    ("Bash", {"command": "cd /srv/custom && tail -n 400 0123456789ab.txt"}),
    ("PowerShell", {"command": r"Get-Content .vexel\offload\0123456789ab.txt -TotalCount 400"}),
    ("PowerShell", {"command": r'gc "C:\\work\\.vexel\\offload\\0123456789ab.txt"'}),
]


@pytest.mark.parametrize("name,args", OFFLOAD_READS)
def test_offload_reads_come_back_whole(tmp_path, name, args):
    off = Offloader(tmp_path / "o")
    # The same text already appeared (trimmed) in turn 1 and is read back twice:
    # neither read may be trimmed, offloaded again or stubbed as a duplicate.
    turns = [("Bash", {"command": "make"}, log()), (name, args, log()), (name, args, log())]
    for result in (prune_anthropic_tail(anthropic(*turns), [], offload=off),
                   prune_chat_tail(chat(*turns), [], offload=off)):
        first, second, third = sent(result)
        assert find_pointers(first) and second == third == log()
        assert [d["reason"] for d in result["decisions"] if d["role"] == "tool"][1:] == ["offload_read"] * 2
    for result in (prune_anthropic(anthropic(*turns), offload=off), prune_messages(chat(*turns), offload=off)):
        assert sent(result)[1:] == [log(), log()]
    failing = prune_anthropic_tail(anthropic((name, args, failing_log(), True)), [], offload=off)
    assert sent(failing) == [failing_log()]


def test_reads_from_a_custom_offload_directory_come_back_whole(tmp_path):
    off = Offloader(tmp_path / "Kept Output")
    command = f'cat "{off.directory}"/*.txt'
    assert sent(prune_anthropic_tail(anthropic(("Bash", {"command": command}, log())), [], offload=off)) == [log()]


def test_references_offload_ignores_unrelated_calls():
    for args in ({"command": "cat build.txt"}, {"command": "git show 0123456789abcdef.txt"}, {"n": 3}, None, "raw"):
        assert not references_offload(ToolCall("Bash", args))
    assert not references_offload(ToolCall("Bash", {"command": "make", "description": "like .vexel/offload"}))
    assert references_offload(ToolCall("run", 'not json: cat .vexel/offload/x.txt'))
    assert not references_offload(None)


# ---- duplicates ------------------------------------------------------------


@pytest.mark.parametrize("with_offload", [True, False])
def test_a_large_duplicate_names_its_source_for_every_tool(tmp_path, with_offload):
    off = Offloader(tmp_path / "o") if with_offload else None
    args = {"file_path": "src/app.py"}
    turns = [("Read", args, log()), ("Read", args, log()), ("mcp__fs__read", {"path": "src/app.py"}, log())]
    stub = "[vexel: duplicate of earlier tool_result {} (Read src/app.py)]"
    for result, source in ((prune_anthropic_tail(anthropic(*turns), [], offload=off), "toolu_1"),
                           (prune_anthropic(anthropic(*turns), offload=off), "toolu_1"),
                           (prune_chat_tail(chat(*turns), [], offload=off), "call_1"),
                           (prune_messages(chat(*turns), offload=off), "call_1")):
        assert sent(result) == [log(), stub.format(source), stub.format(source)]
        assert result["offloaded_blocks"] == 0


def test_a_duplicate_of_a_trimmed_result_also_says_where_the_full_text_is(tmp_path):
    off = Offloader(tmp_path / "o")
    turns = [("Bash", {"command": "make"}, log())] * 2
    cold = prune_anthropic_tail(anthropic(*turns), [], offload=off)
    first, second = sent(cold)
    path = find_pointers(first)[0].rpartition(" -> ")[2].rstrip("]")
    assert second == f"[vexel: duplicate of earlier tool_result toolu_1 (Bash make); full output: {path}]"

    # The same stub comes out when the first result is replayed instead of pruned now.
    tracker = PrefixTracker()
    body = anthropic(*turns)
    body["messages"][-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
    turn_1 = {**body, "messages": copy.deepcopy(body["messages"][:1])}
    turn_1["messages"][0]["content"][0]["cache_control"] = {"type": "ephemeral"}
    turn_2 = {**body, "messages": copy.deepcopy(body["messages"][:3])}
    turn_2["messages"][-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
    for request in (turn_1, turn_2):
        tracker.prune(request, offload=off)
    warm = tracker.prune(body, offload=off)
    assert warm["prefix_replayed"] == 3 and sent(warm) == sent(cold)


def test_stub_label_is_dropped_when_it_would_not_be_worth_it():
    text = "alpha beta gamma delta " * 11  # 44 tokens: just large enough to deduplicate
    args = {"command": "grep -rn 'a.b' src | sort | uniq -c | sort -rn | head -5 && echo done; date"}
    _, second = sent(prune_anthropic_tail(anthropic(("Bash", args, text), ("Bash", args, text)), []))
    assert second == "[vexel: duplicate of earlier tool_result toolu_1]"


def test_describe():
    assert describe(ToolCall("Bash", {"command": "a \n  b"})) == "Bash a b"
    assert describe(ToolCall("Read", {})) == "Read" and describe(None) == ""
    assert len(describe(ToolCall("Bash", {"command": "x" * 500}))) == len("Bash ") + 80


# ---- state written by earlier versions -----------------------------------------


def test_state_saved_by_v041_replays_identically(tmp_path):
    """v0.4.1 trimmed `Read` output and turned duplicates into generic pointers.
    A session it started must keep getting exactly those bytes."""
    args = {"file_path": "build.log"}
    body = anthropic(("Read", args, log()), ("Read", args, log()))
    trimmed = "> build 1\n[... 460 lines omitted ...]\n[Vexel offloaded 3000 tokens -> /p/.vexel/offload/0123456789ab.txt]"
    pointer = "[Vexel offloaded 3000 tokens -> /p/.vexel/offload/0123456789ab.txt]"
    key = conversation_key(body)
    chains = chain_hashes(key, body["messages"])
    patches: dict[str, list] = {chain: [] for chain in chains}
    patches[chains[2]] = [[0, None, trimmed]]
    patches[chains[4]] = [[0, None, pointer]]
    (tmp_path / f"{key}.json").write_text(json.dumps({
        "format": 1, "key": key, "pruner_version": "0.4.1", "created_pruner_version": "0.4.0",
        "offload": "/p/.vexel/offload|min=200", "updated_at": 1_000.0, "patches": patches}), encoding="utf-8")

    grown = anthropic(("Read", args, log()), ("Read", args, log()), ("Read", args, log(2)), ("Read", args, log()))
    grown["messages"][-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
    tracker = PrefixTracker(state_dir=tmp_path, wall_clock=lambda: 2_000.0)
    result = tracker.prune(grown, offload=Offloader(tmp_path / "o"))
    assert result["prefix_source"] == "disk" and result["prefix_replayed"] == 5
    first, second, third, fourth = sent(result)
    assert (first, second) == (trimmed, pointer)
    assert third == log(2)  # new messages follow the new rules
    assert fourth == ("[vexel: duplicate of earlier tool_result toolu_1 (Read build.log); "
                      "full output: /p/.vexel/offload/0123456789ab.txt]")
