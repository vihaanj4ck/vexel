"""v0.4.2: tool-call ids that are reused, read-backs that name no file, what counts
as a read-back, and savings on replies without usage."""

from __future__ import annotations

import copy
import json
import sys
import time
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

pytest.importorskip("httpx")

import httpx  # noqa: E402
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli.core import prune_anthropic, prune_anthropic_tail, prune_chat_tail, prune_messages  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402
from vexel_cli.tools import ToolCall, reads_offload  # noqa: E402

FILE = ".vexel/offload/0123456789ab.txt"


def log(tag: str = "a", lines: int = 400) -> str:
    return "".join(f"plain {tag} line number {i} with several words\n" for i in range(lines))


def anthropic(*turns, ids=None) -> dict:
    messages = [{"role": "user", "content": "go"}]
    for n, (name, args, text, *error) in enumerate(turns):
        call_id = ids[n] if ids else f"toolu_{n}"
        messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": args}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": text,
                                          **({"is_error": True} if error else {})}]}]
    return {"model": "m", "messages": messages}


def chat(*turns, ids=None) -> list[dict]:
    messages: list[dict] = [{"role": "user", "content": "go"}]
    for n, (name, args, text, *_error) in enumerate(turns):
        call_id = ids[n] if ids else f"call_{n}"
        messages += [
            {"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
            {"role": "tool", "tool_call_id": call_id, "content": text}]
    return messages


def results(result: dict) -> list[str]:
    out = []
    for m in result["messages"]:
        if m["role"] == "tool":
            out.append(m["content"])
        elif isinstance(m["content"], list):
            out += [b["content"] for b in m["content"] if b["type"] == "tool_result"]
    return out


def every_route(turns, off, ids=None) -> dict[str, list[str]]:
    return {
        "messages": results(prune_anthropic_tail(anthropic(*turns, ids=ids), [], offload=off)),
        "messages, stateless": results(prune_anthropic(anthropic(*turns, ids=ids), offload=off)),
        "chat": results(prune_chat_tail(chat(*turns, ids=ids), [], offload=off)),
        "chat, stateless": results(prune_messages(chat(*turns, ids=ids), offload=off)),
    }


# ---- #1: ids that are not unique ---------------------------------------------------------


@pytest.mark.parametrize("call_id", ["call_0", ""])
def test_a_reused_id_belongs_to_the_nearest_call_before_the_result(tmp_path, call_id):
    turns = [("bash", {"command": "make"}, log("make")), ("read_file", {"path": "src/app.py"}, log("source")),
             ("bash", {"command": f"cat {FILE}"}, log("kept")), ("bash", {"command": "make all"}, log("all"))]
    for route, sent in every_route(turns, Offloader(tmp_path / "o"), ids=[call_id] * 4).items():
        assert find_pointers(sent[0]) and find_pointers(sent[3]), route  # shell output: trimmed
        assert sent[1:3] == [log("source"), log("kept")], route


@pytest.mark.parametrize("names", [("bash", "read_file"), ("read_file", "bash")])
def test_parallel_calls_that_share_an_id_are_only_trimmed_if_all_are_shell_calls(tmp_path, names):
    def request(names, commands=("make", "ls")):
        calls = [{"id": "", "type": "function", "function": {"name": n, "arguments": json.dumps({"command": c})}}
                 for n, c in zip(names, commands)]
        return [{"role": "user", "content": "go"}, {"role": "assistant", "content": None, "tool_calls": calls},
                *({"role": "tool", "tool_call_id": "", "content": log(t)} for t in "xy")]

    off = Offloader(tmp_path / "o")
    assert results(prune_chat_tail(request(names), [], offload=off)) == [log("x"), log("y")]
    assert all(map(find_pointers, results(prune_chat_tail(request(("bash", "bash")), [], offload=off))))
    either = request(("bash", "bash"), ("make", f"cat {FILE}"))
    assert results(prune_chat_tail(either, [], offload=off)) == [log("x"), log("y")]


def test_a_reused_id_is_replayed_and_counted_correctly(tmp_path):
    off, tracker, stats = Offloader(tmp_path / "o"), PrefixTracker(), ProxyStats()
    turns = [("bash", {"command": "make"}, log()), ("read_file", {"path": FILE}, log()),
             ("read_file", {"path": FILE}, log())]
    history = chat(*turns, ids=["call_0"] * 3)
    for end in (1, 3, 5, 7):
        warm = tracker.prune_chat(copy.deepcopy(history[:end]), offload=off)
        stats.record(body={"messages": warm["messages"]}, result=warm, status=200, usage={"in": 9}, anthropic=False,
                     conversation="c")
    assert warm["messages"] == prune_chat_tail(history, [], offload=off)["messages"]
    assert stats.snapshot()["vexel"]["offload_reads"] == 2


# ---- #3: reading the file without naming it -------------------------------------------------


@pytest.mark.parametrize("name, args", [
    ("Bash", {"command": "cat $F"}), ("Bash", {"command": "cat 01*.txt"}), ("BashOutput", {"bash_id": "1"}),
    ("TaskOutput", {"task_id": "1"}),
])
@pytest.mark.parametrize("ending", ["", "\n\n"])
def test_an_indirect_read_back_is_sent_whole(tmp_path, name, args, ending):
    again = log().rstrip("\n") + ending
    turns = [("Bash", {"command": "make"}, log()), (name, args, again), (name, args, again)]
    for route, sent in every_route(turns, Offloader(tmp_path / "o")).items():
        assert find_pointers(sent[0]) and sent[1:] == [again, again], route


def test_an_indirect_read_back_of_a_failed_command_is_sent_whole(tmp_path):
    failed = log() + "Error: boom\n"
    body = anthropic(("Bash", {"command": "make"}, failed, True), ("Bash", {"command": "cat $F"}, failed))
    first, second = results(prune_anthropic_tail(body, [], offload=Offloader(tmp_path / "o")))
    assert find_pointers(first) and second == failed


def test_the_same_command_run_again_is_still_a_duplicate(tmp_path):
    turns = [("Bash", {"command": "make", "description": "Build"}, log()),
             ("Bash", {"command": "make", "description": "Build it again"}, log())]
    for route, sent in every_route(turns, Offloader(tmp_path / "o")).items():
        assert sent[1].startswith("[vexel: duplicate of earlier tool_result"), route
    turns[1] = ("Bash", {"command": "make -s"}, log())  # nothing was trimmed: nothing to read back
    assert results(prune_anthropic_tail(anthropic(*turns), []))[1].startswith("[vexel: duplicate")


def test_an_indirect_read_back_is_decided_the_same_after_a_restart(tmp_path):
    off, tracker = Offloader(tmp_path / "o"), PrefixTracker()
    for error in ((), (True,)):
        body = anthropic(("Bash", {"command": "make"}, log(), *error), ("Bash", {"command": "cat $F"}, log()))
        for end in (1, 3, 5):
            turn = copy.deepcopy({**body, "messages": body["messages"][:end], "cache_control": {"type": "ephemeral"}})
            warm = tracker.prune(turn, offload=off)
        assert warm["messages"] == prune_anthropic_tail(body, [], offload=off)["messages"]
        assert results(warm)[1] == log()


# ---- #2: what counts as a read-back ------------------------------------------------------------

READS = [
    ("Read", {"file_path": f"C:\\w\\{FILE}".replace("/", "\\")}), ("read_file", {"path": FILE}),
    ("Grep", {"pattern": "FAILED", "path": ".vexel/offload"}), ("mcp__fs__read_files", {"paths": ["a.py", FILE]}),
    *(("Bash", {"command": c}) for c in (
        f"cat {FILE}", f"cat '{FILE}' | grep x", f"sudo /bin/cat {FILE}", f"cat < {FILE}", f"grep -n FAILED {FILE}",
        f"grep -A 5 -e FAILED {FILE}", f"sed -n '1,50p' {FILE}", f"awk -F , '{{print $1}}' {FILE}",
        "cd .vexel/offload && tail -5 *.txt", "ls .vexel/offload | xargs cat", f"echo {FILE} | xargs cat",
        "ls -t .vexel/offload/*.txt | head -1 | xargs -I{} cat {}", "find .vexel/offload -name '*.txt' -exec cat {} +",
        "find .vexel/offload -type f -exec grep -n FAILED {} \\;", "find .vexel/offload -type f -print0 | xargs -0 grep x",
        'for f in .vexel/offload/*; do cat "$f"; done', f'F={FILE}; head -n 50 "$F"', f"out=$(cat {FILE})",
        f'echo "$(head -5 {FILE})"', f"bash -lc 'cat {FILE}'", f"test -f {FILE} && cat {FILE}",
        f"python -c \"print(open('{FILE}').read())\"", f"make 2>&1 >/dev/null; cat \\\n  {FILE}")),
    *(("PowerShell", {"command": c}) for c in (
        r"Get-Content .vexel\offload\0123456789ab.txt -Tail 5", r"$t = gc '.vexel\offload\0123456789ab.txt'",
        r"$f = '.vexel\offload\0123456789ab.txt'; Get-Content $f", r"Get-ChildItem .vexel\offload | Get-Content",
        r"gci .vexel\offload | ForEach-Object { Get-Content $_ }",
        r"Select-String -Path .vexel\offload\*.txt -Pattern FAILED")),
    ("shell", {"command": ["bash", "-lc", f"cat {FILE}"]}), ("shell", {"command": ["cat", FILE]}),
    ("run", f"not json: ; cat {FILE}"),
]
MENTIONS = [
    ("Grep", {"pattern": ".vexel/offload", "path": "src"}), ("Glob", {"pattern": ".vexel/offload/*"}),
    ("Agent", {"prompt": f"Trimmed logs are in {FILE}"}), ("Task", {"prompt": "Never read .vexel/offload"}),
    ("TodoWrite", {"todos": [{"content": "document .vexel/offload"}]}), ("WebSearch", {"query": ".vexel/offload"}),
    ("Write", {"file_path": FILE, "content": "x"}), ("Edit", {"file_path": "a.md", "new_string": FILE}),
    ("mcp__fs__write_file", {"path": FILE}), ("mcp__fs__list_directory", {"path": ".vexel/offload"}),
    *(("Bash", {"command": c}) for c in (
        "grep -rn '.vexel/offload' src/", "grep -rnA 5 '.vexel/offload' src/", "rg -e .vexel/offload src",
        "sed -i 's#.vexel/offload#x#' README.md", 'git commit -m "docs\n\ncat .vexel/offload is how to read it"',
        "git commit -m \"$(cat <<'EOF'\nExplain .vexel/offload\n\ncat .vexel/offload/0123456789ab.txt\nEOF\n)\"",
        "cat >> .gitignore <<'EOF'\n.vexel/offload/\nEOF", "cat <<EOF > notes.md\ncat .vexel/offload/x\nEOF",
        "printf '.vexel/offload\\n' >> .gitignore", "gh pr create --body 'cat .vexel/offload/x.txt; done'",
        "ls .vexel/offload", "ls .vexel/offload | wc -l", "ls .vexel/offload | cat", "ls .vexel/offload; cat a.txt",
        "ls .vexel/offload | xargs rm", "find .vexel/offload -exec rm {} +", "find src -exec grep .vexel/offload {} +",
        f"rm -f {FILE} && cat build.log", f"cat build.log > {FILE}", f"cp {FILE} x.txt", "make  # cat .vexel/offload",
        "cd .vexel/offload && cat ../../README.md", "cd .vexel/offload; cd ../..; cat a.txt",
        "python build.py --exclude .vexel/offload")),
    ("PowerShell", {"command": "git commit -m @'\ncat .vexel/offload/x.txt\n'@"}),
    ("PowerShell", {"command": r"Select-String -Pattern '.vexel\offload' -Path src\*.py"}),
]


@pytest.mark.parametrize("name, args", READS)
def test_reads(name, args):
    assert reads_offload(ToolCall(name, args)) is True


@pytest.mark.parametrize("name, args", MENTIONS)
def test_mentions_are_not_reads(name, args):
    assert reads_offload(ToolCall(name, args)) is False


@pytest.mark.parametrize("unit", ['\\"', "\"'", "<<A\n", "<<A ", "@'\n", "$(", "$(a)", "cat $a;", "a=b ", "bash -c 'x' ", " "])
def test_no_command_line_stalls_the_proxy(unit):
    call = ToolCall("Bash", {"command": "ls .vexel/offload " + unit * (20_000 // len(unit))})
    best = float("inf")
    for _ in range(3):  # the best of three, so a busy machine cannot fail this
        start = time.perf_counter()
        assert reads_offload(call) is False
        best = min(best, time.perf_counter() - start)
    assert best < 0.5


# ---- #4: replies without usage --------------------------------------------------------------------


@pytest.mark.parametrize("status, stream", [(200, True), (200, False), (500, True)])
def test_a_chat_reply_without_usage_still_credits_what_was_trimmed(tmp_path, status, stream):
    def upstream(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=b'data: {"choices": []}\n\ndata: [DONE]\n\n' if stream else b'{"id": "x"}')

    off = Offloader(tmp_path / "o")
    stats = ProxyStats(offload=off)
    app = create_app("http://up.test/v1", offload=off, stats=stats, log=lambda _line: None,
                     client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)))
    history = chat(("bash", {"command": "make"}, log()))
    with TestClient(app) as client:
        client.post("/v1/chat/completions", json={"model": "m", "stream": stream, "messages": history[:1]})
        for _ in range(2):  # trimmed now, then replayed: each prompt sent without it counts
            client.post("/v1/chat/completions", json={"model": "m", "stream": stream, "messages": history})
    snap = stats.snapshot()
    pruned = snap["vexel"]["tokens_pruned"]
    assert pruned > 1_000 and not any(snap["tokens"].values())
    assert snap["vexel"]["saved_uncached_in_tokens"] == (2 * pruned if status == 200 else 0)
    assert snap["vexel"]["saved_cache_read_tokens"] == snap["vexel"]["saved_cache_write_tokens"] == 0


def test_a_messages_reply_without_usage_is_not_credited():
    result = {"decisions": [{"original_tokens": 900, "resulting_tokens": 100}]}
    stats = ProxyStats()
    stats.record(body={"model": "m", "messages": [{"role": "user", "content": "x"}]}, result=result, status=200, usage=None)
    assert stats.snapshot()["vexel"]["saved_uncached_in_tokens"] == 0
