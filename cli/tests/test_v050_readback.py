"""v0.5.0: how many tokens agents read back from offloaded originals."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli import cli  # noqa: E402
from vexel_cli.core import _approx_tokens  # noqa: E402
from vexel_cli.launcher import format_receipt  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402

LOG = "".join(f"compiled chunk_{i} in {i % 7} ms\n" for i in range(500))
SIZE = _approx_tokens(LOG)


class Agent:
    """A client that sends its whole history on every turn."""

    def __init__(self, tmp_path: Path, chat: bool = False, **app) -> None:
        self.chat, self.bodies, self.messages, self.n = chat, [], [{"role": "user", "content": "go"}], 0
        off = Offloader(tmp_path / ".vexel" / "offload")
        self.stats = ProxyStats(offload=off)

        def upstream(request):
            self.bodies.append(json.loads(request.content))
            usage = {"prompt_tokens": 9, "completion_tokens": 1} if chat else {
                "input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 9}
            return httpx.Response(200, json={"id": "m", "model": "x", "usage": usage})

        self.http = TestClient(create_app(
            "https://o.test/v1", upstream="https://a.test", offload=off, stats=self.stats, log=lambda line: None,
            client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)), **app))
        self.send()

    def send(self) -> None:
        body = {"model": "x", "messages": self.messages}
        self.http.post("/v1/chat/completions" if self.chat else "/v1/messages",
                       json=body if self.chat else {**body, "cache_control": {"type": "ephemeral"}})

    def tool(self, output, name: str = "Bash", **args) -> None:
        self.n += 1
        call_id = f"t{self.n}"
        if self.chat:
            self.messages += [{"role": "assistant", "content": None, "tool_calls": [
                {"id": call_id, "type": "function", "function": {"name": name, "arguments": json.dumps(args)}}]},
                {"role": "tool", "tool_call_id": call_id, "content": output}]
        else:
            self.messages += [
                {"role": "assistant", "content": [{"type": "tool_use", "id": call_id, "name": name, "input": args}]},
                {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]}]
        self.send()

    def last(self):
        content = self.bodies[-1]["messages"][-1]["content"]
        return content if self.chat else content[0]["content"]

    @property
    def read(self) -> tuple[int, int]:
        vx = self.http.get("/vexel/stats").json()["vexel"]
        return vx["offload_reads"], vx["offload_readback_tokens"]


@pytest.fixture(params=["messages", "messages, stateless", "chat", "chat, stateless"])
def agent(request, tmp_path):
    options = {"prefix_tracker": False} if "stateless" in request.param else {}
    return Agent(tmp_path, request.param.startswith("chat"), **options)


def test_every_way_to_read_back_counts_once(tmp_path):
    agent = Agent(tmp_path)
    agent.tool(LOG, command="make")
    (pointer,) = find_pointers(agent.last())
    path = pointer.rpartition(" -> ")[2].rstrip("]")
    assert agent.read == (0, 0)
    assert "  Offloads   1 file  |  0 read back" in format_receipt(agent.stats.snapshot()).splitlines()

    part = LOG[:3_000]
    expected = 0
    for n, (name, args, output) in enumerate([
        ("Read", {"file_path": path}, LOG),
        ("Bash", {"command": f"cat '{path}'"}, LOG),
        ("Bash", {"command": f"head -50 {path}"}, part),
        ("Bash", {"command": "cat $F"}, LOG),  # names no file: known by its text
        ("BashOutput", {"bash_id": "1"}, LOG + "\n"),
        ("Grep", {"pattern": "x", "path": path}, [{"type": "text", "text": part}, {"type": "text", "text": "end"}]),
    ], 1):
        agent.tool(output, name, **args)
        assert agent.last() == output  # sent whole
        expected += _approx_tokens(output) if isinstance(output, str) else _approx_tokens(part) + _approx_tokens("end")
        for _ in range(3):  # later turns carry it again
            assert agent.read == (n, expected)
            agent.messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
            agent.send()
    agent.tool("removed", command=f"rm {path}")
    agent.tool("ok", command="make again")
    assert agent.read == (6, expected)


@pytest.mark.parametrize("args", [{"command": "cat .vexel/offload/0123456789ab.txt"}, {"command": "cat $F"}])
def test_on_every_route(agent, args):
    agent.tool(LOG, command="make")
    for _ in range(4):  # stateless pruning leaves the latest results alone
        agent.tool("ok", command="true")
    agent.tool(LOG, **args)
    for _ in range(4):
        agent.tool("ok", command="true")
    if not agent.chat and args["command"] == "cat $F" and agent.stats.snapshot()["vexel"]["offload_files"] == 0:
        assert agent.read == (0, 0)  # a breakpoint freezes everything: nothing trimmed, nothing to read back
    else:
        assert agent.read == (1, SIZE)


def test_a_restarted_proxy_does_not_count_the_history_again(tmp_path):
    first = Agent(tmp_path, prefix_tracker=PrefixTracker(state_dir=tmp_path / "s"))
    first.tool(LOG, command="make")
    first.tool(LOG, command="cat $F")
    assert first.read == (1, SIZE)
    again = Agent(tmp_path, prefix_tracker=PrefixTracker(state_dir=tmp_path / "s"))
    again.messages = first.messages
    again.send()
    assert again.bodies[-1]["messages"] == first.bodies[-1]["messages"] and again.read == (0, 0)


def test_the_receipt_and_the_stats_store(tmp_path, monkeypatch, capsys):
    agent = Agent(tmp_path)
    agent.tool(LOG, command="make")
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"proxy": {"sessions": 1, "requests": 5, "offload_reads": 2}}), encoding="utf-8")
    monkeypatch.setattr(cli, "STATS_PATH", path)
    cli.main(["stats"])
    assert ", 2 read back\n" in capsys.readouterr().out  # an older file does not say how many tokens
    agent.tool("word " * 2_800, "Read", file_path=".vexel/offload/0123456789ab.txt")
    tokens = agent.read[1]
    assert f"  Offloads   1 file  |  1 read back (~{tokens / 1000:.1f}k tok)" in format_receipt(
        agent.stats.snapshot()).splitlines()
    assert agent.stats.persist(path) and agent.stats.persist(path)
    proxy = json.loads(path.read_text(encoding="utf-8"))["proxy"]
    assert (proxy["offload_reads"], proxy["offload_readback_tokens"]) == (4, 2 * tokens)
    assert proxy["recent_sessions"][-1]["offload_readback_tokens"] == tokens
    cli.main(["stats"])
    assert f"4 read back (~{2 * tokens / 1000:.1f}k tokens)" in capsys.readouterr().out
