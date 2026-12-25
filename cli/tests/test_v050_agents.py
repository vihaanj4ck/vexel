"""v0.5.0: tokens per agent, and compactions that are not cache breaks."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli import cli, launcher, telemetry  # noqa: E402
from vexel_cli.launcher import format_receipt  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402
from vexel_cli.telemetry import SHARE_COUNTERS, ProxyStats, merge_session  # noqa: E402

NONE = {"decisions": []}
CC = {"type": "ephemeral"}


def history(name: str, turns: int) -> list[dict]:
    out = [{"role": "user", "content": f"{name}: start"}]
    for i in range(turns):
        out += [{"role": "assistant", "content": f"{name} reply {i}"}, {"role": "user", "content": f"{name} ask {i}"}]
    return out


def send(stats, messages, *, agent=None, parent=None, prompt=None, summary=None, after=None, status=200,
         read=0, write=0, out=10, uncached=2, session="s", result=NONE):
    # Header names arrive in whatever case the client writes them.
    headers = {"X-Claude-Code-Session-Id": session, "x-claude-code-agent-id": agent,
               "X-CLAUDE-CODE-PARENT-AGENT-ID": parent, "x-claude-code-prompt-id": prompt,
               "X-Claude-Code-Compaction": summary, "x-claude-code-context-compacted": after}
    return stats.record(
        body={"model": "claude-opus-5-6", "cache_control": CC, "system": "S", "messages": messages}, result=result,
        status=status, usage={"in": uncached, "out": out, "cache_read": read, "cache_write": write},
        headers={k: v for k, v in headers.items() if v is not None})


def receipt(stats) -> list[str]:
    return format_receipt(stats.snapshot()).splitlines()


# ---- who used the tokens --------------------------------------------------------------------


def interleaved() -> ProxyStats:
    """The main thread, two subagents at the same time, and one started by a subagent."""
    stats = ProxyStats()
    cached: dict = {}
    for turn in range(4):
        for agent, parent in ((None, None), ("a1", None), ("a2", None), ("a1.1", "a1")):
            total = 20_000 + 5_000 * turn
            assert send(stats, history(agent or "main", turn), agent=agent, parent=parent, prompt="p1" if turn < 2 else "p2",
                        read=cached.get(agent, 0), write=total - cached.get(agent, 0)) == []
            cached[agent] = total
    return stats


def test_every_agent_has_its_own_numbers():
    snap = interleaved().snapshot()
    agents = snap["agents"]
    assert agents["subagents"]["count"] == 3
    assert {(a["id"], a["parent"]) for a in agents["by_id"]} == {("a1", None), ("a2", None), ("a1.1", "a1")}
    for share in (agents["main"], *agents["by_id"]):
        assert (share["requests"], share["cache_read"], share["cache_write"], share["output"], share["uncached"]) == (
            4, 75_000, 35_000, 40, 8)
        assert share["breaks"] == 0
    for key in SHARE_COUNTERS:
        assert agents["subagents"][key] == sum(a[key] for a in agents["by_id"])
    assert snap["prompts"]["count"] == 2
    assert [(p["id"], p["requests"], p["cache_write"]) for p in snap["prompts"]["recent"]] == [
        ("p2", 8, 40_000), ("p1", 8, 100_000)]


def total_of(snap: dict) -> dict:
    return {"requests": snap["requests"], "cache_read": snap["tokens"]["cache_read"],
            "cache_write": snap["tokens"]["cache_write"], "output": snap["tokens"]["output"],
            "uncached": snap["tokens"]["input"], "breaks": snap["cache_breaks"]["count"],
            "wasted_cache_write": snap["cache_breaks"]["wasted_write_tokens"],
            **{k.removesuffix("_tokens"): snap["vexel"][k] for k in snap["vexel"] if k.startswith("saved_")}}


def test_main_and_subagents_add_up_to_the_session():
    stats = interleaved()
    # A break and savings in one subagent, a failed request in the main thread.
    trimmed = {"decisions": [{"original_tokens": 9_000, "resulting_tokens": 1_000, "message_index": 8, "block_index": 0,
                              "reason": "offloaded"}]}
    assert send(stats, history("a2", 4), agent="a2", read=0, write=40_000, result=trimmed)
    send(stats, history("main", 4), status=529)
    snap = stats.snapshot("s")
    for data in (snap, snap["session"]):
        agents, total = data["agents"], total_of(data)
        assert {k: agents["main"][k] + agents["subagents"][k] for k in SHARE_COUNTERS} == {
            k: total[k] for k in SHARE_COUNTERS}
        a2 = next(a for a in agents["by_id"] if a["id"] == "a2")
        assert a2["breaks"] == agents["subagents"]["breaks"] == 1 and agents["main"]["breaks"] == 0
        assert a2["saved_cache_write"] == 8_000 and a2["wasted_cache_write"] == 35_000


def test_the_receipt_shows_agents_only_when_there_were_some():
    stats = ProxyStats()
    send(stats, history("main", 0), read=820_000, write=45_000, uncached=0)
    alone = receipt(stats)
    assert not any("Agents" in line or "subagent" in line or "Compactions" in line for line in alone)
    assert [line.split()[0] for line in alone] == [
        "--", "Requests", "Usage", "Cache", "Saved", "Offloads", alone[-1]]
    send(stats, history("x", 0), agent="x", read=90_000, write=8_900, uncached=0)
    lines = receipt(stats)
    at = next(i for i, line in enumerate(lines) if "Cache" in line)
    assert lines[at + 1:at + 3] == [
        "  Agents     main (1 req: 820k read, 45k write, 94.8% hit)",
        "             1 subagent (1 req: 90k read, 8.9k write, 91.0% hit)"]
    for i in range(2):
        send(stats, history(f"y{i}", 0), agent=f"y{i}", read=1_000_000, write=50_000, uncached=0)
    assert "             3 subagents (3 req: 2.09M read, 108.9k write, 95.0% hit)" in receipt(stats)


def test_agents_are_told_apart_by_session_and_bounded(monkeypatch):
    monkeypatch.setattr(telemetry, "MAX_AGENTS", 60)
    stats = ProxyStats()
    for i in range(70):
        send(stats, history("x", 0), agent=f"a{i}", session=f"s{i % 2}")
    send(stats, history("x", 0), agent="a69", session="s0")
    snap = stats.snapshot("s1")
    assert snap["agents"]["subagents"]["count"] == 71 and snap["session"]["agents"]["subagents"]["count"] == 35
    assert len(snap["agents"]["by_id"]) == telemetry.MAX_LISTED and len(stats.total.by_agent) == 60


def test_the_proxy_reads_the_headers_and_serves_the_breakdown():
    def upstream(request):
        assert not any(name.startswith("x-claude-code") for name in request.headers)
        return httpx.Response(200, json={"id": "m", "model": "x", "usage": {
            "input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 3, "cache_creation_input_tokens": 4}})

    http = TestClient(create_app(None, upstream="https://a.test", log=lambda line: None,
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(upstream))))
    for extra in ({}, {"X-Claude-Code-Agent-Id": "a", "X-Claude-Code-Parent-Agent-Id": "p"},
                  {"X-Claude-Code-Context-Compacted": "MANUAL"}):
        http.post("/v1/messages", json={"model": "x", "messages": history("m", 1)},
                  headers={"X-Claude-Code-Session-Id": "s", "X-Claude-Code-Prompt-Id": "q", **extra})
    data = http.get("/vexel/stats?session=s").json()
    assert data["session"]["agents"] == data["agents"] and data["agents"]["main"]["requests"] == 2
    assert data["agents"]["by_id"][0]["parent"] == "p" and data["prompts"]["recent"][0]["requests"] == 3
    assert data["compactions"] == {"count": 1, "by_trigger": {"manual": 1}}


# ---- compaction ---------------------------------------------------------------------------------

SUMMARY = {"role": "user", "content": "Summarize the conversation."}


def after_compaction(turns: int) -> list[dict]:
    """The context Claude Code puts first stays the same; everything else is new."""
    return [{"role": "user", "content": "main: start"}, {"role": "assistant", "content": "[summary]"},
            {"role": "user", "content": "go on"}, *history("later", turns)[1:]]


@pytest.mark.parametrize("trigger", ["auto", "manual", "reactive"])
def test_a_compaction_is_not_a_break(trigger):
    stats = ProxyStats()
    send(stats, history("main", 1), write=50_000)
    send(stats, history("main", 2), read=50_000, write=50_000)
    # The summary request reads nothing: other tools, or the cache expired.
    assert send(stats, [*history("main", 2), SUMMARY], summary=trigger, write=100_000) == []
    assert send(stats, after_compaction(0), after=trigger, read=0, write=20_000) == []
    assert send(stats, after_compaction(1), read=20_000, write=1_000) == []
    snap = stats.snapshot()
    assert snap["cache_breaks"]["count"] == 0
    assert snap["compactions"] == {"count": 1, "by_trigger": {trigger: 1}}
    assert f"  Compactions  1 ({trigger})" in receipt(stats)
    # Breaks after it are found again.
    assert "upstream_eviction" in send(stats, after_compaction(2), read=0, write=25_000)[0]


def test_what_was_cached_before_a_compaction_is_forgotten():
    stats = ProxyStats()
    send(stats, history("main", 1), write=50_000)
    send(stats, history("main", 1), agent="a", write=50_000, session="s")
    send(stats, history("other", 1), session="s2", write=50_000)
    held = len(stats.ledger)
    send(stats, after_compaction(0), after="auto", write=20_000)
    assert stats.forensics.branch_count() == 3  # the new history, the subagent, the other session
    assert len(stats.ledger) == held  # the old history's entry made way for the new one
    # Without the header the same request would have been compared with the old history.
    assert stats.snapshot()["cache_breaks"]["count"] == 0


def test_the_header_decides_not_the_shape_of_the_history():
    """The first messages stay the same: without the header this is an ordinary miss."""
    def run(after):
        stats = ProxyStats()
        send(stats, history("main", 0), write=30_000)
        send(stats, history("main", 1), read=30_000, write=30_000)
        return send(stats, after_compaction(0), after=after, read=5_000, write=30_000)

    assert run(None) != [] and run("auto") == []


def test_a_subagent_compacts_on_its_own():
    stats = ProxyStats()
    for agent in (None, "a"):
        send(stats, history("main", 0), agent=agent, write=30_000)
        send(stats, history("main", 1), agent=agent, read=30_000, write=30_000)
    send(stats, [*history("main", 1), SUMMARY], agent="a", summary="auto", read=0, write=60_000)
    assert send(stats, after_compaction(0), agent="a", read=0, write=30_000) == []  # not announced for subagents
    # The main thread's expectations are untouched.
    assert "upstream_eviction" in send(stats, history("main", 2), read=0, write=70_000)[0]
    snap = stats.snapshot()
    assert snap["compactions"]["count"] == 1 and snap["agents"]["main"]["breaks"] == 1


def test_each_compaction_is_counted_once():
    stats = ProxyStats()
    send(stats, [SUMMARY], summary="auto", status=529)  # failed: not a compaction yet
    send(stats, [SUMMARY], summary="auto")
    send(stats, [SUMMARY], summary="auto")  # retried
    send(stats, after_compaction(0), after="auto", status=529)
    assert stats.snapshot()["compactions"]["count"] == 0  # nothing has used the new history yet
    send(stats, after_compaction(0), after="auto")
    assert stats.snapshot()["compactions"]["count"] == 1
    send(stats, after_compaction(1))
    send(stats, after_compaction(3), after="manual", status=500)  # summary written in the background
    send(stats, after_compaction(3))  # retried without the header
    send(stats, after_compaction(3), after="AUTO ")
    send(stats, after_compaction(3), after="")
    send(stats, after_compaction(3), after="surprise")
    assert stats.snapshot()["compactions"] == {"count": 4, "by_trigger": {"auto": 2, "manual": 1, "other": 1}}
    assert "  Compactions  4 (2 auto, 1 manual, 1 other)" in receipt(stats)


def test_an_abandoned_compaction_does_not_hide_the_next():
    stats = ProxyStats()
    send(stats, history("main", 1), write=50_000)
    send(stats, [*history("main", 1), SUMMARY], summary="manual", read=50_000)  # then Esc
    # The old history goes on, and is still expected in the cache.
    assert "upstream_eviction" in send(stats, history("main", 2), read=0, write=60_000)[0]
    assert stats.snapshot()["compactions"]["count"] == 0
    send(stats, [*history("main", 2), SUMMARY], summary="auto", read=60_000)
    assert send(stats, after_compaction(0), after="auto", write=9_000) == []
    assert stats.snapshot()["compactions"] == {"count": 1, "by_trigger": {"auto": 1}}


# ---- the stats store ------------------------------------------------------------------------------


@pytest.mark.parametrize("old", [
    {}, {"sessions": 3, "requests": 40, "cache_read_tokens": 10, "saved_usd": 1.5, "recent_sessions": [{"requests": 4}]},
    {"agents": None, "compactions": 7}, {"agents": {"main": [], "subagents": {"count": "x"}}, "compactions": {"count": None}},
])
def test_older_stats_files_keep_working(tmp_path, capsys, monkeypatch, old):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"proxy": old, "sessions": 2}), encoding="utf-8")
    monkeypatch.setattr(cli, "STATS_PATH", path)
    cli.main(["stats"])
    assert "subagent" not in capsys.readouterr().out
    stats = interleaved()
    send(stats, after_compaction(0), after="auto")
    assert stats.persist(path) and stats.persist(path)
    data = json.loads(path.read_text(encoding="utf-8"))
    proxy = data["proxy"]
    assert data["sessions"] == 2 and proxy["requests"] == 34 + old.get("requests", 0)
    assert proxy["agents"]["subagents"]["count"] == 6 and proxy["agents"]["subagents"]["cache_read"] == 450_000
    assert proxy["agents"]["main"]["requests"] == 10 and "a1" not in json.dumps(proxy)
    assert proxy["compactions"] == {"count": 2, "by_trigger": {"auto": 2}}
    assert proxy.get("saved_usd") == old.get("saved_usd")
    cli.main(["stats"])
    out = capsys.readouterr().out
    assert "6 subagent(s): 24 requests, 450.0k cache read" in out and "Compactions:  2 (2 auto)" in out


def test_a_session_without_subagents_adds_no_agent_lines(tmp_path, capsys, monkeypatch):
    stats = ProxyStats()
    send(stats, history("main", 0))
    proxy: dict = {}
    merge_session(proxy, stats.snapshot(), ended_at=0)
    path = tmp_path / "stats.json"
    path.write_text(json.dumps({"proxy": proxy}), encoding="utf-8")
    monkeypatch.setattr(cli, "STATS_PATH", path)
    cli.main(["stats"])
    out = capsys.readouterr().out
    assert "Agents" not in out and "Compactions" not in out


@pytest.mark.parametrize("own, seen", [(None, "1"), ("0", "0")])
def test_vexel_claude_asks_for_the_hint_headers(tmp_path, monkeypatch, own, seen):
    env_seen = {}
    monkeypatch.setattr(launcher, "find_claude", lambda explicit=None: ["claude"])
    monkeypatch.setattr(launcher, "run_child", lambda cmd, env: env_seen.update(env) or 0)
    if own is None:
        monkeypatch.delenv("CLAUDE_CODE_GATEWAY_HINT_HEADERS", raising=False)
    else:
        monkeypatch.setenv("CLAUDE_CODE_GATEWAY_HINT_HEADERS", own)
    assert launcher.run(["--no-offload", "--prefix-state-dir", str(tmp_path), "--log-file", str(tmp_path / "l.log"),
                         "--quiet-receipt"]) == 0
    assert env_seen["CLAUDE_CODE_GATEWAY_HINT_HEADERS"] == seen
