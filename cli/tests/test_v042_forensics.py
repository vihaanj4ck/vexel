"""v0.4.2: cache-break forensics without false breaks: branches, rewinds, message
forms, request settings, and TTL attribution by real idle time."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

from vexel_cli.forensics import (  # noqa: E402
    MAX_BRANCHES, CacheForensics, cause_label, fingerprint, format_break,
)
from vexel_cli.telemetry import ProxyStats  # noqa: E402
from vexel_cli.usage import normalize_usage  # noqa: E402

BASE = 20_000  # tools + system
PER_MESSAGE = 2_000


def user(text: str, *, form: str = "blocks") -> dict:
    return {"role": "user", "content": text if form == "string" else [{"type": "text", "text": text}]}


def reply(text: str) -> dict:
    return {"role": "assistant", "content": [{"type": "text", "text": text}]}


def thread(n: int, tag: str = "main") -> list[dict]:
    """1 + 2n messages: a prompt, then n (reply, prompt) pairs."""
    out = [user("Fix the parser.")]
    for i in range(n):
        out += [reply(f"{tag} step {i}"), user(f"{tag} ok {i}")]
    return out


class Line:
    """Requests against a simulated cache: per settings, prefixes that expire."""

    def __init__(self, **options) -> None:
        self.now = 1_000.0
        self.f = CacheForensics(clock=lambda: self.now, **options)
        self.cache: dict[str, float] = {}
        self.events: list = []

    def send(self, messages: list[dict], *, ttl: str | None = None, headers: dict | None = None,
             agent: str | None = None, session: str | None = "s", salt: str = "", **settings):
        body = {"model": "claude-opus-5-6", "system": "You are Claude Code.", "tools": [{"name": "Bash"}],
                "output_config": {"effort": "high"}, **settings, "messages": copy.deepcopy(messages)}
        marker = {"type": "ephemeral", **({"ttl": ttl} if ttl else {})}
        last = body["messages"][-1]
        if isinstance(last["content"], str):
            last["content"] = [{"type": "text", "text": last["content"]}]
        last["content"][-1]["cache_control"] = marker
        chains = fingerprint({"messages": messages}).messages
        scope = salt + json.dumps([body["model"], body["system"], body["tools"], settings], sort_keys=True)
        life = 3600 if ttl == "1h" else 300
        read = 0
        for i, chain in enumerate(chains, 1):
            at = self.cache.get(scope + chain)
            if at is not None and self.now - at <= life:
                read = BASE + i * PER_MESSAGE
                hit = scope + chain
        if read:
            self.cache[hit] = self.now
        self.cache[scope + chains[-1]] = self.now
        total = BASE + len(chains) * PER_MESSAGE
        event = self.f.observe(body, normalize_usage({
            "input_tokens": 3, "cache_read_input_tokens": read, "cache_creation_input_tokens": total - read}),
            headers=headers, session=session, agent=agent)
        if event is not None:
            self.events.append(event)
        self.now += 5
        return event


@pytest.fixture(params=["s", None], ids=["session id", "no session id"])
def line(request):
    out = Line()
    out.session = request.param
    send = out.send
    out.send = lambda messages, **kw: send(messages, **{"session": request.param, **kw})
    return out


# ---- branches ------------------------------------------------------------------------


def test_interleaved_forks_never_look_like_breaks(line):
    """The main thread and three forks of it take turns, each at its own pace."""
    trunk = thread(6)
    for n in range(1, 7):
        line.send(trunk[: 1 + 2 * n])
    forks = {name: list(trunk) for name in ("main", "a", "b", "c")}
    for step in range(12):
        for name, messages in forks.items():
            if name == "c" and step % 3:
                continue
            messages += [reply(f"{name} {step}"), user(f"{name} go {step}")]
            line.send(messages)
    assert line.events == []


def test_a_real_break_on_one_fork_is_reported_with_that_forks_tokens(line):
    trunk = thread(5)
    line.send(trunk)
    a, b = trunk + thread(3, "a")[1:], trunk + thread(8, "b")[1:]
    line.send(a)
    line.send(b)
    line.cache.clear()
    event = line.send(a + [reply("x"), user("y")])
    assert event.cause == "upstream_eviction" and event.missed_tokens == BASE + len(a) * PER_MESSAGE
    assert event.rewritten_tokens == event.missed_tokens


def test_agents_are_tracked_separately():
    line = Line()
    line.send(thread(4), agent=None)
    line.send(thread(5), agent=None)
    # The same opening messages from a subagent with a cache of its own.
    assert line.send(thread(4), agent="agent-1", salt="x") is None
    assert line.send(thread(5), agent="agent-1", salt="x") is None
    assert line.send(thread(6), agent=None) is None and line.events == []


def test_side_requests_in_a_session_are_not_breaks():
    line = Line()
    for n in range(1, 5):
        line.send(thread(n))
        line.send([user(f"Write a title for: {n}")], model="claude-haiku-5-5", system="Titles.")
        line.send([user(f"Summarize {n}"), reply("ok"), user("shorter")], model="claude-haiku-5-5", tools=[])
    assert line.events == []


def test_interleaved_requests_with_other_settings_keep_their_own_line(line):
    line.send(thread(3))
    line.send(thread(3) + [user("side")], system="Answer a side question.")
    before = len(line.events)
    for n in range(4, 9):
        line.send(thread(n))
        line.send(thread(n) + [user("side")], system="Answer a side question.")
    assert len(line.events) == before


# ---- rewinds and edits ---------------------------------------------------------------------


def test_rewind_and_new_prompt_is_not_an_edit(line):
    for n in range(1, 6):
        line.send(thread(n))
    rewound = thread(3)[:-1] + [user("Actually, do it differently.")]
    assert line.send(rewound) is None
    assert line.send(rewound + [reply("sure"), user("thanks")]) is None
    assert line.send(thread(2)) is None  # back to an earlier point, nothing new typed
    assert line.send(thread(5) + [reply("z"), user("and back to the old thread")]) is None


def test_another_reply_to_the_same_prompt_is_not_an_edit(line):
    line.send(thread(2))
    line.send(thread(3))
    line.send(thread(2))  # the same prompt retried ...
    assert line.send(thread(2) + [reply("a different answer"), user("ok")]) is None


def test_rewind_past_the_ttl_names_the_ttl_not_an_edit(line):
    for n in range(1, 9):
        line.send(thread(n))
        line.now += 100
    event = line.send(thread(1)[:-1] + [user("start over")])
    assert event is None or event.cause == "ttl_expired"
    event = line.send(thread(3)[:-1] + [user("another way")])
    assert event.cause == "ttl_expired" and event.idle_seconds > 300


@pytest.mark.parametrize("index", [1, 2, 4])
def test_a_message_changed_in_place_is_an_edit(line, index):
    line.send(thread(3))
    line.send(thread(4))
    messages = thread(5)
    messages[index] = {**messages[index], "content": [{"type": "text", "text": "[old tool result cleared]"}]}
    event = line.send(messages)
    assert event.cause == f"message_edited_at_{index}" and event.message_index == index
    assert event.missed_tokens == BASE + 9 * PER_MESSAGE and cause_label(event.cause) == "edit"


def test_the_newest_message_changed_after_it_was_answered_is_an_edit(line):
    line.send(thread(2))
    messages = thread(3)
    messages[4] = user("main ok 1, plus a reminder that was not there")
    assert line.send(messages).cause == "message_edited_at_4"


def test_a_changed_first_message_is_reported(line):
    line.send(thread(3))
    messages = thread(4)
    messages[0] = user("Fix the parser. <reminder>CLAUDE.md changed</reminder>")
    event = line.send(messages)
    assert event.cause == "message_edited_at_0" and event.missed_tokens == BASE + 7 * PER_MESSAGE
    assert line.send(messages + [reply("a"), user("b")]) is None


def test_compaction_starts_a_new_line():
    line = Line()
    for n in range(1, 6):
        line.send(thread(n))
    line.send([user("This session is being continued. Summary: ...")])
    line.send([user("This session is being continued. Summary: ..."), reply("ok"), user("go on")])
    assert line.events == []


# ---- string and block forms ------------------------------------------------------------------


def test_string_and_block_forms_are_the_same_message(line):
    """Claude Code sends its environment message as blocks on turn 1 (it carries the
    breakpoint) and as a string from turn 2 on."""
    opening = [user("Fix the parser."), user("<env>cwd: /work</env>")]
    line.send(opening)
    later = [user("Fix the parser.", form="string"), user("<env>cwd: /work</env>", form="string"), reply("a"), user("b")]
    assert line.send(later) is None
    line.cache.clear()
    assert line.send(later + [reply("c"), user("d")]).cause == "upstream_eviction"  # and not message_edited_at_1


def test_tool_result_and_system_forms_are_normalized():
    def body(as_text: bool) -> dict:
        def form(text):
            return text if as_text else [{"type": "text", "text": text}]
        return {"system": form("s"), "messages": [
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t", "content": form("out")}]}]}

    a, b = fingerprint(body(True)), fingerprint(body(False))
    assert a.messages == b.messages and a.settings == b.settings


# ---- request settings ------------------------------------------------------------------------


@pytest.mark.parametrize("change, cause", [
    ({"model": "claude-sonnet-5-6"}, "model_changed"),
    ({"tools": [{"name": "Bash"}, {"name": "mcp__db__query"}]}, "tools_changed"),
    ({"system": "You are Claude Code. CLAUDE.md: use tabs."}, "system_changed"),
    ({"speed": "fast"}, "speed_changed"),
    ({"tool_choice": {"type": "none"}}, "tool_choice_changed"),
    ({"thinking": {"type": "disabled"}}, "thinking_changed"),
    ({"output_config": {"effort": "low"}}, "effort_changed"),
    ({"context_management": {"edits": [{"type": "clear_tool_uses_20250919"}]}}, "params_changed"),
])
def test_each_changed_setting_is_named(line, change, cause):
    line.send(thread(2))
    line.send(thread(3))
    event = line.send(thread(4), **change)
    assert event.cause == cause and event.changed == [cause.removesuffix("_changed")]
    assert event.missed_tokens == event.rewritten_tokens == BASE + 7 * PER_MESSAGE
    assert f"{BASE / 1000 + 14:.1f}k wasted cache-write tokens | cause={cause}" in format_break(event)
    assert line.send(thread(5), **change) is None  # the new setting is the baseline now


def test_beta_header_and_ttl_changes_are_named_only_when_the_cache_missed(line):
    old, new = {"anthropic-beta": "a-1,b-2"}, {"anthropic-beta": "a-1,b-2,c-3"}
    line.send(thread(2), headers=old)
    assert line.send(thread(3), headers={"anthropic-beta": "b-2, a-1"}) is None  # same set, other order
    assert line.send(thread(4), headers=new) is None  # changed, but everything was read back
    line.cache.clear()
    assert line.send(thread(5), headers=old).cause == "beta_header_changed"
    line.cache.clear()
    assert line.send(thread(6), headers=old, ttl="1h").cause == "cache_ttl_changed"


def test_several_changes_at_once_name_the_most_invalidating_first(line):
    line.send(thread(3))
    event = line.send(thread(4), output_config={"effort": "low"}, model="claude-sonnet-5-6")
    assert event.cause == "model_changed" and event.changed == ["model", "effort"]
    assert "(also changed: effort)" in format_break(event)


def test_switching_a_setting_back_costs_what_was_added_meanwhile(line):
    low = {"output_config": {"effort": "low"}}
    line.send(thread(3))
    assert line.send(thread(4), **low).cause == "effort_changed"
    assert line.send(thread(5)) is None  # one turn later the old entry is still there
    line.send(thread(6), **low)
    for n in range(7, 30):
        assert line.send(thread(n), **low) is None
    assert line.send(thread(30)).cause == "effort_changed"  # nearly everything is written again


def test_same_opening_prompt_on_another_model_is_a_new_conversation():
    line = Line()
    for model in ("claude-opus-5-6", "claude-sonnet-5-6"):
        for n in range(4):
            assert line.send(thread(n), session=None, model=model) is None


def test_thinking_display_is_not_a_change():
    a = fingerprint({"messages": [], "thinking": {"type": "adaptive"}})
    assert a == fingerprint({"messages": [], "thinking": {"type": "adaptive", "display": "omitted"}})


# ---- TTL ---------------------------------------------------------------------------------------


@pytest.mark.parametrize("ttl, idle, cause", [
    (None, 200, "upstream_eviction"), (None, 400, "ttl_expired"),
    ("1h", 400, "upstream_eviction"), ("1h", 3000, "upstream_eviction"), ("1h", 4000, "ttl_expired"),
])
def test_ttl_is_blamed_only_when_the_idle_time_exceeds_it(line, ttl, idle, cause):
    line.send(thread(2), ttl=ttl)
    line.send(thread(3), ttl=ttl)
    line.now += idle
    line.cache.clear()
    event = line.send(thread(4), ttl=ttl)
    assert event.cause == cause and event.idle_seconds == pytest.approx(idle + 5)
    assert ("TTL)" in format_break(event)) is (cause == "ttl_expired")


def test_an_expired_entry_is_the_cause_even_if_a_setting_changed_too(line):
    line.send(thread(3))
    line.now += 1_000
    event = line.send(thread(4), output_config={"effort": "low"})
    assert event.cause == "ttl_expired" and event.changed == ["effort"]


def test_ttl_runs_from_the_start_of_a_request():
    f = CacheForensics(clock=lambda: 9_999.0)

    def body(n):
        messages = thread(n)
        messages[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
        return {"model": "m", "messages": messages}

    f.observe(body(2), {"cache_read": 0, "cache_write": 50_000, "input": 0}, started=100.0)
    event = f.observe(body(3), {"cache_read": 0, "cache_write": 54_000, "input": 0}, started=420.0)
    assert event.cause == "ttl_expired" and event.idle_seconds == 320


def test_a_fork_keeps_the_shared_entry_alive(line):
    line.send(thread(3))
    for n in range(1, 8):  # a fork that reads the shared prefix every 100 s
        line.now += 100
        line.send(thread(3)[:-1] + [user("ok 2")] if n == 0 else thread(3) + [user(f"fork {n}")])
    line.cache.clear()
    event = line.send(thread(4))
    assert event.cause == "upstream_eviction" and event.idle_seconds < 300


# ---- bounds ---------------------------------------------------------------------------------------


def test_branches_and_conversations_are_bounded():
    line = Line(max_sessions=3)
    trunk = thread(4)
    line.send(trunk)
    for i in range(200):
        line.send(trunk + [reply(f"fork {i}"), user("go")])
        line.send(trunk)  # still in use, so never the one that is dropped
    assert MAX_BRANCHES == 32 and line.f.branch_count() == MAX_BRANCHES
    assert line.events == []
    for i in range(20):
        line.send([user(f"conversation {i}")], session=None)
        line.send([user(f"c{i}"), reply("a"), user("b")], session=None)
    assert len(line.f) == 3 and len(line.f._aliases) <= 12


def test_a_long_session_stays_one_branch():
    line = Line()
    for n in range(300):
        line.send(thread(n))
    assert line.f.branch_count() == 1 and line.events == []


# ---- through the stats ------------------------------------------------------------------------------


def test_stats_pass_headers_and_report_wasted_write_tokens():
    stats = ProxyStats()

    def record(n: int, read: int, write: int, beta: str, agent: str | None = None) -> list[str]:
        messages = thread(n)
        messages[-1]["content"][0]["cache_control"] = {"type": "ephemeral"}
        headers = {"anthropic-beta": beta, "x-claude-code-session-id": "sid-1"}
        if agent:
            headers["x-claude-code-agent-id"] = agent
        return stats.record(body={"model": "claude-opus-6-0", "messages": messages}, result={}, status=200, headers=headers,
                            usage={"in": 1, "out": 1, "cache_read": read, "cache_write": write}, started=1_000.0 + n)

    assert record(2, 0, 50_000, "x") == []
    assert record(3, 0, 50_000, "x", agent="sub") == []
    (line,) = record(3, 0, 54_000, "y")
    assert line.startswith("CACHE BREAK: 50.0k wasted cache-write tokens | cause=beta_header_changed")
    breaks = stats.snapshot("sid-1")["session"]["cache_breaks"]
    assert breaks["wasted_write_tokens"] == 50_000 and breaks["by_cause"]["beta_header_changed"]["count"] == 1
