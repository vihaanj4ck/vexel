"""v0.4.2: exact token usage, per-prompt forward savings, offload read-backs, and
stats files written by versions that still counted dollars."""

from __future__ import annotations

import importlib.util
import io
import json
import re
import sys
import warnings
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

import vexel_cli  # noqa: E402
from vexel_cli import cli as cli_mod  # noqa: E402
from vexel_cli.core import _approx_tokens  # noqa: E402
from vexel_cli.launcher import format_receipt  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402
from vexel_cli.savings import SavingsLedger  # noqa: E402
from vexel_cli.statusline import render  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402
from vexel_cli.tools import ToolCall, reads_offload  # noqa: E402

SYSTEM_TOKENS = 20_000


def noisy(seed: int, lines: int = 500) -> str:
    return "".join(f"compiled chunk_{seed}_{i} in {i % 7} ms\n" for i in range(lines))


class Anthropic:
    """A fake upstream with a real prefix cache: it remembers every prompt it was
    sent up to its last breakpoint and reports reads / writes accordingly."""

    def __init__(self) -> None:
        self.cache: list[tuple[str, int]] = []
        self.bodies: list[dict] = []
        self.status = 200
        self.caching = True

    @staticmethod
    def _key(messages: list[dict]) -> str:
        return re.sub(r', "cache_control": \{[^}]*\}', "", json.dumps(messages))[1:-1]

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.bodies.append(body)
        if self.status != 200:
            return httpx.Response(self.status, json={"type": "error"})
        prompt = self._key(body["messages"])
        size = SYSTEM_TOKENS + _approx_tokens(prompt)
        if not self.caching:
            usage = {"input_tokens": size, "output_tokens": 10}
        else:
            read = max((n for key, n in self.cache if prompt.startswith(key)), default=0)
            self.cache.append((prompt, size))
            usage = {"input_tokens": 2, "output_tokens": 10, "cache_read_input_tokens": read,
                     "cache_creation_input_tokens": size - read}
        return httpx.Response(200, json={"model": body["model"], "content": [], "usage": usage})


class Session:
    """Claude Code talking to a real proxy app in front of the fake upstream."""

    def __init__(self, tmp_path: Path, **app_options) -> None:
        self.upstream = Anthropic()
        self.stats = ProxyStats(offload=(off := Offloader(tmp_path / "off")))
        self.lines: list[str] = []
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.upstream.handler))
        self.http = TestClient(create_app("https://oai.test/v1", upstream="https://a.test", client=client, offload=off,
                                          stats=self.stats, log=self.lines.append, **app_options))
        self.model = "claude-opus-5-6"
        self.messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "go"}]}]
        self.n = 0

    def tool(self, output: str, name: str = "Bash", **args) -> None:
        self.n += 1
        self.messages += [
            {"role": "assistant", "content": [{"type": "tool_use", "id": f"t{self.n}", "name": name,
                                               "input": args or {"command": f"make step{self.n}"}}]},
            {"role": "user", "content": [{"type": "tool_result", "tool_use_id": f"t{self.n}", "content": output}]}]

    def send(self, messages: list[dict] | None = None, *, cached: bool = True) -> dict[str, int]:
        """One request; returns what it added to each saved bucket."""
        before = self.saved()
        messages = json.loads(json.dumps(messages or self.messages))
        if cached:
            messages[-1]["content"][-1]["cache_control"] = {"type": "ephemeral"}
        self.http.post("/v1/messages", json={"model": self.model, "max_tokens": 5, "messages": messages})
        after = self.saved()
        return {k: after[k] - before[k] for k in after if after[k] != before[k]}

    def saved(self) -> dict[str, int]:
        vx = self.stats.snapshot()["vexel"]
        return {k: vx[f"saved_{k}_tokens"] for k in ("cache_write", "cache_read", "uncached_in")}

    def trimmed(self, index: int, raw: str) -> int:
        """Tokens the last forwarded request saved on tool result `index`."""
        results = [b["content"] for m in self.upstream.bodies[-1]["messages"] if isinstance(m["content"], list)
                   for b in m["content"] if b["type"] == "tool_result"]
        return _approx_tokens(raw) - _approx_tokens(results[index])


@pytest.fixture
def session(tmp_path):
    return Session(tmp_path)


# ---- (a) - (e): forward accounting ----------------------------------------------


def test_a_single_turn_trim_is_a_cache_write_saving_only(session):
    session.send()
    session.tool(noisy(1))
    credited = session.send()
    size = session.trimmed(0, noisy(1))
    assert size > 1_000 and credited == {"cache_write": size}


def test_b_each_later_prompt_adds_a_cache_read_saving(session):
    session.send()
    session.tool(noisy(1))
    first = session.send()["cache_write"]
    for _ in range(3):
        session.tool("short output")
        assert session.send() == {"cache_read": first}
    # A second trimmed block: written now, while the first is read.
    session.tool(noisy(2))
    both = session.send()
    second = session.trimmed(4, noisy(2))
    assert both == {"cache_read": first, "cache_write": second}
    session.tool("done")
    assert session.send() == {"cache_read": first + second}
    # Nothing beyond the prompts actually sent.
    assert session.saved() == {"cache_write": first + second, "cache_read": 5 * first + second, "uncached_in": 0}


def test_c_a_cache_break_credits_a_write_again_then_reads_resume(session):
    session.send()
    session.tool(noisy(1))
    size = session.send()["cache_write"]
    session.tool("x")
    assert session.send() == {"cache_read": size}
    session.upstream.cache.clear()  # expired
    session.tool("y")
    assert session.send() == {"cache_write": size}
    session.tool("z")
    assert session.send() == {"cache_read": size}


def test_c_a_hit_on_the_system_prompt_alone_is_not_a_read_of_the_messages(session):
    """After an effort change (or a 5-minute expiry under a 1-hour system
    breakpoint) `cache_read` is large but the messages were rewritten."""
    session.send()
    session.tool(noisy(1))
    size = session.send()["cache_write"]
    session.upstream.cache = [("", SYSTEM_TOKENS)]
    session.tool("x")
    assert session.send() == {"cache_write": size}
    assert session.stats.snapshot()["tokens"]["cache_read"] >= SYSTEM_TOKENS


def test_c_a_partial_break_splits_blocks_by_what_was_really_read(session):
    session.send()
    session.tool(noisy(1))
    first = session.send()["cache_write"]
    session.tool(noisy(2))
    session.send()
    second = session.trimmed(1, noisy(2))
    session.upstream.cache.pop()  # only the newest entry was evicted
    session.tool("x")
    assert session.send() == {"cache_read": first, "cache_write": second}


@pytest.mark.parametrize("how", ["compact", "rewind"])
def test_d_a_block_that_left_the_history_stops_earning(session, how):
    session.send()
    session.tool(noisy(1))
    size = session.send()["cache_write"]
    session.tool("x")
    assert session.send() == {"cache_read": size}
    if how == "compact":
        session.messages = [{"role": "user", "content": [{"type": "text", "text": "Summary of the work so far."}]}]
    else:
        session.messages = [session.messages[0], {"role": "assistant", "content": [{"type": "text", "text": "ok"}]},
                            {"role": "user", "content": [{"type": "text", "text": "try something else"}]}]
    before = session.saved()
    for _ in range(3):
        assert session.send() == {}
        session.tool("short")
    assert session.saved() == before


def test_e_uncached_turns_count_as_plain_input(tmp_path):
    session = Session(tmp_path, epoch_threshold=0)
    session.upstream.caching = False
    session.tool(noisy(1))
    for n in range(2, 7):
        session.tool(f"short {n}")
    credited = session.send(cached=False)
    assert credited == {"uncached_in": session.trimmed(0, noisy(1))}
    assert session.send(cached=False) == credited  # the same prompt sent again saves again


def _chat_app(tmp_path, usages: list[dict | None]):
    replies = iter(usages)
    stats = ProxyStats()

    def handler(_request):
        usage = next(replies)
        return httpx.Response(200, json={"model": "gpt-x", "choices": [], **({"usage": usage} if usage else {})})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    app = create_app("https://oai.test/v1", client=client, stats=stats, offload=Offloader(tmp_path / "o"), log=lambda _l: None)
    return TestClient(app), stats


def test_e_chat_completions_mapping(tmp_path):
    def usage(cached: int) -> dict:
        return {"prompt_tokens": 10_000, "completion_tokens": 5, "prompt_tokens_details": {"cached_tokens": cached}}

    http, stats = _chat_app(tmp_path, [usage(0), usage(8_000), usage(9_000), usage(0)])
    messages: list[dict] = [{"role": "user", "content": "go"}]
    http.post("/v1/chat/completions", json={"model": "gpt-x", "messages": messages})
    messages += [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "bash", "arguments": '{"command": "make"}'}}]},
        {"role": "tool", "tool_call_id": "c1", "content": noisy(1)}]
    seen = []
    for _ in range(3):
        http.post("/v1/chat/completions", json={"model": "gpt-x", "messages": messages})
        vx = stats.snapshot()["vexel"]
        seen.append((vx["saved_uncached_in_tokens"], vx["saved_cache_read_tokens"], vx["saved_cache_write_tokens"]))
        messages += [{"role": "assistant", "content": "ok"}, {"role": "user", "content": "next"}]
    size = seen[0][0]
    # Trimmed on this turn: uncached input even though the rest of the prompt hit. Then a hit, then a miss.
    assert size > 1_000 and seen == [(size, 0, 0), (size, size, 0), (2 * size, size, 0)]
    # OpenAI's prompt_tokens include the cached ones.
    tokens = stats.snapshot()["tokens"]
    assert tokens["cache_read"] == 17_000 and tokens["input"] == 40_000 - 17_000


def test_a_failed_request_earns_nothing_and_its_retry_is_still_the_write(session):
    session.send()
    session.tool(noisy(1))
    session.upstream.status = 529
    assert session.send() == {}
    session.upstream.status = 200
    assert session.send() == {"cache_write": session.trimmed(0, noisy(1))}


def test_after_a_restart_replayed_blocks_follow_the_reported_usage():
    replayed = {"decisions": [{"reason": "prefix_replay", "message_index": 2, "block_index": 0,
                               "original_tokens": 900, "resulting_tokens": 100}]}
    chains, bp = ["a", "b", "c", "d"], (3, 0)

    def usage(read, write):
        return {"cache_read": read, "cache_write": write}

    assert SavingsLedger().credit(replayed, usage(50_000, 300), chains=chains, breakpoint=bp)["cache_read"] == 800
    assert SavingsLedger().credit(replayed, usage(20_000, 90_000), chains=chains, breakpoint=bp)["cache_write"] == 800


def test_ledger_is_bounded_and_separates_models():
    ledger = SavingsLedger(max_checkpoints=10)
    for i in range(50):
        ledger.credit({}, {"cache_read": 0, "cache_write": 5_000}, model="m", chains=[f"c{i}"], breakpoint=(0, 0))
    assert len(ledger) == 10
    block = {"decisions": [{"reason": "prefix_replay", "message_index": 0, "original_tokens": 500, "resulting_tokens": 0}]}
    # Another model has its own cache: its first prompt is a write whatever model m had cached.
    saved = ledger.credit(block, {"cache_read": 0, "cache_write": 5_000}, model="other", chains=["c49"], breakpoint=(0, 0))
    assert saved == {"cache_write": 500, "cache_read": 0, "uncached_in": 0}


# ---- (f): reading offloaded output back -------------------------------------------


def test_f_read_backs_are_counted_once_for_read_and_for_shell(session):
    session.send()
    session.tool(noisy(1))
    session.send()
    results = [b for m in session.upstream.bodies[-1]["messages"] for b in m["content"] if b["type"] == "tool_result"]
    path = find_pointers(results[0]["content"])[0].rpartition(" -> ")[2].rstrip("]")
    vexel = lambda: session.stats.snapshot()["vexel"]  # noqa: E731
    assert (vexel()["offload_files"], vexel()["offload_reads"]) == (1, 0)

    session.tool("1\tcompiled ...", name="Read", file_path=path)
    session.send()
    assert vexel()["offload_reads"] == 1
    session.tool("compiled chunk_1_3", name="Bash", command=f"cat '{path}' | grep chunk_1_3")
    session.send()
    assert vexel()["offload_reads"] == 2
    session.tool("ok", command="ls -la .vexel/offload/ && rm -f .vexel/offload/0123456789ab.txt")
    session.send()
    session.send()
    assert vexel()["offload_reads"] == 2 and vexel()["offload_files"] == 1
    assert "Offloads   1 file  |  2 read back" in format_receipt(session.stats.snapshot())


@pytest.mark.parametrize("name, args, expected", [
    ("Read", {"file_path": ".vexel/offload/0123456789ab.txt"}, True),
    ("Grep", {"pattern": "x", "path": ".vexel/offload"}, True),
    ("Bash", {"command": "sed -n 1,50p .vexel/offload/0123456789ab.txt"}, True),
    ("Bash", {"command": "cd .vexel/offload && tail -5 *.txt"}, True),
    ("PowerShell", {"command": r"Get-Content .vexel\offload\0123456789ab.txt"}, True),
    ("Bash", {"command": "ls .vexel/offload"}, False),
    ("Bash", {"command": "rm -rf .vexel/offload; make"}, False),
    ("Glob", {"pattern": ".vexel/offload/*"}, False),
    ("Read", {"file_path": "src/app.py"}, False),
])
def test_what_counts_as_a_read_back(name, args, expected):
    assert reads_offload(ToolCall(name, args)) is expected


def test_f_stateless_pruning_does_not_recount_the_same_call(tmp_path):
    session = Session(tmp_path, prefix_tracker=False)
    session.tool("text", name="Read", file_path=".vexel/offload/0123456789ab.txt")
    for cached in (False, True, False):  # frozen by a breakpoint or not
        session.send(cached=cached)
        assert session.stats.snapshot()["vexel"]["offload_reads"] == 1


# ---- (g): stats.json from v0.4.0 / v0.4.1 ----------------------------------------------

LEGACY = {
    "runs": 7, "before_tokens": 1000, "after_tokens": 400, "saved_tokens": 600,
    "proxy": {"sessions": 3, "requests": 120, "cost_usd": 4.2, "output_usd": 1.0, "cache_read_usd": 1.0,
              "cache_write_usd": 2.0, "input_usd": 0.2, "cache_read_tokens": 900_000, "cache_write_tokens": 100_000,
              "input_tokens": 0, "output_tokens": 50_000, "cache_breaks": 2, "wasted_usd": 0.4, "tokens_pruned": 12_000,
              "est_savings_usd": 0.3,
              "recent_sessions": [{"ended_at": 1_765_000_000, "requests": 120, "primary_model": "claude-opus-5-5",
                                   "cost_usd": 4.2, "cache_breaks": 2, "wasted_usd": 0.4, "est_savings_usd": 0.3}]},
}


def _show_stats(path: Path) -> str:
    out = io.StringIO()
    with redirect_stdout(out), mock.patch("vexel_cli.cli.STATS_PATH", path):
        cli_mod.main(["stats"])
    return out.getvalue()


def test_g_legacy_stats_load_and_keep_their_history(tmp_path, session):
    path = tmp_path / "stats.json"
    path.write_text(json.dumps(LEGACY), encoding="utf-8")
    text = _show_stats(path)
    assert "Sessions:     3 (120 requests)" in text and "900.0k cache read, 100.0k cache write" in text
    assert "90.0% hit rate" in text and "Last session:" in text and "$" not in text

    session.send()
    assert session.stats.persist(path)
    saved = json.loads(path.read_text(encoding="utf-8"))
    assert saved["runs"] == 7 and saved["proxy"]["sessions"] == 4 and saved["proxy"]["requests"] == 121
    assert saved["proxy"]["cost_usd"] == 4.2  # not extended, not erased
    assert saved["proxy"]["recent_sessions"][0] == LEGACY["proxy"]["recent_sessions"][0]
    assert "usd" not in json.dumps(saved["proxy"]["recent_sessions"][1])
    assert "Sessions:     4 (121 requests)" in _show_stats(path)


# ---- (h): any model, no prices ----------------------------------------------------------------


@pytest.mark.parametrize("model", ["claude-opus-6-0", "claude-opus-5-6", "some-gateway/model:latest"])
def test_h_unknown_models_are_reported_like_any_other(session, model):
    session.model = model
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        session.send()
        session.tool(noisy(1))
        session.send()
        snap = session.stats.snapshot()
        texts = [format_receipt(snap), render(snap), *session.lines, json.dumps(snap)]
    assert snap["primary_model"] == model and snap["tokens"]["cache_read"] > SYSTEM_TOKENS
    for text in texts:
        assert "$" not in text and "usd" not in text.lower() and "price" not in text and "warn" not in text.lower()
    assert f"Requests   2  |  {model}" in texts[0]


def test_h_the_runtime_has_no_price_table():
    assert importlib.util.find_spec("vexel_cli.pricing") is None
    for source in Path(vexel_cli.__file__).parent.glob("*.py"):
        text = source.read_text(encoding="utf-8")
        assert not re.search(r"(?i)\busd\b|_usd|\$\d|per_mtok|pricing", text), source.name


# ---- receipt and status line layout -----------------------------------------------------------


def test_receipt_layout():
    snap = {
        "requests": 12, "errors": 0, "models": {"claude-opus-5-6": 12}, "primary_model": "claude-opus-5-6",
        "uptime_seconds": 74, "cache_hit_rate": 0.935,
        "tokens": {"cache_read": 389_900, "cache_write": 27_300, "output": 5_400, "input": 210},
        "cache_breaks": {"count": 0, "wasted_write_tokens": 0, "tokens": 0, "by_cause": {}},
        "vexel": {"saved_cache_write_tokens": 3_000, "saved_cache_read_tokens": 21_000, "saved_uncached_in_tokens": 0,
                  "offload_files": 2, "offload_reads": 0},
    }
    assert format_receipt(snap, log_path="/tmp/v.log") == """\
-- Vexel Session Receipt -----------------------------------------
  Requests   12  |  claude-opus-5-6  |  1m14s
  Usage      389.9k cache read  |  27.3k cache write  |  5.4k out  |  210 uncached
  Cache      93.5% hit rate  |  0 breaks (0 wasted cache-write tok)
  Saved      ~3.0k cache-write  +  ~21.0k cache-read  (est.)
  Offloads   2 files  |  0 read back
  Log        /tmp/v.log
------------------------------------------------------------------"""
    assert render(snap) == "vexel | 93.5% cache | 0 breaks | 389.9k read, 27.3k write | ~24.0k saved"
