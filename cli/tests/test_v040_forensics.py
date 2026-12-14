"""v0.4.0: usage accounting, dollar pricing, cache-break forensics, /vexel/stats
and persistence of proxy sessions into `vexel stats` (mocked upstream, no network)."""

from __future__ import annotations

import copy
import io
import json
import sys
from contextlib import redirect_stdout
from pathlib import Path
from unittest import mock

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli import cli as cli_mod  # noqa: E402
from vexel_cli.forensics import CacheForensics, cause_label, classify, fingerprint, format_break  # noqa: E402
from vexel_cli.pricing import PRICES, cost, normalize_usage, price_for, usage_from_tap  # noqa: E402
from vexel_cli.proxy import UsageTap, create_app, extract_usage  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402

SONNET = PRICES["claude-sonnet-5-5"]
HEADERS = {"x-api-key": "sk-ant-test-0123456789abcdef", "anthropic-version": "2023-06-01"}
EPHEMERAL = {"type": "ephemeral"}


# ---- pricing ---------------------------------------------------------------------


@pytest.mark.parametrize("model, key", [
    ("claude-sonnet-5-5", "claude-sonnet-5-5"),
    ("claude-sonnet-5-5-20261001", "claude-sonnet-5-5"),
    ("claude-opus-5-5[1m]", "claude-opus-5-5"),
    ("claude-opus-5", "claude-opus-5"),
    ("claude-haiku-5-5", "claude-haiku-5-5"),
    ("claude-fable-5-2", "claude-fable-5-2"),
    ("us.anthropic.claude-opus-4-5-20251101-v1:0", "claude-opus-4-5"),
    ("claude-opus-4-5@20251101", "claude-opus-4-5"),
    ("claude-sonnet-4-20250514", "claude-sonnet-4"),
    ("claude-haiku-4-5", "claude-haiku-4-5"),
])
def test_price_lookup_matches_versioned_ids_by_family(model, key):
    assert price_for(model)[0] == key


@pytest.mark.parametrize("model", ["gpt-4o", "claude-3-5-sonnet-latest", "claude-test", "", None, 42])
def test_unknown_models_are_unpriced_not_guessed(model):
    assert price_for(model) is None


def test_list_prices_and_cache_multipliers():
    p = {k: (v.input, v.output, v.read) for k, v in PRICES.items()}
    assert p["claude-sonnet-5-5"] == (2.00, 10.00, 0.05)
    assert p["claude-opus-5-5"] == (4.00, 20.00, 0.05)
    assert p["claude-haiku-5-5"] == (0.10, 0.50, 0.05)
    assert p["claude-fable-5-2"] == (8.00, 40.00, 0.025)
    assert p["claude-sonnet-4-6"] == (3.00, 15.00, 0.1) and p["claude-opus-4-8"] == (5.00, 25.00, 0.1)
    assert all(v.write_5m == 1.25 and v.write_1h == 2.0 for v in PRICES.values())


def test_cost_breakdown_5m_writes_sonnet():
    usage = normalize_usage({"input_tokens": 100, "output_tokens": 1000, "cache_read_input_tokens": 100_000,
                             "cache_creation_input_tokens": 10_000})
    c = cost(usage, SONNET)
    assert c["input"] == pytest.approx(0.0002)
    assert c["output"] == pytest.approx(0.01)
    assert c["cache_read"] == pytest.approx(0.01)  # 100k x $2/M x 0.05
    assert c["cache_write_5m"] == pytest.approx(0.025) and c["cache_write_1h"] == 0  # no breakdown -> 5m rate
    assert c["total"] == pytest.approx(0.0452)


def test_cost_breakdown_tiered_1h_writes():
    usage = normalize_usage({"input_tokens": 0, "output_tokens": 0, "cache_creation_input_tokens": 10_000,
                             "cache_creation": {"ephemeral_5m_input_tokens": 4_000,
                                                "ephemeral_1h_input_tokens": 6_000}})
    c = cost(usage, SONNET)
    assert c["cache_write_5m"] == pytest.approx(4_000 * 2e-6 * 1.25)
    assert c["cache_write_1h"] == pytest.approx(6_000 * 2e-6 * 2.0)
    assert c["cache_write"] == pytest.approx(0.01 + 0.024)


@pytest.mark.parametrize("model, expected", [
    ("claude-fable-5-2", 1_000_000 * 8e-6 * 0.025),
    ("claude-opus-5-5", 1_000_000 * 4e-6 * 0.05),
    ("claude-haiku-5-5", 1_000_000 * 0.1e-6 * 0.05),
    ("claude-sonnet-4-6", 1_000_000 * 3e-6 * 0.1),
])
def test_cache_read_rates_per_model(model, expected):
    usage = normalize_usage({"cache_read_input_tokens": 1_000_000})
    assert cost(usage, price_for(model)[1])["cache_read"] == pytest.approx(expected)


# ---- SSE usage parsing ----------------------------------------------------------------


SSE = (
    b'event: message_start\ndata: {"type":"message_start","message":{"id":"msg_1","model":"claude-sonnet-5-5",'
    b'"usage":{"input_tokens":12,"output_tokens":1,"cache_read_input_tokens":90000,'
    b'"cache_creation_input_tokens":3000,"cache_creation":{"ephemeral_5m_input_tokens":1000,'
    b'"ephemeral_1h_input_tokens":2000}}}}\n\n'
    b'event: content_block_delta\ndata: {"type":"content_block_delta","index":0,'
    b'"delta":{"type":"text_delta","text":"the word usage in text"}}\n\n'
    b'event: message_delta\ndata: {"type":"message_delta","delta":{"stop_reason":"end_turn"},'
    b'"usage":{"output_tokens":420}}\n\n'
    b'event: message_stop\ndata: {"type":"message_stop"}\n\n'
)


@pytest.mark.parametrize("size", [1, 7, 64, len(SSE)])
def test_usage_tap_reads_message_start_and_delta_at_any_chunking(size):
    tap = UsageTap()
    for i in range(0, len(SSE), size):
        tap.feed(SSE[i:i + size])
    tap.finish()
    assert tap.model == "claude-sonnet-5-5"
    assert tap.usage == {"in": 12, "out": 420, "cache_read": 90_000, "cache_write": 3_000,
                         "cache_write_5m": 1_000, "cache_write_1h": 2_000}
    norm = usage_from_tap(tap.usage)
    assert norm["cache_write_5m"] == 1_000 and norm["cache_write_1h"] == 2_000 and norm["output"] == 420


def test_extract_usage_keeps_old_shape_without_tiers():
    assert extract_usage({"usage": {"input_tokens": 1, "output_tokens": 2, "cache_read_input_tokens": 3,
                                    "cache_creation_input_tokens": 4}}) == {
        "in": 1, "out": 2, "cache_read": 3, "cache_write": 4}


# ---- forensics ---------------------------------------------------------------------------


def _body(n_turns: int = 3, *, system: str = "You are Claude Code.", tools: list | None = None) -> dict:
    messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Fix the parser."}]}]
    for i in range(n_turns):
        messages.append({"role": "assistant", "content": [{"type": "text", "text": f"step {i}"}]})
        messages.append({"role": "user", "content": [{"type": "text", "text": f"ok {i}"}]})
    messages[-1]["content"][-1]["cache_control"] = dict(EPHEMERAL)  # moves every turn: ignored
    return {"model": "claude-sonnet-5-5", "system": [{"type": "text", "text": system}],
            "tools": tools if tools is not None else [{"name": "Bash", "input_schema": {"type": "object"}}],
            "messages": messages}


def _usage(read: int, write: int, inp: int = 3, out: int = 50) -> dict:
    return normalize_usage({"input_tokens": inp, "output_tokens": out, "cache_read_input_tokens": read,
                            "cache_creation_input_tokens": write})


def _warm(forensics: CacheForensics) -> None:
    assert forensics.observe(_body(1), _usage(0, 50_000), SONNET) is None
    assert forensics.observe(_body(2), _usage(50_000, 2_000), SONNET) is None  # append: no break


def test_append_only_turns_and_moving_breakpoints_are_not_breaks():
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    assert f.observe(_body(3), _usage(52_000, 1_500), SONNET) is None


@pytest.mark.parametrize("mutate, cause", [
    (lambda b: b.update(tools=[{"name": "Bash", "input_schema": {"type": "object"}}, {"name": "mcp__db"}]),
     "tools_changed"),
    (lambda b: b.update(system=[{"type": "text", "text": "You are Claude Code. CLAUDE.md: use tabs."}]),
     "system_changed"),
    (lambda b: b["messages"][1]["content"][0].update(text="step 0 (edited)"), "message_edited_at_1"),
    (lambda b: None, "ttl_or_upstream_eviction"),
])
def test_break_causes_and_dollar_penalty(mutate, cause):
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    body = _body(3)
    mutate(body)
    event = f.observe(body, _usage(0, 53_500), SONNET)
    assert event is not None and event.cause == cause
    assert event.missed_tokens == 52_000 and event.rewritten_tokens == 52_000 and event.uncached_tokens == 0
    # rewriting 52k tokens at 1.25x instead of reading them at 0.05x, $2 / MTok
    assert event.penalty_usd == pytest.approx(52_000 * 2e-6 * (1.25 - 0.05))
    line = format_break(event)
    assert line.startswith("CACHE BREAK: -$0.12 | cause=" + cause) and "52.0k tokens rewritten" in line
    if cause.startswith("message_edited_at_"):
        assert event.message_index == 1 and cause_label(cause) == "edit"


def test_break_rewritten_as_uncached_input_and_1h_writes_are_priced():
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    uncached = f.observe(_body(3), _usage(0, 0, inp=53_500), SONNET)
    assert uncached.uncached_tokens == 52_000 and uncached.rewritten_tokens == 0
    assert uncached.penalty_usd == pytest.approx(52_000 * 2e-6 * (1 - 0.05))

    g = CacheForensics(clock=lambda: 1000.0)
    _warm(g)
    hour = normalize_usage({"input_tokens": 3, "cache_creation_input_tokens": 53_500,
                            "cache_creation": {"ephemeral_1h_input_tokens": 53_500}})
    event = g.observe(_body(3), hour, SONNET)
    assert event.penalty_usd == pytest.approx(52_000 * 2e-6 * (2.0 - 0.05))


def test_small_misses_rewinds_and_failed_turns_are_not_breaks():
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    assert f.observe(_body(3), _usage(51_500, 2_000), SONNET) is None  # 500-token miss: noise
    assert f.observe(_body(1), _usage(0, 50_000), SONNET) is None  # rewind to an earlier point
    assert f.observe(_body(2), None, SONNET) is None  # no usage (error): never a baseline either


def test_idle_gap_is_reported_with_ttl_breaks():
    now = [1000.0]
    f = CacheForensics(clock=lambda: now[0])
    _warm(f)
    now[0] += 420
    event = f.observe(_body(3), _usage(0, 53_500), SONNET)
    assert event.cause == "ttl_or_upstream_eviction" and event.idle_seconds == 420
    assert "idle 7m00s (past the 5-min TTL)" in format_break(event)


def test_interleaved_side_request_keeps_its_own_baseline():
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    side = _body(2, system="Summarize the conversation.")
    f.observe(side, _usage(0, 52_000), SONNET)  # first sight of the other prompt
    # The main loop continues: compared with its own previous turn, not the side request.
    assert f.observe(_body(3), _usage(52_000, 1_500), SONNET) is None


def test_classify_and_fingerprint_ignore_cache_control():
    a, b = _body(2), _body(2)
    b["messages"][-1]["content"][-1].pop("cache_control")
    b["system"][0]["cache_control"] = dict(EPHEMERAL)
    assert fingerprint(a) == fingerprint(b)
    assert classify(fingerprint(a), fingerprint(_body(3))) == (None, None)
    assert classify(fingerprint(_body(3)), fingerprint(a))[0] == "rewind"


def test_unpriced_model_still_reports_breaks_without_dollars():
    f = CacheForensics(clock=lambda: 1000.0)
    _warm(f)
    event = f.observe(_body(3), _usage(0, 53_500), None)
    assert event.penalty_usd is None and "cost n/a" in format_break(event)


# ---- through the proxy: /vexel/stats, log lines, persistence -------------------------------


class Upstream:
    """Streams usage like Anthropic; `reads` scripts cache_read per request."""

    def __init__(self, reads: list[int], writes: list[int]) -> None:
        self.reads, self.writes, self.n = reads, writes, 0

    def handler(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        read, write = self.reads[self.n], self.writes[self.n]
        self.n += 1
        usage = {"input_tokens": 3, "output_tokens": 1, "cache_read_input_tokens": read,
                 "cache_creation_input_tokens": write,
                 "cache_creation": {"ephemeral_5m_input_tokens": write, "ephemeral_1h_input_tokens": 0}}
        start = {"type": "message_start", "message": {"id": "m", "model": body["model"], "usage": usage}}
        delta = {"type": "message_delta", "delta": {"stop_reason": "end_turn"}, "usage": {"output_tokens": 200}}
        blob = (f"event: message_start\ndata: {json.dumps(start)}\n\n"
                f"event: message_delta\ndata: {json.dumps(delta)}\n\n").encode()

        async def sse():
            yield blob[:40]
            yield blob[40:]

        return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse())


def _post(tc: TestClient, body: dict) -> bytes:
    with tc.stream("POST", "/v1/messages", json={**body, "stream": True}, headers=HEADERS) as resp:
        assert resp.status_code == 200
        return b"".join(resp.iter_raw())


def test_live_stats_endpoint_reports_cost_cache_and_breaks():
    upstream = Upstream(reads=[0, 50_000, 0], writes=[50_000, 2_000, 53_500])
    lines: list[str] = []
    stats = ProxyStats()
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    app = create_app(None, upstream="https://anthropic.test", client=client, log=lines.append, stats=stats)
    with TestClient(app) as tc:
        assert tc.get("/health").json()["ok"] is True
        _post(tc, _body(1))
        _post(tc, _body(2))
        changed = _body(3, tools=[{"name": "Bash", "input_schema": {"type": "object"}}, {"name": "mcp__x"}])
        _post(tc, changed)
        data = tc.get("/vexel/stats").json()

    assert data["requests"] == 3 and data["primary_model"] == "claude-sonnet-5-5"
    assert data["tokens"]["cache_read"] == 50_000 and data["tokens"]["output"] == 600
    expected_writes = (50_000 + 2_000 + 53_500) * 2e-6 * 1.25
    assert data["cost_usd"]["cache_write"] == pytest.approx(expected_writes, rel=1e-6)
    assert data["cost_usd"]["output"] == pytest.approx(600 * 10e-6)
    assert data["cache_breaks"]["count"] == 1
    assert list(data["cache_breaks"]["by_cause"]) == ["tools_changed"]
    assert data["cache_breaks"]["wasted_usd"] == pytest.approx(52_000 * 2e-6 * 1.2, rel=1e-6)
    assert data["cache_breaks"]["recent"][0]["label"] == "tools"
    assert 0 < data["cache_hit_rate"] < 1 and data["uptime_seconds"] >= 0
    # One request line each, with its cost, plus the forensic line right after the break.
    assert sum(line.startswith("vexel ") for line in lines) == 3
    assert all("cost $" in line for line in lines if line.startswith("vexel "))
    assert any(line.startswith("CACHE BREAK: -$0.12 | cause=tools_changed | 52.0k tokens rewritten")
               for line in lines)
    assert lines.index(next(x for x in lines if x.startswith("CACHE BREAK"))) == len(lines) - 1


def test_streamed_bytes_are_relayed_unchanged_while_usage_is_tapped():
    upstream = Upstream(reads=[0], writes=[10])
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    with TestClient(create_app(None, upstream="https://a.test", client=client, log=lambda _l: None)) as tc:
        raw = _post(tc, _body(1))
    assert raw.startswith(b"event: message_start") and b'"output_tokens": 200' in raw


def test_stats_disabled_and_session_bucket():
    client = httpx.AsyncClient(transport=httpx.MockTransport(Upstream([0], [10]).handler))
    with TestClient(create_app(None, client=client, log=lambda _l: None, stats=False)) as tc:
        assert tc.get("/vexel/stats").status_code == 404

    upstream = Upstream(reads=[0, 0], writes=[10, 10])
    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream.handler))
    with TestClient(create_app(None, client=client, log=lambda _l: None)) as tc:
        body = _body(1)
        body["metadata"] = {"user_id": "user_abc_account_def_session_1234-5678"}
        _post(tc, body)
        _post(tc, _body(1))  # no session: global only
        data = tc.get("/vexel/stats", params={"session": "1234-5678"}).json()
    assert data["requests"] == 2 and data["session"]["requests"] == 1


def test_session_is_persisted_and_shown_by_vexel_stats(tmp_path):
    stats_file = tmp_path / "stats.json"
    stats = ProxyStats()
    assert stats.persist(stats_file) is False  # nothing happened: nothing written
    body = _body(1)
    tap = {"in": 3, "out": 500, "cache_read": 0, "cache_write": 40_000}
    result = {"mode": "tail", "tail_before_tokens": 9_000, "tail_after_tokens": 1_000, "decisions": [
        {"reason": "offloaded", "filter": "pytest"}]}
    stats.record(body=body, result=result, status=200, usage=tap, conversation="c1")
    stats.record(body=_body(2), result={"mode": "tail", "tail_before_tokens": 0, "tail_after_tokens": 0},
                 status=200, usage={"in": 3, "out": 10, "cache_read": 40_000, "cache_write": 500},
                 conversation="c1")
    snap = stats.snapshot()
    assert snap["vexel"]["tokens_pruned"] == 8_000 and snap["vexel"]["filtered_blocks"] == 1
    # 8k tokens not written (1.25x) on turn 1, not read (0.05x) on turn 2, at $2 / MTok
    assert snap["vexel"]["est_savings_usd"] == pytest.approx(8_000 * 2e-6 * (1.25 + 0.05))
    assert stats.persist(stats_file) is True
    stats.persist(stats_file)  # a second session adds up
    saved = json.loads(stats_file.read_text(encoding="utf-8"))
    assert saved["proxy"]["sessions"] == 2 and saved["proxy"]["requests"] == 4
    assert len(saved["proxy"]["recent_sessions"]) == 2

    out = io.StringIO()
    with redirect_stdout(out), mock.patch("vexel_cli.cli.STATS_PATH", stats_file):
        cli_mod.main(["stats"])
    text = out.getvalue()
    assert "Runs:" in text and "Proxy sessions" in text and "Sessions:     2 (4 requests)" in text
    assert "0 break(s)" in text and "Trimmed:      16.0k tail tokens" in text


def test_stats_persist_survives_a_corrupt_store(tmp_path):
    stats_file = tmp_path / "stats.json"
    stats_file.write_text("{not json", encoding="utf-8")
    stats = ProxyStats()
    stats.record(body=_body(1), result={}, status=200, usage={"in": 1, "out": 1})
    assert stats.persist(stats_file) is True
    assert json.loads(stats_file.read_text(encoding="utf-8"))["proxy"]["sessions"] == 1


def test_accounting_never_breaks_a_request():
    class Boom(ProxyStats):
        def record(self, **_kwargs):
            raise RuntimeError("bug")

    lines: list[str] = []
    client = httpx.AsyncClient(transport=httpx.MockTransport(Upstream([0], [10]).handler))
    with TestClient(create_app(None, client=client, log=lines.append, stats=Boom())) as tc:
        _post(tc, copy.deepcopy(_body(1)))
    assert len(lines) == 1 and lines[0].startswith("vexel ")
