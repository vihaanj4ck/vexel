"""benchmarks/run_agent_bench.py: dry-run execution, report schema, and the live
loop driven by a fake model (no network)."""

from __future__ import annotations

import json
import re
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "cli" / "src"))
sys.path.insert(0, str(ROOT / "benchmarks"))

bench = pytest.importorskip("run_agent_bench")
from agent_tasks import TASKS  # noqa: E402

ARM_KEYS = {
    "requests", "input_tokens", "input_tokens_approx", "token_reduction_pct", "cache_weighted_cost",
    "cache_read_tokens", "cache_write_tokens",
    "cost_reduction_pct", "prefix_rewrites", "median_prune_latency_ms", "offloaded_blocks",
    "offload_recoveries", "pointers_found", "pointers_verified", "evidence", "evidence_retained",
    "evidence_visible", "evidence_via_pointer", "evidence_total",
}


@pytest.fixture(scope="module")
def dry_report(tmp_path_factory):
    out = tmp_path_factory.mktemp("bench") / "latest.json"
    code = bench.main(["--mode", "dry-run", "--output", str(out)])
    return code, json.loads(out.read_text(encoding="utf-8"))


def test_dry_run_passes_its_checks_and_writes_the_report_schema(dry_report):
    code, report = dry_report
    assert code == 0
    assert report["schema_version"] == bench.SCHEMA_VERSION and report["mode"] == "dry-run"
    assert report["benchmark"] == "vexel-agent-bench"
    assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\dZ", report["generated_at"])
    assert report["config"]["arms"] == list(bench.DRY_ARMS) and report["config"]["offload"] is True
    assert len(report["tasks"]) == len(TASKS) >= 5

    summary = report["summary"]
    assert summary["checks_passed"] is True
    assert summary["checks"] == {"evidence_retained": True, "prefix_stable": True, "pointers_ok": True}
    for task in report["tasks"]:
        assert set(task["arms"]) == set(bench.DRY_ARMS)
        for entry in task["arms"].values():
            assert ARM_KEYS <= set(entry)
            assert "final_view" not in entry and "answer" not in entry


def test_dry_run_shows_tail_tracking_saves_where_stateless_cannot(dry_report):
    _, report = dry_report
    arms = report["summary"]["arms"]
    tracked, stateless = arms[bench.VEXEL_MESSAGES], arms[bench.STATELESS_MESSAGES]
    assert tracked["prefix_rewrites"] == 0  # never busts Anthropic's cache
    # v0.3.2: failing commands carry is_error (never pruned), so savings are modest but real.
    assert tracked["token_reduction_pct"] > 5 and tracked["cost_reduction_pct"] > 5
    assert tracked["cost_reduction_pct_1h"] > 5
    assert stateless["token_reduction_pct"] == 0.0  # v0.2: the trailing breakpoint froze everything
    assert tracked["pointers_verified"].split("/")[0] == tracked["pointers_verified"].split("/")[1] != "0"


def test_fixed_prefix_projection_charges_one_cache_write_then_reads():
    entry = {"requests": 4, "input_tokens": 1000, "cache_weighted_cost": 500, "cache_weighted_cost_1h": 700}
    tokens, cost = bench.with_fixed_prefix(entry, prefix=10_000)
    assert tokens == 1000 + 4 * 10_000
    assert cost == pytest.approx(500 + 10_000 * bench.CACHE_WRITE + 3 * 10_000 * bench.CACHE_READ)
    _, cost_1h = bench.with_fixed_prefix(entry, prefix=10_000, one_hour=True)
    assert cost_1h == pytest.approx(700 + 10_000 * bench.CACHE_WRITE_1H + 3 * 10_000 * bench.CACHE_READ)


def test_token_buckets_add_up_and_carry_no_dollars(dry_report):
    _, report = dry_report
    assert (bench.CACHE_READ, bench.CACHE_WRITE, bench.CACHE_WRITE_1H) == (0.05, 1.25, 2.0)
    requests = sum(t["arms"][bench.BASELINE]["requests"] for t in report["tasks"])
    for summary in report["summary"]["arms"].values():
        read, write = summary["cache_read_tokens"], summary["cache_write_tokens"]
        assert read + write == summary["input_tokens"]
        assert summary["cache_weighted_cost"] == pytest.approx(read * 0.05 + write * 1.25, abs=len(TASKS))
        net = summary["fixed_prefix_projection"]
        assert net["cache_write_tokens"] == write + 15_000 * len(TASKS)
        assert net["cache_read_tokens"] == read + 15_000 * (requests - len(TASKS))
        assert net["cache_read_tokens"] + net["cache_write_tokens"] == net["input_tokens"]
    assert "usd" not in json.dumps(report)


def test_failing_commands_are_sent_with_is_error(dry_report):
    _, report = dry_report
    assert report["config"]["failing_commands_marked_is_error"] is True
    flagged = {t.name for t in TASKS if any(s.is_error for s in t.steps)}
    assert {"traceback-keyerror", "pytest-noise", "regression-hunt", "build-log"} <= flagged
    for task in TASKS:
        for step in task.steps:
            if step.tool in ("read_file", "ls", "grep"):
                assert not step.is_error


def test_dry_run_reports_net_savings_with_the_fixed_prefix_and_evidence_split(dry_report):
    _, report = dry_report
    arms = report["summary"]["arms"]
    assert report["config"]["fixed_prefix_tokens"] == bench.FIXED_PREFIX_TOKENS == 15_000
    tail, net = arms["vexel-messages"], arms["vexel-messages"]["fixed_prefix_projection"]
    # The unprunable prefix dilutes the tail savings but never reverses them.
    assert 0 < net["token_reduction_pct"] < tail["token_reduction_pct"]
    assert 0 < net["cost_reduction_pct"] < tail["cost_reduction_pct"]
    assert arms["baseline"]["fixed_prefix_projection"]["token_reduction_pct"] == 0
    for summary in arms.values():
        assert summary["evidence_visible"] + summary["evidence_via_pointer"] == summary["evidence_facts"]


def test_dry_run_is_deterministic_apart_from_timing(tmp_path):
    def stable(path):
        report = json.loads(path.read_text(encoding="utf-8"))
        for task in report["tasks"]:
            for entry in task["arms"].values():
                entry.pop("median_prune_latency_ms")
        report["summary"]["arms"] = {k: {**v, "median_prune_latency_ms": None} for k, v in report["summary"]["arms"].items()}
        report.pop("generated_at")
        return report

    # Pointers embed the offload path, so both runs use the same directory.
    a, b = tmp_path / "a.json", tmp_path / "b.json"
    off = str(tmp_path / "off")
    assert bench.main(["--mode", "dry-run", "--output", str(a), "--offload-dir", off]) == 0
    assert bench.main(["--mode", "dry-run", "--output", str(b), "--offload-dir", off]) == 0
    assert stable(a)["tasks"] == stable(b)["tasks"]
    assert stable(a)["summary"] == stable(b)["summary"]


def test_dry_run_fails_loudly_when_evidence_is_lost(tmp_path, monkeypatch):
    real = bench.evidence_status
    monkeypatch.setattr(bench, "evidence_status",
                        lambda task, text: {k: "lost" for k in real(task, text)})
    assert bench.main(["--mode", "dry-run", "--tasks", "pytest-noise", "--output", str(tmp_path / "r.json")]) == 1


def test_live_mode_grades_answers_and_counts_offload_recoveries(tmp_path, monkeypatch, capsys):
    """A fake model: asks to read the first offload pointer it sees, then answers."""
    answers = {
        "traceback-keyerror": "src/billing/invoice.py:88 tax_rate",
        "pytest-noise": "tests/test_parser.py::test_unicode_escape",
    }
    by_question = {t.question: answers[t.name] for t in TASKS if t.name in answers}
    usage = {"prompt_tokens": 100}

    def fake_factory(base_url, api_key, model, **_):
        assert base_url == bench.DEFAULT_BASE_URL and model == "fake-model"

        def reply(messages):
            contents = [m.get("content") or "" for m in messages]
            question = next((c for c in contents if c in by_question), None)
            if question is None:
                return "noted", usage
            if not any(c.startswith("Contents of") for c in contents):
                for c in contents:
                    pointer = re.search(r"\[Vexel offloaded \d+ tokens -> (.+?)\]", c)
                    if pointer:
                        return f"VEXEL_READ {pointer.group(1)}", usage
            return by_question[question], usage

        return reply

    monkeypatch.setattr(bench, "make_live_reply", fake_factory)
    out = tmp_path / "live.json"
    code = bench.main(["--mode", "live", "--model", "fake-model", "--tasks", "traceback-keyerror,pytest-noise",
                       "--output", str(out)])
    assert code == 0
    report = json.loads(out.read_text(encoding="utf-8"))
    assert report["mode"] == "live" and report["config"]["model"] == "fake-model"
    summary = report["summary"]
    assert set(summary["arms"]) == set(bench.LIVE_ARMS)
    for arm in summary["arms"].values():
        assert arm["pass_rate"] == 100.0
    assert summary["arms"][bench.BASELINE]["offload_recovery_count"] == 0  # baseline never sees pointers
    vexel_recoveries = sum(summary["arms"][a]["offload_recovery_count"] for a in (bench.VEXEL_CHAT, bench.VEXEL_MESSAGES))
    assert vexel_recoveries >= 1
    assert summary["token_source"] == "server"
    table = capsys.readouterr().out
    assert "| Arm | Pass rate |" in table and "vexel-messages" in table


def test_recover_only_reads_inside_the_offload_dir(tmp_path):
    from vexel_cli.offload import Offloader

    off = Offloader(tmp_path / "off")
    pointer = off.offload("original text " * 100, 300)
    path = pointer.split("-> ", 1)[1].rstrip("]")
    assert bench.recover(path, off) == "original text " * 100
    secret = tmp_path / "secret.txt"
    secret.write_text("nope", encoding="utf-8")
    assert bench.recover(str(secret), off) is None
    assert bench.recover(str(tmp_path / "off" / ".." / "secret.txt"), off) is None
    assert bench.recover(path, None) is None


def test_live_reply_answers_ignored_tool_choice_with_a_tool_result(monkeypatch):
    """Ollama ignores tool_choice="none": a tool call is refused and re-asked."""
    responses = [
        {"choices": [{"message": {"content": "", "tool_calls": [
            {"id": "c1", "type": "function", "function": {"name": "read_file", "arguments": "{}"}}]}}],
         "usage": {"prompt_tokens": 40}},
        {"choices": [{"message": {"content": "4e7a91c | for attempt in range(MAX_RETRIES):"}}],
         "usage": {"prompt_tokens": 55}},
    ]
    sent: list[dict] = []

    class FakeResponse:
        def __init__(self, body):
            self.body = json.dumps(body).encode()

        def read(self):
            return self.body

        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

    def fake_urlopen(request, timeout):
        sent.append(json.loads(request.data))
        return FakeResponse(responses[len(sent) - 1])

    monkeypatch.setattr(bench.urllib.request, "urlopen", fake_urlopen)
    reply = bench.make_live_reply("http://x/v1", "k", "m", max_tokens=64, timeout=5, send_tools=True)
    text, usage = reply([{"role": "user", "content": "q"}])
    assert text.startswith("4e7a91c") and usage == {"prompt_tokens": 95}
    assert sent[0]["tool_choice"] == "none" and len(sent[0]["messages"]) == 1
    assert sent[1]["messages"][-1] == {"role": "tool", "tool_call_id": "c1", "content": bench.TOOLS_UNAVAILABLE}


def test_live_mode_reports_unreachable_endpoint(tmp_path, capsys):
    code = bench.main(["--mode", "live", "--base-url", "http://127.0.0.1:9/v1", "--timeout", "2",
                       "--tasks", "pytest-noise", "--final-only", "--output", str(tmp_path / "x.json")])
    assert code == 2
    assert "could not get a completion" in capsys.readouterr().err


def test_unknown_arm_or_task_is_a_usage_error():
    with pytest.raises(SystemExit):
        bench.main(["--arms", "nope"])
    with pytest.raises(SystemExit):
        bench.main(["--tasks", "nope"])
