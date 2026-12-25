"""v0.3.1 Patch A regressions: exact dedup, prefix-pure tail pruning, safe text
pruning / offloading, proxy protocol fixes and Windows UTF-8 handling."""

from __future__ import annotations

import copy
import io
import json
import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

import vexel_cli.cli as cli_mod  # noqa: E402
from vexel_cli.core import (  # noqa: E402
    ASSISTANT_DUPLICATE_STUB,
    _has_error,
    prune_anthropic,
    prune_anthropic_tail,
    prune_messages,
    prune_text,
)
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, strip_cache_control  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402

EPHEMERAL = {"type": "ephemeral"}
ANTHROPIC_UPSTREAM = "https://anthropic.test"
ANTHROPIC_HEADERS = {"x-api-key": "sk-ant-test-0123456789abcdef", "anthropic-version": "2023-06-01"}


@pytest.fixture(autouse=True)
def _isolated_stats(tmp_path, monkeypatch):
    monkeypatch.setattr(cli_mod, "STATS_PATH", tmp_path / "stats.json")
    monkeypatch.delenv("VEXEL_OFFLOAD_DIR", raising=False)


# ---- fixtures ---------------------------------------------------------------


def code_listing(op: str = ">", failures: int = 3, indent: str = "    ") -> str:
    """A file read of ~60 lines whose single varying character is the point."""
    lines = [f"{i:4d}  # helper line {i} of the retry module" for i in range(1, 55)]
    lines += [
        "  55  def should_retry(attempts, limit):",
        f"  56  {indent}return attempts {op} limit",
        "  57",
        f"  58  MAX_FAILURES = {failures}",
        f"  59  log.info('failures={failures}')",
    ]
    return "\n".join(lines) + "\n"


def noisy_log(seed: int, unique: int = 200) -> str:
    """>= 400 tokens: a repeated warning run plus many unique lines."""
    lines = [f"> build attempt {seed}"]
    lines += ["WARNING: asset size limit exceeded for bundle main.js"] * 40
    lines += [f"compiled module chunk_{seed}_{i} in {i % 7} ms" for i in range(unique)]
    lines += ["ERROR in ./src/app.ts 12:4", "webpack compiled with 1 error"]
    return "\n".join(lines) + "\n"


class Convo:
    """Claude Code-style raw history (breakpoint moves to the newest block)."""

    def __init__(self) -> None:
        self.messages: list[dict] = [{"role": "user", "content": [{"type": "text", "text": "Fix the retry bug."}]}]
        self.tools = [{"name": "Bash", "description": "run", "input_schema": {"type": "object"}}]
        self.n = 0
        self.first: dict[str, int] = {}  # output -> the call that first printed it

    def tool(self, output, *, is_error: bool = False, thinking: bool = False) -> None:
        self.n += 1
        tid = f"toolu_{self.n:02d}"
        blocks = [{"type": "thinking", "thinking": f"step {self.n}", "signature": f"s{self.n}"}] if thinking else []
        blocks += [{"type": "text", "text": f"Step {self.n}."},
                   {"type": "tool_use", "id": tid, "name": "Bash",
                    "input": {"n": self.first.setdefault(str(output), self.n)}}]  # a repeat is the same call again
        self.messages.append({"role": "assistant", "content": blocks})
        result = {"type": "tool_result", "tool_use_id": tid, "content": output}
        if is_error:
            result["is_error"] = True
        self.messages.append({"role": "user", "content": [result]})

    def body(self) -> dict:
        messages = copy.deepcopy(self.messages)
        messages[-1]["content"][-1]["cache_control"] = dict(EPHEMERAL)
        return {"model": "claude-test", "max_tokens": 64, "system": "You are a coding agent.",
                "tools": copy.deepcopy(self.tools), "messages": messages}


def _tool_result(msg: dict) -> dict:
    return next(b for b in msg["content"] if b["type"] == "tool_result")


def _dump(messages: list[dict]) -> str:
    return json.dumps(messages, sort_keys=True, ensure_ascii=False)


# ---- C6: exact-byte deduplication ------------------------------------------


@pytest.mark.parametrize("variant", [
    {"op": ">="},              # punctuation / operator
    {"failures": 2},           # digit
    {"indent": "      "},      # indentation
])
def test_near_duplicates_are_never_stubbed_on_any_path(variant):
    first, second = code_listing(), code_listing(**variant)
    assert first != second

    # Chat path (Vexel items: a duplicate would be DROPped).
    chat = prune_messages([{"role": "tool", "content": first}, {"role": "tool", "content": second}],
                          dedup_min_tokens=0)
    assert [d["reason"] for d in chat["decisions"]] != ["exact_duplicate"] * 2
    assert all(d["action"] != "DROP" for d in chat["decisions"])
    assert chat["messages"][1]["content"] == second  # no offload: never rewritten

    # Anthropic stateless and tail paths.
    convo = Convo()
    convo.tool(first)
    convo.tool(second)
    body = convo.body()
    for result in (prune_anthropic(body, recency_tail=0), prune_anthropic_tail(body, [])):
        assert not any(d["reason"] == "duplicate_stubbed" for d in result["decisions"])
    tail = prune_anthropic_tail(body, [])
    assert _tool_result(tail["messages"][-1])["content"] == second


def test_exact_duplicate_stub_names_the_source_tool_call():
    convo = Convo()
    convo.tool(code_listing())
    convo.tool(code_listing())
    result = prune_anthropic_tail(convo.body(), [])
    assert _tool_result(result["messages"][-1])["content"] == "[vexel: duplicate of earlier tool_result toolu_01 (Bash)]"
    assert _tool_result(result["messages"][2])["content"] == code_listing()

    chat = prune_messages([
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_a", "type": "function",
                                                               "function": {"name": "cat", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_a", "content": code_listing()},
        {"role": "assistant", "content": None, "tool_calls": [{"id": "call_b", "type": "function",
                                                               "function": {"name": "cat", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "call_b", "content": code_listing()},
    ])
    assert chat["messages"][-1]["content"] == "[vexel: duplicate of earlier tool_result call_a (cat)]"


# ---- C1 / C2: prefix-pure tail pruning ---------------------------------------


def _session_steps(convo: Convo) -> list:
    return [
        lambda: None,
        lambda: convo.tool(noisy_log(1)),                                  # log-pruned
        lambda: convo.tool(code_listing()),                                # kept
        lambda: convo.tool(code_listing(op=">=")),                         # near-duplicate: kept
        lambda: convo.tool(noisy_log(1)),                                  # exact repeat: stubbed
        lambda: convo.tool("Traceback (most recent call last):\n  boom\nKeyError: 'x'\n" * 30, is_error=True),
        lambda: convo.tool("Traceback (most recent call last):\n  boom\nKeyError: 'x'\n" * 30),  # same text, not error
        lambda: convo.tool(noisy_log(2), thinking=True),
        lambda: convo.tool([{"type": "text", "text": noisy_log(3)},
                            {"type": "image", "source": {"type": "base64", "media_type": "image/png", "data": "AA=="}}]),
    ]


@pytest.mark.parametrize("with_offload", [False, True])
def test_tracker_never_rewrites_sent_history_across_restarts_ttl_and_tool_changes(tmp_path, with_offload):
    """With saved state, what is sent for old messages never changes: through a
    proxy restart, in-memory TTL expiry and a `tools` change the recorded
    prefix is replayed (no re-inflation to raw, no re-pruning), and the result
    equals prune_anthropic_tail(body, []) byte for byte on every turn."""
    offload = Offloader(tmp_path / "off") if with_offload else None
    state = tmp_path / "state"
    now = [0.0]
    tracker = PrefixTracker(ttl_seconds=60, clock=lambda: now[0], state_dir=state)
    convo = Convo()
    previous: list[dict] | None = None
    modes = []
    for turn, step in enumerate(_session_steps(convo)):
        step()
        if turn == 3:
            tracker = PrefixTracker(ttl_seconds=60, clock=lambda: now[0], state_dir=state)  # proxy restart
        if turn == 5:
            now[0] += 3600  # TTL expiry
        if turn == 7:
            convo.tools.append({"name": "Read", "description": "read", "input_schema": {"type": "object"}})
        body = convo.body()
        original = copy.deepcopy(body)
        tracked = tracker.prune(body, offload=offload)
        stateless = prune_anthropic_tail(copy.deepcopy(body), [], offload=offload)
        modes.append(tracked["mode"])

        assert body == original  # the client's request is never mutated
        assert _dump(tracked["messages"]) == _dump(stateless["messages"]), f"turn {turn}"
        if previous is not None:
            assert _dump(strip_cache_control(tracked["messages"][: len(previous)])) == _dump(
                strip_cache_control(previous)), f"prefix changed at turn {turn}"
        # tools / system / protocol blocks / client markers untouched
        assert tracked["body"]["tools"] == body["tools"] and tracked["body"]["system"] == body["system"]
        for raw_msg, sent_msg in zip(body["messages"], tracked["messages"]):
            for raw_block, sent_block in zip(raw_msg["content"], sent_msg["content"]):
                if raw_block.get("type") in ("tool_use", "thinking", "image", "text") or raw_block.get("is_error"):
                    assert sent_block == raw_block
                assert sent_block.get("cache_control") == raw_block.get("cache_control")
        previous = tracked["messages"]

    assert modes[0] == "new"
    assert all(mode == "tail" for mode in modes[1:])  # restart / TTL / tools change: replayed, never re-pruned
    results = [_tool_result(m)["content"] for m in previous if any(b["type"] == "tool_result" for b in m["content"])]
    assert len(results[0]) < len(noisy_log(1))                           # pruned, still pruned after restarts
    assert results[2] == code_listing(op=">=")                           # near-duplicate kept verbatim
    if with_offload:
        assert results[3].startswith("[vexel: duplicate of earlier tool_result toolu_01 (Bash); full output: ")
    else:
        assert results[3] == "[vexel: duplicate of earlier tool_result toolu_01 (Bash)]"
    assert not results[5].startswith("[vexel: duplicate")               # an is_error result is never a dedup source


def _restartable_proxy(sent: list[dict], lines: list[str], **kwargs) -> TestClient:
    def handler(request: httpx.Request) -> httpx.Response:
        sent.append(json.loads(request.content))
        return httpx.Response(200, json={"type": "message", "content": [], "usage": {"input_tokens": 1}})

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    return TestClient(create_app(None, upstream=ANTHROPIC_UPSTREAM, client=client, log=lines.append, **kwargs))


def test_proxy_restart_mid_session_sends_the_same_pruned_history(tmp_path):
    state = tmp_path / "state"
    sent: list[dict] = []
    convo = Convo()
    lines_a: list[str] = []
    with _restartable_proxy(sent, lines_a, prefix_tracker=PrefixTracker(state_dir=state)) as tc:
        tc.post("/v1/messages", json=convo.body(), headers=ANTHROPIC_HEADERS)
        convo.tool(noisy_log(1))
        convo.tool(noisy_log(1))
        tc.post("/v1/messages", json=convo.body(), headers=ANTHROPIC_HEADERS)
    before_restart = sent[-1]["messages"]
    assert len(json.dumps(before_restart)) < len(json.dumps(convo.body()["messages"]))  # pruned

    convo.tool(code_listing())
    lines_b: list[str] = []
    with _restartable_proxy(sent, lines_b, prefix_tracker=PrefixTracker(state_dir=state)) as tc:  # new process
        tc.post("/v1/messages", json=convo.body(), headers=ANTHROPIC_HEADERS)
    after_restart = sent[-1]["messages"]
    assert f"prefix kept={len(before_restart)} msg (byte-identical, restored from disk)" in lines_b[-1]
    assert _dump(strip_cache_control(after_restart[: len(before_restart)])) == _dump(
        strip_cache_control(before_restart))


def test_proxy_restart_without_saved_state_passes_history_through(tmp_path):
    """No state on disk: the new process cannot know what was sent, so it sends
    the client's history untouched instead of re-pruning it."""
    sent: list[dict] = []
    convo = Convo()
    convo.tool(noisy_log(1))
    convo.tool(noisy_log(1))
    lines: list[str] = []
    with _restartable_proxy(sent, lines) as tc:  # in-memory tracker, nothing saved
        body = convo.body()
        tc.post("/v1/messages", json=body, headers=ANTHROPIC_HEADERS)
    assert sent[-1]["messages"] == body["messages"]
    assert "prefix join: 5 msg of untracked history passed through untouched" in lines[-1]


# ---- C7: CamelCase exception names -----------------------------------------


@pytest.mark.parametrize("line", [
    "KeyError: 'user_id'", "AssertionError: assert 1 == 2", "TypeError: unsupported operand",
    "ValueError: bad", "builtins.RuntimeError: boom", "java.lang.IllegalStateException: closed",
])
def test_camelcase_exception_names_are_errors(line):
    assert _has_error(line)
    # Prioritised by log trimming ...
    text = line + "\n" + "".join(f"noise {i}\n" for i in range(300))
    assert line in prune_text(text, max_lines=10)["pruned"]
    # ... and protected from message compression.
    msg = {"role": "tool", "content": f"Ran the suite. {line}. " + "More output follows here. " * 30}
    assert prune_messages([msg])["decisions"][0]["action"] == "KEEP"


def test_error_regex_is_not_overbroad():
    assert not _has_error("terror and mirrors, all is fine")
    assert not _has_error("errorless run")


# ---- C10: no content redaction -----------------------------------------------


def test_source_code_with_secret_like_names_is_never_rewritten():
    code = "def login(raw):\n    password = hash_password(raw)\n    token = issue_token(user)\n    return token\n"
    assert prune_text(code * 3)["pruned"] == code * 3
    chat = prune_messages([{"role": "tool", "content": "password = hash_password(raw). Then more text. " * 20}])
    assert "[REDACTED]" not in chat["messages"][0]["content"]
    convo = Convo()
    convo.tool(code * 60)
    sent = prune_anthropic_tail(convo.body(), [])
    assert "password = hash_password(raw)" in _tool_result(sent["messages"][-1])["content"]


# ---- C8 / C11 / C12: explicit elision markers --------------------------------


def test_consecutive_run_marker_and_exact_line_matching():
    out = prune_text("ping ok\n" * 5 + "ping ok \n" + "    indented\n" + "  indented\n")["pruned"]
    assert out == "ping ok [×5]\nping ok \n    indented\n  indented\n"


def test_trimmed_logs_mark_every_gap_and_respect_the_budget():
    lines = [f"step {i}" for i in range(300)]
    lines[10] = "ERROR: disk full"
    out = prune_text("\n".join(lines) + "\n", max_lines=20)["pruned"].splitlines()
    assert len(out) <= 20
    assert out[0] == "[... 10 lines omitted ...]" and out[1] == "ERROR: disk full"
    assert out[2].startswith("[... ") and out[2].endswith(" lines omitted ...]")
    assert out[-1] == "step 299"
    omitted = sum(int(line.split()[1]) for line in out if line.startswith("[... "))
    assert omitted + sum(1 for line in out if not line.startswith("[... ")) == 300


def test_code_is_never_cut_at_sentence_punctuation():
    """v0.3.1 kept only a tool result's "first sentence", which cut TSX at
    `{open ?` and Python at `x.y`. Without offload nothing is ever truncated."""
    tsx = "export function Menu({ open }) {\n  return <div>{open ? <List /> : null}</div>;\n}\n" * 12
    msgs = [{"role": "user", "content": "go"}, {"role": "tool", "content": tsx},
            *({"role": "tool", "content": f"step {i}"} for i in range(6))]
    result = prune_messages(msgs, recency_tail=0)
    assert result["messages"][1]["content"] == tsx
    body = {"model": "m", "messages": [
        {"role": "user", "content": [{"type": "text", "text": "go"}]},
        {"role": "assistant", "content": [{"type": "tool_use", "id": "t1", "name": "Read", "input": {}}]},
        {"role": "user", "content": [{"type": "tool_result", "tool_use_id": "t1", "content": tsx}]},
    ]}
    assert prune_anthropic(body, recency_tail=0)["messages"] == body["messages"]


def test_frames_dedup_within_one_traceback_but_chained_tracebacks_stay_whole():
    frame_a = '  File "app.py", line 10, in recurse\n    return recurse(n - 1)\n'
    frame_b = '  File "lib.py", line 4, in helper\n    raise KeyError(key)\n'
    first = "Traceback (most recent call last):\n" + frame_a * 6 + frame_b + "KeyError: 'a'\n"
    chained = (
        "\nDuring handling of the above exception, another exception occurred:\n\n"
        "Traceback (most recent call last):\n" + frame_a + frame_b + "ValueError: wrapped\n"
    )
    out = prune_text(first + chained)["pruned"]
    assert out.count('File "app.py"') == 2  # once per traceback
    assert out.count('File "lib.py"') == 2
    assert "[... 10 repeated frame lines omitted ...]" in out
    assert "KeyError: 'a'" in out and "ValueError: wrapped" in out
    # Two separate tracebacks in one log (e.g. a retry) are both kept.
    assert prune_text(first + first)["pruned"].count("Traceback (most recent call last):") == 2
    assert prune_text(first + first)["pruned"].count('File "lib.py"') == 2


# ---- C9: offload integrity -----------------------------------------------------


def _unwritable(tmp_path: Path) -> Path:
    blocker = tmp_path / "blocker"
    blocker.write_text("x", encoding="utf-8")
    return blocker / "sub"


def test_tail_trims_only_after_a_successful_offload_write(tmp_path):
    convo = Convo()
    convo.tool(noisy_log(1))
    convo.tool(noisy_log(2))
    body = convo.body()

    ok = prune_anthropic_tail(body, [], offload=Offloader(tmp_path / "off"))
    trimmed = _tool_result(ok["messages"][2])["content"]
    assert len(trimmed.splitlines()) <= 81 and "lines omitted" in trimmed
    assert read_pointer(find_pointers(trimmed)[0]) == noisy_log(1)

    warnings: list[str] = []
    failing = Offloader(_unwritable(tmp_path), warn=warnings.append)
    bad = prune_anthropic_tail(body, [], offload=failing)
    for msg, seed in ((bad["messages"][2], 1), (bad["messages"][4], 2)):
        content = _tool_result(msg)["content"]
        assert "lines omitted" not in content and not find_pointers(content)
        for i in range(200):  # every unique line survives
            assert f"compiled module chunk_{seed}_{i} " in content
        assert "WARNING: asset size limit exceeded for bundle main.js [×40]" in content
    assert len(warnings) == 1 and "cannot write offload files" in warnings[0]


def test_cli_text_prune_keeps_all_lines_when_offload_fails(tmp_path, monkeypatch, capsys):
    text = "".join(f"unique line {i} with some words\n" for i in range(400))
    monkeypatch.setattr(sys, "stdin", io.StringIO(text))
    cli_mod.main(["prune", "--offload-dir", str(_unwritable(tmp_path))])
    captured = capsys.readouterr()
    assert captured.out == text
    assert captured.err.count("cannot write offload files") == 1


def test_offload_dir_gets_gitignore_only_when_vexel_creates_it(tmp_path):
    created = tmp_path / "new" / "off"
    assert Offloader(created).offload(noisy_log(1), 500)
    assert (created / ".gitignore").read_text(encoding="utf-8") == "*\n"

    existing = tmp_path / "mine"
    existing.mkdir()
    assert Offloader(existing).offload(noisy_log(1), 500)
    assert not (existing / ".gitignore").exists()
    assert not [p for p in existing.iterdir() if p.suffix == ".tmp"]  # temp files cleaned up


def test_offload_replaces_a_planted_symlink_instead_of_writing_through_it(tmp_path):
    import hashlib

    off_dir = tmp_path / "off"
    off_dir.mkdir()
    victim = tmp_path / "victim.txt"
    victim.write_text("precious", encoding="utf-8")
    text = noisy_log(1)
    target = off_dir / f"{hashlib.sha256(text.encode()).hexdigest()[:12]}.txt"
    try:
        os.symlink(victim, target)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks not permitted here")
    pointer = Offloader(off_dir).offload(text, 500)
    assert victim.read_text(encoding="utf-8") == "precious"
    assert not target.is_symlink() and read_pointer(pointer) == text


# ---- X10: chat route never drops assistant messages ----------------------------


def test_chat_route_keeps_role_alternation_for_duplicate_assistant_turns():
    reply = "Working on it now: reading the retry module, then the tests, then the config loader. " * 3
    msgs = [
        {"role": "system", "content": "Be brief."},
        {"role": "user", "content": "first"},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "second"},
        {"role": "assistant", "content": reply},
        {"role": "user", "content": "third"},
    ]
    result = prune_messages(msgs)
    assert [m["role"] for m in result["messages"]] == [m["role"] for m in msgs]
    assert result["messages"][4]["content"] == ASSISTANT_DUPLICATE_STUB
    assert not any(d["action"] == "DROP" for d in result["decisions"])
    assert result["cache_safe"] is False and result["prefix_preserved"] is True  # X7


# ---- proxy: X1 / X2 / C4 / X3 ------------------------------------------------


class Recorder:
    def __init__(self) -> None:
        self.requests: list[httpx.Request] = []

    def handler(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return httpx.Response(200, json={"type": "message", "choices": [], "content": []})


def _app(recorder: Recorder, target: str | None = None, **kwargs) -> TestClient:
    client = httpx.AsyncClient(transport=httpx.MockTransport(recorder.handler))
    return TestClient(create_app(target, upstream=ANTHROPIC_UPSTREAM, client=client, log=lambda _l: None, **kwargs))


def test_query_strings_are_forwarded_and_azure_api_key_is_allowed():
    rec = Recorder()
    body = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    with _app(rec, "https://azure.test/openai/deployments/gpt") as tc:
        tc.post("/v1/messages?beta=true", json=body, headers=ANTHROPIC_HEADERS)
        tc.post("/v1/chat/completions?api-version=2024-10-21", json=body, headers={"api-key": "azure-key-123"})
        tc.post("/v1/messages/count_tokens?beta=true", json=body, headers=ANTHROPIC_HEADERS)
    assert str(rec.requests[0].url) == f"{ANTHROPIC_UPSTREAM}/v1/messages?beta=true"
    assert str(rec.requests[1].url) == "https://azure.test/openai/deployments/gpt/chat/completions?api-version=2024-10-21"
    assert rec.requests[1].headers["api-key"] == "azure-key-123"
    assert str(rec.requests[2].url) == f"{ANTHROPIC_UPSTREAM}/v1/messages/count_tokens?beta=true"


def test_anthropic_routes_pass_client_identity_and_all_anthropic_headers():
    rec = Recorder()
    headers = {
        **ANTHROPIC_HEADERS,
        "user-agent": "claude-cli/2.1.0 (external, cli)",
        "x-app": "cli",
        "anthropic-beta": "prompt-caching-2024-07-31",
        "anthropic-dangerous-direct-browser-access": "true",
        "anthropic-future-header": "on",
        "x-internal-secret": "nope",
    }
    body = {"model": "m", "max_tokens": 5, "messages": [{"role": "user", "content": "hi"}]}
    with _app(rec) as tc:
        tc.post("/v1/messages", json=body, headers=headers)
        tc.post("/v1/messages/count_tokens", json=body, headers=headers)
    for req in rec.requests:
        assert req.headers["user-agent"] == "claude-cli/2.1.0 (external, cli)"
        assert "python-httpx" not in req.headers["user-agent"]
        assert req.headers["x-app"] == "cli"
        for name in ("anthropic-version", "anthropic-beta", "anthropic-dangerous-direct-browser-access",
                     "anthropic-future-header"):
            assert req.headers[name] == headers[name]
        assert "x-internal-secret" not in req.headers


def test_unchanged_requests_are_forwarded_as_the_exact_client_bytes():
    rec = Recorder()
    # Lone UTF-16 surrogate (valid JSON, not encodable as UTF-8) plus unusual formatting.
    raw = (b'{ "model":"m",  "max_tokens":5, "messages":[{"role":"user",'
           b'"content":"pasted \\ud83d half an emoji"}] }')
    with _app(rec, "https://oai.test/v1") as tc:
        resp_a = tc.post("/v1/messages", content=raw, headers={**ANTHROPIC_HEADERS, "content-type": "application/json"})
        resp_c = tc.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert resp_a.status_code == 200 and resp_c.status_code == 200
    assert rec.requests[0].content == raw and rec.requests[1].content == raw


def test_pruned_body_with_a_lone_surrogate_is_still_forwarded():
    rec = Recorder()
    out = "result with \ud83d lone surrogate. " + "same output line repeated. " * 30
    body = {"model": "m", "messages": [
        {"role": "user", "content": "go"},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "a", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "a", "content": out},
        {"role": "assistant", "content": None, "tool_calls": [
            {"id": "b", "type": "function", "function": {"name": "x", "arguments": "{}"}}]},
        {"role": "tool", "tool_call_id": "b", "content": out},
    ]}
    raw = json.dumps(body).encode("ascii")  # ensure_ascii escapes the surrogate
    # Stateless chat pruning (v0.4's tracked chat route would pass a first request
    # that already has history through untouched, so nothing would be re-encoded).
    with _app(rec, "https://oai.test/v1", epoch_threshold=0, chat_prefix_tracking=False) as tc:
        resp = tc.post("/v1/chat/completions", content=raw, headers={"content-type": "application/json"})
    assert resp.status_code == 200
    sent = json.loads(rec.requests[0].content)
    assert sent["messages"][-1]["content"] == "[vexel: duplicate of earlier tool_result a (x)]"
    assert sent["messages"][2]["content"] == out


@pytest.mark.parametrize("fail_midway", [False, True])
def test_streamed_upstream_response_is_always_closed(fail_midway):
    """Also when the upstream stream dies mid-relay: then Starlette never runs
    the response's background task, so only relay()'s `finally` closes it."""
    closed: list[bool] = []

    class TrackedStream(httpx.AsyncByteStream):
        async def __aiter__(self):
            yield b'data: {"type":"ping"}\n\n'
            if fail_midway:
                raise httpx.ReadError("upstream connection reset")
            yield b'data: {"type":"message_stop"}\n\n'

        async def aclose(self) -> None:
            closed.append(True)

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, headers={"content-type": "text/event-stream"}, stream=TrackedStream())

    client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
    body = {"model": "m", "max_tokens": 5, "stream": True, "messages": [{"role": "user", "content": "hi"}]}
    with TestClient(create_app(None, upstream=ANTHROPIC_UPSTREAM, client=client, log=lambda _l: None)) as tc:
        if fail_midway:
            with pytest.raises(httpx.ReadError):
                with tc.stream("POST", "/v1/messages", json=body, headers=ANTHROPIC_HEADERS) as resp:
                    b"".join(resp.iter_raw())
        else:
            with tc.stream("POST", "/v1/messages", json=body, headers=ANTHROPIC_HEADERS) as resp:
                assert b"".join(resp.iter_raw()).endswith(b'"message_stop"}\n\n')
    assert closed


# ---- X8: Windows cp1252 pipes ------------------------------------------------


def _cp1252_stdio(monkeypatch, stdin_bytes: bytes = b"") -> io.BytesIO:
    out = io.BytesIO()
    monkeypatch.setattr(sys, "stdin", io.TextIOWrapper(io.BytesIO(stdin_bytes), encoding="cp1252"))
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(out, encoding="cp1252"))
    return out


def test_prune_reads_and_writes_utf8_on_cp1252_pipes(monkeypatch):
    # 0x81 (in "ā") is undefined in cp1252: a cp1252 decode would crash.
    text = "ā → 中文 ok\n" * 5 + "done\n"
    out = _cp1252_stdio(monkeypatch, text.encode("utf-8"))
    cli_mod.main(["prune"])
    sys.stdout.flush()
    written = out.getvalue().decode("utf-8")
    assert "ā → 中文 ok [×5]" in written and "done" in written


def test_wrap_decodes_utf8_and_merges_stderr(monkeypatch):
    script = (
        "import sys; sys.stdout.buffer.write('out ā → 中\\n'.encode()); sys.stdout.flush(); "
        "sys.stderr.buffer.write('err ā\\n'.encode()); sys.stderr.flush()"
    )
    out = _cp1252_stdio(monkeypatch)
    with pytest.raises(SystemExit) as exc:
        cli_mod.main(["wrap", "--", sys.executable, "-c", script])
    assert exc.value.code == 0
    written = out.getvalue().decode("utf-8").replace("\r\n", "\n")
    assert written == "out ā → 中\nerr ā\n"
