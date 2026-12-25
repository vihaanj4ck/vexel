"""v0.5.1: a message the API has answered is never changed, on any /v1/messages route.

Everything here runs against `strict_api.StrictAnthropic`, which refuses a request with
HTTP 400 if the history before a `thinking` block is not the one it was produced from."""

from __future__ import annotations

import copy
import hashlib
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from strict_api import Agent, StrictAnthropic, meaning, tool_outputs  # noqa: E402
from vexel_cli import cli  # noqa: E402
from vexel_cli.core import PRUNER_VERSION  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, conversation_key, strip_cache_control  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402


def noisy(seed: object, lines: int = 400) -> str:
    return "".join(f"compiled chunk_{seed}_{i} in {i % 7} ms\n" for i in range(lines))


class Vexel:
    """A proxy in front of `api`. `restart()` is a new process with the same disk."""

    def __init__(self, api: StrictAnthropic, tmp: Path, **app) -> None:
        self.api, self.tmp, self.app = api, tmp, app
        self.restart()

    def restart(self) -> None:
        self.log: list[str] = []
        self.offload = Offloader(self.tmp / "off")
        options = {"prefix_tracker": PrefixTracker(state_dir=self.tmp / "state", warn=self.log.append), **self.app}
        self.http = TestClient(create_app(
            None, upstream="https://a.test", client=httpx.AsyncClient(transport=self.api.transport),
            offload=self.offload, log=self.log.append, **options))

    def post(self, body: dict, path: str = "/v1/messages"):
        self.sent = json.dumps(body, indent=1).encode()  # not the proxy's own formatting
        return self.http.post(path, content=self.sent)

    def count(self, body: dict):
        return self.post(body, "/v1/messages/count_tokens")

    @property
    def stats(self) -> dict:
        return self.http.get("/vexel/stats").json()

    def state(self) -> dict[str, bytes]:
        return {p.name: p.read_bytes() for p in (self.tmp / "state").glob("*")}


@pytest.fixture
def api() -> StrictAnthropic:
    return StrictAnthropic()


@pytest.fixture
def vexel(api, tmp_path) -> Vexel:
    return Vexel(api, tmp_path)


# ---- the fake itself ----------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens"])
def test_the_strict_api_refuses_a_changed_history_only(api, path):
    agent = Agent(api, api.direct)
    agent.ask("go", run="make")
    agent.result("some output")
    good = agent.body()
    good["messages"].append({"role": "user", "content": "next"})
    assert api.direct(good, path).status_code == 200

    same = copy.deepcopy(good)  # another marker, another form: the same prompt
    same["messages"][0]["content"] = "go"
    same["messages"][2]["content"][0]["cache_control"] = {"type": "ephemeral"}
    assert api.direct(same, path).status_code == 200

    for change in (lambda b: b["messages"][2]["content"][0].update(content="trimmed"),
                   lambda b: b["messages"][0].update(content="Go"),
                   lambda b: b.update(system="another"), lambda b: b.update(tools=[])):
        bad = copy.deepcopy(good)
        change(bad)
        assert api.direct(bad, path).status_code == 400
    after = copy.deepcopy(good)  # after the last thinking block nothing is bound yet
    after["messages"][-1]["content"] = "something else"
    assert api.direct(after, path).status_code == 200


# ---- H1: conversations without prompt caching -------------------------------------------------


@pytest.mark.parametrize("cached", [True, False])
def test_h1_a_long_loop_is_never_refused(api, vexel, cached):
    agent = Agent(api, vexel.post, cached=cached)
    assert agent.ask("go", run="make 0").status_code == 200
    for n in range(12):
        output = noisy(n % 5)  # large, and repeated later on
        assert agent.result(output, run=f"make {(n + 1) % 5}").status_code == 200, f"turn {n}"
    outputs = tool_outputs(api.messages)
    assert api.rejected == [] and len(outputs) == 12
    assert all(find_pointers(o) for o in outputs[:5])  # trimmed when it was new ...
    assert all(o.startswith("[vexel: duplicate of earlier") for o in outputs[5:])
    assert read_pointer(find_pointers(outputs[0])[0]) == noisy(0)
    assert "prefix kept=23 msg" in vexel.log[-1]


def test_h1_repeated_assistant_text_is_never_stubbed(api, vexel):
    """What v0.5.0 did to a request that caches no message."""
    text = "I will now look at the very same thing once more. " * 12
    agent = Agent(api, vexel.post, cached=False)
    for _ in range(4):
        agent.ask("again")
        agent.history[-1]["content"][-1]["text"] = text
        agent.history[-1]["content"].pop(0)  # its thinking does not belong to this text
    agent.ask("and now?")
    assert api.raw[-1] == vexel.sent


def test_h1_an_uncached_conversation_survives_a_restart(api, vexel):
    agent = Agent(api, vexel.post, cached=False)
    agent.ask("go", run="make a")
    assert vexel.state() == {}  # a single request (a title, a summary) leaves no record behind
    agent.result(noisy("a"), run="make b")
    assert len(vexel.state()) == 1
    vexel.restart()
    assert agent.result(noisy("b")).status_code == 200
    assert all(map(find_pointers, tool_outputs(api.messages)))


@pytest.mark.parametrize("cached", [True, False])
def test_h1_without_tracking_every_request_is_forwarded_unchanged(api, tmp_path, cached):
    vexel = Vexel(api, tmp_path, prefix_tracker=False)
    agent = Agent(api, vexel.post, cached=cached)
    agent.ask("go", run="make")
    for _ in range(8):
        assert agent.result(noisy("same"), run="make").status_code == 200
        assert api.raw[-1] == vexel.sent
    assert vexel.count(agent.body()).status_code == 200 and api.raw[-1] == vexel.sent
    snap = vexel.stats
    assert snap["requests"] == 9 and snap["vexel"]["tokens_pruned"] == 0 and snap["vexel"]["offload_files"] == 0
    assert "tracking off: forwarded unchanged" in vexel.log[-1] and "0.0% saved" in vexel.log[-1]


# ---- H2: turns sent without Vexel, and the two forms of a message ---------------------------------


@pytest.mark.parametrize("restart", [False, True])
def test_h2_turns_sent_outside_vexel_stay_as_they_were_sent(api, vexel, restart):
    """`vexel claude`, `claude --continue`, `vexel claude --continue`."""
    agent = Agent(api, vexel.post)
    agent.ask("go", run="ls")
    agent.result("a.py b.py", run="make a")
    agent.post = api.direct
    assert agent.result(noisy("a"), run="make a").status_code == 200
    assert agent.result(noisy("a"), run="make b").status_code == 200
    agent.post = vexel.post
    if restart:
        vexel.restart()
    assert agent.result(noisy("b"), run="make b").status_code == 200
    small, first, second, new = tool_outputs(api.messages)
    assert (small, first, second) == ("a.py b.py", noisy("a"), noisy("a"))
    assert find_pointers(new)  # only what is new is trimmed
    line = next(line for line in vexel.log if "outside Vexel" in line)
    assert "HTTP 400" in line and "forwarded untouched" in line
    assert "prefix kept=3 msg" in vexel.log[-1] and "5 msg not on record passed through untouched" in vexel.log[-1]

    vexel.log.clear()
    assert agent.result(noisy("b")).status_code == 200  # now on record: no gap any more
    assert tool_outputs(api.messages)[:4] == [small, first, second, new]
    assert api.rejected == [] and not any("outside" in line for line in vexel.log)


def as_string(message: dict) -> dict:
    """`message` with every lone text block as a plain string."""
    out = copy.deepcopy(message)
    for holder in (out, *(b for b in out["content"] if isinstance(b, dict) and b.get("type") == "tool_result")):
        inner = holder["content"]
        if isinstance(inner, list) and len(inner) == 1 and inner[0]["type"] == "text":
            holder["content"] = inner[0]["text"]
    return out


def as_blocks(message: dict) -> dict:
    return meaning(message)


FORMS = {"blocks to string": (as_blocks, as_string), "string to blocks": (as_string, as_blocks)}


@pytest.mark.parametrize("restart", [False, True])
@pytest.mark.parametrize("forms", FORMS.values(), ids=FORMS)
def test_h2_a_message_in_its_other_form_is_the_same_message(api, vexel, forms, restart):
    agent = Agent(api, vexel.post)
    before, after = forms
    agent.post = lambda body: vexel.post({**body, "messages": [before(m) for m in body["messages"]]})
    agent.ask("go", run="make a")
    agent.result(noisy("a"), run="make a")
    agent.result(noisy("a"), run="make b")
    held = tool_outputs(api.messages)
    if restart:
        vexel.restart()
    agent.post = lambda body: vexel.post({**body, "messages": [after(m) for m in body["messages"]]})
    assert agent.result(noisy("b")).status_code == 200
    outputs = tool_outputs(api.messages)
    assert outputs[:2] == held and find_pointers(held[0]) and "duplicate" in held[1] and find_pointers(outputs[2])
    assert "prefix kept=5 msg" in vexel.log[-1] and len(vexel.state()) == 1


def test_h2_the_clients_nested_marker_survives_a_change_of_form(api, vexel):
    agent = Agent(api, vexel.post, cached=False)
    agent.ask("go", run="make a")
    agent.result(noisy("a"), run="make b")
    marked = agent.history[2]["content"][0]
    marked["content"] = [{"type": "text", "text": marked["content"], "cache_control": {"type": "ephemeral"}}]
    assert agent.result("ok").status_code == 200
    (block,) = api.messages[2]["content"][0]["content"]
    assert find_pointers(block["text"]) and block["cache_control"] == {"type": "ephemeral"}


def test_h2_the_chat_route_leaves_answered_turns_alone_too(tmp_path):
    tracker, offload = PrefixTracker(warn=lambda _m: None), Offloader(tmp_path / "off")

    def turn(n: int, output: str) -> list[dict]:
        return [{"role": "assistant", "content": None, "tool_calls": [
                    {"id": f"c{n}", "type": "function", "function": {"name": "bash", "arguments": f'{{"command": "m{n}"}}'}}]},
                {"role": "tool", "tool_call_id": f"c{n}", "content": output}]

    history = [{"role": "user", "content": "go"}]
    tracker.prune_chat(history, offload=offload)
    history += [*turn(1, noisy(1)), *turn(2, noisy(2))]  # turn 1 was answered elsewhere
    sent = tracker.prune_chat(history, offload=offload)["messages"]
    assert sent[:4] == history[:4] and find_pointers(sent[4]["content"])
    history += turn(3, noisy(3))
    assert tracker.prune_chat(history, offload=offload)["messages"][:5] == sent


# ---- H2: records saved by v0.4.1 to v0.5.0 --------------------------------------------------------


def _old_digest(value) -> str:
    """How those versions hashed a message: in the exact form it came in."""
    blob = json.dumps(strip_cache_control(value), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    return hashlib.sha256(blob.encode("utf-8", errors="surrogatepass")).hexdigest()


def write_old_record(state: Path, raw: list[dict], sent: list[dict], version: str) -> Path:
    key = prev = _old_digest({"first": raw[0]})
    patches: dict[str, list] = {}
    for a, b in zip(raw, sent):
        prev = hashlib.sha256((prev + _old_digest(a)).encode("ascii")).hexdigest()
        patches[prev] = []
        for j, block in enumerate(a["content"] if isinstance(a["content"], list) else ()):
            inner = block.get("content")
            if isinstance(inner, str) and inner != b["content"][j]["content"]:
                patches[prev].append([j, None, b["content"][j]["content"]])
            for k, part in enumerate(inner if isinstance(inner, list) else ()):
                if part != b["content"][j]["content"][k]:
                    patches[prev].append([j, k, b["content"][j]["content"][k]["text"]])
    state.mkdir(exist_ok=True)
    path = state / f"{key}.json"
    path.write_text(json.dumps({
        "format": 1, "key": key, "pruner_version": version, "created_pruner_version": version, "offload": "x",
        "updated_at": __import__("time").time(), "patches": patches}), encoding="utf-8")
    return path


@pytest.mark.parametrize("version", ["0.4.1", "0.5.0"])
@pytest.mark.parametrize("saved, now", [
    (as_string, as_string), (as_blocks, as_blocks), (as_string, as_blocks), (as_blocks, as_string),
    (lambda m: m, lambda m: m), (lambda m: m, as_string),
], ids=["strings", "blocks", "string to blocks", "blocks to string", "mixed", "mixed to string"])
def test_h2_older_records_are_still_replayed(api, tmp_path, version, saved, now):
    # A session of the old version: two results trimmed, each answered with a thinking block.
    def old_vexel(body: dict):
        old_vexel.sent = [as_sent(saved(m)) for m in body["messages"]]
        old_vexel.raw = [saved(m) for m in body["messages"]]
        return api.direct({**body, "messages": old_vexel.sent})

    def as_sent(message: dict) -> dict:
        return json.loads(json.dumps(message).replace(json.dumps(noisy("a"))[1:-1], "trimmed A")
                          .replace(json.dumps(noisy("b"))[1:-1], "trimmed B"))

    agent = Agent(api, old_vexel)
    agent.ask("go", run="make a")
    agent.result(noisy("a"), run="make b")
    agent.result(noisy("b"), run="make c")
    old = write_old_record(tmp_path / "state", old_vexel.raw, old_vexel.sent, version)
    before = old.read_bytes()

    vexel = Vexel(api, tmp_path)
    agent.post = lambda body: vexel.post({**body, "messages": [now(m) for m in body["messages"]]})
    assert vexel.count({**agent.body(), "messages": [now(m) for m in agent.history]}).status_code == 200
    assert agent.result(noisy("c"), run="make d").status_code == 200
    outputs = tool_outputs(api.messages)
    assert outputs[:2] == ["trimmed A", "trimmed B"] and find_pointers(outputs[2])
    assert "prefix kept=5 msg (byte-identical, restored from disk)" in vexel.log[-1]
    record = json.loads((tmp_path / "state" / f"{conversation_key(agent.body())}.json").read_text(encoding="utf-8"))
    assert record["created_pruner_version"] == version and record["pruner_version"] == PRUNER_VERSION

    vexel.restart()  # from the new record alone, and from there on without the old one
    if old.name != f"{conversation_key(agent.body())}.json":
        assert old.read_bytes() == before  # left as it is, for the version that wrote it
        old.unlink()
    assert agent.result("done").status_code == 200
    assert tool_outputs(api.messages)[:3] == outputs and api.rejected == []


# ---- H3: count_tokens ---------------------------------------------------------------------------


@pytest.mark.parametrize("restart", [False, True])
def test_h3_count_tokens_gets_the_history_as_it_was_sent(api, vexel, restart):
    agent = Agent(api, vexel.post)
    agent.ask("go", run="make a")
    agent.result(noisy("a"), run="make b")
    assert find_pointers(tool_outputs(api.messages)[0])
    if restart:
        vexel.restart()
    stats, state, log = vexel.stats, vexel.state(), list(vexel.log)
    agent.history.append({"role": "user", "content": [
        {"type": "tool_result", "tool_use_id": "toolu_02", "content": noisy("b")}]})
    held = api.messages
    answer = vexel.count(agent.body())
    assert answer.status_code == 200
    assert meaning(api.messages[:3]) == meaning(held) and tool_outputs(api.messages)[1] == noisy("b")  # new: not trimmed
    after = vexel.stats
    for snap in (stats, after):
        snap.pop("uptime_seconds")
    assert after == stats and vexel.state() == state and vexel.log == log
    assert len(vexel.offload.files) == (0 if restart else 1)

    vexel.count({**agent.body(), "messages": [{"role": "user", "content": "another"}]})  # nothing on record
    assert api.raw[-1] == vexel.sent and vexel.state() == state


@pytest.mark.parametrize("body", [b"not json", b"[1]", b'{"messages": 3}', b'{"messages": [1, 2]}', b'{"messages": []}', b""])
def test_h3_a_body_vexel_cannot_read_is_relayed(tmp_path, body):
    seen: list[bytes] = []

    def upstream(request: httpx.Request) -> httpx.Response:
        seen.append(request.content)
        return httpx.Response(200, json={})

    client = httpx.AsyncClient(transport=httpx.MockTransport(upstream))
    http = TestClient(create_app(None, upstream="https://a.test", client=client, log=lambda _l: None))
    assert http.post("/v1/messages/count_tokens", content=body).status_code == 200 and seen == [body]


# ---- H4: a lost record ------------------------------------------------------------------------------


def test_h4_a_missing_record_is_reported_and_the_history_left_alone(api, vexel):
    agent = Agent(api, vexel.post)
    agent.ask("go", run="make a")
    assert not any("warning" in line for line in vexel.log)
    agent.result(noisy("a"), run="make b")
    for path in (vexel.tmp / "state").iterdir():
        path.unlink()
    vexel.restart()
    answer = agent.result(noisy("b"))
    assert api.raw[-1] == vexel.sent and answer.status_code == 400  # Vexel cannot know what was trimmed: it says so
    (warning,) = [line for line in vexel.log if "warning" in line]
    for part in ("no saved record", "5 messages", "forwarded untouched", "HTTP 400", "start a new session"):
        assert part in warning


def test_h4_warnings_about_missing_records_are_bounded(tmp_path):
    warnings: list[str] = []
    tracker = PrefixTracker(warn=warnings.append)
    for i in range(100):
        tracker.prune({"messages": [{"role": "user", "content": f"{i}"}, {"role": "assistant", "content": "a"},
                                    {"role": "user", "content": "b"}]})
    assert 1 < len(warnings) <= 21 and "not be reported" in warnings[-1]


def test_h4_the_save_failure_and_the_help_name_the_risk(tmp_path, capsys):
    (tmp_path / "file").write_text("x", encoding="utf-8")
    warnings: list[str] = []
    tracker = PrefixTracker(state_dir=tmp_path / "file" / "state", warn=warnings.append)
    tracker.prune({"cache_control": {"type": "ephemeral"}, "messages": [{"role": "user", "content": "go"}]})
    assert "cannot save prefix state" in warnings[0] and "HTTP 400" in warnings[0]
    with pytest.raises(SystemExit):
        cli.main(["proxy", "--help"])
    assert "HTTP 400" in " ".join(capsys.readouterr().out.split())


def test_a_pruning_bug_still_replays_what_was_sent(api, vexel, monkeypatch):
    from vexel_cli import prefix_cache

    agent = Agent(api, vexel.post)
    agent.ask("go", run="make a")
    agent.result(noisy("a"), run="make b")
    held = tool_outputs(api.messages)

    def boom(*_a, **_k):
        raise RuntimeError("bug")

    monkeypatch.setattr(prefix_cache, "prune_anthropic_tail", boom)
    assert agent.result(noisy("b")).status_code == 200
    assert tool_outputs(api.messages) == [*held, noisy("b")]
