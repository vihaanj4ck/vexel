"""v0.5.0: Message Threads (`thread: create / continue`), Resumable Messages, and
the other routes under /v1/messages.

The fake upstream keeps threads and a prefix cache the way the API documents
them, so what the proxy sends is checked against what the API would hold."""

from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli.core import _approx_tokens  # noqa: E402
from vexel_cli.launcher import format_receipt  # noqa: E402
from vexel_cli.offload import Offloader, find_pointers, read_pointer  # noqa: E402
from vexel_cli.prefix_cache import PrefixTracker, strip_cache_control  # noqa: E402
from vexel_cli.proxy import create_app  # noqa: E402
from vexel_cli.telemetry import ProxyStats  # noqa: E402
from vexel_cli.threads import StreamedReply, ThreadBook, ThreadState, thread_type  # noqa: E402

SYSTEM = [{"type": "text", "text": "You are Claude Code. " * 2_000}]
TOOLS = [{"name": n, "input_schema": {"type": "object"}} for n in ("Bash", "Read")]
CC = {"type": "ephemeral"}
SESSION = {"x-claude-code-session-id": "s-1"}


def noisy(seed: str, lines: int = 500) -> str:
    return "".join(f"compiled chunk_{seed}_{i} in {i % 7} ms\n" for i in range(lines))


def text(t: str) -> dict:
    return {"role": "user", "content": [{"type": "text", "text": t}]}


def result(call_id: str, output: str) -> dict:
    return {"role": "user", "content": [{"type": "tool_result", "tool_use_id": call_id, "content": output}]}


def call(call_id: str, name: str, **args) -> dict:
    return {"type": "tool_use", "id": call_id, "name": name, "input": args}


def rendered(messages: list[dict]) -> str:
    """What the cache is keyed on: the prompt, not the JSON it came in."""
    return json.dumps([[m["role"], [{k: v for k, v in b.items() if v is not None} for b in m["content"]]]
                       for m in strip_cache_control(messages)], sort_keys=True)


def sse(message: dict) -> bytes:
    """`message` as the API streams it: text and tool input in small pieces."""
    head = {**message, "content": [], "usage": {**message["usage"], "output_tokens": 1}}
    events = [{"type": "message_start", "message": head}]
    for i, block in enumerate(message["content"]):
        if block["type"] == "tool_use":
            raw = json.dumps(block["input"])
            events.append({"type": "content_block_start", "index": i, "content_block": {**block, "input": {}}})
            deltas = [{"type": "input_json_delta", "partial_json": raw[k:k + 7]} for k in range(0, len(raw), 7)]
        else:
            events.append({"type": "content_block_start", "index": i, "content_block": {"type": "text", "text": ""}})
            deltas = [{"type": "text_delta", "text": block["text"]}]
        events += [{"type": "content_block_delta", "index": i, "delta": d} for d in deltas]
        events.append({"type": "content_block_stop", "index": i})
    events += [{"type": "message_delta", "delta": {"stop_reason": "end_turn"},
                "usage": {"output_tokens": message["usage"]["output_tokens"]}}, {"type": "message_stop"}]
    return b"".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n".encode() for e in events)


class Api:
    """Threads and prompt cache of the Messages API."""

    def __init__(self) -> None:
        self.threads: dict[str, dict] = {}
        self.cache: set[str] = set()
        self.raw: list[bytes] = []
        self.prompts: list[dict] = []  # what the model saw: the whole conversation of every request
        self.replies: list[list[dict]] = []
        self.n = 0

    def expire(self) -> None:
        self.threads.clear()

    @staticmethod
    def _error(status: int, code: str) -> httpx.Response:
        return httpx.Response(status, headers={"x-should-retry": "false", "request-id": "req_1"}, content=json.dumps(
            {"type": "error", "error": {"type": "not_found_error", "message": code,
                                        "details": {"error_code": code}}}, indent=1).encode())

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.raw.append(request.content)
        if not request.url.path.endswith("/messages"):
            return httpx.Response(200, json={"input_tokens": 77})
        body = json.loads(request.content)
        thread = body.get("thread") or {}
        prompt = {"system": body.get("system"), "tools": body.get("tools"), "messages": body["messages"]}
        if thread.get("type") == "continue":
            assert "system" not in body and "tools" not in body
            held = self.threads.pop(thread["previous_message_id"], None)
            if held is None:
                return self._error(404, "thread_not_found")
            prompt = {**held, "messages": held["messages"] + body["messages"]}
        prompt = copy.deepcopy(prompt)
        self.prompts.append(prompt)
        self.n += 1
        content = self.replies.pop(0) if self.replies else [{"type": "text", "text": f"ok {self.n}"}]

        base = json.dumps([prompt["system"], prompt["tools"]])
        prefixes = [base + rendered(prompt["messages"][:i])
                    for i in range(1, len(prompt["messages"]) + 1)]
        read = max((_approx_tokens(p) for p in prefixes if p in self.cache), default=0)
        total = _approx_tokens(prefixes[-1])
        self.cache.add(prefixes[-1])
        message = {"id": f"msg_{self.n}", "type": "message", "role": "assistant", "model": body["model"],
                   "content": content, "stop_reason": "end_turn",
                   "usage": {"input_tokens": 2, "output_tokens": 9, "cache_read_input_tokens": read,
                             "cache_creation_input_tokens": total - read}}
        if thread:
            self.threads[message["id"]] = {
                **prompt, "messages": prompt["messages"] + [{"role": "assistant", "content": content}]}
        if body.get("stream"):
            return httpx.Response(200, headers={"content-type": "text/event-stream"}, content=sse(message))
        return httpx.Response(200, json=message)


class Client:
    """Claude Code: keeps the conversation, continues the thread, replays it on 404."""

    def __init__(self, tmp_path: Path, *, stream: bool = True, state: bool = True, **app) -> None:
        self.api = Api()
        self.tmp, self.stream, self.state, self.app = tmp_path, stream, state, app
        self.history: list[dict] = []
        self.previous: str | None = None
        self.start()

    def start(self) -> None:
        """A fresh proxy process (the API and the client stay)."""
        off = Offloader(self.tmp / "off")
        self.stats, self.log = ProxyStats(offload=off), []
        options = {"prefix_tracker": PrefixTracker(state_dir=self.tmp / "state" if self.state else None), **self.app}
        upstream = httpx.AsyncClient(transport=httpx.MockTransport(self.api))
        self.http = TestClient(create_app(None, upstream="https://a.test", client=upstream, offload=off,
                                          stats=self.stats, log=self.log.append, **options))

    def post(self, messages: list[dict], thread: dict | None, **extra) -> httpx.Response:
        body = {"model": "claude-opus-5-6", "max_tokens": 99, "stream": self.stream, "cache_control": CC,
                "messages": copy.deepcopy(messages), **extra}
        if thread is not None:
            body["thread"] = thread
        if (thread or {}).get("type") != "continue":
            body.update(system=SYSTEM, tools=TOOLS)
        self.sent = json.dumps(body, indent=1).encode()  # not the proxy's own formatting
        return self.http.post("/v1/messages", content=self.sent, headers=SESSION)

    def turn(self, *new: dict, reply: list[dict] | None = None, **extra) -> None:
        if reply:
            self.api.replies = [reply]
        if self.previous is not None:
            answer = self.post(list(new), {"type": "continue", "previous_message_id": self.previous}, **extra)
            if answer.status_code == 200:
                return self._done(new, answer)
            assert answer.status_code == 404
        self._done(new, self.post(self.history + list(new), {"type": "create"}, **extra))

    def _done(self, new, answer) -> None:
        assert answer.status_code == 200
        self.previous = f"msg_{self.api.n}"
        # The client's own form of the reply: other key order, extra fields, a trimmed text.
        content = [{**dict(reversed(list(b.items()))), **({"citations": None} if b["type"] == "text" else {})}
                   for b in self.api.threads[self.previous]["messages"][-1]["content"]]
        self.history += [*copy.deepcopy(list(new)), {"role": "assistant", "content": content}]

    @property
    def vexel(self) -> dict:
        return self.stats.snapshot()["vexel"]

    @property
    def breaks(self) -> dict:
        return self.stats.snapshot()["cache_breaks"]["by_cause"]


def outputs(prompt: dict) -> list[str]:
    return [b["content"] for m in prompt["messages"] if isinstance(m["content"], list)
            for b in m["content"] if b["type"] == "tool_result"]


@pytest.fixture(params=[True, False], ids=["stream", "json"])
def client(request, tmp_path):
    return Client(tmp_path, stream=request.param)


# ---- lifecycle --------------------------------------------------------------------------


def test_the_whole_life_of_a_thread(client):
    client.turn(text("go"), reply=[{"type": "text", "text": "Building."}, call("t1", "Bash", command="make"),
                                   call("t2", "Read", file_path="a.py")])
    client.turn(result("t1", noisy("a")), result("t2", noisy("src")), reply=[call("t3", "Bash", command="make b")])
    bash, read = outputs(client.api.prompts[-1])
    assert find_pointers(bash) and read_pointer(find_pointers(bash)[0]) == noisy("a")  # Bash: trimmed, recoverable
    assert read == noisy("src")  # Read: whole
    saved = _approx_tokens(noisy("a")) - _approx_tokens(bash)
    assert saved > 1_000
    assert (client.vexel["saved_cache_write_tokens"], client.vexel["saved_cache_read_tokens"]) == (saved, 0)

    client.turn(result("t3", "ok"))
    client.turn(text("and now?"))
    # The API still reads the trimmed block on every turn, though no request carries it.
    assert (client.vexel["saved_cache_write_tokens"], client.vexel["saved_cache_read_tokens"]) == (saved, 2 * saved)
    assert client.vexel["tokens_pruned"] == saved

    held = json.dumps([outputs(client.api.prompts[-1]), client.api.prompts[-1]["system"]])
    client.api.expire()
    client.turn(text("back again"))  # 404 thread_not_found, then the full conversation
    assert json.loads(client.api.raw[-1])["thread"] == {"type": "create"}
    assert json.dumps([outputs(client.api.prompts[-1]), client.api.prompts[-1]["system"]]) == held
    assert client.vexel["tokens_pruned"] == saved and client.vexel["offload_files"] == 1

    client.turn(text("one more"))  # and the new thread goes on
    assert json.loads(client.api.raw[-1])["thread"]["type"] == "continue"
    assert client.vexel["saved_cache_read_tokens"] >= 3 * saved
    assert client.breaks == {}
    snap = client.stats.snapshot()
    assert (snap["requests"], snap["errors"], snap["expired_threads"]) == (7, 0, 1)
    assert "  Requests   7, 1 expired thread  |  claude-opus-5-6" in format_receipt(snap)
    assert "thread expired" in client.log[4] and client.log[4].endswith("-> 404")


def test_a_replay_reads_everything_the_thread_had_cached(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", noisy("a")), reply=[call("t2", "Bash", command="make b")])
    client.turn(result("t2", noisy("b")))
    client.api.expire()
    before = client.vexel["saved_cache_read_tokens"]
    client.turn(text("again"))
    assert rendered(client.api.prompts[-1]["messages"]).startswith(rendered(client.api.prompts[-2]["messages"])[:-1])
    total = sum(_approx_tokens(noisy(s)) for s in "ab") - sum(map(_approx_tokens, outputs(client.api.prompts[-1])))
    assert client.vexel["saved_cache_read_tokens"] - before == total and client.breaks == {}


def test_a_duplicate_on_a_thread_names_the_result_the_api_holds(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", noisy("a")), reply=[call("t2", "Bash", command="make")])
    client.turn(result("t2", noisy("a")), reply=[call("t3", "Bash", command="cat $F")])
    client.turn(result("t3", noisy("a")))  # another call returning the original: a read-back, sent whole
    first, stub, back = outputs(client.api.prompts[-1])
    assert find_pointers(first) and stub.startswith("[vexel: duplicate of earlier tool_result t1") and back == noisy("a")
    client.api.expire()
    client.turn(text("x"))
    assert outputs(client.api.prompts[-1]) == [first, stub, back]


def test_a_stub_is_not_replayed_once_its_source_left_the_history(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", noisy("a")), reply=[call("t2", "Bash", command="make")])
    client.turn(result("t2", noisy("a")))
    del client.history[1:3]  # t1 and its result
    client.api.expire()
    client.turn(text("x"))
    (only,) = outputs(client.api.prompts[-1])
    assert "duplicate" not in only and read_pointer(find_pointers(only)[0]) == noisy("a")


def test_the_same_continue_sent_twice_is_the_same_request(client):
    """A dropped stream: the client sends the request again, or replays."""
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    thread = {"type": "continue", "previous_message_id": client.previous}
    held = copy.deepcopy(client.api.threads)
    client.post([result("t1", noisy("a"))], thread)
    pruned = client.vexel["tokens_pruned"]
    client.api.threads = held
    client.post([result("t1", noisy("a"))], thread)
    assert client.api.raw[-1] == client.api.raw[-2] and client.vexel["tokens_pruned"] == pruned > 0


def test_a_thread_without_any_cache_breakpoint_is_still_tracked(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")], cache_control=None)
    client.turn(result("t1", noisy("a")), cache_control=None)
    held = outputs(client.api.prompts[-1])
    client.api.expire()
    client.turn(text("x"), cache_control=None)
    assert find_pointers(held[0]) and outputs(client.api.prompts[-1]) == held


def test_breakpoints_the_api_keeps_count_for_requests_without_one(client):
    marked = result("t1", noisy("a"))
    marked["content"][0]["cache_control"] = CC
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")], cache_control=None)
    client.turn(marked, cache_control=None)
    saved = client.vexel["saved_cache_write_tokens"]
    assert saved > 1_000
    client.turn(text("x"), cache_control=None)
    assert client.vexel["saved_cache_read_tokens"] == saved


def test_a_real_break_on_a_thread_is_still_reported(client):
    client.turn(text("go " * 3_000), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", "ok"))
    client.api.cache.clear()
    client.turn(text("x"))
    assert list(client.breaks) == ["upstream_eviction"]


def test_pause_turn_continues_with_no_messages(client):
    client.turn(text("go"))
    client.turn()
    client.turn(text("x"))
    assert client.stats.snapshot()["requests"] == 3 and client.breaks == {}


# ---- threads the proxy did not see ---------------------------------------------------------


def test_an_unknown_previous_message_is_passed_through(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make"), call("t2", "Read", file_path="a.py")])
    client.start()  # the proxy was restarted in the middle of the thread
    client.turn(result("t1", noisy("a")), result("t2", noisy("a")), reply=[call("t3", "Bash", command="make b")])
    assert client.api.raw[-1] == client.sent  # the client's exact bytes, duplicates included
    client.turn(result("t3", noisy("b")))  # this call was seen: trimmed as usual
    a, src, b = held = outputs(client.api.prompts[-1])
    assert a == src == noisy("a") and find_pointers(b)
    client.api.expire()
    client.turn(text("x"))
    assert outputs(client.api.prompts[-1]) == held  # what went out untouched stays untouched
    assert client.breaks == {}


@pytest.mark.parametrize("previous", [None, 7, "", "msg_nope"])
def test_malformed_continues_reach_the_api_unchanged(client, previous):
    thread = {"type": "continue", "previous_message_id": previous}
    if previous is None:
        del thread["previous_message_id"]
    if previous in (None, 7):
        client.api.threads[previous] = {"system": None, "tools": None, "messages": []}
        thread = {"type": "continue", "previous_message_id": "msg_nope"} if previous is None else thread
    answer = client.post([result("t9", noisy("a"))], thread)
    assert client.api.raw[-1] == client.sent and answer.status_code in (200, 404)


def test_a_restarted_proxy_replays_what_threads_sent(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", noisy("a")), reply=[call("t2", "Bash", command="make b")])
    client.turn(result("t2", noisy("b")))
    held = outputs(client.api.prompts[-1])
    client.start()
    client.api.expire()
    client.turn(text("x"))
    assert all(map(find_pointers, held)) and outputs(client.api.prompts[-1]) == held
    assert client.vexel["offload_files"] == 0  # replayed, not trimmed again


def test_without_prefix_tracking_a_continue_is_never_changed(tmp_path):
    client = Client(tmp_path, prefix_tracker=False)
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")])
    client.turn(result("t1", noisy("a")))
    assert client.api.raw[-1] == client.sent and client.breaks == {}


# ---- the parts --------------------------------------------------------------------------------


def test_streamed_replies_survive_odd_events():
    reply = StreamedReply()
    for event in ({"type": "message_start", "message": {"id": "m"}}, {"type": "ping"}, "x",
                  {"type": "content_block_start", "index": 0, "content_block": call("t", "Bash")},
                  {"type": "content_block_delta", "index": 0, "delta": {"type": "input_json_delta",
                                                                        "partial_json": '{"command": "cat'}}):
        reply.feed(event)
    assert reply.message() is None  # not complete: the thread cannot be continued yet
    reply.feed({"type": "message_stop"})
    assert reply.message()["content"][0]["input"] == '{"command": "cat'  # cut off, but still there to look at


def test_the_book_is_bounded_and_keeps_the_last_two_of_a_thread():
    from vexel_cli.core import TailContext

    book = ThreadBook(max_threads=5, ttl_seconds=10)
    parent = None
    for n in range(20):
        book.add(ThreadState("k", n, TailContext(), parent=parent), {"id": f"m{n}", "content": []}, 0.0)
        parent = f"m{n}"
    assert len(book) == 2 and book.get("m19", 5.0) and book.get("m18", 5.0) and not book.get("m17", 5.0)
    assert book.get("m19", 11.0) is None and book.get(None, 0.0) is None
    for n in range(20):
        book.add(ThreadState("k", 0, TailContext()), {"id": f"o{n}", "content": []}, 1.0)
    assert len(book) == 5
    assert [thread_type({"thread": t}) for t in (None, "create", {"type": "none"}, {"type": "create"})] == [
        None, None, None, "create"]


# ---- Resumable Messages --------------------------------------------------------------------------


ON = {"resumption": {"type": "enabled"}}
RESUME = {"resumption": {"type": "enabled", "token": "Er0B"}}
PAUSED = {"role": "assistant", "content": [{"type": "text", "text": "part one"}]}


def reply(*blocks: dict) -> dict:
    return {"role": "assistant", "content": list(blocks)}


def step(n: int) -> list[dict]:
    return [reply(call(f"t{n}", "Bash", command=f"make {n}")), result(f"t{n}", noisy(str(n)))]


def parsed(raw: bytes) -> str:
    """The request with its keys in the order they were sent, without what a resuming request may change."""
    body = json.loads(raw)
    return json.dumps({k: v for k, v in body.items() if k not in ("messages", "resumption", "thread")})


def test_a_tool_loop_that_always_enables_resumption_is_trimmed_like_any_other(tmp_path):
    seen = []
    for n, extra in enumerate(({}, ON)):
        client = Client(tmp_path / str(n), state=False)
        history = [text("go")]
        for turn in range(5):
            client.post(history, None, **extra)
            history += step(turn)
        client.post(history, None, **extra)
        sent = [p["messages"] for p in client.api.prompts]
        assert all(b[:len(a)] == a for a, b in zip(sent, sent[1:]))  # history is only ever added to
        assert all(map(find_pointers, outputs(client.api.prompts[-1]))) and client.breaks == {}
        seen.append(client.vexel["tokens_pruned"])
    assert seen[0] == seen[1] > 5_000


def test_enabling_resumption_later_does_not_change_the_history(client):
    history = [text("go")]
    client.post(history, None)
    history += step(1)
    client.post(history, None)
    before = client.api.prompts[-1]["messages"]
    assert find_pointers(outputs(client.api.prompts[-1])[0])
    for extra in (ON, {}, ON):
        history += [reply({"type": "text", "text": "ok"}), text("go on")]
        client.post(history, None, **extra)
        assert client.api.prompts[-1]["messages"][:3] == before
    assert client.breaks == {}


def test_a_resumed_turn_repeats_the_paused_request(client):
    history = [text("go")]
    client.post(history, None, **ON)
    history += step(1)
    client.post(history, None, **ON)
    paused, raw = client.api.prompts[-1]["messages"], client.api.raw[-1]
    pruned = client.vexel["tokens_pruned"]
    client.start()  # also after a restart
    client.api.cache.clear()  # the turn took longer than the cache lives
    client.post([*history, PAUSED], None, **RESUME)
    assert client.api.prompts[-1]["messages"] == [*paused, PAUSED] and find_pointers(outputs(client.api.prompts[-1])[0])
    assert parsed(client.api.raw[-1]) == parsed(raw)  # key order included
    assert client.vexel["tokens_pruned"] == 0 < pruned and client.breaks == {}
    assert "resumed turn: 3 msg as sent before" in client.log[-1]
    client.post([*history, PAUSED, text("next")], None, **ON)
    assert client.api.prompts[-1]["messages"][:4] == [*paused, PAUSED]


def test_a_resumed_turn_trims_nothing_that_is_not_on_record(client):
    history = [text("go"), *step(1)]
    client.post(history[:1], None, **ON)
    client.post([*history, PAUSED], None, **RESUME)  # the paused request did not go through this proxy
    assert client.api.raw[-1] == client.sent
    client.post([*history, PAUSED, text("next")], None, **ON)
    assert outputs(client.api.prompts[-1]) == [noisy("1")]


def test_resumption_on_a_thread(client):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")], **ON)
    client.turn(result("t1", noisy("a")), **ON)
    held = outputs(client.api.prompts[-1])
    assert find_pointers(held[0]) and read_pointer(find_pointers(held[0])[0]) == noisy("a")
    client.api.cache.clear()
    client.turn(**RESUME)
    assert client.api.raw[-1] == client.sent and client.breaks == {}  # no messages: nothing to change
    client.api.expire()
    client.turn(text("x"), **ON)
    assert outputs(client.api.prompts[-1]) == held and client.breaks == {}


@pytest.mark.parametrize("earlier", [{}, ON])
def test_a_paused_turn_is_resumed_in_a_new_thread(client, earlier):
    client.turn(text("go"), reply=[call("t1", "Bash", command="make")], **earlier)
    client.turn(result("t1", noisy("a")), **earlier)
    client.turn(text("a long guide"), reply=PAUSED["content"], **ON)
    paused = client.api.prompts[-1]["messages"]
    assert find_pointers(outputs(client.api.prompts[-1])[0])
    client.api.expire()
    client.turn(**RESUME)  # 404, then the conversation with the same token
    assert json.loads(client.api.raw[-1])["thread"] == {"type": "create"}
    sent = client.api.prompts[-1]["messages"]
    assert outputs({"messages": sent}) == outputs({"messages": paused}) and len(sent) == len(paused) + 1
    assert client.breaks == {}


def test_without_prefix_tracking_resumption_is_passed_through(tmp_path):
    client = Client(tmp_path, prefix_tracker=False)
    client.post([text("go"), *step(1)], None, **ON)
    assert client.api.raw[-1] == client.sent


# ---- other routes, errors --------------------------------------------------------------------------


@pytest.mark.parametrize("method, path", [
    ("POST", "/v1/messages/count_tokens?beta=true"), ("POST", "/v1/messages/batches"),
    ("GET", "/v1/messages/batches/b_1/results"), ("DELETE", "/v1/messages/batches/b_1"),
])
def test_routes_below_messages_are_relayed_and_not_counted(client, method, path):
    client.turn(text("go"))
    before = client.stats.snapshot()
    body = json.dumps({"model": "m", "messages": [text("go"), result("t1", noisy("a"))]}, indent=3).encode()
    answer = client.http.request(method, path, content=body, headers=SESSION)
    assert answer.json() == {"input_tokens": 77} and client.api.raw[-1] == body
    client.turn(text("x"))
    after = client.stats.snapshot()
    assert after["requests"] == before["requests"] + 1 and after["cache_breaks"]["count"] == 0


def test_errors_reach_the_client_as_the_api_sent_them(client):
    answer = client.post([text("x")], {"type": "continue", "previous_message_id": "msg_gone"})
    assert answer.status_code == 404 and answer.headers["x-should-retry"] == "false"
    assert answer.headers["request-id"] == "req_1"
    assert answer.content == Api._error(404, "thread_not_found").content


@pytest.mark.parametrize("status, code, thread, failed", [
    (404, "thread_not_found", "continue", 0), (404, "not_found_error", "continue", 1),
    (404, "thread_not_found", None, 1), (400, "thread_already_continued", "continue", 1),
])
def test_only_an_expired_thread_is_not_a_failure(client, monkeypatch, status, code, thread, failed):
    monkeypatch.setattr(Api, "__call__", lambda self, request: self._error(status, code))
    answer = client.post([text("x")], thread and {"type": thread, "previous_message_id": "msg_1"})
    snap = client.stats.snapshot()
    assert (snap["errors"], snap["expired_threads"]) == (failed, 1 - failed)
    assert answer.status_code == status and answer.content == Api._error(status, code).content
