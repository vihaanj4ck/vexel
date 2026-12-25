"""Message Threads and Resumable Messages (Anthropic /v1/messages betas).

With `thread: {"type": "create"}` the API keeps the conversation under the id of
its response. The next request says `{"type": "continue", "previous_message_id":
<id>}` and carries only the new messages: no history, no `system`, no `tools`.
What Vexel would otherwise read from the history is remembered here per response
id: the tool calls (which decide what may be trimmed), the results already sent
(duplicates, read-backs) and the trimmed blocks the API still holds.

Each id can be continued once and a thread lives for at most an hour, so the
book is small, in memory only, and keeps a thread's last two responses. A
`continue` of an id it does not know (the proxy was restarted) is forwarded
untouched.

Resumable Messages: a request that only enables them (`resumption: {"type":
"enabled"}`) is a turn like any other. One that carries a token goes on with a
paused response, and the API refuses it (`resumption_request_changed`) unless its
messages are the ones the paused request had. So it is sent the way those were
sent, and nothing in it is trimmed for the first time.
"""

from __future__ import annotations

import json
from collections import OrderedDict
from dataclasses import dataclass, replace
from typing import Any

from vexel_cli.core import TailContext
from vexel_cli.tools import anthropic_tool_calls

MAX_THREADS = 512
# The API deletes a thread one hour after its last use; a response can take a while.
THREAD_TTL_SECONDS = 2 * 3600.0


def thread_type(body: dict[str, Any]) -> str | None:
    """"create", "continue", or None for a request that uses no thread."""
    thread = body.get("thread")
    kind = thread.get("type") if isinstance(thread, dict) else None
    return kind if kind in ("create", "continue") else None


def previous_message_id(body: dict[str, Any]) -> str | None:
    thread = body.get("thread")
    previous = thread.get("previous_message_id") if isinstance(thread, dict) else None
    return previous if isinstance(previous, str) and previous else None


def has_resumption(body: dict[str, Any]) -> bool:
    """True for every request that enables Resumable Messages, with a token or not."""
    return body.get("resumption") is not None


def resumes_a_turn(body: dict[str, Any]) -> bool:
    """True if the request goes on with a paused response (it carries its token)."""
    resumption = body.get("resumption")
    return isinstance(resumption, dict) and bool(resumption.get("token"))


# ---- what the API answered ---------------------------------------------------------


def reply_message(data: Any) -> dict[str, Any] | None:
    """The assistant message of a non-streamed response, or None if it is not one."""
    if not (isinstance(data, dict) and isinstance(data.get("id"), str) and isinstance(data.get("content"), list)):
        return None
    return {"id": data["id"], "role": "assistant", "content": data["content"]}


def thread_expired(data: Any) -> bool:
    """True for the error that says the API no longer has a thread. Clients answer it
    by sending the whole conversation."""
    error = data.get("error") if isinstance(data, dict) else None
    details = error.get("details") if isinstance(error, dict) else None
    return isinstance(details, dict) and details.get("error_code") == "thread_not_found"


class StreamedReply:
    """The same message put together from the events of a stream. Only text and
    `tool_use` blocks are kept."""

    def __init__(self) -> None:
        self.id: str | None = None
        self.complete = False  # `message_stop` arrived: only then can the thread be continued
        self._blocks: dict[int, dict[str, Any]] = {}
        self._parts: dict[int, list[str]] = {}

    def feed(self, event: Any) -> None:
        kind = event.get("type") if isinstance(event, dict) else None
        if kind == "content_block_delta":
            delta = event["delta"]
            part = delta.get("partial_json") if delta["type"] == "input_json_delta" else (
                delta.get("text") if delta["type"] == "text_delta" else None)
            if part and event["index"] in self._blocks:
                self._parts[event["index"]].append(part)
        elif kind == "content_block_start":
            if event["content_block"].get("type") in ("text", "tool_use"):
                self._blocks[event["index"]] = dict(event["content_block"])
                self._parts[event["index"]] = []
        elif kind == "message_start":
            self.id = event["message"]["id"]
        elif kind == "message_stop":
            self.complete = True

    def message(self) -> dict[str, Any] | None:
        if not (self.complete and isinstance(self.id, str)):
            return None
        content = []
        for index, block in sorted(self._blocks.items()):
            joined = "".join(self._parts[index])
            if block["type"] == "text":
                block = {**block, "text": str(block.get("text") or "") + joined}
            elif joined:
                block = {**block, "input": _json_or_text(joined)}
            content.append(block)
        return {"id": self.id, "role": "assistant", "content": content}


def _json_or_text(raw: str) -> Any:
    try:
        return json.loads(raw)
    except ValueError:
        return raw  # cut off or invalid: still searched for the offload directory


# ---- what the API holds --------------------------------------------------------------


@dataclass(frozen=True)
class ThreadState:
    """A conversation as the API stores it after one response."""

    key: str  # the prefix record that says how its messages were sent
    messages: int  # how many messages it has
    context: TailContext
    trimmed: tuple[tuple[int, int, int], ...] = ()  # (message, block, tokens saved) of every trimmed block
    breakpoint: tuple[int, int] | None = None  # the last cache breakpoint, which the API keeps too
    parent: str | None = None  # the response this one continued


class ThreadBook:
    def __init__(self, max_threads: int = MAX_THREADS, ttl_seconds: float = THREAD_TTL_SECONDS) -> None:
        self.max_threads = max_threads
        self.ttl_seconds = ttl_seconds
        self._states: OrderedDict[str, tuple[float, ThreadState]] = OrderedDict()

    def __len__(self) -> int:
        return len(self._states)

    def get(self, response_id: str | None, now: float) -> ThreadState | None:
        at, state = self._states.get(response_id or "", (0.0, None))
        return state if state is not None and now - at <= self.ttl_seconds else None

    def add(self, state: ThreadState, reply: dict[str, Any], now: float) -> None:
        """The request described by `state` was answered with `reply`."""
        state.context.calls.update(anthropic_tool_calls(reply))
        self._states[reply["id"]] = (now, replace(state, messages=state.messages + 1))
        self._states.move_to_end(reply["id"])
        # The parent stays, in case the client lost this reply and asks again. What came
        # before the parent was continued successfully and cannot be continued twice.
        _, parent = self._states.get(state.parent or "", (0.0, None))
        if parent is not None and parent.parent:
            self._states.pop(parent.parent, None)
        while self._states and (len(self._states) > self.max_threads
                                or now - next(iter(self._states.values()))[0] > self.ttl_seconds):
            self._states.popitem(last=False)
