"""A fake Anthropic API that is as strict about history as the 5.6 models are.

Every reply carries a `thinking` block whose signature is bound to the `system`,
the `tools` and all messages it was produced from. A later request on
`/v1/messages` or `/v1/messages/count_tokens` that carries the block after a
different history is refused with HTTP 400, whoever changed that history.

What does not count as a change is what the API does not see as one: a moved
`cache_control` marker, and a string instead of the one text block it stands for.
This file normalizes messages itself, so that a mistake in Vexel's own
normalization cannot hide here.
"""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any, Callable

import httpx

MODEL = "claude-opus-5-6"
SYSTEM = [{"type": "text", "text": "You are a coding agent."}]
TOOLS = [{"name": n, "input_schema": {"type": "object"}} for n in ("Bash", "Read")]
EPHEMERAL = {"type": "ephemeral"}


def meaning(value: Any) -> Any:
    """`value` without the differences the API ignores."""
    if isinstance(value, list):
        return [meaning(v) for v in value]
    if not isinstance(value, dict):
        return value
    out = {k: meaning(v) for k, v in value.items() if k != "cache_control"}
    if isinstance(out.get("content"), str) and ("role" in out or out.get("type") == "tool_result"):
        out["content"] = [{"type": "text", "text": out["content"]}]
    return out


def _signature(body: dict[str, Any], upto: int) -> str:
    bound = meaning([body.get("system") or [], body.get("tools") or [], body["messages"][:upto]])
    return "sig_" + hashlib.sha256(json.dumps(bound, sort_keys=True).encode()).hexdigest()


class StrictAnthropic:
    """Use `transport` for a proxy's upstream client, `direct` to call the API without Vexel."""

    def __init__(self) -> None:
        self.raw: list[bytes] = []  # every request body, as received
        self.requests: list[tuple[str, dict[str, Any]]] = []  # (path, body)
        self.rejected: list[str] = []
        self.call: dict[str, Any] | None = None  # the tool call of the next reply
        self.thinks = True
        self._n = 0

    @property
    def transport(self) -> httpx.MockTransport:
        return httpx.MockTransport(self)

    @property
    def messages(self) -> list[dict[str, Any]]:
        """The messages of the last request."""
        return self.requests[-1][1]["messages"]

    def direct(self, body: dict[str, Any], path: str = "/v1/messages") -> httpx.Response:
        return self(httpx.Request("POST", "https://a.test" + path, json=body))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content)
        self.raw.append(request.content)
        self.requests.append((request.url.path, body))
        for i, message in enumerate(body["messages"]):
            for block in message["content"] if isinstance(message["content"], list) else ():
                if block.get("type") == "thinking" and block["signature"] != _signature(body, i):
                    self.rejected.append(f"messages.{i}")
                    return httpx.Response(400, json={"type": "error", "error": {
                        "type": "invalid_request_error",
                        "message": f"messages.{i}: `thinking` blocks must follow the history they were created in"}})
        tokens = len(json.dumps(meaning(body["messages"]))) // 4
        if request.url.path.endswith("/count_tokens"):
            return httpx.Response(200, json={"input_tokens": tokens})
        self._n += 1
        content: list[dict[str, Any]] = []
        if self.thinks:
            content.append({"type": "thinking", "thinking": "Let me think.",
                            "signature": _signature(body, len(body["messages"]))})
        content.append({"type": "text", "text": f"Step {self._n}."})
        if self.call is not None:
            content.append({"type": "tool_use", "id": f"toolu_{self._n:02d}", **self.call})
        return httpx.Response(200, json={
            "id": f"msg_{self._n}", "type": "message", "role": "assistant", "model": MODEL, "content": content,
            "stop_reason": "tool_use" if self.call else "end_turn",
            "usage": {"input_tokens": tokens, "output_tokens": 5}})


class Agent:
    """A tool loop that keeps the raw history, as an agent does, and re-sends all of it on
    every turn. `post` sends a body somewhere: it can be swapped between two turns."""

    def __init__(self, api: StrictAnthropic, post: Callable[[dict[str, Any]], Any], *, cached: bool = True) -> None:
        self.api, self.post, self.cached = api, post, cached
        self.history: list[dict[str, Any]] = []

    def body(self) -> dict[str, Any]:
        body = {"model": MODEL, "max_tokens": 99, "system": SYSTEM, "tools": TOOLS,
                "messages": copy.deepcopy(self.history)}
        if self.cached:
            body["cache_control"] = dict(EPHEMERAL)
        return body

    def send(self, message: dict[str, Any], run: str | None = None, name: str = "Bash") -> Any:
        """Add `message` and send the conversation. `run`: the command the reply asks for."""
        self.history.append(message)
        self.api.call = {"name": name, "input": {"command": run}} if run else None
        answer = self.post(self.body())
        if answer.status_code == 200:
            self.history.append({"role": "assistant", "content": answer.json()["content"]})
        return answer

    def ask(self, text: str, run: str | None = None, **kw: Any) -> Any:
        return self.send({"role": "user", "content": [{"type": "text", "text": text}]}, run, **kw)

    def result(self, output: Any, run: str | None = None, **kw: Any) -> Any:
        """Answer the pending tool call with `output`."""
        call = self.history[-1]["content"][-1]
        return self.send({"role": "user", "content": [
            {"type": "tool_result", "tool_use_id": call["id"], "content": output}]}, run, **kw)


def tool_outputs(messages: list[dict[str, Any]]) -> list[str]:
    """The text of every tool result, whichever form it was sent in."""
    return ["".join(part["text"] for part in block["content"])
            for message in meaning(messages) for block in message["content"] if block["type"] == "tool_result"]
