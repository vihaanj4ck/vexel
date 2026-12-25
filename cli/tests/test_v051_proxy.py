"""v0.5.1: who may use the proxy, what it passes on unchanged, and how bad input ends."""

from __future__ import annotations

import asyncio
import gzip
import json
import os
import subprocess
import sys
import time
import zlib
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))

httpx = pytest.importorskip("httpx")
pytest.importorskip("starlette")
from starlette.testclient import TestClient  # noqa: E402

from vexel_cli import cli  # noqa: E402
from vexel_cli.proxy import create_app, upstream_client  # noqa: E402

BODY = {"model": "m", "messages": [{"role": "user", "content": "hi"}]}


class Upstream:
    def __init__(self, reply=None) -> None:
        self.requests: list[httpx.Request] = []
        self.reply = reply or (lambda _request: httpx.Response(200, json={"id": "m"}))

    def __call__(self, request: httpx.Request) -> httpx.Response:
        self.requests.append(request)
        return self.reply(request)


def proxy(upstream: Upstream, **options) -> TestClient:
    options.setdefault("log", lambda _line: None)
    return TestClient(create_app("https://o.test/v1", upstream="https://a.test",
                                 client=httpx.AsyncClient(transport=httpx.MockTransport(upstream)), **options))


ROUTES = [("GET", "/health"), ("GET", "/vexel/stats"), ("POST", "/v1/messages"), ("POST", "/v1/messages/count_tokens"),
          ("POST", "/v1/chat/completions"), ("GET", "/v1/models"), ("DELETE", "/v1/x"), ("GET", "/nothing")]


# ---- Host and Origin ----------------------------------------------------------------------------


@pytest.mark.parametrize("host", ["127.0.0.1", "127.0.0.1:4000", "localhost", "LOCALHOST:81", "[::1]", "[::1]:4000"])
def test_requests_to_this_machine_are_answered(host):
    http = proxy(Upstream())
    for origin in ({}, {"origin": "http://localhost:3000"}, {"origin": "https://127.0.0.1"}, {"origin": "http://[::1]:5"}):
        assert http.get("/health", headers={"host": host, **origin}).status_code == 200
        assert http.post("/v1/messages", json=BODY, headers={"host": host, **origin}).status_code == 200


@pytest.mark.parametrize("host", [
    "evil.test", "evil.test:4000", "127.0.0.1.evil.test", "localhost.evil.test:4000", "192.168.1.5:4000", "0.0.0.0:4000",
    "evil.test@127.0.0.1", "127.0.0.1:4000@evil.test", "127.0.0.1:x", "[::2]", "::1", "", "127.0.0.1, evil.test", "[localhost",
])
def test_dns_rebinding_is_refused_on_every_route(host):
    upstream = Upstream()
    http = proxy(upstream)
    for method, path in ROUTES:
        answer = http.request(method, path, headers={"host": host})
        assert answer.status_code == 403 and "--allow-host" in answer.json()["error"]["message"], path
    assert upstream.requests == []


@pytest.mark.parametrize("origin", ["https://evil.test", "http://127.0.0.1.evil.test", "null", "file://", "https://evil.test:4000",
                                    "chrome-extension://abc", "http://", "", "http://localhost@evil.test"])
def test_foreign_web_pages_are_refused_on_every_route(origin):
    upstream = Upstream()
    http = proxy(upstream)
    for method, path in [*ROUTES, ("OPTIONS", "/v1/chat/completions")]:
        assert http.request(method, path, headers={"origin": origin}).status_code == 403, path
    assert upstream.requests == []
    assert http.post("/v1/messages", headers={"origin": origin}).json()["type"] == "error"  # in the API's own form


def test_more_hosts_can_be_allowed():
    named = proxy(Upstream(), allow_hosts=["host.docker.internal"])
    assert named.get("/health", headers={"host": "host.docker.internal:4000"}).status_code == 200
    assert named.get("/health", headers={"host": "192.168.1.5"}).status_code == 403
    for bind in ("0.0.0.0", "::", "192.168.1.5"):  # reachable from outside on purpose
        http = proxy(Upstream(), bind=bind)
        for host, status in (("192.168.1.5:4000", 200), ("[fe80::1]:4000", 200), ("localhost", 200), ("evil.test", 403)):
            assert http.get("/health", headers={"host": host}).status_code == status, (bind, host)
        assert http.get("/health", headers={"origin": "https://evil.test"}).status_code == 403


# ---- cookies and headers ------------------------------------------------------------------------------


@pytest.mark.parametrize("path, stream", [("/v1/messages", False), ("/v1/messages", True), ("/v1/chat/completions", False),
                                          ("/v1/chat/completions", True), ("/v1/embeddings", False)])
def test_cookies_are_passed_on_one_by_one_and_never_kept(path, stream):
    cookies = ["session=key-1; Path=/; HttpOnly", "__cf_bm=x; Expires=Wed, 01 Jan 2098 00:00:00 GMT", "session=other; Path=/v1"]
    upstream = Upstream(lambda _request: httpx.Response(200, json={"id": "m"}, headers=[
        *(("set-cookie", c) for c in cookies), ("x-request-id", "r-1")]))
    http = proxy(upstream)
    for key in ("key-1", "key-2"):
        answer = http.post(path, json={**BODY, "stream": stream}, headers={"x-api-key": key, "authorization": key})
        assert answer.headers.get_list("set-cookie") == cookies and answer.headers["x-request-id"] == "r-1"
        assert answer.json() == {"id": "m"} and len(answer.headers.get_list("content-type")) == 1
        http.cookies.clear()  # the test client is a browser of its own
    assert [r.headers["authorization"] for r in upstream.requests] == ["key-1", "key-2"]
    assert not any("cookie" in r.headers for r in upstream.requests)


def test_idle_connections_are_reused_for_minutes(monkeypatch):
    from httpcore._async import http11

    late = [0.0]
    monkeypatch.setattr(http11, "time", SimpleNamespace(monotonic=lambda: time.monotonic() + late[0]))
    connections = []

    async def serve(reader: asyncio.StreamReader, writer: asyncio.StreamWriter) -> None:
        connections.append(writer)
        while await reader.readuntil(b"\r\n\r\n"):
            writer.write(b"HTTP/1.1 200 OK\r\ncontent-length: 2\r\n\r\nok")

    async def main() -> list[int]:
        server = await asyncio.start_server(serve, "127.0.0.1", 0)
        url = "http://127.0.0.1:%d/" % server.sockets[0].getsockname()[1]
        seen = []
        async with upstream_client() as client:
            for wait in (0, 200, 280, 400):
                late[0] += wait
                assert (await client.get(url)).text == "ok"
                seen.append(len(connections))
        server.close()
        return seen

    for name in ("HTTP_PROXY", "http_proxy", "ALL_PROXY", "all_proxy"):
        monkeypatch.delenv(name, raising=False)
    assert asyncio.run(main()) == [1, 1, 1, 2]


# ---- compressed requests ---------------------------------------------------------------------------------


RAW = json.dumps(BODY).encode()


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/messages/count_tokens", "/v1/chat/completions", "/v1/responses"])
@pytest.mark.parametrize("encoding, payload", [
    ("gzip", gzip.compress(RAW)), ("deflate", zlib.compress(RAW)), ("br", b"\x8b\x01\x80not really brotli"), ("GZIP", gzip.compress(RAW)),
])
def test_a_compressed_body_is_forwarded_as_it_is(path, encoding, payload):
    upstream, log = Upstream(), []
    http = proxy(upstream, log=log.append)
    answer = http.post(path + "?beta=true", content=payload, headers={"content-encoding": encoding, "content-type": "application/json",
                                                                      "x-api-key": "k", "authorization": "k"})
    (request,) = upstream.requests
    assert answer.status_code == 200 and request.content == payload and request.url.query == b"beta=true"
    assert request.headers["content-encoding"] == encoding and request.headers["authorization"] == "k"
    assert any("compressed" in line for line in log) is (path in ("/v1/messages", "/v1/chat/completions"))
    assert http.get("/vexel/stats").json()["requests"] == 0


def test_the_reply_to_a_compressed_request_is_streamed():
    async def events():
        yield b"data: 1\n\n"
        yield b"data: 2\n\n"

    http = proxy(Upstream(lambda _r: httpx.Response(200, headers={"content-type": "text/event-stream"}, content=events())))
    with http.stream("POST", "/v1/messages", content=gzip.compress(RAW), headers={"content-encoding": "gzip"}) as answer:
        assert b"".join(answer.iter_raw()) == b"data: 1\n\ndata: 2\n\n" and "content-length" not in answer.headers


def test_identity_is_not_a_compression():
    upstream = Upstream()
    http = proxy(upstream)
    http.post("/v1/messages", content=RAW, headers={"content-encoding": "identity"})
    assert upstream.requests[0].content == RAW and http.get("/vexel/stats").json()["requests"] == 1


# ---- JSON nested too deeply --------------------------------------------------------------------------------


@pytest.mark.parametrize("path", ["/v1/messages", "/v1/chat/completions"])
def test_deep_json_is_answered_or_forwarded_never_a_crash(path):
    upstream = Upstream()
    http = proxy(upstream)
    hopeless = b'{"messages": ' + b"[" * 200_000 + b"]" * 200_000 + b"}"
    answer = http.post(path, content=hopeless)
    assert answer.status_code == 400 and "nested" in answer.json()["error"]["message"] and upstream.requests == []
    assert http.post("/v1/messages/count_tokens", content=hopeless).status_code == 200  # nothing to change in it
    # What json can read but Vexel's own recursion cannot is forwarded as it came.
    deep = b'{"messages": [{"role": "user", "content": [{"type": "x", "y": ' + b"[" * 700 + b"]" * 700 + b"}]}]}"
    assert http.post(path, content=deep).status_code == 200 and upstream.requests[-1].content == deep


# ---- the command line ----------------------------------------------------------------------------------------


def vexel(*args: str, stdin: str = "") -> subprocess.CompletedProcess:
    env = {**os.environ, "PYTHONPATH": str(Path(cli.__file__).parents[1]), "PYTHONIOENCODING": "utf-8"}
    return subprocess.run([sys.executable, "-m", "vexel_cli.cli", *args], input=stdin, env=env, capture_output=True,
                          encoding="utf-8", timeout=60)


DEEP = '[{"role": "user", "content": ' + "[" * 200_000 + "]" * 200_000 + "}]"
DEEP_BUT_VALID = '[{"role": "user", "content": ' + "[" * 900 + "]" * 900 + "}]"


@pytest.mark.parametrize("args, stdin, code, message", [
    (["wrap"], "", 2, "needs a command"), (["wrap", "--"], "", 2, "needs a command"), (["wrap", "--", ""], "", 2, "needs a command"),
    (["wrap", "--", "no-such-program-x"], "", 127, "command not found: no-such-program-x"),
    (["prune", "no/such/file.log"], "", 1, "cannot read no/such/file.log"), (["prune", "."], "", 1, "it is a directory"),
    (["prune"], DEEP, 2, "nested too deeply"), (["prune", "--mode", "messages"], DEEP, 2, "nested too deeply"),
    (["proxy", "--port", "0"], "", 2, "1-65535"), (["proxy", "--port", "65536"], "", 2, "1-65535"),
    (["proxy", "--port", "-1"], "", 2, "1-65535"), (["proxy", "--port", "http"], "", 2, "1-65535"),
    (["claude", "--port", "70000"], "", 2, "between 0 and 65535"), (["claude", "--port", "x"], "", 2, "expects a number"),
], ids=lambda v: " ".join(v)[:40] if isinstance(v, list) else "")
def test_bad_input_ends_with_one_line_and_an_exit_code(args, stdin, code, message):
    done = vexel(*args, stdin=stdin)
    assert done.returncode == code and message in done.stderr and done.stdout == ""
    assert "Traceback" not in done.stderr and len(done.stderr) < 1_500


def test_json_that_can_be_read_but_not_written_back(tmp_path):
    done = vexel("prune", stdin=DEEP_BUT_VALID)
    assert "Traceback" not in done.stderr
    assert (done.returncode, done.stdout) == (2, "") or json.loads(done.stdout) == json.loads(DEEP_BUT_VALID)
    assert vexel("prune", "--mode", "text", stdin=DEEP).returncode == 0


def test_wrap_still_passes_the_exit_code_on():
    assert vexel("wrap", "--", sys.executable, "-c", "print('hi'); raise SystemExit(3)").returncode == 3
