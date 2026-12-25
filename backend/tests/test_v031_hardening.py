"""v0.3.1 Patch B backend hardening: CamelCase errors (C7), IPv6 SSRF denylist
and bracketed Host (S2), upstream deadline / size cap / pool isolation (S3),
no probing of ambiguous keys (S4), O(1) bounded rate limiter (S5). The
comparison default (S7) is covered in test_chat_comparison.py."""

from __future__ import annotations

import asyncio
import threading
import time

import httpx
import pytest

from backend import outbound
from backend import provider as provider_mod
from backend import provider_catalog as catalog
from backend.config import Settings
from backend.models import ContextItem
from backend.optimizer import features, is_error_text, protected
from backend.provider import OpenAICompatibleProvider, ProviderFailure, main_llm_provider
from backend.security import (
    RateLimiter,
    UnsafeBaseUrl,
    host_header,
    is_public_address,
    resolve_public_addresses,
)

_REAL_CLIENT = httpx.Client


# ---- C7: CamelCase exception names -------------------------------------------


@pytest.mark.parametrize("line", [
    "KeyError: 'user_id'", "AssertionError: assert 1 == 2", "TypeError: bad operand",
    "ValueError: invalid literal", "builtins.RuntimeError: boom", "IllegalStateException: closed",
])
def test_camelcase_exception_names_mark_items_as_errors(line):
    assert is_error_text(line)
    item = ContextItem(id="t", role="tool", content=f"Ran it. {line}. More output here.")
    assert features(item)["error"] and protected(item)


def test_error_regex_does_not_overmatch():
    assert not is_error_text("terror and mirrors, an errorless run")


# ---- S2: IPv6 denylist and bracketed Host ------------------------------------


@pytest.mark.parametrize("address", [
    "::7f00:1",             # IPv4-compatible 127.0.0.1
    "::a9fe:a9fe",          # IPv4-compatible 169.254.169.254 (cloud metadata)
    "::808:808",            # IPv4-compatible, even for a public IPv4
    "::ffff:127.0.0.1",     # IPv4-mapped
    "::ffff:0:7f00:1",      # IPv4-translated 127.0.0.1
    "::ffff:0:808:808",     # IPv4-translated, even for a public IPv4
    "64:ff9b:1::a00:1",     # local-use NAT64
    "64:ff9b:1::808:808",
    "fec0::1",              # site-local
    "fec0:1234::5",
])
def test_ipv6_translation_and_site_local_ranges_are_refused(address):
    assert not is_public_address(address)
    with pytest.raises(UnsafeBaseUrl):
        resolve_public_addresses("llm.example.com", resolver=lambda *a, **k: [(10, 1, 6, "", (address, 443, 0, 0))])


@pytest.mark.parametrize("address", ["2606:4700:4700::1111", "2001:4860:4860::8888", "93.184.216.34"])
def test_public_addresses_still_pass(address):
    assert is_public_address(address)


def test_host_header_brackets_ipv6_literals_only():
    assert host_header("2606:4700::1111") == "[2606:4700::1111]"
    assert host_header("[2606:4700::1111]") == "[2606:4700::1111]"
    assert host_header("llm.example.com") == "llm.example.com"
    assert host_header("93.184.216.34") == "93.184.216.34"


class _RecordingClient:
    posts: list = []

    def __init__(self, **kwargs):
        self.timeout = kwargs.get("timeout")

    def post(self, url, headers=None, json=None, **kwargs):
        type(self).posts.append({"url": url, "headers": headers, **kwargs})
        return httpx.Response(200, json={"choices": [{"message": {"content": "hi"}, "finish_reason": "stop"}],
                                         "usage": {"prompt_tokens": 1, "completion_tokens": 1}})

    def close(self):
        pass


def test_custom_ipv6_literal_endpoint_gets_bracketed_host_and_bare_sni(monkeypatch):
    from backend import security

    address = "2606:4700:4700::1111"
    monkeypatch.setattr(security.socket, "getaddrinfo",
                        lambda host, port, **kw: [(10, 1, 6, "", (address, port, 0, 0))])
    _RecordingClient.posts = []
    monkeypatch.setattr("backend.provider.httpx.Client", _RecordingClient)
    settings = Settings(main_provider="custom", main_model="m", custom_base_url=f"https://[{address}]/v1")
    assert main_llm_provider(settings).complete("hi", api_key="byok-key-12345678").text == "hi"
    post = _RecordingClient.posts[0]
    assert post["url"] == f"https://[{address}]/v1/chat/completions"
    assert post["headers"]["Host"] == f"[{address}]"
    assert post["extensions"] == {"sni_hostname": address}


# ---- S3: overall deadline, response cap, isolated pool ------------------------


def _openai(monkeypatch, handler, *, attempts: int = 1) -> OpenAICompatibleProvider:
    monkeypatch.setattr(
        provider_mod.httpx, "Client",
        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw),
    )
    return OpenAICompatibleProvider(
        Settings(main_provider="openai", main_model="gpt-4o-mini", gemini_max_attempts=attempts), "main"
    )


class _DripStream(httpx.SyncByteStream):
    """One byte every `gap` seconds: never trips a per-read timeout."""

    def __init__(self, total: int, gap: float):
        self.total, self.gap, self.sent = total, gap, 0

    def __iter__(self):
        for _ in range(self.total):
            time.sleep(self.gap)
            self.sent += 1
            yield b" "


def test_slow_drip_response_is_cut_off_by_the_overall_deadline(monkeypatch):
    monkeypatch.setattr(provider_mod, "deadline_ms", lambda: 300)
    stream = _DripStream(total=200, gap=0.02)  # would take 4 s
    provider = _openai(monkeypatch, lambda request: httpx.Response(200, stream=stream))
    started = time.monotonic()
    with pytest.raises(ProviderFailure) as failure:
        provider.complete("hi", api_key="sk-proj-" + "a" * 40)
    assert failure.value.category == "timeout"
    assert time.monotonic() - started < 1.5
    assert stream.sent < 50


def test_retries_and_backoff_stop_at_the_deadline(monkeypatch):
    monkeypatch.setattr(provider_mod, "deadline_ms", lambda: 400)
    calls = []

    def handler(request):
        calls.append(time.monotonic())
        return httpx.Response(503, json={"error": {"message": "overloaded"}})

    provider = _openai(monkeypatch, handler, attempts=10)
    started = time.monotonic()
    with pytest.raises(ProviderFailure):
        provider.complete("hi", api_key="sk-proj-" + "a" * 40)
    assert time.monotonic() - started < 1.5
    assert len(calls) < 10


@pytest.mark.parametrize("declared", [True, False])
def test_oversized_response_body_is_refused_without_retrying(monkeypatch, declared):
    monkeypatch.setattr(provider_mod, "max_response_bytes", lambda: 4096)
    calls = []
    big = b'{"choices": [{"message": {"content": "' + b"x" * 100_000 + b'"}}]}'

    def handler(request):
        calls.append(1)
        if declared:
            return httpx.Response(200, content=big)  # Content-Length set
        return httpx.Response(200, stream=httpx.ByteStream(big))  # no Content-Length

    provider = _openai(monkeypatch, handler, attempts=3)
    with pytest.raises(ProviderFailure):
        provider.complete("hi", api_key="sk-proj-" + "a" * 40)
    assert len(calls) == 1


def test_normal_responses_are_unaffected_by_the_cap(monkeypatch):
    provider = _openai(monkeypatch, lambda request: httpx.Response(200, json={
        "choices": [{"message": {"content": "hello"}, "finish_reason": "stop"}],
        "usage": {"prompt_tokens": 3, "completion_tokens": 2}}))
    assert provider.complete("hi", api_key="sk-proj-" + "a" * 40).text == "hello"


def test_outbound_work_runs_on_its_own_pool_and_cannot_starve_the_default_pool(monkeypatch):
    monkeypatch.setenv("VEXEL_OUTBOUND_WORKERS", "2")
    monkeypatch.setattr(outbound, "_executor", None)
    release = threading.Event()

    def stuck_upstream() -> str:
        release.wait(5)
        return threading.current_thread().name

    async def scenario():
        stuck = [asyncio.ensure_future(outbound.run_outbound(stuck_upstream)) for _ in range(6)]
        await asyncio.sleep(0.05)
        # Every outbound worker is blocked, yet default-pool work (storage,
        # the /v1/health probe) still completes immediately.
        started = time.monotonic()
        name = await asyncio.wait_for(asyncio.to_thread(lambda: threading.current_thread().name), 1.0)
        elapsed = time.monotonic() - started
        release.set()
        names = await asyncio.gather(*stuck)
        return name, elapsed, names

    try:
        name, elapsed, names = asyncio.run(scenario())
    finally:
        release.set()
        outbound.outbound_executor().shutdown(wait=True)
        monkeypatch.setattr(outbound, "_executor", None)
    assert elapsed < 1.0 and not name.startswith("vexel-outbound")
    assert all(n.startswith("vexel-outbound") for n in names)


def test_deadline_clamps_per_operation_timeouts():
    now = [100.0]
    deadline = outbound.Deadline(10, clock=lambda: now[0])
    assert deadline.timeout(45).read == 10
    now[0] += 9.5
    assert deadline.timeout(45).read == pytest.approx(0.5)
    now[0] += 1
    with pytest.raises(outbound.UpstreamDeadlineExceeded):
        deadline.timeout(45)


# ---- S4: ambiguous keys are never probed against a guessed vendor -------------


AMBIGUOUS_KEYS = {
    "sk-" + "0123456789abcdef" * 2: ("deepseek", "moonshot"),          # sk- + 32 hex
    "sk-" + "Ab1" * 16: ("siliconflow", "openai"),                     # legacy 48-char sk-
    "0123456789abcdef" * 4: ("together", "together"),                  # 64-char hex
    "123e4567-e89b-42d3-a456-426614174000": ("sambanova", "sambanova"),  # UUID
    "Ab1" * 13 + "Z": ("cohere", "cohere"),                            # 40 alphanumerics
    "Zq9" * 10 + "Xy": ("mistral", "mistral"),                         # 32 alphanumerics
}


class _Recorder:
    def __init__(self):
        self.hosts: list[str] = []

    def client(self) -> httpx.Client:
        def handler(request):
            self.hosts.append(request.url.host)
            return httpx.Response(200, json={"data": [], "models": []})

        return _REAL_CLIENT(transport=httpx.MockTransport(handler))


@pytest.mark.parametrize("key, guess_and_pick", AMBIGUOUS_KEYS.items())
def test_ambiguous_key_formats_are_not_sent_anywhere_without_a_choice(key, guess_and_pick):
    guess, pick = guess_and_pick
    rec = _Recorder()
    result = catalog.probe(key, None, rec.client())
    assert rec.hosts == []  # not even to the guessed default
    assert result.provider == guess and result.valid is None and result.source == "curated"
    assert result.message == catalog.AMBIGUOUS_MESSAGE
    assert result.models  # the curated list is still offered

    chosen = catalog.probe(key, None, rec.client(), override=pick)
    assert chosen.provider == pick
    assert rec.hosts == [httpx.URL(catalog.REGISTRY[pick].models_url).host]


@pytest.mark.parametrize("key, vendor", [
    ("AIza" + "B" * 35, "gemini"),
    ("AQ." + "x" * 30, "gemini"),
    ("sk-ant-api03-" + "a" * 60, "anthropic"),
    ("sk-proj-" + "Q" * 40, "openai"),
    ("gsk_" + "a" * 48, "groq"),
    ("sk-or-v1-" + "0123456789abcdef" * 4, "openrouter"),
    ("xai-" + "a" * 48, "xai"),
])
def test_unambiguous_vendor_prefixes_are_still_probed(key, vendor):
    rec = _Recorder()
    result = catalog.probe(key, None, rec.client())
    assert result.provider == vendor and len(rec.hosts) == 1
    spec = catalog.REGISTRY[vendor]
    assert rec.hosts[0] == httpx.URL(spec.auth_check_url or spec.models_url).host


def test_detect_endpoint_does_not_probe_an_ambiguous_key(monkeypatch):
    from fastapi.testclient import TestClient

    import backend.api as api_module

    hosts: list[str] = []

    def recording_client(**kwargs):
        def handler(request):
            hosts.append(request.url.host)
            return httpx.Response(200, json={"data": []})

        return _REAL_CLIENT(transport=httpx.MockTransport(handler))

    monkeypatch.setattr(catalog.httpx, "Client", recording_client)
    client = TestClient(api_module.api)
    body = client.post("/v1/providers/detect", json={"api_key": "sk-" + "Ab1" * 16}).json()
    assert hosts == [] and body["provider"] == "siliconflow" and body["valid"] is None
    picked = client.post("/v1/providers/detect",
                         json={"api_key": "sk-" + "Ab1" * 16, "provider_override": "openai"}).json()
    assert picked["provider"] == "openai" and hosts == ["api.openai.com"]


def test_probe_response_size_is_capped(monkeypatch):
    monkeypatch.setattr(catalog, "PROBE_MAX_RESPONSE_BYTES", 1024)

    def handler(request):
        return httpx.Response(200, content=b'{"models": [' + b'{"name": "x"},' * 5000 + b'{"name": "y"}]}')

    monkeypatch.setattr(catalog.httpx, "Client",
                        lambda **kw: _REAL_CLIENT(transport=httpx.MockTransport(handler), **kw))
    result = catalog.probe("AIza" + "B" * 35)
    assert result.valid is None and result.source == "curated"  # fell back, no crash / OOM


# ---- S5: bounded LRU rate limiter --------------------------------------------


def test_rate_limiter_tracks_a_bounded_number_of_keys_in_constant_time():
    now = [0.0]
    limiter = RateLimiter({"chat": (5, 60)}, clock=lambda: now[0], max_keys=10_000)
    started = time.perf_counter()
    for i in range(40_000):
        assert limiter.check("chat", f"10.{i // 65536}.{i // 256 % 256}.{i % 256}") is None
    elapsed = time.perf_counter() - started
    assert len(limiter) <= 10_000
    # A full scan per request past the cap would be ~30k x 10k operations.
    assert elapsed < 5.0


def test_rate_limiter_still_limits_active_clients_and_sweeps_expired_ones():
    now = [0.0]
    limiter = RateLimiter({"chat": (2, 60)}, clock=lambda: now[0], max_keys=100)
    assert limiter.check("chat", "victim") is None
    assert limiter.check("chat", "victim") is None
    assert limiter.check("chat", "victim") == 60
    for i in range(50):
        limiter.check("chat", f"other-{i}")
    assert limiter.check("chat", "victim") is not None  # recently used: never evicted
    now[0] += 61
    for i in range(60):
        limiter.check("chat", f"fresh-{i}")
    assert len(limiter) <= 62  # expired keys drained from the LRU end as traffic flows
    assert limiter.check("chat", "victim") is None  # its window expired
