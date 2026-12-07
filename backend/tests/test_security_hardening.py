"""Step 10 security hardening: behavioural regression tests."""

import importlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from backend.config import (
    Settings,
    _redact_text,
)
from backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)
from backend.security import (
    RateLimiter,
    parse_rate,
)
from backend.storage import SessionStore
from backend.tests.test_chat_comparison import (
    TrackingProvider,
    _chat,
    _isolated,
    _session,
)
from backend.tests.test_llm_comparison import (
    ControlledProvider,
)
from backend.tests.test_storage import (
    FakeClient,
    configured_store,
)

API = "backend.api"
GEMINI_KEY = "AQ.Ab8RN6-fake-test-key-material-0123456789"


class ExplodingClient:
    """A Supabase client that fails on any use (a real outage)."""

    def __init__(self):
        self.calls = 0

    def table(self, name):
        self.calls += 1
        raise RuntimeError("connection refused")


@pytest.fixture
def prod_api(monkeypatch):
    """The API module re-imported with VEXEL_ENV=production, restored after."""
    for name, value in {
        "VEXEL_ENV": "production",
        "VEXEL_CORS_ORIGINS": "https://app.example.com",
        "SUPABASE_URL": "",
        "SUPABASE_SECRET_KEY": "",
        "MAIN_LLM_PROVIDER": "ollama",
    }.items():
        monkeypatch.setenv(name, value)
    module = importlib.reload(importlib.import_module(API))
    yield module
    monkeypatch.undo()
    importlib.reload(importlib.import_module(API))


# ---- 1-3: session id validation / persistence poisoning -------------------


@pytest.mark.parametrize(
    "path",
    [
        "/v1/sessions/not-a-uuid",
        "/v1/sessions/not-a-uuid/events",
        "/v1/sessions/not-a-uuid/metrics",
        "/v1/sessions/not-a-uuid/events/" + str(uuid4()) + "/restore",
        "/v1/sessions/" + "A" * 36 + "/events",
        "/v1/sessions/%27%20OR%201=1--/events",
    ],
)
def test_malformed_session_id_never_reaches_persistence(monkeypatch, path):
    api_module = _isolated(monkeypatch)
    client = ExplodingClient()
    store = SessionStore()
    store.client = client
    store.persistence_status = "available"
    monkeypatch.setattr(api_module, "store", store)
    http = TestClient(api_module.api)
    for _ in range(25):  # repeated attempts must not change anything
        response = http.get(path, headers={"X-Session-Token": "a" * 43})
        assert 400 <= response.status_code < 500
    assert client.calls == 0
    assert store.persistence_status == "available"


def test_malformed_session_id_in_chat_body_never_reaches_persistence(monkeypatch):
    api_module = _isolated(monkeypatch)
    client = ExplodingClient()
    store = SessionStore()
    store.client = client
    store.persistence_status = "available"
    monkeypatch.setattr(api_module, "store", store)
    response = TestClient(api_module.api).post(
        "/v1/chat/completions",
        json={
            "session_id": "../../etc/passwd",
            "items": [{"id": "u", "role": "user", "content": "hi"}],
        },
        headers={"X-Session-Token": "a" * 43},
    )
    assert response.status_code == 422
    assert client.calls == 0 and store.persistence_status == "available"


def test_unknown_valid_uuid_is_a_normal_404_and_keeps_persistence(monkeypatch):
    api_module = _isolated(monkeypatch)
    db = FakeClient()
    store = configured_store(monkeypatch, db)
    assert store.check_schema() == "available"
    monkeypatch.setattr(api_module, "store", store)
    http = TestClient(api_module.api)
    response = http.get(
        f"/v1/sessions/{uuid4()}/events", headers={"X-Session-Token": "a" * 43}
    )
    assert response.status_code == 404
    assert response.json()["error"]["code"] == "session_not_found"
    assert store.persistence_status == "available"
    created = http.post("/v1/sessions", json={}).json()
    ok = http.get(
        f"/v1/sessions/{created['id']}/events",
        headers={"X-Session-Token": created["session_token"]},
    )
    assert ok.status_code == 200


def test_real_outage_is_still_reported_and_recovers_after_cooldown(monkeypatch):
    db = FakeClient()
    store = configured_store(monkeypatch, db)
    assert store.check_schema() == "available"
    db.fail["sessions"] = "connection refused"
    with pytest.raises(Exception):
        store.get(str(uuid4()), "a" * 43)
    assert store.persistence_status == "unavailable"  # outage not hidden
    db.fail.clear()
    assert store.check_schema() == "unavailable"  # still inside the cooldown
    store._failed_at -= store.retry_seconds + 1
    assert store.check_schema() == "available"


def test_database_rejecting_one_row_does_not_disable_persistence(monkeypatch):
    class RejectedRow(Exception):
        code = "23514"  # check_violation: a property of THIS row only

    store = configured_store(monkeypatch, FakeClient())
    assert store.check_schema() == "available"
    store._failure(RejectedRow("row violates check constraint"))
    assert store.persistence_status == "available"


# ---- 4-7: key handling ------------------------------------------------------


def _byok_client(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setenv("GEMINI_API_KEY", "vexel-analyzer-server-key")
    monkeypatch.setattr(
        api_module, "settings", lambda: Settings(roi_min_savings=0, roi_min_ratio=0)
    )
    tracker = TrackingProvider(ControlledProvider())
    monkeypatch.setattr(api_module, "main_llm_provider", lambda config: tracker)
    monkeypatch.setattr(api_module, "analyzer_llm_provider", lambda config: tracker)
    return api_module, tracker, TestClient(api_module.api)


def test_byok_key_never_appears_in_response_or_stored_events(monkeypatch):
    api_module, tracker, client = _byok_client(monkeypatch)
    session, headers = _session(client)
    response = _chat(
        client,
        session,
        headers,
        provider="gemini",
        api_key=GEMINI_KEY,
        items=[
            {
                "id": "leak",
                "role": "tool",
                "content": f"GEMINI_API_KEY={GEMINI_KEY} " + "Repeated status. " * 100,
            }
        ],
    )
    assert response.status_code == 200
    assert GEMINI_KEY not in response.text
    events = client.get(f"/v1/sessions/{session['id']}/events", headers=headers)
    metrics = client.get(f"/v1/sessions/{session['id']}/metrics", headers=headers)
    stored = repr(api_module.store.events) + repr(api_module.store.metrics)
    for text in (events.text, metrics.text, stored, json.dumps(response.json())):
        assert GEMINI_KEY not in text


def test_byok_analyzer_receives_the_byok_key(monkeypatch):
    _, tracker, client = _byok_client(monkeypatch)
    session, headers = _session(client)
    _chat(
        client,
        session,
        headers,
        provider="gemini",
        api_key=GEMINI_KEY,
        items=[{"id": "o", "role": "tool", "content": "Repeated status. " * 100}],
    )
    assert tracker.analyzer_calls
    assert all(call[1] == GEMINI_KEY for call in tracker.analyzer_calls)


def test_demo_analyzer_uses_server_key_and_main_never_does(monkeypatch):
    _, tracker, client = _byok_client(monkeypatch)
    session, headers = _session(client)
    _chat(
        client,
        session,
        headers,
        items=[{"id": "o", "role": "tool", "content": "Repeated status. " * 100}],
    )
    assert tracker.analyzer_calls
    # No caller key: the analyzer provider resolves the server key itself.
    assert all(call[1] is None for call in tracker.analyzer_calls)
    assert all(call[1] is None for call in tracker.main_calls)

    captured = {}

    def capture_client(**kwargs):
        captured["key"] = kwargs["api_key"]
        raise RuntimeError("stop")

    monkeypatch.setattr(
        "backend.provider.genai.Client",
        capture_client,
    )
    with pytest.raises(ProviderFailure):
        GeminiProvider(Settings(), "analyzer").complete("p", None, json_mode=True)
    assert captured["key"] == "vexel-analyzer-server-key"


def test_production_gemini_main_requires_a_user_key(prod_api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "vexel-analyzer-server-key")
    called = []
    monkeypatch.setattr(
        "backend.provider.genai.Client",
        lambda **kw: called.append(kw) or (_ for _ in ()).throw(RuntimeError("x")),
    )
    with pytest.raises(ProviderFailure) as error:
        GeminiProvider(Settings(), "main").complete("prompt")
    assert error.value.category == "missing_api_key"
    assert called == []  # the server key was never offered to Google

    client = TestClient(prod_api.api)
    session, headers = _session(client)
    response = _chat(client, session, headers, provider="gemini")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "api_key_required"


# ---- 8-9: model allowlists -------------------------------------------------


def test_arbitrary_gemini_model_rejected_before_any_provider_call(monkeypatch):
    api_module, tracker, client = _byok_client(monkeypatch)
    session, headers = _session(client)
    response = _chat(
        client,
        session,
        headers,
        provider="gemini",
        api_key=GEMINI_KEY,
        main_model="gemini-9-ultra-expensive",
    )
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_not_allowed"
    assert tracker.main_calls == [] and tracker.analyzer_calls == []
    assert GEMINI_KEY not in response.text
    for model in ("gemini-3.5-flash-lite", "gemini-3.8-flash", "gemini-4-neon"):
        assert (
            _chat(
                client, session, headers, provider="gemini",
                api_key=GEMINI_KEY, main_model=model,
            ).status_code
            == 200
        )


def test_gemini_allowlist_is_env_configurable(monkeypatch):
    api_module, tracker, client = _byok_client(monkeypatch)
    monkeypatch.setenv("VEXEL_GEMINI_ALLOWED_MODELS", "gemini-custom-1")
    session, headers = _session(client)
    ok = _chat(
        client, session, headers, provider="gemini",
        api_key=GEMINI_KEY, main_model="gemini-custom-1",
    )
    assert ok.status_code == 200


def test_arbitrary_ollama_model_rejected(monkeypatch):
    api_module = _isolated(monkeypatch)
    calls = []
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, *a, **k: calls.append(1) or ProviderResult("x", 1, 1, total_tokens=2),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _chat(client, session, headers, main_model="llama3-400b")
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "model_not_allowed"
    assert calls == []
    # the operator's configured default always works
    assert _chat(client, session, headers, main_model="gpt-oss:20b").status_code == 200
    # malformed names fail request validation
    assert _chat(client, session, headers, main_model="a b;rm -rf").status_code == 422


# ---- 10: rate limiting -------------------------------------------------------


def test_rate_limiter_windows_and_independent_buckets():
    now = {"t": 0.0}
    limiter = RateLimiter(
        {"chat": (2, 60), "demo": (1, 300)}, clock=lambda: now["t"]
    )
    assert limiter.check("chat", "1.1.1.1") is None
    assert limiter.check("chat", "1.1.1.1") is None
    retry = limiter.check("chat", "1.1.1.1")
    assert retry == 60
    assert limiter.check("chat", "2.2.2.2") is None  # other client unaffected
    assert limiter.check("demo", "1.1.1.1") is None  # other bucket unaffected
    assert limiter.check("demo", "1.1.1.1") == 300
    now["t"] = 61
    assert limiter.check("chat", "1.1.1.1") is None  # window slid
    assert limiter.check("unconfigured", "1.1.1.1") is None


def test_rate_limit_configuration(monkeypatch):
    assert parse_rate("X", "30/60") == (30, 60)
    for bad in ("0/60", "30", "a/b", "30/0"):
        with pytest.raises(ValueError):
            parse_rate("X", bad)
    monkeypatch.setenv("VEXEL_RATE_LIMIT_CHAT", "7/11")
    assert RateLimiter.from_env().rules["chat"] == (7, 11)
    monkeypatch.setenv("VEXEL_RATE_LIMIT_ENABLED", "false")
    assert RateLimiter.from_env().rules == {}
    monkeypatch.setenv("VEXEL_ENV", "production")
    with pytest.raises(ValueError):
        RateLimiter.from_env()  # cannot be disabled in production


def test_api_returns_429_with_retry_after_and_buckets_are_separate(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setitem(api_module.rate_limiter.rules, "chat", (1, 60))
    monkeypatch.setitem(api_module.rate_limiter.rules, "sessions", (3, 60))
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, *a, **k: ProviderResult("ok", 5, 3, total_tokens=8),
    )
    client = TestClient(api_module.api)
    session, headers = _session(client)
    assert _chat(client, session, headers).status_code == 200
    limited = _chat(client, session, headers)
    assert limited.status_code == 429
    assert int(limited.headers["Retry-After"]) >= 1
    assert limited.json()["error"]["code"] == "rate_limited"
    assert client.get("/v1/health").status_code == 200  # separate bucket
    assert client.post("/v1/sessions", json={}).status_code == 201


# ---- 11-15: production mode / development ------------------------------------


@pytest.mark.parametrize(
    "path,body",
    [("/v1/demo/run", {}), ("/v1/benchmarks/run", {})],
)
def test_demo_and_benchmarks_disabled_by_default_in_production(
    prod_api, path, body
):
    response = TestClient(prod_api.api).post(path, json=body)
    assert response.status_code == 403
    error = response.json()["error"]
    assert error["code"] == "endpoint_disabled"
    assert "VEXEL" not in response.text and "/" not in error["message"]


def test_enabled_in_production_still_has_strict_caps(prod_api, monkeypatch):
    monkeypatch.setenv("VEXEL_ENABLE_DEMO", "true")
    monkeypatch.setenv("VEXEL_ENABLE_BENCHMARKS", "true")
    client = TestClient(prod_api.api)
    for path, body in (
        ("/v1/demo/run", {"max_steps": 10, "execution_mode": "llm"}),
        ("/v1/benchmarks/run", {"repeats": 10}),
        ("/v1/benchmarks/run", {"max_steps": 10}),
    ):
        response = client.post(path, json=body)
        assert response.status_code == 422, path
        assert response.json()["error"]["code"] == "limit_exceeded"
    assert client.post("/v1/demo/run", json={}).status_code == 200


def test_production_disables_docs_and_openapi(prod_api):
    client = TestClient(prod_api.api)
    for path in ("/docs", "/redoc", "/openapi.json"):
        assert client.get(path).status_code == 404


def test_production_requires_explicit_valid_cors_origins(monkeypatch):
    from backend.security import cors_origins

    monkeypatch.setenv("VEXEL_ENV", "production")
    monkeypatch.delenv("VEXEL_CORS_ORIGINS", raising=False)
    with pytest.raises(ValueError):
        cors_origins()
    for bad in ("*", "http://app.example.com", "https://app.example.com/path"):
        monkeypatch.setenv("VEXEL_CORS_ORIGINS", bad)
        with pytest.raises(ValueError):
            cors_origins()
    monkeypatch.setenv("VEXEL_CORS_ORIGINS", "https://app.example.com/")
    assert cors_origins() == ["https://app.example.com"]


def test_production_security_headers_present(prod_api):
    client = TestClient(prod_api.api)
    for response in (client.get("/v1/health"), client.get("/v1/sessions/nope")):
        h = response.headers
        assert h["x-content-type-options"] == "nosniff"
        assert h["referrer-policy"] == "no-referrer"
        assert "camera=()" in h["permissions-policy"]
        assert "default-src 'none'" in h["content-security-policy"]
        assert h["strict-transport-security"].startswith("max-age=")
        assert h["cache-control"] == "no-store"


def test_development_keeps_docs_demo_and_has_no_hsts(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.delenv("VEXEL_ENV", raising=False)
    client = TestClient(api_module.api)
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert "strict-transport-security" not in health.headers
    assert health.headers["x-content-type-options"] == "nosniff"
    assert client.post("/v1/demo/run", json={}).status_code == 200


def test_invalid_environment_name_fails_fast(monkeypatch):
    from backend.config import app_environment

    monkeypatch.setenv("VEXEL_ENV", "prod")
    with pytest.raises(ValueError):
        app_environment()


# ---- 16-18: CORS and request size -------------------------------------------


def test_cors_allows_local_frontend_and_rejects_foreign_origin(monkeypatch):
    api_module = _isolated(monkeypatch)
    client = TestClient(api_module.api)
    allowed = client.get("/v1/health", headers={"Origin": "http://localhost:3000"})
    assert allowed.headers["access-control-allow-origin"] == "http://localhost:3000"
    assert "access-control-allow-credentials" not in allowed.headers
    denied = client.get("/v1/health", headers={"Origin": "https://evil.example"})
    assert "access-control-allow-origin" not in denied.headers
    preflight = client.options(
        "/v1/chat/completions",
        headers={
            "Origin": "https://evil.example",
            "Access-Control-Request-Method": "POST",
        },
    )
    assert "access-control-allow-origin" not in preflight.headers


def test_oversized_request_rejected_by_header_and_by_streamed_body(monkeypatch):
    api_module = _isolated(monkeypatch)
    client = TestClient(api_module.api)
    big = b"{" + b" " * 2_100_000 + b"}"
    declared = client.post(
        "/v1/sessions", content=big, headers={"Content-Type": "application/json"}
    )
    assert declared.status_code == 413
    assert declared.json()["error"]["code"] == "request_too_large"

    def chunks():  # no Content-Length: chunked transfer
        for _ in range(250):
            yield b" " * 10_000

    streamed = client.post(
        "/v1/sessions", content=chunks(), headers={"Content-Type": "application/json"}
    )
    assert streamed.status_code == 413
    assert streamed.json()["error"]["code"] == "request_too_large"
    # a normal body just under the boundary is not rejected for size
    small = client.post("/v1/sessions", json={"label": "x"})
    assert small.status_code == 201


# ---- 19: redaction -------------------------------------------------------------


def test_newer_google_key_format_is_redacted():
    text = f"request failed for key {GEMINI_KEY} and AQ.short"
    cleaned = _redact_text(text)
    assert GEMINI_KEY not in cleaned and "Ab8RN6" not in cleaned


def test_unexpected_error_response_leaks_nothing(monkeypatch):
    api_module = _isolated(monkeypatch)
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "sb_secret_should_never_leak_value")

    def explode(*a, **k):
        raise RuntimeError(f"boom {GEMINI_KEY} C:\\secret\\path sb_secret_abcdef123456")

    monkeypatch.setattr(api_module, "optimize", explode)
    client = TestClient(api_module.api, raise_server_exceptions=False)
    session, headers = _session(client)
    response = _chat(client, session, headers, api_key=GEMINI_KEY)
    assert response.status_code == 500
    for needle in (GEMINI_KEY, "secret", "Traceback", "RuntimeError", "boom"):
        assert needle not in response.text


# ---- memory bounds -------------------------------------------------------------


def test_store_bounds_sessions_events_and_metrics(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    monkeypatch.setenv("VEXEL_MAX_SESSIONS", "2")
    monkeypatch.setenv("VEXEL_MAX_EVENTS_PER_SESSION", "100")
    monkeypatch.setenv("VEXEL_MAX_METRICS_PER_SESSION", "50")
    store = SessionStore()
    first = store.create("a")
    store.create("b")
    with pytest.raises(Exception) as full:
        store.create("c")
    assert getattr(full.value, "status_code", None) == 503
    # an active session keeps working at capacity
    assert store.get(first["id"], first["session_token"])["id"] == first["id"]
    # idle sessions expire, freeing capacity
    for row in store.sessions.values():
        row["touched"] -= store.session_ttl + 1
    assert store.create("d")["id"]
    assert len(store.sessions) == 1
    sid = next(iter(store.sessions))
    for i in range(130):
        store.add_event(sid, {"type": "x", "step": i})
        store.add_metric(sid, {"step": i})
    assert len(store.events[sid]) == 100
    assert len(store.metrics[sid]) == 50


# ---- Custom OpenAI-compatible endpoint: SSRF protection ----------------------

from backend.security import (  # noqa: E402
    UnsafeBaseUrl,
    is_public_address,
    parse_custom_base_url,
    pinned_custom_target,
    resolve_public_addresses,
    validate_custom_base_url,
)


def _resolver(*addresses):
    return lambda host, port, **kw: [(2, 1, 6, "", (a, port)) for a in addresses]


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1",
        "http://127.0.0.1:8000/v1",
        "http://169.254.169.254",
        "http://169.254.169.254/latest/meta-data/",
        "http://llm.example.com/v1",  # plain http, even for a public host
        "ftp://llm.example.com/v1",
        "//llm.example.com/v1",
        "llm.example.com/v1",
        "https://user:pass@llm.example.com/v1",
        "https://llm.example.com:8443/v1",
        "https://llm.example.com/v1?key=1",
        "https://llm.example.com/v1#frag",
        "https://llm.example.com/../admin",
        "https://2130706433/v1",  # 127.0.0.1 as an integer
        "https://0x7f.1/v1",
        "https://017700000001/v1",
        "https://127.1/v1",
        "https://",
        "",
    ],
)
def test_custom_base_url_syntax_is_rejected(url):
    with pytest.raises(UnsafeBaseUrl):
        validate_custom_base_url(url, resolver=_resolver("93.184.216.34"))


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1", "127.255.255.254", "0.0.0.0",  # loopback / unspecified
        "169.254.169.254", "169.254.0.1",  # link-local, cloud metadata
        "10.0.0.1", "10.255.255.255",  # RFC1918
        "172.16.0.1", "172.31.255.255",
        "192.168.0.1", "192.168.255.255",
        "100.64.0.1",  # CGNAT
        "224.0.0.1", "255.255.255.255",  # multicast / broadcast
        "::1", "::", "fe80::1", "fc00::1", "fd12:3456::1",  # v6 loopback/link-local/ULA
        "::ffff:127.0.0.1", "::ffff:169.254.169.254", "::ffff:10.0.0.1",  # v4-mapped
        "2002:7f00:1::1",  # 6to4 wrapping 127.0.0.1
        "64:ff9b::7f00:1",  # NAT64 wrapping 127.0.0.1
        "not-an-ip",
    ],
)
def test_non_public_addresses_are_never_public(address):
    assert is_public_address(address) is False


@pytest.mark.parametrize("address", ["93.184.216.34", "8.8.8.8", "1.1.1.1", "2606:4700:4700::1111"])
def test_public_addresses_are_allowed(address):
    assert is_public_address(address) is True


@pytest.mark.parametrize(
    "url",
    [
        "https://127.0.0.1/v1",
        "https://169.254.169.254/latest/meta-data/",
        "https://10.1.2.3/v1",
        "https://172.16.5.5/v1",
        "https://192.168.1.10/v1",
        "https://[::1]/v1",
        "https://[::ffff:127.0.0.1]/v1",
        "https://[fd00::1]/v1",
    ],
)
def test_https_ip_literals_in_private_ranges_are_blocked(url):
    # Real resolver on purpose: IP literals resolve to themselves, no network.
    with pytest.raises(UnsafeBaseUrl, match="public host"):
        validate_custom_base_url(url)


@pytest.mark.parametrize("name", ["localhost", "LOCALHOST", "localhost."])
def test_localhost_by_name_is_blocked(name):
    with pytest.raises(UnsafeBaseUrl):
        validate_custom_base_url(f"https://{name}/v1")


def test_a_hostname_resolving_to_a_private_address_is_blocked():
    for bad in ("127.0.0.1", "169.254.169.254", "10.0.0.7", "192.168.0.9", "::1"):
        with pytest.raises(UnsafeBaseUrl, match="public host"):
            validate_custom_base_url("https://evil.example.com/v1", resolver=_resolver(bad))


def test_one_private_answer_among_public_ones_blocks_the_host():
    # The record set a DNS-rebinding attacker serves: public + internal.
    with pytest.raises(UnsafeBaseUrl, match="public host"):
        validate_custom_base_url(
            "https://evil.example.com/v1", resolver=_resolver("93.184.216.34", "127.0.0.1")
        )


def test_unresolvable_host_is_rejected_without_leaking_resolver_details():
    def boom(host, port, **kw):
        raise OSError("[Errno -2] Name or service not known: secret-internal-dns.corp")

    with pytest.raises(UnsafeBaseUrl) as error:
        validate_custom_base_url("https://nope.example.com/v1", resolver=boom)
    assert "secret-internal-dns" not in str(error.value)


def test_public_https_base_url_is_accepted_and_normalized():
    ok = validate_custom_base_url(
        "  HTTPS://LLM.Example.com/openai/v1/  ", resolver=_resolver("93.184.216.34")
    )
    assert ok.base_url == "https://llm.example.com/openai/v1"
    assert ok.host == "llm.example.com" and ok.path == "/openai/v1"
    assert parse_custom_base_url("https://llm.example.com:443/v1").base_url == "https://llm.example.com/v1"


def test_error_messages_never_reveal_the_resolved_address():
    with pytest.raises(UnsafeBaseUrl) as error:
        validate_custom_base_url("https://evil.example.com/v1", resolver=_resolver("10.9.8.7"))
    assert "10.9.8.7" not in str(error.value)


def test_pinned_target_reresolves_and_checks_every_call():
    endpoint = parse_custom_base_url("https://llm.example.com/v1")
    assert pinned_custom_target(endpoint, resolver=_resolver("93.184.216.34")) == (
        "93.184.216.34",
        "llm.example.com",
    )
    with pytest.raises(UnsafeBaseUrl):
        pinned_custom_target(endpoint, resolver=_resolver("127.0.0.1"))
    assert resolve_public_addresses(
        "llm.example.com", resolver=_resolver("93.184.216.34", "93.184.216.34")
    ) == ["93.184.216.34"]


# ---- Custom provider through the chat API ------------------------------------


def _custom_body(session, **extra):
    body = {
        "session_id": session["id"],
        "items": [{"id": "task", "role": "user", "content": "Explain lists."}],
        "provider": "custom",
        "api_key": "byok-secret-token-123",
        "main_model": "my-model",
        "base_url": "https://llm.example.com/v1",
        "comparison_enabled": False,
    }
    body.update(extra)
    return body


def _post_custom(client, session, headers, **extra):
    return client.post("/v1/chat/completions", json=_custom_body(session, **extra), headers=headers)


@pytest.fixture
def custom_api(monkeypatch):
    api_module = _isolated(monkeypatch)
    constructed = []

    def no_provider(config):
        constructed.append(config)
        raise AssertionError("provider must not be built for a rejected request")

    monkeypatch.setattr(api_module, "main_llm_provider", no_provider)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    return api_module, client, session, headers, constructed


@pytest.mark.parametrize(
    "url",
    [
        "http://127.0.0.1",
        "http://169.254.169.254",
        "http://169.254.169.254/latest/meta-data/",
        "https://127.0.0.1/v1",
        "https://169.254.169.254/v1",
        "https://10.0.0.5/v1",
        "https://192.168.1.1/v1",
        "https://localhost/v1",
        "https://[::1]/v1",
    ],
)
def test_chat_rejects_ssrf_targets_before_any_provider_is_built(custom_api, url):
    _, client, session, headers, constructed = custom_api
    response = _post_custom(client, session, headers, base_url=url)
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "invalid_base_url"
    assert "invalid_base_url" in response.text
    assert constructed == []
    assert "byok-secret-token-123" not in response.text


def test_chat_custom_requires_key_model_and_base_url(custom_api):
    _, client, session, headers, constructed = custom_api
    assert "api_key_required" in _post_custom(client, session, headers, api_key=None).text
    assert "model_required" in _post_custom(client, session, headers, main_model=None).text
    assert "invalid_base_url" in _post_custom(client, session, headers, base_url=None).text
    assert constructed == []


def test_chat_base_url_is_only_accepted_for_the_custom_provider(custom_api):
    _, client, session, headers, constructed = custom_api
    response = _post_custom(client, session, headers, provider="openai")
    assert response.status_code == 422 and "base_url_not_allowed" in response.text
    assert constructed == []


def test_chat_custom_routes_through_the_validated_base_url_without_leaking_the_key(
    monkeypatch,
):
    import backend.security as security
    from backend.provider import OpenAICompatibleProvider

    api_module = _isolated(monkeypatch)
    monkeypatch.setattr(
        security.socket, "getaddrinfo",
        lambda host, port, **kw: [(2, 1, 6, "", ("93.184.216.34", port))],
    )
    sent = []

    class FakeHttp:
        def __init__(self, **kwargs):
            pass

        def post(self, url, headers=None, json=None, **kwargs):
            sent.append((url, headers, json, kwargs))
            import httpx

            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "custom-answer"}, "finish_reason": "stop"}],
                    "usage": {"prompt_tokens": 5, "completion_tokens": 3},
                },
            )

        def close(self):
            pass

    monkeypatch.setattr("backend.provider.httpx.Client", FakeHttp)
    built = []
    real_factory = api_module.main_llm_provider

    def spy(config):
        provider = real_factory(config)
        built.append((config, provider))
        return provider

    monkeypatch.setattr(api_module, "main_llm_provider", spy)
    client = TestClient(api_module.api)
    session, headers = _session(client)
    response = _post_custom(client, session, headers)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["provider"] == "custom" and body["main_model"] == "my-model"
    assert body["answer"] == "custom-answer"
    config, provider = built[0]
    assert isinstance(provider, OpenAICompatibleProvider) and provider.kind == "custom"
    assert config.custom_base_url == "https://llm.example.com/v1"
    url, request_headers, payload, kwargs = sent[0]
    assert url == "https://93.184.216.34/v1/chat/completions"
    assert request_headers["Authorization"] == "Bearer byok-secret-token-123"
    assert request_headers["Host"] == "llm.example.com"
    assert kwargs["extensions"] == {"sni_hostname": "llm.example.com"}
    # The key appears nowhere in the response or in what the server stored.
    stored = json.dumps(
        {
            "events": api_module.store.get_events(session["id"]),
            "metrics": api_module.store.get_metrics(session["id"]),
        },
        default=str,
    )
    assert "byok-secret-token-123" not in response.text
    assert "byok-secret-token-123" not in stored


def test_custom_provider_is_not_offered_a_server_side_model_allowlist():
    from fastapi import HTTPException

    from backend.security import check_model_allowed

    check_model_allowed("custom", "any-org/Any_Model:1b", "")
    with pytest.raises(HTTPException):
        check_model_allowed("custom", "bad model!", "")
