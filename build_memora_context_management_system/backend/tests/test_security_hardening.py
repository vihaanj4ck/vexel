"""Step 10 security hardening: behavioural regression tests."""

import importlib
import json
from types import SimpleNamespace
from uuid import uuid4

import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import (
    Settings,
    _redact_text,
)
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
    ProviderResult,
)
from build_memora_context_management_system.backend.security import (
    RateLimiter,
    parse_rate,
)
from build_memora_context_management_system.backend.storage import SessionStore
from build_memora_context_management_system.backend.tests.test_chat_comparison import (
    TrackingProvider,
    _chat,
    _isolated,
    _session,
)
from build_memora_context_management_system.backend.tests.test_llm_comparison import (
    ControlledProvider,
)
from build_memora_context_management_system.backend.tests.test_storage import (
    FakeClient,
    configured_store,
)

API = "build_memora_context_management_system.backend.api"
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
    """The API module re-imported with MEMORA_ENV=production, restored after."""
    for name, value in {
        "MEMORA_ENV": "production",
        "MEMORA_CORS_ORIGINS": "https://app.example.com",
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
    monkeypatch.setenv("GEMINI_API_KEY", "memora-analyzer-server-key")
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
        "build_memora_context_management_system.backend.provider.genai.Client",
        capture_client,
    )
    with pytest.raises(ProviderFailure):
        GeminiProvider(Settings(), "analyzer").complete("p", None, json_mode=True)
    assert captured["key"] == "memora-analyzer-server-key"


def test_production_gemini_main_requires_a_user_key(prod_api, monkeypatch):
    monkeypatch.setenv("GEMINI_API_KEY", "memora-analyzer-server-key")
    called = []
    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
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
    for model in ("gemini-3.8-flash", "gemini-3-flash-preview"):
        assert (
            _chat(
                client, session, headers, provider="gemini",
                api_key=GEMINI_KEY, main_model=model,
            ).status_code
            == 200
        )


def test_gemini_allowlist_is_env_configurable(monkeypatch):
    api_module, tracker, client = _byok_client(monkeypatch)
    monkeypatch.setenv("MEMORA_GEMINI_ALLOWED_MODELS", "gemini-custom-1")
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
    monkeypatch.setenv("MEMORA_RATE_LIMIT_CHAT", "7/11")
    assert RateLimiter.from_env().rules["chat"] == (7, 11)
    monkeypatch.setenv("MEMORA_RATE_LIMIT_ENABLED", "false")
    assert RateLimiter.from_env().rules == {}
    monkeypatch.setenv("MEMORA_ENV", "production")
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
    assert "MEMORA" not in response.text and "/" not in error["message"]


def test_enabled_in_production_still_has_strict_caps(prod_api, monkeypatch):
    monkeypatch.setenv("MEMORA_ENABLE_DEMO", "true")
    monkeypatch.setenv("MEMORA_ENABLE_BENCHMARKS", "true")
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
    from build_memora_context_management_system.backend.security import cors_origins

    monkeypatch.setenv("MEMORA_ENV", "production")
    monkeypatch.delenv("MEMORA_CORS_ORIGINS", raising=False)
    with pytest.raises(ValueError):
        cors_origins()
    for bad in ("*", "http://app.example.com", "https://app.example.com/path"):
        monkeypatch.setenv("MEMORA_CORS_ORIGINS", bad)
        with pytest.raises(ValueError):
            cors_origins()
    monkeypatch.setenv("MEMORA_CORS_ORIGINS", "https://app.example.com/")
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
    monkeypatch.delenv("MEMORA_ENV", raising=False)
    client = TestClient(api_module.api)
    assert client.get("/docs").status_code == 200
    assert client.get("/openapi.json").status_code == 200
    health = client.get("/v1/health")
    assert health.status_code == 200
    assert "strict-transport-security" not in health.headers
    assert health.headers["x-content-type-options"] == "nosniff"
    assert client.post("/v1/demo/run", json={}).status_code == 200


def test_invalid_environment_name_fails_fast(monkeypatch):
    from build_memora_context_management_system.backend.config import app_environment

    monkeypatch.setenv("MEMORA_ENV", "prod")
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
    big = b"{" + b" " * 300_000 + b"}"
    declared = client.post(
        "/v1/sessions", content=big, headers={"Content-Type": "application/json"}
    )
    assert declared.status_code == 413
    assert declared.json()["error"]["code"] == "request_too_large"

    def chunks():  # no Content-Length: chunked transfer
        for _ in range(40):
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
    monkeypatch.setenv("MEMORA_MAX_SESSIONS", "2")
    monkeypatch.setenv("MEMORA_MAX_EVENTS_PER_SESSION", "100")
    monkeypatch.setenv("MEMORA_MAX_METRICS_PER_SESSION", "50")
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
