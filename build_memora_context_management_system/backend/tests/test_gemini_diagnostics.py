import json
import logging
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from google.genai import errors

from build_memora_context_management_system.backend.config import Settings, settings
from build_memora_context_management_system.backend.engine import TASKS, run_llm_pair
from build_memora_context_management_system.backend.provider import GeminiProvider, ProviderFailure, ProviderResult
from build_memora_context_management_system.backend.storage import SessionStore


def sdk_error(
    code, status, message="private provider message", records=None, retry=None
):
    body = {
        "error": {
            "code": code,
            "status": status,
            "message": message,
            "details": records or [],
        }
    }
    response = httpx.Response(
        code,
        headers={"Retry-After": str(retry)} if retry is not None else {},
        json=body,
    )
    return (
        errors.ClientError(code, body, response)
        if code < 500
        else errors.ServerError(code, body, response)
    )


def stub(monkeypatch, outcomes):
    calls = []
    closed = []

    class Models:
        def generate_content(self, **kwargs):
            calls.append(kwargs)
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

    class Client:
        models = Models()

        def __init__(self, **kwargs):
            calls.append(kwargs)

        def close(self):
            closed.append(True)

    monkeypatch.setattr("build_memora_context_management_system.backend.provider.genai.Client", Client)
    monkeypatch.setattr("build_memora_context_management_system.backend.provider.time.sleep", lambda delay: None)
    return calls, closed


def reply(text="ready"):
    return SimpleNamespace(
        text=text,
        usage_metadata=SimpleNamespace(
            prompt_token_count=2,
            candidates_token_count=3,
            thoughts_token_count=4,
            total_token_count=9,
        ),
    )


def test_timeout_floor_attempt_clamp_and_exact_roles(monkeypatch):
    monkeypatch.setenv("MEMORA_TIMEOUT_MS", "7000")
    monkeypatch.setenv("MEMORA_GEMINI_MAX_ATTEMPTS", "8")
    assert (
        settings().timeout_ms == Settings(timeout_ms=7000).timeout_ms == 10000
    )
    assert (
        settings().gemini_max_attempts
        == Settings(gemini_max_attempts=8).gemini_max_attempts
        == 3
    )
    monkeypatch.setenv("MEMORA_GEMINI_MAX_ATTEMPTS", "0")
    assert settings().gemini_max_attempts == 1
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    calls, closed = stub(monkeypatch, [reply(), reply('{"decisions":[]}')])
    monkeypatch.setenv("GOOGLE_API_KEY", "private-shared-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    assert (
        GeminiProvider(Settings(), "main").complete("main task").output_tokens
        == 7
    )
    GeminiProvider(Settings(), "analyzer").complete("analyzer", json_mode=True)
    assert [calls[0]["api_key"], calls[2]["api_key"]] == [
        "private-shared-key"
    ] * 2
    assert [calls[1]["model"], calls[3]["model"]] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert calls[0]["http_options"].retry_options.attempts == 1
    assert calls[0]["http_options"].timeout >= 10000
    assert calls[1]["config"].response_mime_type == "text/plain"
    assert calls[3]["config"].response_mime_type == "application/json"
    assert len(closed) == 2


def test_retry_transient_and_long_or_daily_skip(monkeypatch, caplog):
    transient = sdk_error(
        429,
        "RESOURCE_EXHAUSTED",
        records=[
            {
                "@type": "type.googleapis.com/google.rpc.RetryInfo",
                "retryDelay": "0.2s",
            }
        ],
    )
    calls, closed = stub(monkeypatch, [transient, reply()])
    with caplog.at_level(logging.WARNING):
        result = GeminiProvider(Settings(), "main").complete(
            "secret prompt", api_key="private-byok"
        )
    assert result.attempts == 2 and not result.usage_complete
    assert (
        result.input_tokens,
        result.candidates_tokens,
        result.thoughts_tokens,
        result.output_tokens,
        result.total_tokens,
    ) == (2, 3, 4, 7, 9)
    assert len(calls) == 3 and closed
    assert "'http_status': 429" in caplog.text
    assert "'provider_status': 'RESOURCE_EXHAUSTED'" in caplog.text
    assert "'attempts': 1" in caplog.text
    assert (
        "private provider message" not in caplog.text
        and "private-byok" not in caplog.text
    )
    for error, category in (
        (
            sdk_error(
                429,
                "RESOURCE_EXHAUSTED",
                records=[{"metadata": {"quotaId": "GenerateRequestsPerDay"}}],
            ),
            "quota_exhausted",
        ),
        (
            sdk_error(
                429,
                "RESOURCE_EXHAUSTED",
                message="You exceeded your current quota; check billing details",
            ),
            "quota_exhausted",
        ),
        (sdk_error(429, "RESOURCE_EXHAUSTED", retry=60), "rate_limited"),
        (
            sdk_error(
                429,
                "RESOURCE_EXHAUSTED",
                records=[
                    {
                        "@type": "type.googleapis.com/google.rpc.RetryInfo",
                        "retryDelay": "45s",
                    }
                ],
            ),
            "rate_limited",
        ),
    ):
        calls, closed = stub(monkeypatch, [error])
        with pytest.raises(ProviderFailure) as failed:
            GeminiProvider(Settings(), "main").complete(
                "prompt", api_key="private-byok"
            )
        assert (
            failed.value.category == category
            and failed.value.diagnostic.attempts == 1
        )
        assert len(calls) == 2 and closed
        if category == "rate_limited":
            assert failed.value.diagnostic.retry_after_seconds in (45, 60)


@pytest.mark.parametrize(
    "code,status,category",
    [
        (503, "UNAVAILABLE", "provider_unavailable"),
        (400, "INVALID_ARGUMENT", "invalid_request"),
        (401, "UNAUTHENTICATED", "authentication_failed"),
        (403, "PERMISSION_DENIED", "authentication_failed"),
        (404, "NOT_FOUND", "model_not_found"),
    ],
)
def test_failure_diagnostics_sanitized_and_bounded(
    monkeypatch, caplog, code, status, category
):
    error = sdk_error(
        code,
        status,
        message="secret-key and private prompt https://private.invalid",
    )
    calls, closed = stub(
        monkeypatch, [error, error] if code == 503 else [error]
    )
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ProviderFailure) as failed:
            GeminiProvider(Settings(), "main").complete(
                "private prompt", api_key="secret-key"
            )
    diagnostic = failed.value.diagnostic
    assert (
        diagnostic.category == category and diagnostic.provider_status == status
    )
    assert diagnostic.http_status == code
    assert diagnostic.attempts == (2 if code == 503 else 1)
    assert len(calls) == diagnostic.attempts + 1 and closed
    assert (
        "secret-key" not in caplog.text and "private prompt" not in caplog.text
    )
    assert "private.invalid" not in json.dumps(diagnostic.to_dict())
    assert all(record.exc_info is None for record in caplog.records)
    diagnostics = [
        record.getMessage()
        for record in caplog.records
        if record.getMessage().startswith("provider diagnostic ")
    ]
    assert len(diagnostics) == diagnostic.attempts
    assert all(f"'http_status': {code}" in item for item in diagnostics)
    assert all(f"'provider_status': '{status}'" in item for item in diagnostics)
    assert all(
        "'endpoint': 'Gemini generateContent'" in item for item in diagnostics
    )


def test_transport_timeout_retry(monkeypatch):
    calls, closed = stub(
        monkeypatch, [httpx.ReadTimeout("secret transport detail"), reply()]
    )
    result = GeminiProvider(Settings(), "main").complete(
        "prompt", api_key="secret-key"
    )
    assert result.attempts == 2 and not result.usage_complete
    assert len(calls) == 3 and closed


@pytest.mark.parametrize("failed_attempts", [1, 2])
def test_retry_success_not_a_comparable_priced_pair(
    monkeypatch, failed_attempts
):
    config = Settings(
        gemini_max_attempts=3,
        main_input_price_per_million=1.0,
        main_output_price_per_million=1.0,
    )
    calls, closed = stub(
        monkeypatch,
        [sdk_error(503, "UNAVAILABLE")] * failed_attempts + [reply(), reply()],
    )
    pair = run_llm_pair(
        TASKS[0],
        config,
        GeminiProvider(config, "main"),
        max_steps=1,
        use_analyzer=False,
        analyzer_provider=GeminiProvider(config, "analyzer"),
    )
    assert pair["baseline"]["llm_status"] == "success"
    assert pair["memora"]["llm_status"] == "success"
    assert pair["baseline"]["main_usage_status"] == "incomplete"
    assert pair["baseline"]["main_input_tokens"] == 2
    assert pair["baseline"]["main_output_tokens"] == 7
    assert pair["baseline"]["main_total_tokens"] == 9
    assert pair["baseline"]["main_cost_usd"] is None
    assert pair["provider_status"] == "failed"
    assert pair["net_tokens_saved"] is None
    assert pair["net_cost_saved_usd"] is None
    assert len(calls) == failed_attempts + 4 and len(closed) == 2


def test_engine_and_chat_safe_diagnostics(monkeypatch, caplog):
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    from build_memora_context_management_system.backend.api import api
    import build_memora_context_management_system.backend.api as api_module
    from build_memora_context_management_system.backend.provider import ProviderDiagnostic

    diag = ProviderDiagnostic(
        "main",
        "gemini-3.8-flash",
        "Gemini generateContent",
        503,
        "UNAVAILABLE",
        "provider_unavailable",
        None,
        10,
        15,
        2,
    )
    analyzer_diag = ProviderDiagnostic(
        "analyzer",
        "gemini-3.5-flash-lite",
        "Gemini generateContent",
        429,
        "RESOURCE_EXHAUSTED",
        "rate_limited",
        30,
        10,
        12,
        1,
    )

    def complete(self, prompt, api_key=None, json_mode=False):
        if json_mode:
            raise ProviderFailure("rate_limited", diagnostic=analyzer_diag)
        raise ProviderFailure("provider_unavailable", diagnostic=diag)

    monkeypatch.setattr(GeminiProvider, "complete", complete)
    config = Settings(roi_min_savings=0, roi_min_ratio=0)
    with caplog.at_level(logging.WARNING):
        pair = run_llm_pair(
            TASKS[0],
            config,
            GeminiProvider(config, "main"),
            max_steps=1,
            analyzer_provider=GeminiProvider(config, "analyzer"),
        )
    assert pair["provider_status"] == "failed"
    assert pair["baseline"]["main_diagnostic"]["attempts"] == 2
    assert pair["memora"]["analyzer_diagnostic"]["retry_after_seconds"] == 30
    assert any(event.get("analyzer_diagnostic") for event in pair["events"])
    assert any(event.get("main_diagnostic") for event in pair["events"])
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    local = SessionStore()
    monkeypatch.setattr(api_module, "store", local)
    monkeypatch.setattr(api_module, "settings", lambda: config)
    client = TestClient(api)
    session = client.post("/v1/sessions", json={}).json()
    response = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Token": session["session_token"]},
        json={
            "session_id": session["id"],
            "api_key": "secret-byok-for-testing",
            "items": [
                {"id": "probe", "role": "user", "content": "private prompt"},
                {
                    "id": "long",
                    "role": "tool",
                    "content": "repeated observation " * 80,
                },
            ],
        },
    )
    data = response.json()
    assert data["main_diagnostic"]["category"] == "provider_unavailable"
    assert data["analyzer_diagnostic"]["category"] == "rate_limited"
    assert data["metrics"]["main_usage_status"] == "incomplete"
    assert "secret-byok-for-testing" not in response.text
    events = local.get_events(session["id"])
    assert any(
        event.get("original_item", {}).get("content") == "private prompt"
        for event in events
    )
    assert any(event.get("analyzer_diagnostic") for event in events)
    metrics = local.get_metrics(session["id"])
    diagnostics = [
        data["main_diagnostic"],
        data["analyzer_diagnostic"],
        metrics[0]["main_diagnostic"],
        metrics[0]["analyzer_diagnostic"],
        pair["baseline"]["main_diagnostic"],
        pair["memora"]["analyzer_diagnostic"],
        *[
            event[field]
            for event in events + pair["events"]
            for field in ("main_diagnostic", "analyzer_diagnostic")
            if event.get(field) is not None
        ],
    ]
    serialized_diagnostics = json.dumps(diagnostics)
    for sensitive in ("secret-byok-for-testing", "private prompt"):
        assert sensitive not in serialized_diagnostics
        assert sensitive not in caplog.text
    assert metrics[0]["main_diagnostic"]["endpoint"] == "Gemini generateContent"


def test_smoke_success_and_failure_without_network(monkeypatch, capsys):
    from build_memora_context_management_system.backend.smoke import run

    def success(self, prompt, api_key=None, json_mode=False):
        return ProviderResult(
            '{"decisions":[{"id":"protected-probe","action":"KEEP"}]}'
            if json_mode
            else "ready",
            2,
            3,
            total_tokens=5,
        )

    monkeypatch.setenv("GOOGLE_API_KEY", "secret-not-output")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr(GeminiProvider, "complete", success)
    assert run() == 0
    output = capsys.readouterr().out
    assert "secret-not-output" not in output and "ready" not in output
    data = json.loads(output)
    assert data["results"][1]["analyzer_valid_decision"] is True
    assert data["results"][0]["credential_source"] == "GOOGLE_API_KEY"
    monkeypatch.setattr(
        GeminiProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: (
            _ for _ in ()
        ).throw(ProviderFailure("timeout")),
    )
    assert run("analyzer") == 1
    assert (
        json.loads(capsys.readouterr().out)["results"][0]["status"] == "failed"
    )
