"""Ollama reasoning_effort + empty-response usage preservation."""

from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import Settings, settings
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
)
from build_memora_context_management_system.backend.tests.test_chat_comparison import (
    _chat,
    _isolated,
    _session,
)

PROVIDER = "build_memora_context_management_system.backend.provider"


def _fake_http(monkeypatch, outcomes):
    sent = []

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def post(self, url, headers, json):
            sent.append(json)
            outcome = outcomes.pop(0) if len(outcomes) > 1 else outcomes[0]
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def close(self):
            pass

    monkeypatch.setattr(f"{PROVIDER}.httpx.Client", FakeClient)
    return sent


def _ok(text="ok", usage=None):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": usage or {"prompt_tokens": 8, "completion_tokens": 5, "total_tokens": 13},
        },
    )


def _empty_length(usage="default"):
    body = {
        "choices": [
            {
                "message": {"role": "assistant", "content": "", "reasoning": "thinking..."},
                "finish_reason": "length",
            }
        ],
    }
    body["usage"] = (
        {"prompt_tokens": 134, "completion_tokens": 512, "total_tokens": 646}
        if usage == "default"
        else usage
    )
    return httpx.Response(200, json=body)


@pytest.fixture(autouse=True)
def _clean_env(monkeypatch):
    monkeypatch.delenv("OLLAMA_REASONING_EFFORT", raising=False)
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")


# ---- request shape ------------------------------------------------------------


def test_ollama_request_sends_low_reasoning_effort_and_keeps_the_rest(monkeypatch):
    # Independent of any local .env: pin the provider, model and effort.
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.delenv("OLLAMA_REASONING_EFFORT", raising=False)
    sent = _fake_http(monkeypatch, [_ok()])
    OllamaProvider(settings(), "main").complete("hello")
    assert sent[0] == {
        "model": "gpt-oss:20b",
        "messages": [{"role": "user", "content": "hello"}],
        "temperature": 0,
        "max_tokens": 512,  # deliberately unchanged
        "reasoning_effort": "low",
    }
    assert "stream" not in sent[0]


@pytest.mark.parametrize("value,expected", [("high", "high"), (" Medium ", "medium")])
def test_reasoning_effort_is_configurable(monkeypatch, value, expected):
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", value)
    sent = _fake_http(monkeypatch, [_ok()])
    OllamaProvider(settings(), "main").complete("hello")
    assert sent[0]["reasoning_effort"] == expected
    assert sent[0]["max_tokens"] == 512


def test_off_omits_the_parameter_for_models_without_thinking(monkeypatch):
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "off")
    sent = _fake_http(monkeypatch, [_ok()])
    OllamaProvider(settings(), "main").complete("hello")
    assert "reasoning_effort" not in sent[0]


def test_complete_chat_messages_uses_native_roles(monkeypatch):
    sent = _fake_http(monkeypatch, [_ok()])
    OllamaProvider(settings(), "main").complete_chat_messages(
        [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "hi"},
        ]
    )
    assert sent[0]["messages"] == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "hi"},
    ]


def test_optional_request_overrides_do_not_affect_default_provider(monkeypatch):
    sent = _fake_http(monkeypatch, [_ok()])
    client_kwargs: list[dict] = []

    class FakeClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        def post(self, url, headers, json):
            sent.append(json)
            return _ok()

        def close(self):
            pass

    monkeypatch.setattr(f"{PROVIDER}.httpx.Client", FakeClient)
    OllamaProvider(
        settings(),
        "main",
        request_max_tokens=1536,
        request_reasoning_effort="off",
        request_timeout_ms=120_000,
    ).complete("hello")
    assert sent[0]["max_tokens"] == 1536
    assert "reasoning_effort" not in sent[0]
    assert client_kwargs[0]["timeout"].read == 120.0
    sent.clear()
    client_kwargs.clear()
    monkeypatch.delenv("OLLAMA_REASONING_EFFORT", raising=False)
    OllamaProvider(settings(), "main").complete("hello")
    assert sent[0]["max_tokens"] == 512
    assert sent[0]["reasoning_effort"] == "low"
    assert client_kwargs[0]["timeout"].read == settings().timeout_ms / 1000


def test_invalid_reasoning_effort_fails_fast(monkeypatch):
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "extreme")
    with pytest.raises(ValueError):
        settings()
    with pytest.raises(ValueError):
        Settings(ollama_reasoning_effort="extreme")


def test_gemini_main_and_analyzer_never_receive_reasoning_effort(monkeypatch):
    seen = []

    class FakeModels:
        def generate_content(self, **kwargs):
            seen.append(kwargs)
            return SimpleNamespace(
                text='{"decisions":[]}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=1,
                    candidates_token_count=1,
                    total_token_count=2,
                    thoughts_token_count=0,
                ),
            )

    constructed = []

    def fake_client(**kwargs):
        constructed.append(kwargs)
        return SimpleNamespace(models=FakeModels())

    monkeypatch.setattr(f"{PROVIDER}.genai.Client", fake_client)
    config = settings()
    assert config.ollama_reasoning_effort == "low"
    GeminiProvider(config, "main").complete("prompt", api_key="user-key-12345678")
    GeminiProvider(config, "analyzer").complete(
        "prompt", api_key="user-key-12345678", json_mode=True
    )
    assert len(seen) == 2
    for kwargs in seen + constructed:
        assert "reasoning_effort" not in repr(kwargs)
        assert "reasoning_effort" not in repr(getattr(kwargs.get("config"), "__dict__", ""))


# ---- empty response: classification unchanged, usage preserved ----------------


def test_empty_length_response_keeps_real_usage_and_finish_reason(monkeypatch):
    _fake_http(monkeypatch, [_empty_length()])
    with pytest.raises(ProviderFailure) as failure:
        OllamaProvider(settings(), "main").complete("hello")
    assert failure.value.category == "empty_response"  # classification unchanged
    usage = failure.value.usage
    assert usage is not None
    assert (usage.input_tokens, usage.output_tokens, usage.total_tokens) == (134, 512, 646)
    assert usage.usage_complete is True
    assert usage.finish_reason == "length"
    assert usage.text == ""


@pytest.mark.parametrize(
    "response",
    [
        _empty_length(usage={}),  # no usage reported -> must stay unknown, not 0
        httpx.Response(200, json={"choices": [{"message": {}}]}),  # no content field
        httpx.Response(200, json={"choices": [{"message": {"content": None}}], "usage": {}}),
    ],
)
def test_empty_without_reported_usage_does_not_invent_tokens(monkeypatch, response):
    _fake_http(monkeypatch, [response])
    with pytest.raises(ProviderFailure) as failure:
        OllamaProvider(settings(), "main").complete("hello")
    assert failure.value.category == "empty_response"
    assert failure.value.usage is None


def test_success_still_returns_text_usage_and_finish_reason(monkeypatch):
    _fake_http(monkeypatch, [_ok("fine")])
    result = OllamaProvider(settings(), "main").complete("hello")
    assert result.text == "fine"
    assert (result.input_tokens, result.output_tokens, result.total_tokens) == (8, 5, 13)
    assert result.finish_reason == "stop"


def test_error_classification_is_unchanged(monkeypatch):
    _fake_http(monkeypatch, [httpx.ConnectError("refused")])
    with pytest.raises(ProviderFailure) as failure:
        OllamaProvider(settings(), "main").complete("hello")
    assert failure.value.category == "connection_failed"
    assert failure.value.usage is None
    _fake_http(
        monkeypatch,
        [httpx.Response(404, json={"error": {"message": "model 'x' not found"}})],
    )
    with pytest.raises(ProviderFailure) as failure:
        OllamaProvider(settings(), "main").complete("hello")
    assert failure.value.category == "model_not_found"
    # Ollama rejects reasoning_effort for non-thinking models with a 400.
    _fake_http(
        monkeypatch,
        [httpx.Response(400, json={"error": {"message": '"m" does not support thinking'}})],
    )
    with pytest.raises(ProviderFailure) as failure:
        OllamaProvider(settings(), "main").complete("hello")
    assert failure.value.usage is None


# ---- through the API: telemetry stays truthful ---------------------------------


def test_api_empty_response_reports_real_main_usage_without_scoring_it(monkeypatch):
    api_module = _isolated(monkeypatch)
    _fake_http(monkeypatch, [_empty_length()])
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, session, headers, comparison_enabled=False).json()
    assert body["provider_status"] == "failed:empty_response"
    assert body["answer"] is None
    usage = body["usage"]
    assert (usage["main_input_tokens"], usage["main_output_tokens"], usage["main_total_tokens"]) == (
        134,
        512,
        646,
    )
    assert usage["main_usage_status"] == "complete"
    # A failed arm is never used for savings math.
    savings = body["prompt_savings"]
    assert savings["memora_total_tokens"] is None
    assert savings["saved_tokens"] is None
    assert body["comparison"]["memora_status"] == "failed"


def test_api_empty_response_without_usage_keeps_usage_null(monkeypatch):
    api_module = _isolated(monkeypatch)
    _fake_http(monkeypatch, [_empty_length(usage={})])
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, session, headers, comparison_enabled=False).json()
    assert body["provider_status"] == "failed:empty_response"
    assert body["usage"] is None


def test_api_failed_baseline_with_usage_is_not_scored(monkeypatch):
    api_module = _isolated(monkeypatch)
    _fake_http(monkeypatch, [_empty_length(), _ok("answer", {"prompt_tokens": 40, "completion_tokens": 20, "total_tokens": 60})])
    client = TestClient(api_module.api)
    session, headers = _session(client)
    body = _chat(client, session, headers, comparison_enabled=True).json()
    assert body["provider_status"] == "success"
    assert body["comparison"]["baseline_status"] == "failed"
    savings = body["prompt_savings"]
    assert savings["baseline_total_tokens"] is None
    assert savings["memora_total_tokens"] == 60
    assert savings["saved_tokens"] is None
    assert body["prompt_savings"]["provider_comparison"]["provider_usage_available"] is False
