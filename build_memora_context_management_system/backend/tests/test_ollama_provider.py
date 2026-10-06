import ast
import logging

import httpx
import pytest

from build_memora_context_management_system.backend.config import (
    Settings,
    load_local_env,
    settings,
)
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    OllamaProvider,
    ProviderFailure,
    analyzer_llm_provider,
    main_llm_provider,
)
import build_memora_context_management_system.backend.provider as provider_module


def _clear(monkeypatch):
    monkeypatch.delenv("MAIN_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)


def _client(monkeypatch, outcomes):
    calls = []

    class FakeClient:
        def __init__(self, **kwargs):
            calls.append({"client": kwargs})

        def post(self, url, headers, json):
            calls.append({"url": url, "headers": headers, "json": json})
            outcome = outcomes.pop(0)
            if isinstance(outcome, Exception):
                raise outcome
            return outcome

        def close(self):
            calls.append({"closed": True})

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        FakeClient,
    )
    return calls


def test_ollama_configuration_and_default_model(monkeypatch, tmp_path):
    _clear(monkeypatch)
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    env_file = tmp_path / ".env"
    env_file.write_text(
        "\n".join(
            [
                "MAIN_LLM_PROVIDER=gemini",
                "MAIN_LLM_MODEL=gemini-2.5-pro",
                "OLLAMA_LLM_MODEL=other:model",
                "OLLAMA_BASE_URL=http://127.0.0.1:11434/v1",
            ]
        ),
        encoding="utf-8",
    )
    assert load_local_env(env_file)
    assert settings().main_provider == "ollama"
    assert settings().main_model == "gpt-oss:20b"
    _clear(monkeypatch)
    config = settings()
    assert config.main_provider == "ollama"
    assert config.main_model == "gpt-oss:20b"
    assert config.ollama_model == "gpt-oss:20b"
    assert config.ollama_base_url == "http://localhost:11434/v1"
    assert config.gemini_main_model == "gemini-3.8-flash"
    assert config.analyzer_model == "gemini-3.5-flash-lite"


def test_ollama_provider_initialization_and_request(monkeypatch):
    _clear(monkeypatch)
    calls = _client(
        monkeypatch,
        [
            httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "MEMORA_OLLAMA_OK",
                            }
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 8,
                        "completion_tokens": 5,
                        "total_tokens": 13,
                        "completion_tokens_details": {"reasoning_tokens": 2},
                    },
                },
            )
        ],
    )
    provider = OllamaProvider(settings(), "main")
    assert provider.model == "gpt-oss:20b"
    result = provider.complete("Reply locally", api_key="ignored-key")
    request = next(item for item in calls if "url" in item)
    assert request["url"] == "http://localhost:11434/v1/chat/completions"
    assert request["json"]["model"] == "gpt-oss:20b"
    assert request["json"]["temperature"] == 0
    assert request["json"]["messages"] == [
        {"role": "user", "content": "Reply locally"}
    ]
    assert "Authorization" not in request["headers"]
    assert calls[0]["client"]["trust_env"] is False
    assert result.text == "MEMORA_OLLAMA_OK"
    assert result.input_tokens == 8
    assert result.output_tokens == 5
    assert result.thoughts_tokens == 2
    assert result.total_tokens == 13
    assert result.usage_complete is True
    with pytest.raises(ValueError):
        OllamaProvider(settings(), "analyzer")


def test_ollama_incomplete_usage_and_connection_error(monkeypatch, caplog):
    _clear(monkeypatch)
    calls = _client(
        monkeypatch,
        [httpx.Response(200, json={"choices": [{"message": {"content": "ok"}}], "usage": {}})],
    )
    incomplete = OllamaProvider(settings(), "main").complete("prompt")
    assert incomplete.usage_complete is False
    assert incomplete.total_tokens is None
    calls.clear()
    _client(monkeypatch, [httpx.ConnectError("connection refused")])
    monkeypatch.setenv("MEMORA_GEMINI_MAX_ATTEMPTS", "2")
    with caplog.at_level(logging.WARNING):
        with pytest.raises(ProviderFailure) as error:
            OllamaProvider(settings(), "main").complete("prompt")
    assert error.value.category == "connection_failed"
    assert error.value.diagnostic.endpoint == "Ollama chat completions"
    assert error.value.diagnostic.attempts == 1
    diagnostic = ast.literal_eval(
        next(
            record.getMessage()
            for record in caplog.records
            if record.getMessage().startswith("provider diagnostic ")
        ).removeprefix("provider diagnostic ")
    )
    assert diagnostic["category"] == "connection_failed"
    assert "Authorization" not in caplog.text


def test_provider_selection_keeps_gemini_and_drops_groq(monkeypatch):
    _clear(monkeypatch)
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    local = settings()
    selected = main_llm_provider(local)
    assert isinstance(selected, OllamaProvider)
    assert selected.model == "gpt-oss:20b"
    assert isinstance(analyzer_llm_provider(local), GeminiProvider)
    assert analyzer_llm_provider(local).model == "gemini-3.5-flash-lite"
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "gemini")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gemini-2.5-pro")
    cloud = settings()
    gemini = main_llm_provider(cloud)
    assert isinstance(gemini, GeminiProvider)
    assert gemini.model == "gemini-2.5-pro"
    assert GeminiProvider(local, "main").model == "gemini-3.8-flash"
    assert not hasattr(provider_module, "GroqProvider")
    assert not hasattr(Settings(), "groq_model")
    with pytest.raises(ValueError):
        Settings(ollama_base_url="https://example.com/v1")
    with pytest.raises(ValueError):
        settings_with_bad_provider = None
        monkeypatch.setenv("MAIN_LLM_PROVIDER", "groq")
        settings_with_bad_provider = settings()
        assert settings_with_bad_provider is None
