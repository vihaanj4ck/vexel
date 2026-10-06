import logging
from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.api import api
from build_memora_context_management_system.backend.config import Settings, settings
from build_memora_context_management_system.backend.engine import TASKS, cost, run_llm_pair
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.optimizer import optimize
from build_memora_context_management_system.backend.provider import GeminiProvider, ProviderFailure, ProviderResult
from build_memora_context_management_system.backend.storage import SessionStore


def test_independent_configuration_and_obsolete_setting(monkeypatch):
    monkeypatch.setenv("MEMORA_GEMINI_MODEL", "obsolete-flash")
    monkeypatch.delenv("MAIN_LLM_PROVIDER", raising=False)
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    assert (
        settings().main_provider,
        settings().main_model,
        settings().analyzer_model,
    ) == (
        "ollama",
        "gpt-oss:20b",
        "gemini-3.5-flash-lite",
    )
    for values in (
        {"main_model": ""},
        {"main_provider": "gemini", "main_model": "gemini-3.5-flash-lite"},
        {"analyzer_model": ""},
        {"analyzer_model": "gemini-2.5-pro"},
        {
            "main_provider": "gemini",
            "main_model": "gemini-3.8-flash",
            "analyzer_model": "gemini-3.8-flash",
        },
        {
            "main_provider": "gemini",
            "main_model": "gemini-2.5-flash",
            "analyzer_model": "gemini-2.5-flash",
        },
    ):
        with pytest.raises(ValueError):
            Settings(**values)
    assert (
        Settings(main_model="gemini-2.5-flash").main_model == "gemini-2.5-flash"
    )
    assert (
        cost(
            1_000_000,
            1_000_000,
            Settings(
                main_input_price_per_million=1,
                main_output_price_per_million=2,
            ),
        )
        == 3
    )
    assert (
        cost(
            1_000_000,
            1_000_000,
            Settings(
                main_input_price_per_million=1,
                main_output_price_per_million=2,
            ),
            "analyzer",
        )
        is None
    )


def test_sdk_roles_share_key_and_byok_and_reject_cross_role(monkeypatch):
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    captured = []

    class Models:
        def generate_content(self, **kwargs):
            captured.append(kwargs)
            return SimpleNamespace(
                text='{"decisions":[]}',
                usage_metadata=SimpleNamespace(
                    prompt_token_count=3,
                    candidates_token_count=2,
                    thoughts_token_count=5,
                    total_token_count=11,
                ),
            )

    def client(**kwargs):
        captured.append(kwargs)
        return SimpleNamespace(models=Models())

    monkeypatch.setenv("GOOGLE_API_KEY", "single-connected-key")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.setattr("build_memora_context_management_system.backend.provider.genai.Client", client)
    main = GeminiProvider(Settings(), "main")
    analyzer = GeminiProvider(Settings(), "analyzer")
    assert main.complete("task").output_tokens == 7
    assert analyzer.complete("analyze", json_mode=True).total_tokens == 11
    assert [captured[i]["api_key"] for i in (0, 2)] == [
        "single-connected-key"
    ] * 2
    assert [captured[i]["model"] for i in (1, 3)] == [
        "gemini-3.8-flash",
        "gemini-3.5-flash-lite",
    ]
    assert captured[3]["config"].response_mime_type == "application/json"
    monkeypatch.setenv("GEMINI_API_KEY", "preferred-shared-key")
    main.complete("task")
    analyzer.complete("analyze", json_mode=True, api_key="request-only-key")
    assert captured[4]["api_key"] == "preferred-shared-key"
    assert captured[6]["api_key"] == "request-only-key"
    with pytest.raises(ValueError):
        main.complete("analyze", json_mode=True)
    with pytest.raises(ValueError):
        analyzer.complete("task")
    with pytest.raises(ValueError):
        optimize(
            [ContextItem(id="x", role="tool", content="long note " * 100)],
            Settings(),
            provider=main,
        )
    with pytest.raises(ValueError):
        run_llm_pair(TASKS[0], Settings(), analyzer, max_steps=1)


def test_two_roles_route_roi_and_keep_all_without_leaking(monkeypatch, caplog):
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    calls = []
    secret = "private-request-only-credential"

    def complete(self, prompt, api_key=None, json_mode=False):
        calls.append((self.role, self.model, json_mode, api_key))
        if json_mode:
            return ProviderResult(
                "not valid json",
                10,
                10,
                candidates_tokens=7,
                thoughts_tokens=3,
                total_tokens=20,
            )
        return ProviderResult(
            "hypothesis, not verified", 100, 12, total_tokens=115
        )

    monkeypatch.setattr(GeminiProvider, "complete", complete)
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
        analyzer_input_price_per_million=3,
        analyzer_output_price_per_million=4,
    )
    with caplog.at_level(logging.WARNING):
        pair = run_llm_pair(
            TASKS[0],
            config,
            GeminiProvider(config, "main"),
            api_key=secret,
            max_steps=1,
            analyzer_provider=GeminiProvider(config, "analyzer"),
        )
    assert [role for role, _, _, _ in calls] == ["main", "analyzer", "main"]
    assert all(key == secret for _, _, _, key in calls)
    assert (
        pair["baseline"]["main_model"]
        == pair["memora"]["main_model"]
        == config.main_model
    )
    assert pair["baseline"]["analyzer_model"] is None
    assert pair["memora"]["analyzer_model"] == config.analyzer_model
    assert pair["memora"]["analyzer_calls"] == 1
    assert (
        pair["baseline"]["model_role"] == pair["memora"]["model_role"] == "main"
    )
    assert pair["memora"]["analyzer_model_role"] == "analyzer"
    assert pair["baseline"]["main_total_tokens"] == 115
    assert pair["memora"]["main_total_tokens"] == 115
    assert pair["memora"]["analyzer_total_tokens"] == 20
    assert pair["memora"]["total_tokens"] == 135
    assert pair["net_tokens_saved"] == -20
    assert pair["baseline"]["main_latency_ms"] >= 0
    assert pair["memora"]["main_latency_ms"] >= 0
    assert pair["memora"]["analyzer_latency_ms"] >= 0
    assert pair["memora"]["keep_count"] > 0
    assert pair["memora"]["analyzer_output_tokens"] == 10
    assert pair["baseline"]["main_cost_usd"] == 0.000124
    assert pair["memora"]["main_cost_usd"] == 0.000124
    assert pair["memora"]["analyzer_cost_usd"] == 0.00007
    assert pair["memora"]["total_cost_usd"] == 0.000194
    assert pair["net_cost_saved_usd"] == -0.00007
    assert secret not in repr(pair) and secret not in caplog.text
    calls.clear()
    run_llm_pair(
        TASKS[0],
        Settings(roi_min_savings=999999),
        GeminiProvider(config, "main"),
        max_steps=1,
        analyzer_provider=GeminiProvider(config, "analyzer"),
    )
    assert [role for role, _, _, _ in calls] == ["main", "main"]


def test_unpriced_analyzer_and_rate_limit_missing_usage_are_not_zero(
    monkeypatch, caplog
):
    def fail(self, prompt, api_key=None, json_mode=False):
        if json_mode:
            raise ProviderFailure("rate_limited")
        return ProviderResult("unverified", 1, 2, total_tokens=4)

    monkeypatch.setattr(GeminiProvider, "complete", fail)
    config = Settings(
        roi_min_savings=0,
        roi_min_ratio=0,
        main_input_price_per_million=1,
        main_output_price_per_million=2,
    )
    with caplog.at_level(logging.WARNING):
        result = run_llm_pair(
            TASKS[0],
            config,
            GeminiProvider(config, "main"),
            max_steps=1,
            analyzer_provider=GeminiProvider(config, "analyzer"),
        )
    assert result["baseline"]["main_cost_usd"] == 0.000005
    assert result["memora"]["analyzer_usage_status"] == "incomplete"
    assert result["memora"]["total_cost_usd"] is None
    assert result["memora"]["total_tokens"] is None
    assert result["net_tokens_saved"] is None
    assert result["net_cost_saved_usd"] is None
    assert "private" not in repr(result["events"])
    assert "private" not in caplog.text


def test_api_metadata_and_no_key_in_response(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module
    from build_memora_context_management_system.backend.provider import OllamaProvider

    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.delenv("MAIN_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_LLM_MODEL", raising=False)
    monkeypatch.delenv("OLLAMA_BASE_URL", raising=False)
    monkeypatch.delenv("MEMORA_ANALYZER_MODEL", raising=False)
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    local_store = SessionStore()
    monkeypatch.setattr(api_module, "store", local_store)
    monkeypatch.setattr(local_store, "persistence_status", "unavailable_tables")
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "answer", 2, 3, total_tokens=6
        ),
    )
    client = TestClient(api)
    health = client.get("/v1/health").json()
    assert (health["main_provider"], health["main_model"], health["analyzer_model"]) == (
        "ollama",
        "gpt-oss:20b",
        "gemini-3.5-flash-lite",
    )
    assert (health["model_role"], health["analyzer_model_role"]) == (
        "main",
        "analyzer",
    )
    session = client.post("/v1/sessions", json={}).json()
    key = "private-byok-test-credential"
    response = client.post(
        "/v1/chat/completions",
        headers={"X-Session-Token": session["session_token"]},
        json={
            "session_id": session["id"],
            "api_key": key,
            "use_analyzer": False,
            "items": [
                {"id": "one", "role": "user", "content": "Investigate config"}
            ],
        },
    )
    assert response.status_code == 200
    data = response.json()
    assert (
        data["usage"]["main_model"]
        == data["metrics"]["main_model"]
        == settings().main_model
    )
    assert data["usage"]["analyzer_model"] is None
    assert data["usage"]["model_role"] == "main"
    assert data["metrics"]["main_model"] == "gpt-oss:20b"
    assert key not in response.text
    assert key not in repr(local_store.get_events(session["id"]))
    assert key not in repr(local_store.get_metrics(session["id"]))
