from build_memora_context_management_system.backend.engine import (
    build_analyzer_usage,
    build_provider_comparison,
    prompt_savings_record,
    provider_arm_usage,
    provider_input_savings,
    provider_token_savings,
)
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderResult,
)


def test_provider_arm_usage_maps_reported_fields():
    arm = provider_arm_usage(100, 40, 140)
    assert arm == {
        "input_tokens": 100,
        "output_tokens": 40,
        "total_tokens": 140,
    }


def test_provider_comparison_input_and_total_savings():
    block = build_provider_comparison(
        True,
        1240,
        180,
        1420,
        730,
        175,
        905,
    )
    assert block is not None
    assert block["baseline"]["input_tokens"] == 1240
    assert block["memora"]["total_tokens"] == 905
    assert block["input_tokens_saved"] == 510
    assert block["total_tokens_saved"] == 515
    assert block["input_savings_percent"] == round(510 / 1240 * 100, 6)
    assert block["total_savings_percent"] == round(515 / 1420 * 100, 6)
    assert block["provider_usage_available"] is True


def test_provider_comparison_disabled_returns_none():
    assert build_provider_comparison(True, 10, 5, 15, 8, 4, 12) is not None
    assert build_provider_comparison(False, 10, 5, 15, 8, 4, 12) is None


def test_analyzer_usage_stays_separate_from_main_comparison():
    record = prompt_savings_record(
        0,
        "gemini",
        "gemini-3.8-flash",
        200,
        50,
        250,
        120,
        45,
        165,
        500,
        400,
        1,
        0,
        0,
        1,
        0,
        0,
        comparison_enabled=True,
        analyzer_input=30,
        analyzer_output=10,
        analyzer_total=40,
        analyzer_usage_status="complete",
    )
    comparison = record["provider_comparison"]
    assert comparison["memora"]["total_tokens"] == 165
    assert record["memora_total_tokens"] == 165
    assert record["analyzer"]["total_tokens"] == 40
    assert record["analyzer"]["status"] == "complete"
    assert record["input_tokens_saved"] == 500 - 400


def test_prompt_savings_legacy_fields_match_provider_comparison():
    record = prompt_savings_record(
        0,
        "ollama",
        "gpt-oss:20b",
        100,
        20,
        120,
        80,
        15,
        95,
        90,
        70,
        1,
        0,
        0,
        0,
        0,
        0,
    )
    pc = record["provider_comparison"]
    assert record["saved_tokens"] == pc["total_tokens_saved"]
    assert record["savings_percent"] == pc["total_savings_percent"]
    assert record["baseline_input_tokens"] == pc["baseline"]["input_tokens"]


def test_ollama_provider_maps_openai_compatible_usage(monkeypatch):
    import httpx

    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def post(self, url, headers, json):
            return httpx.Response(
                200,
                json={
                    "choices": [{"message": {"content": "ok"}}],
                    "usage": {
                        "prompt_tokens": 11,
                        "completion_tokens": 7,
                        "total_tokens": 18,
                    },
                },
            )

        def close(self):
            pass

    from build_memora_context_management_system.backend.config import settings

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        FakeClient,
    )
    result = OllamaProvider(settings(), "main").complete("hello")
    assert result.input_tokens == 11
    assert result.output_tokens == 7
    assert result.total_tokens == 18


def test_missing_provider_usage_yields_null_savings():
    saved, pct = provider_token_savings(100, None)
    assert saved is None and pct is None
    inp_saved, inp_pct = provider_input_savings(100, None)
    assert inp_saved is None and inp_pct is None
