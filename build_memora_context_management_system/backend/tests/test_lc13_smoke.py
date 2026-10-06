"""LC13 Ollama smoke CLI (mocked; no live server)."""

from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    LC13_GEN_MAX_TOKENS,
    LC13_GEN_REASONING_EFFORT,
)
from build_memora_context_management_system.backend.eval.lc13_smoke import (
    USER_TURN_1,
    USER_TURN_2,
    run_lc13_ollama_smoke,
)
from build_memora_context_management_system.backend.provider import ProviderResult


def test_smoke_uses_lc13_provider_path_and_two_turn_history(monkeypatch):
    provider = object()
    captured: dict[str, object] = {"invoke_calls": [], "factory_called": False}

    def fake_factory():
        captured["factory_called"] = True
        return provider

    def fake_invoke(prov, messages):
        captured["invoke_calls"].append((prov, messages))
        n = len(captured["invoke_calls"])
        return (
            f"assistant reply {n}",
            "success",
            ProviderResult(
                text=f"assistant reply {n}",
                input_tokens=10,
                output_tokens=5,
                total_tokens=15,
                finish_reason="stop",
            ),
            None,
            12.5,
        )

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.eval.lc13_smoke"
        ".ollama_provider_for_lc13_generation",
        fake_factory,
    )
    monkeypatch.setattr(
        "build_memora_context_management_system.backend.eval.lc13_smoke"
        ".invoke_lc13_main_llm",
        fake_invoke,
    )

    assert run_lc13_ollama_smoke() is True
    assert captured["factory_called"] is True
    assert len(captured["invoke_calls"]) == 2
    assert captured["invoke_calls"][0][0] is provider
    second_messages = captured["invoke_calls"][1][1]
    roles = [m["role"] for m in second_messages]
    assert "assistant" in roles
    assert any(USER_TURN_1 in m.get("content", "") for m in second_messages if m["role"] == "user")
    assert any(USER_TURN_2 in m.get("content", "") for m in second_messages if m["role"] == "user")
    assert any("assistant reply 1" in m.get("content", "") for m in second_messages)


def test_smoke_fails_exit_condition_on_empty(monkeypatch):
    monkeypatch.setattr(
        "build_memora_context_management_system.backend.eval.lc13_smoke"
        ".ollama_provider_for_lc13_generation",
        lambda: object(),
    )

    def empty_invoke(_prov, _messages):
        return (None, "failed:empty_response", None, None, 1.0)

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.eval.lc13_smoke"
        ".invoke_lc13_main_llm",
        empty_invoke,
    )
    assert run_lc13_ollama_smoke() is False


def test_lc13_constants_documented_for_smoke():
    assert LC13_GEN_MAX_TOKENS == 512
    assert LC13_GEN_REASONING_EFFORT == "low"
