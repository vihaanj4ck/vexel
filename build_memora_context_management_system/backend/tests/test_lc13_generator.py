"""LC13 Ollama session generator (no live Ollama required)."""

import json
from pathlib import Path

import httpx
import pytest

from build_memora_context_management_system.backend.config import settings
from build_memora_context_management_system.backend.models import ContextItem
from build_memora_context_management_system.backend.eval.lc13_gen_definitions import (
    blueprint_by_id,
)
from build_memora_context_management_system.backend.eval.lc13_gen_ollama import (
    LC13_GEN_HISTORY_ITEMS,
    LC13_GEN_MAX_TOKENS,
    LC13_GEN_REASONING_EFFORT,
    LC13_GEN_TIMEOUT_MS,
    lc13_chat_messages,
    ollama_provider_for_lc13_generation,
)
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderFailure,
)
from build_memora_context_management_system.backend.eval.lc13_generator import (
    GEN_DIR,
    generate_session,
    save_session_bundle,
)
from build_memora_context_management_system.backend.eval.lc13_ledger import GroundTruthLedger
from build_memora_context_management_system.backend.eval.lc13_load_generated import (
    list_generated_sessions,
    scenario_from_generated_dir,
)
from build_memora_context_management_system.backend.eval.lc13_scenarios import build_turns


def test_ledger_records_history():
    ledger = GroundTruthLedger()
    ledger.apply(
        event_id="e1", turn=5, key="database", value="MongoDB", status="planned"
    )
    ledger.apply(
        event_id="e2",
        turn=20,
        key="database",
        value="Supabase",
        status="implemented",
        previous="MongoDB",
    )
    row = ledger.entries["database"]
    assert row.current == "Supabase"
    assert row.previous == "MongoDB"
    assert len(row.history) == 2


def test_ledger_status_only_keeps_previous():
    ledger = GroundTruthLedger()
    ledger.apply(event_id="e1", turn=10, key="database", value="MongoDB", status="planned")
    ledger.apply(
        event_id="e2",
        turn=38,
        key="database",
        value="Supabase",
        status="planned",
        previous="MongoDB",
    )
    ledger.apply(event_id="e3", turn=48, key="database", value="Supabase", status="implemented")
    row = ledger.entries["database"]
    assert row.current == "Supabase"
    assert row.previous == "MongoDB"


def test_dry_run_generation_structure(tmp_path):
    bp = blueprint_by_id("gen_backend_migration")
    assert bp is not None
    data = generate_session(bp, 65, None, dry_run=True)
    assert data["turns"] == 65
    assert data["source"] == "ollama_generated_replay"
    assert len(data["transcript"]) == 65
    assert "database" in data["ground_truth"]["entries"]
    path = save_session_bundle(data, tmp_path)
    assert (path / "transcript.json").is_file()
    assert (path / "ground_truth.json").is_file()
    assert json.loads((path / "generation_metadata.json").read_text())["source"] == (
        "ollama_generated_replay"
    )


def test_generated_scenario_loads_for_harness(tmp_path):
    bp = blueprint_by_id("gen_backend_migration")
    data = generate_session(bp, 70, None, dry_run=True)
    save_session_bundle(data, tmp_path)
    sc = scenario_from_generated_dir(tmp_path / bp.id)
    assert sc.source == "ollama_generated_replay"
    assert sc.artifact_dir
    from build_memora_context_management_system.backend.eval.lc13_load_generated import (
        build_turns_from_generated,
    )

    rows = build_turns_from_generated(sc, Path(sc.artifact_dir))
    assert len(rows) == 70
    assert rows[0][0].id == "u-1"


def test_no_duplicate_turn_ids_in_transcript(tmp_path):
    bp = blueprint_by_id("gen_debug_heavy")
    data = generate_session(bp, 60, None, dry_run=True)
    ids = [i["id"] for row in data["transcript"] for i in row["items"]]
    assert len(ids) == len(set(ids))


def test_resumability_skips_existing(tmp_path, monkeypatch):
    bp = blueprint_by_id("gen_backend_migration")
    save_session_bundle(generate_session(bp, 60, None, dry_run=True), tmp_path)
    listed = list_generated_sessions(tmp_path)
    assert len(listed) == 1


def test_lc13_generation_ollama_request_shape(monkeypatch):
    sent: list[dict] = []
    client_kwargs: list[dict] = []

    class FakeClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        def post(self, url, headers, json):
            sent.append(json)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )

        def close(self):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        FakeClient,
    )
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "low")
    # Independent of any local .env: pin the provider and model explicitly.
    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
    bp = blueprint_by_id("gen_backend_migration")
    assert bp is not None
    messages = lc13_chat_messages(bp, [], "assistant", "Summarize the API plan.")
    ollama_provider_for_lc13_generation().complete_chat_messages(messages)
    assert len(sent) == 1
    assert sent[0]["model"] == settings().main_model
    assert sent[0]["max_tokens"] == LC13_GEN_MAX_TOKENS
    assert sent[0]["reasoning_effort"] == LC13_GEN_REASONING_EFFORT
    assert isinstance(sent[0]["messages"], list)
    assert sent[0]["messages"][0]["role"] == "system"
    assert sent[0]["messages"][-1]["role"] == "user"
    timeout = client_kwargs[0]["timeout"]
    assert timeout.read == LC13_GEN_TIMEOUT_MS / 1000


def test_production_ollama_provider_defaults_unchanged_with_low_effort(monkeypatch):
    sent: list[dict] = []
    client_kwargs: list[dict] = []

    class FakeClient:
        def __init__(self, **kwargs):
            client_kwargs.append(kwargs)

        def post(self, url, headers, json):
            sent.append(json)
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {"message": {"content": "ok"}, "finish_reason": "stop"}
                    ],
                    "usage": {
                        "prompt_tokens": 10,
                        "completion_tokens": 5,
                        "total_tokens": 15,
                    },
                },
            )

        def close(self):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        FakeClient,
    )
    monkeypatch.setenv("OLLAMA_REASONING_EFFORT", "low")
    OllamaProvider(settings(), "main").complete("hello")
    assert sent[0]["max_tokens"] == 512
    assert sent[0]["reasoning_effort"] == "low"
    assert client_kwargs[0]["timeout"].read == settings().timeout_ms / 1000


def test_generation_metadata_records_lc13_ollama_params(tmp_path):
    bp = blueprint_by_id("gen_backend_migration")
    save_session_bundle(generate_session(bp, 60, None, dry_run=True), tmp_path)
    meta = json.loads((tmp_path / bp.id / "generation_metadata.json").read_text())
    assert meta["source"] == "ollama_generated_replay"
    assert meta["model"] == settings().main_model
    assert meta["lc13_generation_ollama"] == {
        "model": settings().main_model,
        "source": "ollama_generated_replay",
        "max_tokens": LC13_GEN_MAX_TOKENS,
        "reasoning_effort": LC13_GEN_REASONING_EFFORT,
        "reasoning_effort_omitted_from_request": False,
        "timeout_ms": LC13_GEN_TIMEOUT_MS,
        "history_window_items": LC13_GEN_HISTORY_ITEMS,
        "chat_message_format": "native_roles",
    }


def test_lc13_chat_messages_match_demo_roles_not_flat_meta_prompt():
    bp = blueprint_by_id("gen_backend_migration")
    assert bp is not None
    history = [
        ContextItem(id="u-1", role="user", content="Let's pick a database.", step=1),
        ContextItem(
            id="a-1", role="assistant", content="MongoDB could work for documents.", step=1
        ),
    ]
    messages = lc13_chat_messages(bp, history, "user", "Ask about scaling concerns.")
    assert messages[0] == {"role": "system", "content": bp.system}
    assert messages[1]["role"] == "user"
    assert messages[2]["role"] == "assistant"
    assert "ground truth" not in messages[-1]["content"].lower()
    assert bp.system not in messages[-1]["content"]


def test_lc13_empty_reasoning_only_response_still_empty_failure(monkeypatch):
    class FakeClient:
        def __init__(self, **kwargs):
            pass

        def post(self, url, headers, json):
            return httpx.Response(
                200,
                json={
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "",
                                "reasoning": "internal chain only",
                            },
                            "finish_reason": "length",
                        }
                    ],
                    "usage": {
                        "prompt_tokens": 100,
                        "completion_tokens": 512,
                        "total_tokens": 612,
                    },
                },
            )

        def close(self):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.httpx.Client",
        FakeClient,
    )
    bp = blueprint_by_id("gen_backend_migration")
    assert bp is not None
    with pytest.raises(ProviderFailure) as err:
        ollama_provider_for_lc13_generation().complete_chat_messages(
            lc13_chat_messages(bp, [], "assistant", "Reply briefly.")
        )
    assert err.value.category == "empty_response"
