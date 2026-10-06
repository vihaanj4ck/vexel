from fastapi.testclient import TestClient

from build_memora_context_management_system.backend.config import Settings
from build_memora_context_management_system.backend.engine import (
    TASKS,
    build_prompt_savings,
    cumulative_input_tokens_saved,
    prompt_savings_record,
    provider_token_savings,
    run_llm_pair,
)
from build_memora_context_management_system.backend.provider import (
    OllamaProvider,
    ProviderResult,
)
from build_memora_context_management_system.backend.storage import SessionStore
from build_memora_context_management_system.backend.tests.test_llm_comparison import (
    ControlledProvider,
)


def _execution(step, total, status="success", input_tokens=10, output_tokens=5):
    return {
        "type": "execution",
        "step": step,
        "llm_status": status,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": total,
    }


def test_complete_pair_saves_provider_tokens_and_percent():
    saved, percent = provider_token_savings(1400, 1300)
    assert saved == 100
    assert percent == 7.142857
    record = prompt_savings_record(
        1,
        "gemini",
        "gemini-3.8-flash",
        1100,
        300,
        1400,
        1000,
        300,
        1300,
        900,
        700,
        10,
        1,
        2,
        0,
        500,
    )
    assert record["saved_tokens"] == 100
    assert record["savings_percent"] == 7.142857
    assert record["cumulative_saved_tokens"] == 600
    assert record["provider"] == "gemini"
    assert record["estimated_context_reduction"] == 200
    assert record["estimated_compression_ratio"] == 0.777778
    assert record["estimated_context_reduction"] != record["saved_tokens"]
    assert record["input_tokens_original"] == 900
    assert record["input_tokens_pruned"] == 700
    assert record["input_tokens_saved"] == 200
    assert record["input_reduction_pct"] == round(200 / 900 * 100, 6)
    assert record["cumulative_input_tokens_saved"] == 200
    assert record["output_tokens_baseline"] == 300
    assert record["output_tokens_memora"] == 300
    assert record["estimated_before_tokens"] == record["input_tokens_original"]
    assert record["estimated_after_tokens"] == record["input_tokens_pruned"]
    assert (
        record["estimated_context_reduction"] == record["input_tokens_saved"]
    )


def test_input_context_zero_savings_reports_zero_percent():
    record = prompt_savings_record(
        0,
        "ollama",
        "gpt-oss:20b",
        100,
        50,
        150,
        100,
        50,
        150,
        500,
        500,
        1,
        0,
        0,
        0,
        0,
    )
    assert record["input_tokens_saved"] == 0
    assert record["input_reduction_pct"] == 0.0
    assert record["cumulative_input_tokens_saved"] == 0


def test_cumulative_input_tokens_saved_across_records():
    first = prompt_savings_record(
        0,
        "ollama",
        "gpt-oss:20b",
        None,
        None,
        None,
        100,
        20,
        120,
        100,
        80,
        1,
        0,
        0,
        0,
        0,
    )
    second = prompt_savings_record(
        1,
        "ollama",
        "gpt-oss:20b",
        None,
        None,
        None,
        100,
        20,
        120,
        120,
        100,
        1,
        0,
        0,
        0,
        0,
        cumulative_input_before=first["cumulative_input_tokens_saved"],
    )
    assert first["input_tokens_saved"] == 20
    assert second["input_tokens_saved"] == 20
    assert second["cumulative_input_tokens_saved"] == 40
    assert (
        cumulative_input_tokens_saved(
            [first, second],
        )
        == 40
    )


def test_cumulative_savings_skip_null_and_keep_negative():
    events = [
        _execution(0, 1250, input_tokens=1000, output_tokens=250),
        _execution(1, 1100, input_tokens=800, output_tokens=300),
        _execution(2, None, input_tokens=17116, output_tokens=4444),
        _execution(3, 1000, input_tokens=700, output_tokens=300),
    ]
    memora = [
        _execution(0, 750, input_tokens=500, output_tokens=250),
        _execution(1, 1000, input_tokens=700, output_tokens=300),
        _execution(2, 20353, input_tokens=15298, output_tokens=5055),
        _execution(3, 1100, input_tokens=800, output_tokens=300),
    ]
    records = build_prompt_savings(events, memora, "ollama", "gpt-oss:20b")
    assert [row["saved_tokens"] for row in records] == [500, 100, None, -100]
    assert [row["cumulative_saved_tokens"] for row in records] == [
        500,
        600,
        600,
        500,
    ]
    assert all(
        row["input_tokens_saved"] == row["estimated_context_reduction"]
        for row in records
        if row["input_tokens_saved"] is not None
    )
    assert records[2]["savings_percent"] is None
    assert records[2]["baseline_total_tokens"] is None
    assert records[3]["savings_percent"] == -10.0
    assert provider_token_savings(0, 50) == (-50, None)


def test_incomplete_memora_does_not_invent_savings():
    records = build_prompt_savings(
        [_execution(0, 1000)],
        [_execution(0, None, status="failed:empty_response")],
        "gemini",
        "gemini-3.8-flash",
        600,
    )
    assert records[0]["saved_tokens"] is None
    assert records[0]["savings_percent"] is None
    assert records[0]["memora_total_tokens"] is None
    assert records[0]["cumulative_saved_tokens"] == 600


def test_pair_savings_follow_provider_results_for_either_provider(monkeypatch):
    monkeypatch.setenv("SUPABASE_URL", "")
    monkeypatch.setenv("SUPABASE_SECRET_KEY", "")
    config = Settings(
        main_provider="gemini",
        main_model="gemini-3.8-flash",
        roi_min_savings=0,
        roi_min_ratio=0,
    )
    store = SessionStore()
    session = store.create("savings")
    result = run_llm_pair(
        TASKS[0],
        config,
        ControlledProvider(),
        store,
        session["id"],
        max_steps=1,
    )
    record = result["prompt_savings"][0]
    assert record["provider"] == "gemini"
    assert record["model"] == "gemini-3.8-flash"
    assert record["baseline_total_tokens"] == 125
    assert record["memora_total_tokens"] == 166
    assert record["saved_tokens"] == -41
    assert record["savings_percent"] == round(-41 / 125 * 100, 6)
    assert record["analyzer_calls"] == 1
    assert result["net_tokens_saved"] == record["saved_tokens"]
    stored = [
        row
        for row in store.get_metrics(session["id"])
        if row.get("type") == "prompt_savings"
    ]
    assert stored[0]["provider"] == "gemini"
    assert stored[0]["saved_tokens"] == -41
    assert stored[0]["created_at"]


def test_chat_reports_memora_usage_without_inventing_baseline(monkeypatch):
    import build_memora_context_management_system.backend.api as api_module

    monkeypatch.setenv("MAIN_LLM_PROVIDER", "ollama")
    monkeypatch.setenv("MAIN_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setenv("OLLAMA_LLM_MODEL", "gpt-oss:20b")
    monkeypatch.setattr(api_module, "store", SessionStore())
    monkeypatch.setattr(
        api_module.store, "persistence_status", "unavailable_tables"
    )
    monkeypatch.setattr(
        OllamaProvider,
        "complete",
        lambda self, prompt, api_key=None, json_mode=False: ProviderResult(
            "ok", 80, 20, total_tokens=100
        ),
    )
    client = TestClient(api_module.api)
    session = client.post("/v1/sessions", json={}).json()
    headers = {"X-Session-Token": session["session_token"]}
    payload = {
        "session_id": session["id"],
        "items": [
            {"id": "task", "role": "user", "content": "Explain binary search."},
            {
                "id": "note-a",
                "role": "tool",
                "content": "The same stable lookup note.",
            },
            {
                "id": "note-b",
                "role": "tool",
                "content": "The same stable lookup note.",
            },
        ],
    }
    first = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    second = client.post(
        "/v1/chat/completions", json=payload, headers=headers
    ).json()
    assert first["prompt_savings"]["provider"] == "ollama"
    assert first["prompt_savings"]["model"] == "gpt-oss:20b"
    assert first["prompt_savings"]["baseline_total_tokens"] == 100
    assert first["prompt_savings"]["memora_total_tokens"] == 100
    assert first["prompt_savings"]["saved_tokens"] == 0
    assert first["prompt_savings"]["savings_percent"] == 0.0
    assert first["prompt_savings"]["drop_count"] == 1
    assert first["prompt_savings"]["estimated_context_reduction"] > 0
    ctx_saved = first["prompt_savings"]["input_tokens_saved"]
    assert ctx_saved == first["prompt_savings"]["estimated_context_reduction"]
    assert ctx_saved > 0
    assert first["prompt_savings"]["input_tokens_original"] > first[
        "prompt_savings"
    ]["input_tokens_pruned"]
    assert first["prompt_savings"]["input_reduction_pct"] > 0
    assert first["prompt_savings"]["cumulative_saved_tokens"] == 0
    assert first["prompt_savings"]["cumulative_input_tokens_saved"] == ctx_saved
    assert second["prompt_savings"]["step"] == 1
    assert second["prompt_savings"]["saved_tokens"] == 0
    assert second["prompt_savings"]["cumulative_saved_tokens"] == 0
    assert second["prompt_savings"]["cumulative_input_tokens_saved"] == (
        ctx_saved + second["prompt_savings"]["input_tokens_saved"]
    )
    rows = [
        row
        for row in api_module.store.get_metrics(session["id"])
        if row.get("type") == "prompt_savings"
    ]
    assert [row["step"] for row in rows] == [0, 1]
    assert rows[0]["provider"] == "ollama"
