"""Phase L: analyzer transport, batch selection, coverage attestation, injection audit."""

from dataclasses import replace

import httpx
import pytest

from build_memora_context_management_system.backend.eval.product_validation.replay import (
    _item,
    build_items,
)
from build_memora_context_management_system.backend.eval.product_validation.run_short_live import (
    _injected_memory_text,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    USER_TURNS,
)
from build_memora_context_management_system.backend.progress_memory import (
    AnalysisOutcome,
    MemoryEntry,
    MemoryOp,
    ProgressMemoryConfig,
    ProgressMemoryStore,
    _attest,
    _select_batch,
)
from build_memora_context_management_system.backend.provider import (
    GeminiProvider,
    ProviderFailure,
)
from build_memora_context_management_system.backend.tests.test_progress_memory import (
    CFG,
    ScriptedProvider,
    item,
    op,
    run,
)


def test_gemini_connect_error_classified_as_connection_failed(monkeypatch):
    from types import SimpleNamespace

    class Models:
        def generate_content(self, **kwargs):
            raise httpx.ConnectError("connection refused")

    class Client:
        models = Models()

        def __init__(self, **kwargs):
            pass

    monkeypatch.setattr(
        "build_memora_context_management_system.backend.provider.genai.Client",
        Client,
    )
    monkeypatch.setenv("GOOGLE_API_KEY", "test-key-not-logged")
    with pytest.raises(ProviderFailure) as failed:
        from build_memora_context_management_system.backend.config import Settings

        GeminiProvider(Settings(), "analyzer").complete("x", json_mode=True)
    assert failed.value.category == "connection_failed"
    assert failed.value.diagnostic is not None
    assert failed.value.diagnostic.http_status is None
    assert failed.value.diagnostic.duration_ms > 0


def test_pm_analysis_telemetry_includes_provider_diagnostic():
    from build_memora_context_management_system.backend.provider import (
        ProviderDiagnostic,
        ProviderFailure,
    )

    diag = ProviderDiagnostic(
        "analyzer",
        "gemini-3.5-flash-lite",
        "Gemini generateContent",
        None,
        None,
        "connection_failed",
        None,
        50.0,
        70.0,
        1,
    )

    class Failing:
        def complete(self, prompt, api_key=None, json_mode=False):
            raise ProviderFailure("connection_failed", diagnostic=diag)

    store = ProgressMemoryStore()
    _, t = run(
        store,
        [item("m1", "user", "We decided to use MongoDB for persistence.")],
        Failing(),
        cfg=replace(CFG, compaction=False),
    )
    analysis = t["analysis"]
    assert analysis["status"] == "failed:connection_failed"
    pd = analysis.get("provider_diagnostic") or {}
    assert pd.get("category") == "connection_failed"
    assert pd.get("endpoint") == "Gemini generateContent"
    assert "api_key" not in str(pd)


def test_signal_priority_batch_includes_late_migration_user_at_turn_38():
    """Signal-priority ordering must not leave a late migration user past item cap."""
    history = []
    for n in range(1, 39):
        t = USER_TURNS[n - 1]
        history.append(_item(f"u-{n}", "user", t.content, n))
        history.append(_item(f"a-{n}", "assistant", f"Acknowledged turn {n}.", n))
    payload = build_items(history, _item("u-39", "user", "probe", 39))
    from build_memora_context_management_system.backend.models import ContextItem

    items = [ContextItem.model_validate(i) for i in payload[:-1]]
    cfg = ProgressMemoryConfig(enabled=True, batch_max_items=40, batch_max_tokens=6000)
    new = [(f"fp-{i.id}", i) for i in items]
    batch = _select_batch(new, cfg, None)
    ids = {i.id for _, i in batch}
    assert "u-8" in ids and "u-11" in ids
    assert "u-30" in ids


def test_user_only_ops_do_not_attest_stub_assistant_coverage():
    store = ProgressMemoryStore()
    mem = store.session("s1")
    mem.entries["persistence-and-storage"] = MemoryEntry(
        key="persistence-and-storage",
        current="MongoDB for documents",
        status="implemented",
        evidence=["u-8"],
        version=1,
        created_at=1,
        updated_at=1,
    )
    by_id = {
        "a-8": item("a-8", "assistant", "Acknowledged turn 8.", 8),
        "u-8": item(
            "u-8",
            "user",
            "We chose MongoDB because of flexible document storage.",
            8,
        ),
    }
    outcome = AnalysisOutcome(
        ops=[
            MemoryOp(
                "CREATE",
                "persistence-and-storage",
                "MongoDB for documents",
                None,
                None,
                "implemented",
                ("u-8",),
            )
        ],
        covered=("u-8",),
    )
    accepted, refused = _attest(mem, outcome, frozenset({"a-8"}), by_id)
    assert accepted == []
    assert refused == 1


def test_injected_text_matches_assembled_prompt_block():
    store = ProgressMemoryStore()
    items = [
        item("u-1", "user", "We decided to use MongoDB.", 1),
        item("u-2", "user", "Which database again?", 2),
    ]

    def script(_p):
        return {"ops": [op("CREATE", "database", "MongoDB", ids=("u-1",))]}

    out, t = run(
        store,
        items,
        ScriptedProvider(script),
        cfg=replace(CFG, compaction=False, window_items=2),
        prompt_items=[items[1]],
    )
    injected = t["retrieval"]["injected_text"]
    assert injected
    assert "MongoDB" in injected
    sys_items = [i for i in out if i.role == "system" and "PROJECT MEMORY" in i.content]
    assert len(sys_items) == 1
    assert sys_items[0].content == injected
    body = {"progress_memory": t}
    assert _injected_memory_text(body) == injected
