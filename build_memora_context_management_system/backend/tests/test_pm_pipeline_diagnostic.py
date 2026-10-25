"""Isolate the first failing PM stage for short-live v2 (deterministic + optional live)."""

from __future__ import annotations

import json
import os

import pytest

from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
    analyzer_batch_ids_at_turn,
    deterministic_fact_chain,
    item_in_window,
    live_turn38_analyzer_classification,
    production_equivalent_turn38_prompt_metadata,
    simplified_turn38_prompt_metadata,
    simulate_first_analyzer_at_turn38_empty_ops,
)
from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
    EXACT_PORT_TURN,
    READINESS_PORT_TURN,
    recovery_facts_outside_window,
)


def test_turn38_batch_includes_readiness_port_source():
    batch = analyzer_batch_ids_at_turn(38)
    assert f"u-{READINESS_PORT_TURN}" in batch


def test_turn70_port_source_evicted_from_window():
    port_id = f"u-{READINESS_PORT_TURN}"
    assert item_in_window(38, port_id)
    assert not item_in_window(70, port_id)


def test_exact_port_recovery_requires_memory_outside_window():
    outside = recovery_facts_outside_window(EXACT_PORT_TURN)
    assert outside["readiness_port_source"]


def test_empty_analyzer_at_turn38_leaves_port_unseen_without_memory():
    result = simulate_first_analyzer_at_turn38_empty_ops()
    assert result["port_in_batch"]
    assert result["analysis_status"] == "applied"
    assert result["parse_rejected"] == 0
    assert result["observability"]["pm_outcome"] == "no_memory"
    assert result["memory_entry_count"] == 0
    assert not result["port_fingerprint_seen"]
    assert not result["port_in_memory"]


def test_production_equivalent_turn38_prompt_differs_from_simplified_diagnostic():
    prod = production_equivalent_turn38_prompt_metadata()
    simple = simplified_turn38_prompt_metadata()
    assert prod["analysis_attempted"]
    assert prod["analysis_status"] == "applied"
    assert prod["includes_turn38_user"]
    assert not simple["includes_turn38_user"]
    assert prod["port_id_in_batch"]
    assert prod["request_items"] == 75
    assert simple["request_items"] == 74
    assert prod["prompt_hash"]
    assert simple["prompt_hash"]


def test_production_equivalent_turn38_prompt_capture_is_bounded():
    meta = production_equivalent_turn38_prompt_metadata()
    assert meta["batch_items"] == 40
    assert meta["prompt_len"] and meta["prompt_len"] > 1000
    assert "_prompt" not in meta
    assert "ops" not in str(meta).lower() or meta.get("analysis_status")


def test_turn38_and_turn39_prompts_match_and_constructed_port_create_stores():
    """Real scheduler plus a local empty stub. The CREATE below is test-built."""
    from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
        CONTROLLED_ASSISTANT_STUB,
        _invoke_pm,
        _payload_items,
        _prompt_digest,
    )
    from build_memora_context_management_system.backend.eval.product_validation.replay import (
        _item,
    )
    from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
        USER_TURNS,
    )
    from build_memora_context_management_system.backend.progress_memory import (
        LLMProgressAnalyzer,
        ProgressMemoryStore,
        apply_ops,
        parse_ops,
        progress_memory_config,
    )
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        ScriptedProvider,
        op,
    )

    port_id = f"u-{READINESS_PORT_TURN}"
    source = USER_TURNS[READINESS_PORT_TURN - 1].content
    cfg = progress_memory_config()
    store = ProgressMemoryStore()
    provider = ScriptedProvider(lambda _prompt: {"ops": [], "covered": []})
    history: list[dict] = []
    try:
        for turn in range(1, 40):
            _invoke_pm(
                store,
                "pm-port-prompt-offline",
                _payload_items(history, turn),
                cfg,
                lambda: LLMProgressAnalyzer(provider, json_mode=True),
                None,
            )
            if turn < 39:
                history.append(
                    _item(f"u-{turn}", "user", USER_TURNS[turn - 1].content, turn)
                )
                history.append(
                    _item(
                        f"a-{turn}",
                        "assistant",
                        CONTROLLED_ASSISTANT_STUB.format(n=turn),
                        turn,
                    )
                )
        assert len(provider.prompts) == 2
        first, second = provider.prompts
        assert _prompt_digest(first) == _prompt_digest(second)
        items = json.loads(first[first.rfind("New items: ") + len("New items: ") :])
        content = next(row["content"] for row in items if row["id"] == port_id)
        assert content == source
        assert "9443" in content
        assert "/ready" in content
        assert " ... " not in content
        # Test-constructed operation, not a model response.
        constructed = {
            "ops": [
                op(
                    "CREATE",
                    "readiness-probe",
                    "readinessProbe path /ready on port 9443",
                    ids=(port_id,),
                    status="planned",
                )
            ],
            "covered": [],
        }
        ops, rejected = parse_ops(json.dumps(constructed), {row["id"] for row in items})
        assert rejected == 0
        assert len(ops) == 1
        assert ops[0].op == "CREATE"
        assert ops[0].key == "readiness-probe"
        assert ops[0].evidence == (port_id,)
        assert ops[0].current and "9443" in ops[0].current
        applied = ProgressMemoryStore()
        try:
            counts = apply_ops(applied.session("test-constructed-port"), ops, cfg, 1.0)
            entry = applied.session("test-constructed-port").entries["readiness-probe"]
            assert counts["CREATE"] == 1
            assert "9443" in entry.current
            assert "/ready" in entry.current
            assert entry.evidence == [port_id]
        finally:
            applied.clear()
    finally:
        provider.prompts.clear()
        store.clear()


def test_deterministic_pipeline_preserves_injects_and_hides_synthetic_port():
    result = deterministic_fact_chain("19437")
    assert result["stored"]
    assert result["injected"]
    assert result["system_prompt_contains_fact"]
    assert result["fact_absent_from_window"]


@pytest.mark.skipif(
    os.environ.get("MEMORA_PM_LIVE_ANALYZER") != "1",
    reason="Set MEMORA_PM_LIVE_ANALYZER=1 for one bounded Gemini call",
)
def test_live_turn38_analyzer_bounded_classification():
    result = live_turn38_analyzer_classification()
    assert result["provider"] == "success"
    assert result["port_id_in_batch"]
    assert result["batch_items"] == 40
    assert "class" in result
    assert "response_fingerprint" in result
    assert "response_len" in result
    assert "text" not in result
    summary = {
        "provider": result.get("provider"),
        "class": result.get("class"),
        "pm_outcome": result.get("pm_outcome"),
        "parse_rejected": result.get("parse_rejected"),
        "accepted_ops": result.get("accepted_ops"),
        "response_len": result.get("response_len"),
        "response_fingerprint": result.get("response_fingerprint"),
        "output_tokens": result.get("output_tokens"),
        "batch_items": result.get("batch_items"),
        "port_id_in_batch": result.get("port_id_in_batch"),
    }
    print(
        "\nPM live turn-38 bounded classification: "
        + json.dumps(summary, sort_keys=True),
        flush=True,
    )


@pytest.mark.skipif(
    os.environ.get("MEMORA_PM_LIVE_PRODUCTION_TURN38") != "1",
    reason="Set MEMORA_PM_LIVE_PRODUCTION_TURN38=1 for production-path Gemini call",
)
def test_live_production_equivalent_turn38_bounded_classification():
    from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
        production_equivalent_turn38_live_gemini,
    )

    result = production_equivalent_turn38_live_gemini()
    assert result.get("provider") in ("success", "failed", "skipped")
    if result.get("provider") != "success":
        return
    assert "text" not in result
    assert result.get("prompt_hash")
    summary = {
        k: result.get(k)
        for k in (
            "provider",
            "class",
            "pm_outcome",
            "parse_rejected",
            "accepted_ops",
            "response_len",
            "response_fingerprint",
            "output_tokens",
            "prompt_len",
            "prompt_hash",
            "batch_items",
            "batch_full_items",
            "complete_ids_count",
            "port_id_in_batch",
            "port_id_in_prompt",
            "credential_via_request",
        )
    }
    print(
        "\nPM production-equivalent turn-38 bounded classification: "
        + json.dumps(summary, sort_keys=True),
        flush=True,
    )


def _pair_classification_label(classified: dict) -> str:
    clazz = classified.get("class")
    if clazz == "rows_rejected":
        return "parse_rejected"
    if clazz in ("accepted_ops", "valid_empty", "parse_rejected"):
        return clazz
    return "malformed"


@pytest.mark.skipif(
    os.environ.get("MEMORA_PM_LIVE_SAME_PROMPT_PAIR") != "1",
    reason="Set MEMORA_PM_LIVE_SAME_PROMPT_PAIR=1 for two consecutive Gemini calls",
)
def test_live_same_prompt_two_consecutive_classifications():
    from build_memora_context_management_system.backend.config import settings
    from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
        _prompt_digest,
        _replay_controlled_turn38_capture,
        classify_analyzer_text,
    )
    from build_memora_context_management_system.backend.progress_memory import (
        progress_memory_config,
    )
    from build_memora_context_management_system.backend.provider import (
        analyzer_llm_provider,
    )

    sink: dict = {}
    telemetry = _replay_controlled_turn38_capture(
        sink,
        cfg=progress_memory_config(),
        session_id="pm-same-prompt-pair",
        api_key=None,
    )
    prompt = sink.get("_prompt")
    if not isinstance(prompt, str) or not prompt:
        pytest.fail("captured prompt is missing, empty, or not a string")
    batch_ids = sink.get("batch_ids")
    if (
        not isinstance(batch_ids, list)
        or not batch_ids
        or any(not isinstance(item_id, str) or not item_id for item_id in batch_ids)
    ):
        pytest.fail("captured batch ids are missing or invalid")
    if not (telemetry.get("analysis") or {}).get("attempted"):
        pytest.fail("production-equivalent capture did not attempt analysis")

    prompt_hash = _prompt_digest(prompt)
    prompt_bytes = len(prompt.encode("utf-8"))
    print(
        "\nPM same-prompt pair shared: "
        + json.dumps(
            {"prompt_bytes": prompt_bytes, "prompt_hash": prompt_hash},
            sort_keys=True,
        ),
        flush=True,
    )

    valid_ids = set(batch_ids)
    for index in (1, 2):
        reply = None
        call_failed = False
        try:
            reply = analyzer_llm_provider(settings()).complete(
                prompt, api_key=None, json_mode=True
            )
        except Exception:
            call_failed = True
        if call_failed or reply is None:
            print(
                "\nPM same-prompt pair call: "
                + json.dumps({"call": index, "provider": "failed"}, sort_keys=True),
                flush=True,
            )
            pytest.fail(f"provider call {index} failed")
        classified = classify_analyzer_text(reply.text, valid_ids)
        print(
            "\nPM same-prompt pair call: "
            + json.dumps(
                {
                    "accepted_ops": classified.get("accepted_ops"),
                    "call": index,
                    "classification": _pair_classification_label(classified),
                    "output_tokens": reply.output_tokens,
                    "provider": "success",
                    "response_fingerprint": classified.get("response_fingerprint"),
                    "response_len": classified.get("response_len"),
                },
                sort_keys=True,
            ),
            flush=True,
        )


def _analysis_classification(analysis: dict) -> str:
    from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
        pm_analysis_observability,
    )

    status = str(analysis.get("status") or "")
    if status.startswith("failed:"):
        return "analyzer_failed"
    outcome = pm_analysis_observability(analysis)["pm_outcome"]
    if outcome == "no_memory":
        return "valid_empty"
    if outcome == "parse_rejected":
        return "parse_rejected"
    if outcome == "memory_updated":
        return "accepted_ops"
    return outcome or "unclassified"


def _port_stored(store, session_id: str) -> bool:
    for entry in store.session(session_id).entries.values():
        text = " ".join(
            part
            for part in (entry.key, entry.current, entry.previous, entry.transition)
            if part
        )
        if "9443" in text:
            return True
    return False


@pytest.mark.skipif(
    os.environ.get("MEMORA_PM_LIVE_EMPTY_RECOVERY") != "1",
    reason="Set MEMORA_PM_LIVE_EMPTY_RECOVERY=1 for the valid-empty recovery diagnostic",
)
def test_live_valid_empty_port_recovery():
    """Turn 38 then the next gated call, both through real PM apply."""
    from build_memora_context_management_system.backend.config import settings
    from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
        CONTROLLED_ASSISTANT_STUB,
        _invoke_pm,
        _payload_items,
    )
    from build_memora_context_management_system.backend.eval.product_validation.replay import (
        _item,
    )
    from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
        USER_TURNS,
    )
    from build_memora_context_management_system.backend.progress_memory import (
        LLMProgressAnalyzer,
        ProgressMemoryStore,
        _fingerprint,
        progress_memory_config,
    )
    from build_memora_context_management_system.backend.provider import ProviderResult

    import logging

    from build_memora_context_management_system.backend.progress_memory_gemini import (
        gemini_progress_analyzer,
    )

    class _CountingStub:
        def __init__(self) -> None:
            self.calls = 0

        def complete(self, prompt, api_key=None, json_mode=False):
            self.calls += 1
            body = '{"ops":[]}'
            return ProviderResult(body, 1, 1, total_tokens=2)

    class _RecordingAnalyzer:
        def __init__(self, inner) -> None:
            self.inner = inner
            self.batch_ids: list[str] = []

        def analyze(self, existing, batch, api_key=None, complete_ids=frozenset()):
            self.batch_ids = [item.id for item in batch]
            return self.inner.analyze(existing, batch, api_key, complete_ids)

    def _append_turn(turn: int) -> None:
        history.append(_item(f"u-{turn}", "user", USER_TURNS[turn - 1].content, turn))
        history.append(
            _item(
                f"a-{turn}",
                "assistant",
                CONTROLLED_ASSISTANT_STUB.format(n=turn),
                turn,
            )
        )

    def _report(call: int, telemetry: dict) -> dict:
        analysis = telemetry.get("analysis") or {}
        ops = analysis.get("ops") or {}
        status = str(analysis.get("status") or "")
        attempted = bool(analysis.get("attempted"))
        if telemetry.get("status") == "error" or status.startswith("failed:"):
            provider = "failed"
        elif not attempted:
            provider = "not_called"
        else:
            provider = "success"
        row = {
            "accepted_ops": int(ops.get("CREATE") or 0)
            + int(ops.get("UPDATE") or 0)
            + int(ops.get("INVALIDATE") or 0),
            "budget_remaining": analysis.get("budget_remaining"),
            "call": call,
            "calls_used": store.session(session_id).calls,
            "classification": _analysis_classification(analysis),
            "port_stored": _port_stored(store, session_id),
            "provider": provider,
            "rejected_ops": int(analysis.get("rejected") or 0)
            + int(ops.get("REJECTED") or 0),
            "u11_in_batch": attempted and port_id in recorder.batch_ids,
        }
        print(
            "\nPM valid-empty recovery: " + json.dumps(row, sort_keys=True),
            flush=True,
        )
        return row

    port_id = f"u-{READINESS_PORT_TURN}"
    session_id = "pm-live-empty-recovery"
    store = ProgressMemoryStore()
    cfg = progress_memory_config()
    history: list[dict] = []
    stub = _CountingStub()
    recorder = _RecordingAnalyzer(gemini_progress_analyzer(settings()))
    logging.disable(logging.CRITICAL)
    try:
        for turn in range(1, 38):
            _invoke_pm(
                store,
                session_id,
                _payload_items(history, turn),
                cfg,
                lambda: LLMProgressAnalyzer(stub),
                None,
            )
            _append_turn(turn)
        if stub.calls:
            pytest.fail("analyzer invoked before turn 38")

        items38 = _payload_items(history, 38)
        recorder.batch_ids = []
        first = _invoke_pm(
            store, session_id, items38, cfg, lambda: recorder, None
        )
        first_row = _report(1, first)
        if first_row["provider"] == "failed":
            pytest.fail("provider call 1 failed")
        if first_row["classification"] != "valid_empty" or not first_row["u11_in_batch"]:
            pytest.fail("recovery path not exercised")
        port_item = next(item for item in items38 if item.id == port_id)
        if _fingerprint(port_item) in store.session(session_id).seen:
            pytest.fail("valid-empty marked the port source seen")

        _append_turn(38)
        second_row = None
        for turn in range(39, 51):
            recorder.batch_ids = []
            telemetry = _invoke_pm(
                store,
                session_id,
                _payload_items(history, turn),
                cfg,
                lambda: recorder,
                None,
            )
            analysis = telemetry.get("analysis") or {}
            if analysis.get("attempted") or telemetry.get("status") == "error":
                second_row = _report(2, telemetry)
                break
            _append_turn(turn)
        if second_row is None:
            pytest.fail("subsequent analyzer call was not permitted")
        if second_row["provider"] == "failed":
            pytest.fail("provider call 2 failed")
        if not second_row["u11_in_batch"]:
            pytest.fail("subsequent candidate batch did not include u-11")
        if not second_row["port_stored"]:
            pytest.fail("subsequent call did not store the readiness port")
    finally:
        logging.disable(logging.NOTSET)
        store.clear()


_USER_CONFIG_ANCHOR = (
    "If the value appears only in a user message, cite that user id in "
    "evidence; do not invent an assistant reply.\n"
)
_USER_CONFIG_SENTENCE = (
    "A user message that states an explicit durable configuration value is "
    "enough to record it when no assistant reply confirms that value.\n"
)


def _explicit_user_config_prompt(baseline: str) -> str:
    if baseline.count(_USER_CONFIG_ANCHOR) != 1:
        raise AssertionError("prompt variant anchor is missing")
    if "9443" in _USER_CONFIG_SENTENCE or "readiness-probe" in _USER_CONFIG_SENTENCE:
        raise AssertionError("prompt variant names the target fact")
    variant = baseline.replace(_USER_CONFIG_ANCHOR, _USER_CONFIG_ANCHOR + _USER_CONFIG_SENTENCE, 1)
    marker = "Existing memory:"
    if baseline[baseline.find(marker) :] != variant[variant.find(marker) :]:
        raise AssertionError("prompt variant changed the memory batch")
    return variant


def _claimed_value(current: str | None) -> str:
    """Diagnostic substring only. Not a production grounding rule.

    A current value containing ``9443`` is checked as that port. Any other
    current value is matched in full. A miss does not reject the operation.
    """
    text = current or ""
    if "9443" in text:
        return "9443"
    return text


def summarize_variant_operations(
    text: str,
    valid_ids: set[str],
    sources: dict[str, str],
) -> dict:
    """Accept operations only through ``parse_ops``.

    Printed evidence ids are the ids ``parse_ops`` kept from the captured
    batch. ``exact_claim_in_cited_source`` then looks those ids up in the
    captured source text. It is a conservative diagnostic heuristic, not a
    second validator: port claims look for ``9443``, and every other claim
    looks for its entire current string. This does not apply, store, or log
    operation text.
    """
    from build_memora_context_management_system.backend.progress_memory import (
        MAX_OPS_PER_CALL,
        parse_ops,
    )

    start, end = text.find("{"), text.rfind("}")
    response_rows = 0
    if start >= 0 and end > start:
        try:
            data = json.loads(text[start : end + 1])
        except (ValueError, TypeError):
            data = None
        rows = data.get("ops") if isinstance(data, dict) else None
        if isinstance(rows, list):
            response_rows = len(rows)
    try:
        accepted, rejected = parse_ops(text, valid_ids)
    except (ValueError, TypeError, KeyError):
        return {
            "accepted_rows": 0,
            "individually_rejected_rows": 0,
            "operations": [],
            "overflow_rows": 0,
            "response_rows": response_rows,
        }
    overflow = max(0, response_rows - MAX_OPS_PER_CALL)
    operations = []
    for op in accepted:
        claim = _claimed_value(op.current)
        operations.append(
            {
                "exact_claim_in_cited_source": bool(claim)
                and any(claim in sources.get(item_id, "") for item_id in op.evidence),
                "evidence": list(op.evidence),
                "key": op.key,
                "op": op.op,
                "port_in_current": "9443" in (op.current or ""),
            }
        )
    return {
        "accepted_rows": len(accepted),
        "individually_rejected_rows": rejected - overflow,
        "operations": operations,
        "overflow_rows": overflow,
        "response_rows": response_rows,
    }


def test_fixture_variant_summary_distinguishes_port_and_non_port():
    """Constructed rows only. This is not evidence from a Gemini call."""
    sources = {
        "u-11": (
            "For the API deployment readinessProbe, document path /ready "
            "on port 9443 in the Helm values."
        ),
        "u-8": "Use MongoDB because the payloads are heterogeneous documents.",
    }
    body = json.dumps(
        {
            "ops": [
                {
                    "op": "CREATE",
                    "key": "readiness-probe",
                    "current": "documented readiness port 9443",
                    "evidence": ["u-11"],
                    "status": "planned",
                },
                {
                    "op": "CREATE",
                    "key": "database-storage",
                    "current": "MongoDB",
                    "evidence": ["u-8"],
                    "status": "planned",
                },
                {
                    "op": "CREATE",
                    "key": "document-model",
                    "current": "heterogeneous document storage",
                    "evidence": ["u-8"],
                    "status": "planned",
                },
                {
                    "op": "CREATE",
                    "key": "wrong-source",
                    "current": "port 9443",
                    "evidence": ["u-8"],
                    "status": "planned",
                },
            ],
            "covered": [],
        }
    )
    summary = summarize_variant_operations(body, set(sources), sources)
    assert summary["response_rows"] == 4
    assert summary["accepted_rows"] == 4
    assert summary["individually_rejected_rows"] == 0
    assert summary["overflow_rows"] == 0
    by_key = {row["key"]: row for row in summary["operations"]}
    assert by_key["readiness-probe"] == {
        "evidence": ["u-11"],
        "exact_claim_in_cited_source": True,
        "key": "readiness-probe",
        "op": "CREATE",
        "port_in_current": True,
    }
    assert by_key["database-storage"]["port_in_current"] is False
    assert by_key["database-storage"]["exact_claim_in_cited_source"] is True
    assert by_key["document-model"]["evidence"] == ["u-8"]
    assert by_key["document-model"]["port_in_current"] is False
    assert by_key["document-model"]["exact_claim_in_cited_source"] is False
    assert by_key["wrong-source"]["port_in_current"] is True
    assert by_key["wrong-source"]["exact_claim_in_cited_source"] is False
    assert "9443" not in json.dumps(summary)
    assert all(
        {"current", "previous", "transition"}.isdisjoint(row) for row in summary["operations"]
    )


def test_fixture_variant_summary_counts_overflow_separately():
    """Constructed rows only. Overflow is not an individually rejected row."""
    sources = {"u-8": "Use MongoDB because the payloads are heterogeneous documents."}
    ops = []
    for index in range(7):
        ops.append(
            {
                "op": "CREATE",
                "key": f"topic-{index}",
                "current": "MongoDB",
                "evidence": ["u-8"],
                "status": "planned",
            }
        )
    ops.append(
        {
            "op": "CREATE",
            "key": "ungrounded-topic",
            "current": "MongoDB",
            "evidence": ["missing-id"],
            "status": "planned",
        }
    )
    ops.extend(
        {
            "op": "CREATE",
            "key": f"overflow-{index}",
            "current": "MongoDB",
            "evidence": ["u-8"],
            "status": "planned",
        }
        for index in range(2)
    )
    summary = summarize_variant_operations(json.dumps({"ops": ops, "covered": []}), set(sources), sources)
    assert summary["response_rows"] == 10
    assert summary["accepted_rows"] == 7
    assert summary["individually_rejected_rows"] == 1
    assert summary["overflow_rows"] == 2
    keys = [row["key"] for row in summary["operations"]]
    assert "ungrounded-topic" not in keys
    assert all("missing-id" not in row["evidence"] for row in summary["operations"])
    assert "overflow-0" not in keys
    assert "overflow-1" not in keys
    assert keys.count("topic-0") == 1


def _assert_replacement_keeps_both_sides(op) -> None:
    """Test criterion only. ``parse_ops`` does not enforce either side."""
    assert op.previous and "mongodb" in op.previous.lower()
    assert op.current and "supabase" in op.current.lower()


def test_replaced_decision_is_complete_only_when_both_sides_remain():
    """MongoDB then Supabase. Citing both ids is not enough."""
    from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
        MIGRATION_TURN,
        MONGODB_DECISION_TURN,
        USER_TURNS,
    )
    from build_memora_context_management_system.backend.progress_memory import parse_ops
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        op,
    )

    mongo_id = f"u-{MONGODB_DECISION_TURN}"
    supabase_id = f"u-{MIGRATION_TURN}"
    mongo = USER_TURNS[MONGODB_DECISION_TURN - 1].content
    supabase = USER_TURNS[MIGRATION_TURN - 1].content
    assert "MongoDB" in mongo and "Supabase" in supabase
    ids = {mongo_id, supabase_id}
    complete = op(
        "CREATE",
        "database-storage",
        "Supabase",
        ids=(mongo_id, supabase_id),
        previous="MongoDB",
        status="implemented",
    )
    missing_previous = op(
        "CREATE",
        "database-storage",
        "Supabase",
        ids=(mongo_id, supabase_id),
        status="implemented",
    )
    missing_new_side = op(
        "CREATE",
        "database-storage",
        "MongoDB",
        ids=(mongo_id, supabase_id),
        previous="MongoDB",
        status="implemented",
    )

    def parsed(row):
        accepted, rejected = parse_ops(json.dumps({"ops": [row], "covered": []}), ids)
        assert rejected == 0 and len(accepted) == 1
        assert set(accepted[0].evidence) == ids
        return accepted[0]

    _assert_replacement_keeps_both_sides(parsed(complete))
    for row in (missing_previous, missing_new_side):
        with pytest.raises(AssertionError):
            _assert_replacement_keeps_both_sides(parsed(row))


def test_user_stated_port_survives_prompt_builder_and_parser():
    """Local stub only. The production prompt is not given the variant sentence."""
    from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
        USER_TURNS,
    )
    from build_memora_context_management_system.backend.progress_memory import (
        LLMProgressAnalyzer,
        build_analyzer_prompt,
    )
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        ScriptedProvider,
        item,
        op,
    )

    source_id = f"u-{READINESS_PORT_TURN}"
    source = USER_TURNS[READINESS_PORT_TURN - 1].content
    batch = [item(source_id, "user", source, READINESS_PORT_TURN)]
    provider = ScriptedProvider(
        lambda _prompt: {
            "ops": [
                op(
                    "CREATE",
                    "readiness-probe",
                    "readinessProbe path /ready on port 9443",
                    ids=(source_id,),
                    status="planned",
                )
            ],
            "covered": [],
        }
    )
    outcome = LLMProgressAnalyzer(provider, json_mode=True).analyze([], batch)
    assert outcome.rejected == 0
    assert len(outcome.ops) == 1
    assert outcome.ops[0].evidence == (source_id,)
    assert outcome.ops[0].current and "9443" in outcome.ops[0].current
    assert provider.prompts and "9443" in provider.prompts[0]
    assert source_id in provider.prompts[0]
    assert _USER_CONFIG_SENTENCE not in provider.prompts[0]
    assert _USER_CONFIG_SENTENCE not in build_analyzer_prompt([], batch, 600)


def test_parser_overflow_is_not_accepted_or_individually_rejected():
    from unittest.mock import patch

    import build_memora_context_management_system.backend.progress_memory as pm
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        op,
    )

    rows = [
        op("CREATE", f"topic-{index}", "MongoDB", ids=("u-8",), status="planned")
        for index in range(pm.MAX_OPS_PER_CALL - 1)
    ]
    rows.append(
        op("CREATE", "ungrounded-topic", "MongoDB", ids=("missing-id",), status="planned")
    )
    rows.append(
        op("CREATE", "overflow-extra", "MongoDB", ids=("u-8",), status="planned")
    )
    parsed_keys: list[str] = []
    original = pm._parse_row

    def spy(row, valid_ids):
        parsed_keys.append(row.get("key") if isinstance(row, dict) else "")
        return original(row, valid_ids)

    with patch.object(pm, "_parse_row", spy):
        accepted, rejected = pm.parse_ops(
            json.dumps({"ops": rows, "covered": []}),
            {"u-8"},
        )
    overflow = len(rows) - pm.MAX_OPS_PER_CALL
    individual = rejected - overflow
    assert parsed_keys == [row["key"] for row in rows[: pm.MAX_OPS_PER_CALL]]
    assert "overflow-extra" not in parsed_keys
    assert parsed_keys.count("ungrounded-topic") == 1
    assert overflow == 1
    assert individual == 1
    assert len(accepted) == pm.MAX_OPS_PER_CALL - 1
    assert all(item.key != "overflow-extra" for item in accepted)
    assert all(item.key != "ungrounded-topic" for item in accepted)


def test_production_prompt_omits_experimental_user_config_sentence():
    from build_memora_context_management_system.backend.progress_memory import (
        build_analyzer_prompt,
    )

    prompt = build_analyzer_prompt([], [], 600)
    assert _USER_CONFIG_SENTENCE not in prompt


@pytest.mark.skipif(
    os.environ.get("MEMORA_PM_LIVE_PROMPT_VARIANT") != "1",
    reason="Set MEMORA_PM_LIVE_PROMPT_VARIANT=1 for one variant call",
)
def test_live_prompt_variant_port_extraction():
    """One test-only variant call. Does not repeat the recorded baseline call."""
    import logging
    from dataclasses import replace

    from build_memora_context_management_system.backend.config import settings
    from build_memora_context_management_system.backend.eval.product_validation.pm_pipeline_diagnostic import (
        CONTROLLED_ASSISTANT_STUB,
        _invoke_pm,
        _payload_items,
        _prompt_digest,
    )
    from build_memora_context_management_system.backend.eval.product_validation.replay import (
        _item,
    )
    from build_memora_context_management_system.backend.eval.product_validation.scenario_short_live_v2 import (
        USER_TURNS,
    )
    from build_memora_context_management_system.backend.progress_memory import (
        LLMProgressAnalyzer,
        ProgressMemoryStore,
        progress_memory_config,
    )
    from build_memora_context_management_system.backend.provider import (
        analyzer_llm_provider,
    )
    from build_memora_context_management_system.backend.tests.test_progress_memory import (
        ScriptedProvider,
    )

    port_id = f"u-{READINESS_PORT_TURN}"
    source = USER_TURNS[READINESS_PORT_TURN - 1].content
    cfg = progress_memory_config()
    store = ProgressMemoryStore()
    stub = ScriptedProvider(lambda _prompt: {"ops": [], "covered": []})
    history: list[dict] = []
    baseline = ""
    variant = ""
    sources: dict[str, str] = {}
    valid_ids: set[str] = set()
    try:
        for turn in range(1, 40):
            _invoke_pm(
                store,
                "pm-prompt-variant-offline",
                _payload_items(history, turn),
                cfg,
                lambda: LLMProgressAnalyzer(stub, json_mode=True),
                None,
            )
            if turn < 39:
                history.append(
                    _item(f"u-{turn}", "user", USER_TURNS[turn - 1].content, turn)
                )
                history.append(
                    _item(
                        f"a-{turn}",
                        "assistant",
                        CONTROLLED_ASSISTANT_STUB.format(n=turn),
                        turn,
                    )
                )
        if len(stub.prompts) != 2 or _prompt_digest(stub.prompts[0]) != _prompt_digest(
            stub.prompts[1]
        ):
            pytest.fail("turn 38 and turn 39 prompts differ")
        baseline = stub.prompts[0]
        if _prompt_digest(baseline) != "569a5d3d4509c87d" or len(baseline) != 7064:
            pytest.fail("captured prompt does not match the established turn-38 prompt")
        items = json.loads(baseline[baseline.rfind("New items: ") + len("New items: ") :])
        content = next(row["content"] for row in items if row["id"] == port_id)
        if content != source or "9443" not in content or "/ready" not in content:
            pytest.fail("u-11 source is not complete in the captured prompt")
        if " ... " in content:
            pytest.fail("u-11 source was excerpted")
        variant = _explicit_user_config_prompt(baseline)
        valid_ids = {row["id"] for row in items}
        sources = {row["id"]: row.get("content") or "" for row in items}
    finally:
        stub.prompts.clear()
        store.clear()
        baseline = ""

    if not variant:
        pytest.fail("variant prompt was not built")
    call_settings = replace(settings(), gemini_max_attempts=1)
    live = analyzer_llm_provider(call_settings)
    reply = None
    failed = False
    logging.disable(logging.CRITICAL)
    try:
        try:
            reply = live.complete(variant, api_key=None, json_mode=True)
        except Exception:
            failed = True
        if failed or reply is None:
            row = {
                "accepted_rows": 0,
                "individually_rejected_rows": 0,
                "operations": [],
                "output_tokens": None,
                "overflow_rows": 0,
                "prompt_hash": _prompt_digest(variant),
                "provider": "failed",
                "response_rows": None,
                "variant": "explicit_user_config",
            }
        else:
            summary = summarize_variant_operations(reply.text, valid_ids, sources)
            row = {
                "output_tokens": reply.output_tokens,
                "prompt_hash": _prompt_digest(variant),
                "provider": "success",
                "variant": "explicit_user_config",
                **summary,
            }
            del reply
        print(
            "\nPM prompt variant measurement: " + json.dumps(row, sort_keys=True),
            flush=True,
        )
    finally:
        logging.disable(logging.NOTSET)
        variant = ""
        sources.clear()
    if row["provider"] == "failed":
        pytest.fail("provider call failed")
