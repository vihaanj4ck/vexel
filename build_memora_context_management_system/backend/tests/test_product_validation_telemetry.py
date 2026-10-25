"""Progress Memory observability fields on product-validation telemetry."""

from __future__ import annotations

import json

from build_memora_context_management_system.backend.eval.product_validation.run_short_live import (
    _analysis_diag,
    _analyze_turns,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
    derive_pm_outcome,
    pm_analysis_observability,
    turn_from_response,
)


def _pm_body(analysis: dict) -> dict:
    return {
        "answer": "ok",
        "provider_status": "success",
        "usage": {"main_input_tokens": 1, "main_output_tokens": 1},
        "progress_memory": {
            "analysis": analysis,
            "retrieval": {"injected_entries": 0, "injected_tokens": 0, "keys": []},
        },
    }


def test_derive_pm_outcome_matrix():
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=0,
        )
        == "no_memory"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=2,
            op_log_len=0,
        )
        == "parse_rejected"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=1,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=1,
        )
        == "memory_updated"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=1,
        )
        == "unchanged"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=1,
            parse_rejected=0,
            op_log_len=1,
        )
        == "apply_rejected"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=2,
            op_log_len=1,
        )
        == "parse_rejected_mixed"
    )
    assert (
        derive_pm_outcome(
            analysis_status="applied",
            attempted=True,
            ops_create=1,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=2,
            parse_rejected=3,
            op_log_len=2,
        )
        == "memory_updated"
    )
    assert (
        derive_pm_outcome(
            analysis_status="failed:connection_failed",
            attempted=True,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=0,
        )
        == "analyzer_failed"
    )
    assert (
        derive_pm_outcome(
            analysis_status="skipped:uneconomical_deadline",
            attempted=False,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=0,
        )
        == "skipped"
    )
    assert (
        derive_pm_outcome(
            analysis_status="skipped:not_evaluated",
            attempted=False,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=0,
        )
        == "skipped"
    )
    assert (
        derive_pm_outcome(
            analysis_status=None,
            attempted=False,
            ops_create=0,
            ops_update=0,
            ops_invalidate=0,
            ops_apply_rejected=0,
            parse_rejected=0,
            op_log_len=0,
        )
        == "not_attempted"
    )


def test_turn_from_response_no_memory_zeros_explicit():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 0,
            "ops": {
                "CREATE": 0,
                "UPDATE": 0,
                "INVALIDATE": 0,
                "UNCHANGED": 0,
                "REJECTED": 0,
            },
            "op_log": [],
            "input_tokens": 100,
            "output_tokens": 7,
            "total_tokens": 107,
        }
    )
    row = turn_from_response(38, "u-38", None, body)
    assert row.pm_analysis_status == "applied"
    assert row.pm_outcome == "no_memory"
    assert row.pm_parse_rejected == 0
    assert row.pm_op_log_len == 0
    assert row.pm_ops_create == 0
    assert row.pm_ops_update == 0
    assert row.pm_ops_invalidate == 0
    assert row.pm_operations == {}
    assert row.pm_analyzer_output == 7


def test_turn_from_response_parse_rejected():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 3,
            "ops": {"CREATE": 0, "UPDATE": 0, "INVALIDATE": 0},
            "op_log": [],
        }
    )
    row = turn_from_response(1, "u-1", None, body)
    assert row.pm_outcome == "parse_rejected"
    assert row.pm_parse_rejected == 3
    assert row.pm_op_log_len == 0


def test_turn_from_response_memory_updated():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 0,
            "ops": {"CREATE": 2, "UPDATE": 1, "INVALIDATE": 0, "UNCHANGED": 0},
            "op_log": [
                {"op": "CREATE", "key": "database", "evidence": ["u-1"]},
                {"op": "CREATE", "key": "port", "evidence": ["u-2"]},
                {"op": "UPDATE", "key": "database", "evidence": ["u-3"]},
            ],
        }
    )
    row = turn_from_response(2, "u-2", None, body)
    assert row.pm_outcome == "memory_updated"
    assert row.pm_ops_create == 2
    assert row.pm_ops_update == 1
    assert row.pm_ops_invalidate == 0
    assert row.pm_op_log_len == 3
    assert row.pm_operations == {"CREATE": 2, "UPDATE": 1}
    assert row.pm_evidence_ids == ["u-1", "u-2", "u-3"]


def test_checkpoint_roundtrip_ignores_unknown_and_defaults_new_fields():
    legacy = {"turn": 1, "user_item_id": "u-1", "pm_analyzer_total": 10}
    keys = TurnTelemetry.__dataclass_fields__.keys()
    row = TurnTelemetry(**{k: legacy[k] for k in keys if k in legacy})
    assert row.pm_parse_rejected == 0
    assert row.pm_outcome is None
    restored = TurnTelemetry(**row.to_dict())
    assert restored == row
    payload = json.loads(json.dumps(row.to_dict()))
    assert payload["pm_ops_create"] == 0
    assert payload["pm_outcome"] is None


def test_analysis_diag_and_report_keys():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 0,
            "ops": {"CREATE": 0, "UPDATE": 0, "INVALIDATE": 0},
            "op_log": [],
        }
    )
    diag = _analysis_diag(body)
    assert diag["pm_outcome"] == "no_memory"
    assert diag["pm_parse_rejected"] == 0
    assert diag["pm_op_log_len"] == 0
    assert diag["pm_ops_create"] == 0
    per_turn = {"turn": 38, "pm_analysis_status": "applied", **diag}
    serialized = json.dumps(per_turn)
    loaded = json.loads(serialized)
    assert loaded["pm_outcome"] == "no_memory"
    assert loaded["status"] == "applied"


def test_turn_from_response_apply_rejected():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 0,
            "ops": {
                "CREATE": 0,
                "UPDATE": 0,
                "INVALIDATE": 0,
                "UNCHANGED": 0,
                "REJECTED": 1,
            },
            "op_log": [{"op": "CREATE", "key": "full", "evidence": ["u-1"]}],
        }
    )
    row = turn_from_response(5, "u-5", None, body)
    assert row.pm_outcome == "apply_rejected"
    assert row.pm_op_log_len == 1


def test_turn_from_response_parse_rejected_mixed():
    body = _pm_body(
        {
            "attempted": True,
            "status": "applied",
            "rejected": 2,
            "ops": {"CREATE": 0, "UPDATE": 0, "INVALIDATE": 0, "UNCHANGED": 1},
            "op_log": [{"op": "UPDATE", "key": "db", "evidence": ["u-1"]}],
        }
    )
    row = turn_from_response(6, "u-6", None, body)
    assert row.pm_outcome == "parse_rejected_mixed"


def test_analyze_turns_preserves_checkpoint_observability_without_bodies():
    row = TurnTelemetry(
        turn=38,
        user_item_id="u-38",
        pm_analysis_status="applied",
        pm_outcome="no_memory",
        pm_parse_rejected=0,
        pm_op_log_len=0,
        pm_ops_create=0,
        pm_ops_update=0,
        pm_ops_invalidate=0,
        pm_analyzer_output=7,
        pm_analyzer_total=107,
        input_tokens_pruned=1000,
    )
    metrics = _analyze_turns([row], [{}])
    per = metrics["per_turn"][0]
    assert per["pm_outcome"] == "no_memory"
    assert per["pm_parse_rejected"] == 0
    assert per["pm_op_log_len"] == 0
    assert per["pm_ops_create"] == 0
    assert per["pm_analysis_status"] == "applied"


def test_pm_analysis_observability_matches_turn_from_response():
    analysis = {
        "attempted": True,
        "status": "applied",
        "rejected": 1,
        "ops": {"CREATE": 0, "UPDATE": 0, "INVALIDATE": 0},
        "op_log": [],
    }
    obs = pm_analysis_observability(analysis)
    row = turn_from_response(1, "u-1", None, _pm_body(analysis))
    assert row.pm_parse_rejected == obs["pm_parse_rejected"]
    assert row.pm_outcome == obs["pm_outcome"]
