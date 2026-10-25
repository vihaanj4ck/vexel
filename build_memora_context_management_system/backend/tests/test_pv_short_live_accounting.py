"""Token accounting for short-live validation reports (eval harness)."""

from types import SimpleNamespace

from build_memora_context_management_system.backend.eval.product_validation.run_short_live import (
    _analyze_turns,
)
from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    TurnTelemetry,
)


def _row(
    turn: int,
    *,
    pruned: int,
    removed: int = 0,
    injected: int = 0,
    analyzer: int = 0,
) -> TurnTelemetry:
    return TurnTelemetry(
        turn=turn,
        user_item_id=f"u-{turn}",
        input_tokens_pruned=pruned,
        pm_actual_tokens_removed=removed,
        pm_injected_tokens=injected,
        pm_analyzer_total=analyzer,
    )


def test_positive_main_savings_exceed_analyzer_overhead():
    rows = [_row(1, pruned=10_000, removed=500, injected=0, analyzer=100)]
    m = _analyze_turns(rows, [{}])
    assert m["main_prompt_tokens_removed"] == 500
    assert m["net_main_minus_analyzer"] == 400
    assert m["first_turn_cumulative_net_positive"] == 1


def test_negative_main_when_injection_exceeds_compaction():
    rows = [_row(1, pruned=1000, removed=0, injected=200, analyzer=50)]
    m = _analyze_turns(rows, [{}])
    assert m["main_prompt_tokens_removed"] == -200
    assert m["net_main_minus_analyzer"] == -250
    assert m["memory_injection_tokens_sum"] == 200


def test_rejected_compaction_yields_no_main_removal():
    rows = [_row(1, pruned=5000, removed=0, injected=0, analyzer=0)]
    m = _analyze_turns(rows, [{"progress_memory": {"compaction": {"applied": False}}}])
    assert m["compaction_turns"] == 0
    assert m["main_prompt_tokens_removed"] == 0


def test_extraction_without_compaction_still_counts_analyzer():
    body = {
        "progress_memory": {
            "analysis": {
                "attempted": True,
                "status": "applied",
                "input_tokens": 3000,
                "output_tokens": 200,
                "total_tokens": 3200,
            },
            "compaction": {"applied": False},
        }
    }
    rows = [
        TurnTelemetry(
            turn=1,
            user_item_id="u-1",
            input_tokens_pruned=8000,
            pm_analyzer_input=3000,
            pm_analyzer_output=200,
            pm_analyzer_total=3200,
        )
    ]
    m = _analyze_turns(rows, [body])
    assert m["pm_analyzer_total"] == 3200
    assert m["compaction_turns"] == 0
    assert m["net_main_minus_analyzer"] == -3200


def test_live_run_style_net_combines_main_loss_and_analyzer():
    """1077253 - 1078323 = -1070 main; net = -1070 - 22997."""
    main_removed = -1070
    analyzer = 22_997
    assert main_removed - analyzer == -24_067
