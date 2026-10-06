"""Human-readable comparison report for PM OFF vs PM ON."""

from __future__ import annotations

from typing import Any

from build_memora_context_management_system.backend.eval.product_validation.telemetry import (
    RunTotals,
)


def _fmt(n: int | float | None) -> str:
    if n is None:
        return "—"
    if isinstance(n, float):
        return f"{n:.1f}"
    return str(n)


def comparison_table(off: RunTotals, on: RunTotals) -> str:
    rows = [
        ("Main input tokens", off.main_input_tokens, on.main_input_tokens),
        ("Main output tokens", off.main_output_tokens, on.main_output_tokens),
        (
            "Optimizer context saved (Σ input_tokens_saved)",
            off.main_context_input_saved,
            on.main_context_input_saved,
        ),
        ("Avg input reduction %", off.avg_input_reduction_pct, on.avg_input_reduction_pct),
        ("PM analyzer tokens", off.pm_analyzer_tokens, on.pm_analyzer_tokens),
        ("PM analyzer calls", off.pm_analyzer_calls, on.pm_analyzer_calls),
        ("PM memory injections", off.pm_injections, on.pm_injections),
        ("Optimizer analyzer tokens", off.optimizer_analyzer_tokens, on.optimizer_analyzer_tokens),
        ("System total tokens", off.system_total_tokens, on.system_total_tokens),
        ("Turns w/ prompt truncation", off.truncated_turns, on.truncated_turns),
    ]
    lines = [
        "",
        f"{'':32} {'PM OFF':>12} {'PM ON':>12}",
        "-" * 58,
    ]
    for label, a, b in rows:
        lines.append(f"{label:32} {_fmt(a):>12} {_fmt(b):>12}")
    if off.main_input_tokens:
        delta = off.main_input_tokens - on.main_input_tokens
        pct = (delta / off.main_input_tokens) * 100
        lines.append("")
        lines.append(
            f"main_input_delta (OFF − ON): {delta} tokens ({pct:+.1f}% vs OFF)"
        )
    sys_delta = off.system_total_tokens - on.system_total_tokens
    lines.append(
        f"system_total_delta (OFF − ON): {sys_delta} tokens "
        "(includes PM + optimizer analyzer overhead)"
    )
    return "\n".join(lines)


def interpretation_block(
    off_recovery: dict[str, Any],
    on_recovery: dict[str, Any],
    off: RunTotals,
    on: RunTotals,
) -> str:
    optimizer_saves = (off.avg_input_reduction_pct or 0) > 0 or off.main_context_input_saved > 0
    pm_recovers = on_recovery["passed"] > off_recovery["passed"]
    lines = [
        "",
        "=== Interpretation ===",
    ]
    if off.truncated_turns or on.truncated_turns:
        lines.append(
            f"INVALID RUN: the main LLM read a truncated prompt on "
            f"{off.truncated_turns} OFF / {on.truncated_turns} ON turns "
            "(raise OLLAMA_CONTEXT_LENGTH); A-C below are not meaningful."
        )
    lines += [
        f"A. Optimizer main-context savings in this run: "
        f"{'yes' if optimizer_saves else 'unclear/no'} "
        f"(avg reduction OFF={_fmt(off.avg_input_reduction_pct)}%, "
        f"ON={_fmt(on.avg_input_reduction_pct)}%).",
        f"B. Progress Memory durable recovery: "
        f"OFF {off_recovery['score']} vs ON {on_recovery['score']} "
        f"({'PM recovered more' if pm_recovers else 'PM did not beat OFF on score'}).",
    ]
    if on.pm_analyzer_tokens > 0 and on_recovery["passed"] <= off_recovery["passed"]:
        lines.append(
            "C. Hybrid ROI: PM added analyzer cost without higher recovery score in this run."
        )
    elif on.pm_analyzer_tokens > 0 and pm_recovers:
        lines.append(
            "C. Hybrid ROI: PM improved recovery with measurable analyzer cost; "
            "insufficient evidence for broad ROI conclusion."
        )
    else:
        lines.append("C. Hybrid ROI: Insufficient evidence for broad ROI conclusion.")
    lines.append(
        "MAIN CONTEXT SAVINGS (optimizer) are separate from PM ANALYZER COST "
        "(progress_memory.analysis tokens)."
    )
    return "\n".join(lines)
