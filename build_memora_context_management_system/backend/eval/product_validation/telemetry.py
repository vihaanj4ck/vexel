"""Extract per-turn metrics from production /v1/chat/completions responses."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass
class TurnTelemetry:
    turn: int
    user_item_id: str
    recovery_id: str | None = None
    provider_status: str | None = None
    main_input_tokens: int | None = None
    main_output_tokens: int | None = None
    main_total_tokens: int | None = None
    input_tokens_original: int | None = None
    input_tokens_pruned: int | None = None
    input_tokens_saved: int | None = None
    input_reduction_pct: float | None = None
    optimizer_analyzer_input: int | None = None
    optimizer_analyzer_output: int | None = None
    optimizer_analyzer_total: int | None = None
    optimizer_analyzer_calls: int = 0
    pm_attempted: bool = False
    pm_trigger: str | None = None
    pm_analysis_status: str | None = None
    pm_analyzer_input: int = 0
    pm_analyzer_output: int = 0
    pm_analyzer_total: int = 0
    pm_injected: bool = False
    pm_injected_entries: int = 0
    pm_injected_tokens: int = 0
    pm_injected_keys: list[str] = field(default_factory=list)
    execution_ms: float | None = None
    error: str | None = None
    answer_preview: str | None = None

    @property
    def prompt_truncation_suspected(self) -> bool:
        """Provider read far fewer prompt tokens than Memora sent (Ollama num_ctx overflow)."""
        sent = self.input_tokens_pruned or 0
        read = self.main_input_tokens
        return read is not None and sent >= 1000 and read < 0.75 * sent

    @property
    def answer_outcome(self) -> str:
        """Why this turn did or did not yield answer text (truncation is separate)."""
        if self.error:
            if "timed out" in self.error.lower() or self.error.startswith("TimeoutError"):
                return "harness_timeout"
            if self.error.startswith("RuntimeError: HTTP "):
                return "http_error"
            return "transport_error"
        status = self.provider_status or ""
        if status == "success":
            return "answered" if (self.answer_preview or "").strip() else "malformed_response"
        if status == "failed:timeout":
            return "provider_timeout"
        if status == "failed:empty_response":
            return "empty_response"
        if status.startswith("failed:"):
            return "provider_error"
        return "malformed_response"

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _int(value: Any) -> int | None:
    if value is None:
        return None
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def turn_from_response(
    turn: int,
    user_item_id: str,
    recovery_id: str | None,
    body: dict[str, Any],
    elapsed_ms: float | None = None,
    error: str | None = None,
) -> TurnTelemetry:
    usage = body.get("usage") or {}
    ps = body.get("prompt_savings") or {}
    analyzer = ps.get("analyzer") or {}
    pm = body.get("progress_memory") or {}
    analysis = pm.get("analysis") or {}
    retrieval = pm.get("retrieval") or {}
    answer = body.get("answer")
    preview = None
    if isinstance(answer, str):
        preview = answer[:240] + ("…" if len(answer) > 240 else "")

    return TurnTelemetry(
        turn=turn,
        user_item_id=user_item_id,
        recovery_id=recovery_id,
        provider_status=body.get("provider_status"),
        main_input_tokens=_int(usage.get("main_input_tokens")),
        main_output_tokens=_int(usage.get("main_output_tokens")),
        main_total_tokens=_int(usage.get("main_total_tokens")),
        input_tokens_original=_int(ps.get("input_tokens_original"))
        or _int(ps.get("estimated_before_tokens")),
        input_tokens_pruned=_int(ps.get("input_tokens_pruned"))
        or _int(ps.get("estimated_after_tokens")),
        input_tokens_saved=_int(ps.get("input_tokens_saved")),
        input_reduction_pct=_float(ps.get("input_reduction_pct")),
        optimizer_analyzer_input=_int(analyzer.get("input_tokens")),
        optimizer_analyzer_output=_int(analyzer.get("output_tokens")),
        optimizer_analyzer_total=_int(analyzer.get("total_tokens")),
        optimizer_analyzer_calls=_int(ps.get("analyzer_calls")) or 0,
        pm_attempted=bool(analysis.get("attempted")),
        pm_trigger=analysis.get("trigger"),
        pm_analysis_status=analysis.get("status"),
        pm_analyzer_input=_int(analysis.get("input_tokens")) or 0,
        pm_analyzer_output=_int(analysis.get("output_tokens")) or 0,
        pm_analyzer_total=_int(analysis.get("total_tokens")) or 0,
        pm_injected=bool((retrieval.get("injected_entries") or 0) > 0),
        pm_injected_entries=_int(retrieval.get("injected_entries")) or 0,
        pm_injected_tokens=_int(retrieval.get("injected_tokens")) or 0,
        pm_injected_keys=list(retrieval.get("keys") or []),
        execution_ms=_float((body.get("metrics") or {}).get("execution_ms"))
        or elapsed_ms,
        error=error,
        answer_preview=preview,
    )


@dataclass
class RunTotals:
    main_input_tokens: int = 0
    main_output_tokens: int = 0
    main_context_input_saved: int = 0
    optimizer_analyzer_tokens: int = 0
    pm_analyzer_tokens: int = 0
    pm_analyzer_calls: int = 0
    pm_injections: int = 0
    truncated_turns: int = 0
    turns: int = 0
    reduction_pcts: list[float] = field(default_factory=list)
    outcomes: dict[str, int] = field(default_factory=dict)

    @property
    def system_total_tokens(self) -> int:
        return (
            self.main_input_tokens
            + self.main_output_tokens
            + self.optimizer_analyzer_tokens
            + self.pm_analyzer_tokens
        )

    @property
    def avg_input_reduction_pct(self) -> float | None:
        if not self.reduction_pcts:
            return None
        return sum(self.reduction_pcts) / len(self.reduction_pcts)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["system_total_tokens"] = self.system_total_tokens
        d["avg_input_reduction_pct"] = self.avg_input_reduction_pct
        return d


def aggregate_turns(rows: list[TurnTelemetry]) -> RunTotals:
    totals = RunTotals(turns=len(rows))
    for row in rows:
        totals.main_input_tokens += row.main_input_tokens or 0
        totals.main_output_tokens += row.main_output_tokens or 0
        totals.main_context_input_saved += row.input_tokens_saved or 0
        totals.optimizer_analyzer_tokens += row.optimizer_analyzer_total or 0
        totals.pm_analyzer_tokens += row.pm_analyzer_total or 0
        if row.pm_attempted:
            totals.pm_analyzer_calls += 1
        if row.pm_injected:
            totals.pm_injections += 1
        if row.prompt_truncation_suspected:
            totals.truncated_turns += 1
        outcome = row.answer_outcome
        totals.outcomes[outcome] = totals.outcomes.get(outcome, 0) + 1
        if row.input_reduction_pct is not None:
            totals.reduction_pcts.append(row.input_reduction_pct)
    return totals
