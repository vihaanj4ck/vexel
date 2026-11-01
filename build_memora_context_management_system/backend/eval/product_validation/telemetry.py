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
    pm_enabled: bool = False
    pm_compaction_enabled: bool = False
    pm_skip_reason: str | None = None
    pm_batch_size: int = 0
    pm_batch_full_items: int = 0
    pm_analyzer_calls: int = 0  # cumulative billed calls in the session
    pm_analyzer_failures: int = 0  # cumulative
    pm_budget_remaining: int | None = None
    pm_memory_keys: list[str] = field(default_factory=list)
    pm_memory_tokens: int = 0
    pm_operations: dict[str, int] = field(default_factory=dict)
    pm_parse_rejected: int = 0
    pm_op_log_len: int = 0
    pm_ops_create: int = 0
    pm_ops_update: int = 0
    pm_ops_invalidate: int = 0
    pm_outcome: str | None = None
    pm_evidence_ids: list[str] = field(default_factory=list)
    pm_covered_item_count: int = 0
    pm_protected_item_count: int = 0
    pm_original_tokens_represented: int = 0
    pm_projected_tokens_removed: int | None = None
    pm_projected_net_savings: int | None = None
    pm_actual_tokens_removed: int = 0
    pm_actual_net_savings: int = 0
    pm_compaction_applied: bool = False
    pm_compaction_kept_raw: dict[str, int] = field(default_factory=dict)
    main_finish_reason: str | None = None
    # Recovery facts already visible in the window sent this turn (set by replay).
    visible_facts: list[str] = field(default_factory=list)
    execution_ms: float | None = None
    error: str | None = None
    answer_preview: str | None = None

    @property
    def prompt_tokens_sent(self) -> int:
        """Optimizer output, adjusted for what PM then removed and injected.

        ``input_tokens_pruned`` is measured before Progress Memory. Comparing
        the provider's count to that figure treats compaction as truncation."""
        pruned = self.input_tokens_pruned or 0
        return max(0, pruned - self.pm_actual_tokens_removed + self.pm_injected_tokens)

    @property
    def prompt_truncation_suspected(self) -> bool:
        """Provider read far fewer prompt tokens than Memora sent (Ollama num_ctx overflow)."""
        sent = self.prompt_tokens_sent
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


def _applied_mutation_counts(ops: dict[str, Any] | None) -> tuple[int, int, int]:
    raw = ops or {}
    return (
        _int(raw.get("CREATE")) or 0,
        _int(raw.get("UPDATE")) or 0,
        _int(raw.get("INVALIDATE")) or 0,
    )


def _apply_rejected_count(ops: dict[str, Any] | None) -> int:
    raw = ops or {}
    return _int(raw.get("REJECTED")) or 0


def derive_pm_outcome(
    *,
    analysis_status: str | None,
    attempted: bool,
    ops_create: int,
    ops_update: int,
    ops_invalidate: int,
    ops_apply_rejected: int,
    parse_rejected: int,
    op_log_len: int,
) -> str | None:
    """Classify analyzer apply results without changing production PM status strings."""
    mutations = ops_create + ops_update + ops_invalidate
    if mutations > 0:
        return "memory_updated"
    status = analysis_status or ""
    if status == "applied":
        if parse_rejected > 0 and op_log_len == 0:
            return "parse_rejected"
        if op_log_len == 0 and parse_rejected == 0:
            return "no_memory"
        if op_log_len > 0 and parse_rejected > 0:
            return "parse_rejected_mixed"
        if op_log_len > 0 and ops_apply_rejected > 0:
            return "apply_rejected"
        if op_log_len > 0:
            return "unchanged"
        return "no_memory"
    if status.startswith("failed:"):
        return "analyzer_failed"
    if status.startswith("skipped:"):
        return "skipped"
    if not attempted:
        return "not_attempted"
    return "unclassified"


def pm_analysis_observability(analysis: dict[str, Any]) -> dict[str, Any]:
    """Fields derived from progress_memory.analysis for harness reporting."""
    op_log = analysis.get("op_log") or []
    op_log_len = len(op_log) if isinstance(op_log, list) else 0
    parse_rejected = _int(analysis.get("rejected")) or 0
    ops_raw = analysis.get("ops") if isinstance(analysis.get("ops"), dict) else {}
    ops_create, ops_update, ops_invalidate = _applied_mutation_counts(ops_raw)
    ops_apply_rejected = _apply_rejected_count(ops_raw)
    attempted = bool(analysis.get("attempted"))
    outcome = derive_pm_outcome(
        analysis_status=analysis.get("status"),
        attempted=attempted,
        ops_create=ops_create,
        ops_update=ops_update,
        ops_invalidate=ops_invalidate,
        ops_apply_rejected=ops_apply_rejected,
        parse_rejected=parse_rejected,
        op_log_len=op_log_len,
    )
    return {
        "pm_parse_rejected": parse_rejected,
        "pm_op_log_len": op_log_len,
        "pm_ops_create": ops_create,
        "pm_ops_update": ops_update,
        "pm_ops_invalidate": ops_invalidate,
        "pm_outcome": outcome,
    }


def pm_observability_from_row(row: TurnTelemetry) -> dict[str, Any]:
    """Checkpoint-safe PM observability fields (no API response body required)."""
    return {
        "pm_parse_rejected": row.pm_parse_rejected,
        "pm_op_log_len": row.pm_op_log_len,
        "pm_ops_create": row.pm_ops_create,
        "pm_ops_update": row.pm_ops_update,
        "pm_ops_invalidate": row.pm_ops_invalidate,
        "pm_outcome": row.pm_outcome,
    }


def body_has_progress_memory(body: dict[str, Any]) -> bool:
    pm = body.get("progress_memory")
    return isinstance(pm, dict) and bool(pm)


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
    compaction = pm.get("compaction") or {}
    cumulative = pm.get("cumulative") or {}
    econ = analysis.get("economics") or {}
    op_log = analysis.get("op_log") or []
    answer = body.get("answer")
    preview = None
    if isinstance(answer, str):
        preview = answer[:240] + ("…" if len(answer) > 240 else "")

    obs = pm_analysis_observability(analysis if isinstance(analysis, dict) else {})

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
        pm_enabled=bool(pm.get("enabled")),
        pm_compaction_enabled=bool(compaction.get("enabled")),
        pm_skip_reason=analysis.get("skip_reason"),
        pm_batch_size=_int(analysis.get("batch_items")) or 0,
        pm_batch_full_items=_int(analysis.get("batch_full_items")) or 0,
        pm_analyzer_calls=_int(cumulative.get("analyzer_calls")) or 0,
        pm_analyzer_failures=_int(cumulative.get("analyzer_failures")) or 0,
        pm_budget_remaining=_int(analysis.get("budget_remaining")),
        pm_memory_keys=list(pm.get("memory_keys") or []),
        pm_memory_tokens=_int((pm.get("memory") or {}).get("tokens")) or 0,
        pm_operations={k: v for k, v in (analysis.get("ops") or {}).items() if v},
        pm_parse_rejected=obs["pm_parse_rejected"],
        pm_op_log_len=obs["pm_op_log_len"],
        pm_ops_create=obs["pm_ops_create"],
        pm_ops_update=obs["pm_ops_update"],
        pm_ops_invalidate=obs["pm_ops_invalidate"],
        pm_outcome=obs["pm_outcome"],
        pm_evidence_ids=sorted({e for o in op_log for e in o.get("evidence", [])}),
        pm_covered_item_count=_int(analysis.get("covered_items")) or 0,
        pm_protected_item_count=_int(compaction.get("protected_items")) or 0,
        pm_original_tokens_represented=_int(
            compaction.get("original_tokens_represented")
        ) or 0,
        pm_projected_tokens_removed=_int(econ.get("projected_tokens_removed_per_turn")),
        pm_projected_net_savings=_int(econ.get("projected_net_savings")),
        pm_actual_tokens_removed=(_int(compaction.get("original_tokens_represented")) or 0)
        - (_int(compaction.get("stub_tokens")) or 0),
        pm_actual_net_savings=_int(compaction.get("net_tokens_removed")) or 0,
        pm_compaction_applied=bool(compaction.get("applied")),
        pm_compaction_kept_raw=dict(compaction.get("kept_raw") or {}),
        main_finish_reason=usage.get("main_finish_reason"),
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
    pm_analyzer_failures: int = 0
    pm_compaction_turns: int = 0
    pm_compaction_net_removed: int = 0
    finish_reason_length: int = 0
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
        if row.pm_analysis_status and row.pm_analysis_status.startswith("failed:"):
            totals.pm_analyzer_failures += 1
        if row.pm_compaction_applied:
            totals.pm_compaction_turns += 1
        totals.pm_compaction_net_removed += row.pm_actual_net_savings
        if row.main_finish_reason == "length":
            totals.finish_reason_length += 1
        if row.prompt_truncation_suspected:
            totals.truncated_turns += 1
        outcome = row.answer_outcome
        totals.outcomes[outcome] = totals.outcomes.get(outcome, 0) + 1
        if row.input_reduction_pct is not None:
            totals.reduction_pcts.append(row.input_reduction_pct)
    return totals
