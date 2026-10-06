import type { PromptSavingsTelemetry } from "./api/types";

/** Map legacy `estimated_*` fields to canonical input-context telemetry. */
export function normalizePromptSavings(
  raw: PromptSavingsTelemetry | null | undefined,
): PromptSavingsTelemetry | null {
  if (!raw) return null;
  const original =
    raw.input_tokens_original ?? raw.estimated_before_tokens ?? null;
  const pruned = raw.input_tokens_pruned ?? raw.estimated_after_tokens ?? null;
  let saved = raw.input_tokens_saved;
  if (saved == null && original != null && pruned != null) {
    saved = original - pruned;
  }
  let reductionPct = raw.input_reduction_pct;
  if (
    reductionPct == null &&
    saved != null &&
    original != null &&
    original > 0
  ) {
    reductionPct = saved === 0 ? 0 : (saved / original) * 100;
  }
  const cumulativeInput = raw.cumulative_input_tokens_saved ?? null;
  const baselineOut =
    raw.output_tokens_baseline ?? raw.baseline_output_tokens ?? null;
  const memoraOut =
    raw.output_tokens_memora ?? raw.memora_output_tokens ?? null;
  return {
    ...raw,
    input_tokens_original: original,
    input_tokens_pruned: pruned,
    input_tokens_saved: saved,
    input_reduction_pct: reductionPct,
    cumulative_input_tokens_saved: cumulativeInput,
    output_tokens_baseline: baselineOut,
    output_tokens_memora: memoraOut,
  };
}

export function headlineReductionPercent(
  savings: PromptSavingsTelemetry | null | undefined,
): number {
  const normalized = normalizePromptSavings(savings);
  const saved = normalized?.input_tokens_saved;
  if (saved === 0) return 0;
  const pct = normalized?.input_reduction_pct;
  return pct != null && !Number.isNaN(pct) ? pct : 0;
}

export function formatHeadlineReduction(
  savings: PromptSavingsTelemetry | null | undefined,
): string {
  return `${headlineReductionPercent(savings).toFixed(1)}%`;
}

export function formatSavingsSubLabel(
  savings: PromptSavingsTelemetry | null | undefined,
): string {
  const normalized = normalizePromptSavings(savings);
  const inputSaved = normalized?.input_tokens_saved ?? 0;
  const baseline = normalized?.output_tokens_baseline;
  const memora = normalized?.output_tokens_memora;
  const outputVar =
    baseline != null && memora != null ? Math.abs(baseline - memora) : 0;
  return `Input Saved: ${inputSaved} tok | Output Var: ${outputVar} tok`;
}
