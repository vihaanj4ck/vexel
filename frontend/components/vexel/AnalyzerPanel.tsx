"use client";

import type { PromptSavingsTelemetry } from "@/lib/api/types";
import { fmtTokens } from "./format";
import { PanelHeading } from "./PanelHeading";

/** Analyzer overhead, reported separately from main-LLM usage. */
export function AnalyzerPanel({ savings }: { savings: PromptSavingsTelemetry | null }) {
  const analyzer = savings?.analyzer;
  if (!analyzer) return null;
  const calls = analyzer.calls ?? 0;

  if (calls === 0) {
    return (
      <p className="px-1 font-mono text-[11px] text-subtle">
        Analyzer not used for this prompt
        {analyzer.status ? ` (status: ${analyzer.status})` : ""}.
      </p>
    );
  }

  const rows = [
    { label: "Input", value: fmtTokens(analyzer.input_tokens) },
    { label: "Output", value: fmtTokens(analyzer.output_tokens) },
    { label: "Total", value: fmtTokens(analyzer.total_tokens) },
    { label: "Calls", value: String(calls) },
  ];
  return (
    <section className="rounded-xl border border-line bg-surface-2/60 p-4">
      <PanelHeading
        title="ANALYZER"
        aside={<span className="font-mono text-[11px] text-subtle">{analyzer.status ?? "—"}</span>}
      />
      <dl className="mt-3 grid grid-cols-4 gap-2">
        {rows.map((r) => (
          <div key={r.label}>
            <dt className="text-[11px] text-muted">{r.label}</dt>
            <dd className="font-mono text-[13px] tabular-nums text-ink">{r.value}</dd>
          </div>
        ))}
      </dl>
      <p className="mt-2 text-[11px] text-muted">
        Overhead from the ROI-gated analyzer. Not included in the provider comparison.
      </p>
    </section>
  );
}
