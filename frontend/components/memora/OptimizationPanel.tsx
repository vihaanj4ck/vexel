"use client";

import type { PromptSavingsTelemetry } from "@/lib/api/types";
import { BorderGlow } from "@/components/effects/BorderGlow";
import { fmtPct, fmtTokens } from "./format";
import { PanelHeading } from "./PanelHeading";

/** Local context reduction measured by Memora's tokenizer, before the main LLM call. */
export function OptimizationPanel({ savings }: { savings: PromptSavingsTelemetry | null }) {
  const reduction = savings?.input_reduction_pct;
  const rows = [
    { label: "Original", value: fmtTokens(savings?.input_tokens_original) },
    { label: "After Memora", value: fmtTokens(savings?.input_tokens_pruned) },
    { label: "Saved", value: fmtTokens(savings?.input_tokens_saved) },
    { label: "Cumulative saved", value: fmtTokens(savings?.cumulative_input_tokens_saved) },
  ];
  return (
    <BorderGlow>
      <div className="p-4">
        <PanelHeading
          title="OPTIMIZATION"
          aside={<span className="font-mono text-[11px] text-subtle">input context</span>}
        />
        <div className="mt-3 flex items-baseline gap-2">
          <span className="font-mono text-3xl font-semibold tabular-nums text-primary">
            {fmtPct(reduction)}
          </span>
          <span className="text-[13px] text-muted">reduction</span>
        </div>
        <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5">
          {rows.map((r) => (
            <div key={r.label}>
              <dt className="text-[12px] text-muted">{r.label}</dt>
              <dd className="font-mono text-[15px] tabular-nums text-ink">{r.value}</dd>
            </div>
          ))}
        </dl>
        {!savings && (
          <p className="mt-3 text-[12px] leading-relaxed text-muted">
            Send a prompt to see how many input tokens Memora removes.
          </p>
        )}
      </div>
    </BorderGlow>
  );
}
