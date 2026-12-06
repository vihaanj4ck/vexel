"use client";

import type { PromptSavingsTelemetry } from "@/lib/api/types";
import { BorderGlow } from "@/components/effects/BorderGlow";
import { fmtPct, fmtTokens } from "./format";
import { PanelHeading } from "./PanelHeading";

function Note({ children }: { children: React.ReactNode }) {
  return (
    <section className="rounded-xl border border-line bg-surface-2/60 p-4">
      <PanelHeading title="PROVIDER COMPARISON" />
      <div className="mt-2 text-[12px] leading-relaxed text-muted">{children}</div>
    </section>
  );
}

function savedTone(value: number | null | undefined): string {
  return value != null && value < 0 ? "text-warn" : "text-secondary";
}

/** Main-LLM usage as reported by the provider: baseline call vs Vexel call. */
export function ProviderComparisonPanel({
  savings,
  comparisonEnabled,
}: {
  savings: PromptSavingsTelemetry | null;
  comparisonEnabled: boolean;
}) {
  if (!comparisonEnabled) {
    return (
      <Note>
        Comparison is off. Vexel sends only the optimized request, so there is no baseline call
        to compare against.
      </Note>
    );
  }
  const pc = savings?.provider_comparison;
  if (!pc?.enabled) {
    return (
      <Note>
        Vexel will also send the unoptimized request as a baseline and show the token counts
        each call reported.
      </Note>
    );
  }
  if (pc.provider_usage_available !== true) {
    return (
      <Note>
        <span className="font-mono text-warn">Provider usage unavailable</span>
        <br />
        The baseline or Vexel call did not return complete token usage. Vexel does not
        estimate missing values.
      </Note>
    );
  }

  const rows = [
    { label: "Baseline", input: pc.baseline?.input_tokens, total: pc.baseline?.total_tokens },
    { label: "Vexel", input: pc.memora?.input_tokens, total: pc.memora?.total_tokens },
  ];
  return (
    <BorderGlow colors={["#22d3ee80", "#f59e0b30", "#0e749080"]} glowColor="187 85% 53%">
      <div className="p-4">
        <PanelHeading
          title="PROVIDER COMPARISON"
          aside={<span className="font-mono text-[11px] text-subtle">provider-reported</span>}
        />
        <table className="mt-3 w-full font-mono text-[12px] tabular-nums">
          <thead>
            <tr className="text-muted">
              <th scope="col" className="pb-1.5 text-left font-normal">
                <span className="sr-only">Call</span>
              </th>
              <th scope="col" className="pb-1.5 text-right font-normal">Input</th>
              <th scope="col" className="pb-1.5 text-right font-normal">Total</th>
            </tr>
          </thead>
          <tbody className="text-ink">
            {rows.map((r) => (
              <tr key={r.label} className="border-t border-line">
                <th scope="row" className="py-1.5 text-left font-normal text-muted">{r.label}</th>
                <td className="py-1.5 text-right">{fmtTokens(r.input)}</td>
                <td className="py-1.5 text-right">{fmtTokens(r.total)}</td>
              </tr>
            ))}
            <tr className="border-t border-line">
              <th scope="row" className="py-1.5 text-left font-normal text-secondary">Saved</th>
              <td className={`py-1.5 text-right ${savedTone(pc.input_tokens_saved)}`}>
                {fmtTokens(pc.input_tokens_saved)}
                <span className="block text-[11px] text-muted">{fmtPct(pc.input_savings_percent)}</span>
              </td>
              <td className={`py-1.5 text-right ${savedTone(pc.total_tokens_saved)}`}>
                {fmtTokens(pc.total_tokens_saved)}
                <span className="block text-[11px] text-muted">{fmtPct(pc.total_savings_percent)}</span>
              </td>
            </tr>
          </tbody>
        </table>
      </div>
    </BorderGlow>
  );
}
