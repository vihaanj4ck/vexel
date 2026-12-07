"use client";

import type { ChatCompletionResponse, ContextItemInput, VexelDecision, PromptSavingsTelemetry } from "@/lib/api/types";
import { OptimizationPanel } from "./OptimizationPanel";
import { DecisionStream } from "./DecisionStream";
import { ProviderComparisonPanel } from "./ProviderComparisonPanel";
import { AnalyzerPanel } from "./AnalyzerPanel";
import { PanelHeading } from "./PanelHeading";
import { fmtTokens } from "./format";

export function VexelInsightsColumn({
  savings,
  comparisonEnabled,
  decisions,
  itemsById,
  usage,
}: {
  savings: PromptSavingsTelemetry | null;
  comparisonEnabled: boolean;
  decisions: VexelDecision[];
  itemsById: Record<string, ContextItemInput>;
  usage?: ChatCompletionResponse["usage"];
}) {
  const cached = usage?.main_cached_input_tokens;
  const created = usage?.main_cache_creation_tokens;
  return (
    <div className="flex flex-col gap-3 p-3">
      <OptimizationPanel savings={savings} />
      <DecisionStream decisions={decisions} itemsById={itemsById} />
      <ProviderComparisonPanel savings={savings} comparisonEnabled={comparisonEnabled} />
      {(cached != null || created != null) && (
        <section data-testid="provider-cache" className="rounded-xl border border-line bg-surface-2/60 p-4">
          <PanelHeading
            title="PROVIDER CACHE"
            aside={<span className="font-mono text-[11px] text-subtle">provider-reported</span>}
          />
          <dl className="mt-2 grid grid-cols-[1fr_auto] gap-y-1 font-mono text-[12px] tabular-nums">
            {cached != null && (
              <>
                <dt className="text-muted">Cached input tokens</dt>
                <dd className="text-right text-secondary">{fmtTokens(cached)}</dd>
              </>
            )}
            {created != null && (
              <>
                <dt className="text-muted">Cache creation tokens</dt>
                <dd className="text-right text-ink">{fmtTokens(created)}</dd>
              </>
            )}
          </dl>
        </section>
      )}
      <AnalyzerPanel savings={savings} />
    </div>
  );
}
