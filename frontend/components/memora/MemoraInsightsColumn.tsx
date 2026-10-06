"use client";

import type { ContextItemInput, MemoraDecision, PromptSavingsTelemetry } from "@/lib/api/types";
import { OptimizationPanel } from "./OptimizationPanel";
import { DecisionStream } from "./DecisionStream";
import { ProviderComparisonPanel } from "./ProviderComparisonPanel";
import { AnalyzerPanel } from "./AnalyzerPanel";

export function MemoraInsightsColumn({
  savings,
  comparisonEnabled,
  decisions,
  itemsById,
}: {
  savings: PromptSavingsTelemetry | null;
  comparisonEnabled: boolean;
  decisions: MemoraDecision[];
  itemsById: Record<string, ContextItemInput>;
}) {
  return (
    <div className="flex flex-col gap-3 p-3">
      <OptimizationPanel savings={savings} />
      <DecisionStream decisions={decisions} itemsById={itemsById} />
      <ProviderComparisonPanel savings={savings} comparisonEnabled={comparisonEnabled} />
      <AnalyzerPanel savings={savings} />
    </div>
  );
}
