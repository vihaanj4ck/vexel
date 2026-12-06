"use client";

import type { ContextItemInput, VexelDecision, PromptSavingsTelemetry } from "@/lib/api/types";
import { OptimizationPanel } from "./OptimizationPanel";
import { DecisionStream } from "./DecisionStream";
import { ProviderComparisonPanel } from "./ProviderComparisonPanel";
import { AnalyzerPanel } from "./AnalyzerPanel";

export function VexelInsightsColumn({
  savings,
  comparisonEnabled,
  decisions,
  itemsById,
}: {
  savings: PromptSavingsTelemetry | null;
  comparisonEnabled: boolean;
  decisions: VexelDecision[];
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
