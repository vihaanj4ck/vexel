"use client";

import { useState } from "react";
import { useHealth } from "@/lib/api/health";
import { useMemoraChat } from "@/lib/chat/useMemoraChat";
import { DEMO_STEPS, DEMO_SYSTEM_ITEMS } from "@/lib/demo/narrative";
import { WorkspaceLayout } from "@/components/workspace/WorkspaceLayout";
import { ChatHeader, providerLabel } from "@/components/workspace/ChatHeader";
import { ChatShell } from "@/components/chat/ChatShell";
import { MemoraInsightsColumn } from "@/components/memora/MemoraInsightsColumn";
import { LivePrunePanel } from "@/components/demo/LivePrunePanel";

const OPTIONS = { comparison_enabled: true } as const;

export function DemoExperience() {
  const { health, state } = useHealth();
  const chat = useMemoraChat({ sessionLabel: "Demo", systemItems: DEMO_SYSTEM_ITEMS });
  const [stepsDone, setStepsDone] = useState(0);

  const provider = providerLabel(health?.main_provider ?? "ollama");
  const model = chat.lastModel ?? health?.main_model ?? "gpt-oss:20b";

  const runStep = async (index: number) => {
    const step = DEMO_STEPS[index];
    await chat.send(step.prompt, OPTIONS, step.items);
    setStepsDone((n) => Math.max(n, index + 1));
  };

  // What the guided demo has sent so far (or the whole script before it starts).
  const liveItems = [
    ...DEMO_SYSTEM_ITEMS,
    ...DEMO_STEPS.slice(0, Math.max(stepsDone, 1)).flatMap((s) => s.items),
  ];

  const restart = () => {
    chat.reset();
    setStepsDone(0);
  };

  const toolbar = (
    <div className="-mx-3 flex items-center gap-2 overflow-x-auto px-3 sm:mx-0 sm:flex-wrap sm:px-0">
      <span className="mr-1 shrink-0 font-mono text-[11px] text-muted">Guided demo</span>
      {DEMO_STEPS.map((step, i) => {
        const done = i < stepsDone;
        const next = i === stepsDone;
        return (
          <button
            key={step.step}
            type="button"
            disabled={!next || chat.busy}
            onClick={() => void runStep(i)}
            title={step.prompt}
            className={`min-h-8 shrink-0 whitespace-nowrap rounded-md border px-2.5 py-1 text-[12px] transition-colors disabled:cursor-not-allowed ${
              done
                ? "border-primary/30 text-primary"
                : next
                  ? "border-line-strong text-ink hover:border-primary/50 hover:text-primary disabled:opacity-50"
                  : "border-line text-subtle"
            }`}
          >
            <span className="font-mono">{done ? "✓" : `${step.step}`}</span>
            <span className="px-1 text-subtle">·</span>
            {step.title}
          </button>
        );
      })}
      <span className="hidden text-[12px] text-muted xl:inline">
        Sends a scripted prompt with repeated tool output, or type your own below.
      </span>
      {(chat.messages.length > 0 || chat.logsError) && (
        <div className="ml-auto flex shrink-0 items-center gap-3">
          {chat.logsError && (
            <span role="alert" className="text-[12px] text-danger">
              {chat.logsError}
            </span>
          )}
          <button
            type="button"
            onClick={restart}
            disabled={chat.busy}
            className="text-[12px] text-muted hover:text-ink disabled:opacity-40"
          >
            Restart
          </button>
        </div>
      )}
    </div>
  );

  return (
    <WorkspaceLayout
      active="demo"
      providerLabel={provider}
      modelLabel={model}
      healthState={state}
      onLogs={() => void chat.downloadLogs()}
      logsDisabled={!chat.session}
      toolbar={toolbar}
      chat={
        <ChatShell
          messages={chat.messages}
          busy={chat.busy}
          busyHint="Running baseline and Vexel requests on the local model"
          header={<ChatHeader title="VEXEL DEMO" provider={provider} model={model} />}
          onSend={(text) => void chat.send(text, OPTIONS)}
        />
      }
      insights={
        <>
          <div className="px-3 pt-3">
            <LivePrunePanel items={liveItems} />
          </div>
          <MemoraInsightsColumn
            savings={chat.savings}
            comparisonEnabled={chat.lastComparison ?? true}
            decisions={chat.decisions}
            itemsById={chat.itemsById}
          />
        </>
      }
    />
  );
}
