"use client";

import { useState } from "react";
import { useHealth } from "@/lib/api/health";
import { useMemoraChat } from "@/lib/chat/useMemoraChat";
import { WorkspaceLayout } from "@/components/workspace/WorkspaceLayout";
import { ChatHeader, providerLabel } from "@/components/workspace/ChatHeader";
import { ChatShell } from "@/components/chat/ChatShell";
import { MemoraInsightsColumn } from "@/components/memora/MemoraInsightsColumn";

type Provider = "gemini" | "ollama";

const MODEL_SUGGESTIONS: Record<Provider, string[]> = {
  gemini: ["gemini-3.8-flash", "gemini-3-flash-preview"],
  ollama: ["gpt-oss:20b"],
};

const fieldClass =
  "h-9 rounded-md border border-line-strong bg-canvas/70 px-2.5 text-[13px] text-ink placeholder:text-subtle focus:border-primary/50 focus:outline-none";

export function ByokExperience() {
  const { state } = useHealth();
  const chat = useMemoraChat({ sessionLabel: "BYOK" });
  const [provider, setProvider] = useState<Provider>("gemini");
  const [model, setModel] = useState(MODEL_SUGGESTIONS.gemini[0]);
  const [apiKey, setApiKey] = useState("");
  const [comparisonOn, setComparisonOn] = useState(true);

  const keyMissing = provider === "gemini" && apiKey.trim().length < 8;
  const modelMissing = !model.trim();
  const sendDisabledReason = keyMissing
    ? "Enter your Gemini API key above to send"
    : modelMissing
      ? "Choose a model above to send"
      : null;

  const activeProvider = providerLabel(provider);
  const activeModel = model.trim() || "—";

  const send = (text: string) =>
    void chat.send(text, {
      provider,
      main_model: model.trim(),
      api_key: provider === "gemini" ? apiKey.trim() : undefined,
      comparison_enabled: comparisonOn,
    });

  const toolbar = (
    <div className="flex flex-wrap items-end gap-x-3 gap-y-2">
      <label className="flex flex-col gap-1">
        <span className="text-[11px] text-muted">Provider</span>
        <select
          value={provider}
          onChange={(e) => {
            const next = e.target.value as Provider;
            setProvider(next);
            setModel(MODEL_SUGGESTIONS[next][0]);
          }}
          className={`${fieldClass} w-36`}
        >
          <option value="gemini">Gemini</option>
          <option value="ollama">Ollama (local)</option>
        </select>
      </label>
      <label className="flex flex-col gap-1">
        <span className="text-[11px] text-muted">Model</span>
        <input
          value={model}
          onChange={(e) => setModel(e.target.value)}
          list="byok-models"
          spellCheck={false}
          className={`${fieldClass} w-52 font-mono`}
        />
        <datalist id="byok-models">
          {MODEL_SUGGESTIONS[provider].map((m) => (
            <option key={m} value={m} />
          ))}
        </datalist>
      </label>
      {provider === "gemini" && (
        <label className="flex min-w-0 flex-1 basis-56 flex-col gap-1 sm:max-w-xs">
          <span className="text-[11px] text-muted">Gemini API key</span>
          <input
            type="password"
            value={apiKey}
            onChange={(e) => setApiKey(e.target.value)}
            autoComplete="off"
            spellCheck={false}
            placeholder="Paste key (kept in this tab only)"
            className={`${fieldClass} w-full font-mono`}
          />
        </label>
      )}
      <fieldset className="flex flex-col gap-1">
        <legend className="mb-1 text-[11px] text-muted">Comparison</legend>
        <div className="flex h-9 rounded-md border border-line-strong p-0.5">
          {[true, false].map((on) => (
            <button
              key={String(on)}
              type="button"
              aria-pressed={comparisonOn === on}
              onClick={() => setComparisonOn(on)}
              className={`rounded px-3 font-mono text-[12px] transition-colors ${
                comparisonOn === on ? "bg-primary/15 text-primary" : "text-muted hover:text-ink"
              }`}
            >
              {on ? "ON" : "OFF"}
            </button>
          ))}
        </div>
      </fieldset>
      <button
        type="button"
        onClick={chat.reset}
        disabled={chat.busy || chat.messages.length === 0}
        title="Clear the conversation and start a new Memora session"
        className="h-9 rounded-md border border-line-strong px-3 text-[13px] text-ink/90 transition-colors hover:border-primary/40 hover:text-primary disabled:opacity-40"
      >
        New session
      </button>
      {chat.logsError && (
        <span role="alert" className="self-center text-[12px] text-danger">
          {chat.logsError}
        </span>
      )}
    </div>
  );

  return (
    <WorkspaceLayout
      active="byok"
      providerLabel={activeProvider}
      modelLabel={activeModel}
      healthState={state}
      onLogs={() => void chat.downloadLogs()}
      logsDisabled={!chat.session}
      toolbar={toolbar}
      chat={
        <ChatShell
          messages={chat.messages}
          busy={chat.busy}
          busyHint={
            comparisonOn
              ? "Running baseline and Memora requests"
              : "Optimizing context, then calling the main LLM"
          }
          header={<ChatHeader title="MEMORA BYOK" provider={activeProvider} model={activeModel} />}
          onSend={send}
          sendDisabledReason={sendDisabledReason}
        />
      }
      insights={
        <MemoraInsightsColumn
          savings={chat.savings}
          comparisonEnabled={chat.lastComparison ?? comparisonOn}
          decisions={chat.decisions}
          itemsById={chat.itemsById}
        />
      }
    />
  );
}
