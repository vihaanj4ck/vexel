"use client";

import { useEffect, useState } from "react";
import { probeProviderKey, type ProviderProbe } from "@/lib/api/client";
import { useHealth } from "@/lib/api/health";
import { detectProvider, isKeyed } from "@/lib/providerDetect";
import { useVexelChat } from "@/lib/chat/useVexelChat";
import { WorkspaceLayout } from "@/components/workspace/WorkspaceLayout";
import { ChatHeader, providerLabel } from "@/components/workspace/ChatHeader";
import { ChatShell } from "@/components/chat/ChatShell";
import { VexelInsightsColumn } from "@/components/vexel/VexelInsightsColumn";

const fieldClass =
  "h-9 rounded-md border border-line-strong bg-canvas/70 px-2.5 text-[13px] text-ink placeholder:text-subtle focus:border-primary/50 focus:outline-none";

const OTHER_MODEL = "__other__";

type Probe = { key: string; result: ProviderProbe };

export function ByokExperience() {
  const { state } = useHealth();
  const chat = useVexelChat({ sessionLabel: "BYOK" });
  const [model, setModel] = useState(detectProvider("").defaultModel ?? "");
  const [apiKey, setApiKey] = useState("");
  const [probe, setProbe] = useState<Probe | null>(null);
  // Chosen candidate for an ambiguous key format (null = the detected default).
  const [override, setOverride] = useState<string | null>(null);
  const [comparisonOn, setComparisonOn] = useState(false);
  // Custom OpenAI-compatible endpoint: the user supplies base_url + key + model.
  const [customMode, setCustomMode] = useState(false);
  const [baseUrl, setBaseUrl] = useState("");
  // Ollama serves arbitrary local tags, so its picker offers a typed-tag escape hatch.
  const [ollamaOther, setOllamaOther] = useState(false);

  // The key's prefix decides the provider immediately; the backend probe then
  // verifies it and narrows the model list. The key lives in component state
  // only and goes nowhere except this app's own API.
  const trimmedKey = apiKey.trim();
  const detected = detectProvider(apiKey, override);
  const provider = customMode ? ("custom" as const) : detected.provider;
  const keyed = isKeyed(provider);
  // Only catalog providers can be verified against a models list.
  const probeable = keyed && !customMode;
  const verified = probe && probe.key === trimmedKey && probe.result.provider === provider ? probe.result : null;
  const models = customMode ? [] : verified && verified.models.length > 0 ? verified.models : detected.models;
  // Free text only where the model list can't be known: custom endpoints and
  // user-chosen Ollama tags. Everything else picks from the detected models.
  const textModel = customMode || (provider === "ollama" && ollamaOther);
  const modelOptions = model && !models.includes(model) ? [model, ...models] : models;
  const baseUrlValid = /^https:\/\/[^\s/]+/i.test(baseUrl.trim());

  const enterCustom = () => {
    setCustomMode(true);
    setOllamaOther(false);
    setOverride(null);
    setModel("");
  };

  const leaveCustom = () => {
    setCustomMode(false);
    setOllamaOther(false);
    setModel(detectProvider(apiKey).defaultModel ?? "");
  };

  const onKeyChange = (value: string) => {
    if (customMode) {
      setApiKey(value);
      return;
    }
    const next = detectProvider(value);
    setOllamaOther(false);
    if (next.provider !== provider || override) setModel(next.defaultModel ?? "");
    setOverride(null);
    setApiKey(value);
  };

  const onCandidateChange = (value: string) => {
    setOverride(value);
    setModel(detectProvider(apiKey, value).defaultModel ?? "");
  };

  useEffect(() => {
    if (!probeable || trimmedKey.length < 8) return;
    const controller = new AbortController();
    const timer = setTimeout(() => {
      probeProviderKey(trimmedKey, override, controller.signal)
        .then((result) => {
          setProbe({ key: trimmedKey, result });
          if (result.provider === provider && result.models.length > 0) {
            setModel((m) => (result.models.includes(m) ? m : (result.default_model ?? result.models[0])));
          }
        })
        .catch(() => {
          /* offline or aborted: the prefix-based list stays in place */
        });
    }, 500);
    return () => {
      clearTimeout(timer);
      controller.abort();
    };
  }, [probeable, trimmedKey, provider, override]);

  const keyMissing = keyed && trimmedKey.length < 8;
  const keyUnknown = !customMode && (provider === "unknown" || provider === "unsupported");
  const modelMissing = !model.trim();
  const sendDisabledReason = keyUnknown
    ? `${detected.message ?? "Unrecognized key format"}. Paste a supported chat API key, use a custom endpoint, or clear the field for local Ollama`
    : customMode && !baseUrlValid
      ? "Enter your endpoint's https:// base URL (local and private addresses are blocked)"
      : keyMissing
        ? "That key looks too short. Paste your full API key, or clear it to use local Ollama"
        : modelMissing
          ? customMode
            ? "Enter the model name your endpoint serves"
            : "Choose a model above to send"
          : null;

  const activeProvider = customMode
    ? "Custom"
    : keyUnknown
      ? "—"
      : provider === "ollama"
        ? providerLabel("ollama")
        : detected.label;
  const activeModel = model.trim() || "—";

  const send = (text: string) => {
    if (keyUnknown) return;
    void chat.send(text, {
      provider: provider as Exclude<typeof provider, "unknown" | "unsupported">,
      main_model: model.trim(),
      api_key: keyed ? trimmedKey : undefined,
      base_url: customMode ? baseUrl.trim() : undefined,
      comparison_enabled: comparisonOn,
    });
  };

  const toolbar = (
    <div className="flex flex-wrap items-end gap-x-3 gap-y-2">
      <label className="flex min-w-0 flex-1 basis-64 flex-col gap-1 sm:max-w-sm">
        <span className="text-[11px] text-muted">API Key</span>
        <input
          type="password"
          value={apiKey}
          onChange={(e) => onKeyChange(e.target.value)}
          autoComplete="off"
          spellCheck={false}
          placeholder="Paste API key (leave empty for local Ollama)"
          className={`${fieldClass} w-full font-mono`}
        />
        <span className="text-[11px] text-subtle">
          Used for one request, never logged or stored.{" "}
          <a
            href="https://github.com/vihaanj4ck/vexel/blob/main/backend/api.py"
            target="_blank"
            rel="noreferrer noopener"
            className="underline underline-offset-2 hover:text-ink"
          >
            Verify in source ↗
          </a>
        </span>
      </label>
      <div className="flex flex-col gap-1">
        <span className="text-[11px] text-muted">Detected</span>
        <div className="flex h-9 items-center gap-2">
          <span
            data-testid="byok-detected"
            title={
              verified?.valid === false
                ? "The provider rejected a models request with this key. You can still try a chat."
                : verified?.valid === true
                  ? "Key verified against the provider's models list"
                  : (verified?.message ?? undefined)
            }
            className={`inline-flex min-h-9 max-w-md items-center gap-1.5 rounded-md border px-2.5 py-1 font-mono text-[12px] leading-snug ${
              keyUnknown
                ? "border-danger/50 bg-danger/10 text-danger"
                : verified?.valid === false
                  ? "border-primary/50 bg-primary/10 text-primary"
                  : keyed
                    ? "border-secondary/40 bg-secondary/10 text-secondary"
                    : "border-line-strong bg-white/[0.03] text-ink/80"
            }`}
          >
            <span
              aria-hidden
              className={`size-1.5 rounded-full ${
                keyUnknown ? "bg-danger" : verified?.valid === false ? "bg-primary" : keyed ? "bg-secondary" : "bg-primary"
              }`}
            />
            {customMode
              ? "Custom OpenAI-compatible"
              : keyUnknown
                ? (detected.message ?? detected.label)
                : `Detected: ${detected.label}`}
            {keyed && verified?.valid === true && <span aria-label="verified">✓</span>}
            {keyed && verified?.valid === false && <span aria-label="key rejected">!</span>}
          </span>
          {customMode ? (
            <button
              type="button"
              onClick={leaveCustom}
              data-testid="byok-use-detected"
              className="text-[12px] text-muted underline underline-offset-2 hover:text-ink"
            >
              Use detected provider
            </button>
          ) : (
            <button
              type="button"
              onClick={enterCustom}
              data-testid="byok-use-custom"
              className={`rounded-md border px-2 py-1 text-[12px] transition-colors ${
                keyUnknown
                  ? "border-primary/50 bg-primary/10 text-primary hover:bg-primary/20"
                  : "border-line text-muted hover:text-ink"
              }`}
            >
              {keyUnknown ? "Use a custom endpoint →" : "Custom endpoint"}
            </button>
          )}
          {detected.candidates.length > 1 && (
            <select
              aria-label="Switch provider"
              title="This key format fits several providers. Switch if the default is wrong."
              value={provider}
              onChange={(e) => onCandidateChange(e.target.value)}
              className={`${fieldClass} w-auto max-w-44 rounded-full pr-6 font-mono text-[12px]`}
            >
              {detected.candidates.map((c) => (
                <option key={c.provider} value={c.provider}>
                  {c.label}
                </option>
              ))}
            </select>
          )}
          {customMode && (
            <input
              value={baseUrl}
              onChange={(e) => setBaseUrl(e.target.value)}
              type="url"
              inputMode="url"
              spellCheck={false}
              autoComplete="off"
              aria-label="Base URL"
              data-testid="byok-base-url"
              title="OpenAI-compatible base URL, e.g. https://api.example.com/v1. https only; localhost and private networks are blocked."
              placeholder="https://api.example.com/v1"
              className={`${fieldClass} w-64 font-mono`}
            />
          )}
          {textModel ? (
            <>
              <input
                value={model}
                onChange={(e) => setModel(e.target.value)}
                spellCheck={false}
                autoComplete="off"
                aria-label="Model"
                data-testid="byok-model-input"
                placeholder={customMode ? "model name" : "ollama tag, e.g. llama3.2:3b"}
                title={customMode ? "Model name your endpoint serves" : "Any model tag pulled into your local Ollama"}
                className={`${fieldClass} w-44 rounded-full font-mono text-primary`}
              />
              {!customMode && (
                <button
                  type="button"
                  onClick={() => {
                    setOllamaOther(false);
                    setModel(detected.defaultModel ?? "");
                  }}
                  className="text-[12px] text-muted underline underline-offset-2 hover:text-ink"
                >
                  Pick from list
                </button>
              )}
            </>
          ) : (
            <select
              value={model}
              onChange={(e) => {
                if (e.target.value === OTHER_MODEL) {
                  setOllamaOther(true);
                  setModel("");
                } else {
                  setModel(e.target.value);
                }
              }}
              disabled={keyUnknown}
              aria-label="Model"
              data-testid="byok-model-select"
              title="Switch model for the detected provider"
              className={`${fieldClass} w-auto max-w-64 rounded-full pr-6 font-mono text-primary disabled:opacity-40`}
            >
              {modelOptions.length === 0 && <option value="">No models</option>}
              {modelOptions.map((m) => (
                <option key={m} value={m} className="bg-canvas text-ink">
                  {m}
                </option>
              ))}
              {provider === "ollama" && (
                <option value={OTHER_MODEL} className="bg-canvas text-ink">
                  Other tag…
                </option>
              )}
            </select>
          )}
        </div>
      </div>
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
        {comparisonOn && (
          <span data-testid="byok-comparison-hint" className="max-w-56 text-[11px] leading-snug text-warn">
            Sends a second unoptimized baseline call (2x upstream tokens) for provider-side verification.
          </span>
        )}
      </fieldset>
      <button
        type="button"
        onClick={chat.reset}
        disabled={chat.busy || chat.messages.length === 0}
        title="Clear the conversation and start a new Vexel session"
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
              ? "Running baseline and Vexel requests"
              : "Optimizing context, then calling the main LLM"
          }
          header={<ChatHeader title="VEXEL BYOK" provider={activeProvider} model={activeModel} />}
          onSend={send}
          sendDisabledReason={sendDisabledReason}
        />
      }
      insights={
        <VexelInsightsColumn
          savings={chat.savings}
          comparisonEnabled={chat.lastComparison ?? comparisonOn}
          decisions={chat.decisions}
          itemsById={chat.itemsById}
          usage={chat.lastUsage}
        />
      }
    />
  );
}
