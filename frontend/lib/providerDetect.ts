/**
 * Provider detection from the key's format alone. Runs on every keystroke and
 * never leaves the browser; the backend probe (POST /v1/providers/detect) then
 * verifies the key and narrows the model list. Keep the rules in step with
 * backend/provider_catalog.py.
 */

type Spec = { label: string; models: string[] };

const SPECS = {
  ollama: { label: "Ollama (local)", models: ["gpt-oss:20b"] },
  gemini: { label: "Gemini", models: ["gemini-3.5-flash-lite", "gemini-3.6-flash", "gemini-3.8-flash", "gemini-4-hydrogen", "gemini-4-neon", "gemini-4-carbon"] },
  anthropic: { label: "Anthropic", models: ["claude-sonnet-4-5", "claude-haiku-4-5", "claude-opus-4-5"] },
  openai: { label: "OpenAI", models: ["gpt-4o-mini", "gpt-4o", "o4-mini"] },
  groq: { label: "Groq", models: ["llama-3.3-70b-versatile", "llama-3.1-8b-instant"] },
  openrouter: {
    label: "OpenRouter",
    models: ["anthropic/claude-sonnet-4.5", "openai/gpt-4o-mini", "google/gemini-2.5-flash", "deepseek/deepseek-chat"],
  },
  xai: { label: "xAI Grok", models: ["grok-3-mini", "grok-3"] },
  perplexity: { label: "Perplexity", models: ["sonar", "sonar-pro", "sonar-reasoning-pro"] },
  huggingface: { label: "Hugging Face", models: ["Qwen/Qwen2.5-72B-Instruct", "meta-llama/Llama-3.3-70B-Instruct"] },
  fireworks: {
    label: "Fireworks AI",
    models: ["accounts/fireworks/models/llama-v3p3-70b-instruct", "accounts/fireworks/models/deepseek-v3"],
  },
  nvidia: { label: "NVIDIA NIM", models: ["meta/llama-3.3-70b-instruct", "nvidia/llama-3.1-nemotron-70b-instruct"] },
  cerebras: { label: "Cerebras", models: ["llama-3.3-70b", "llama3.1-8b"] },
  together: { label: "Together AI", models: ["meta-llama/Llama-3.3-70B-Instruct-Turbo", "deepseek-ai/DeepSeek-V3"] },
  deepseek: { label: "DeepSeek", models: ["deepseek-chat", "deepseek-reasoner"] },
  moonshot: { label: "Moonshot AI (Kimi)", models: ["moonshot-v1-8k", "kimi-latest"] },
  dashscope: { label: "Alibaba Qwen (DashScope)", models: ["qwen-plus", "qwen-max"] },
  minimax: { label: "MiniMax", models: ["MiniMax-Text-01"] },
  siliconflow: { label: "SiliconFlow", models: ["deepseek-ai/DeepSeek-V3", "Qwen/Qwen2.5-72B-Instruct"] },
  mistral: { label: "Mistral AI", models: ["mistral-small-latest", "mistral-large-latest", "codestral-latest"] },
  cohere: { label: "Cohere", models: ["command-r-plus", "command-r"] },
  sambanova: { label: "SambaNova Cloud", models: ["Meta-Llama-3.3-70B-Instruct", "DeepSeek-R1"] },
  // Never auto-detected: the user supplies base_url + key + model (see /byok).
  custom: { label: "Custom OpenAI-compatible", models: [] },
} satisfies Record<string, Spec>;

export type ProviderId = keyof typeof SPECS;
export type DetectedProvider = ProviderId | "unknown" | "unsupported";

export type ProviderInfo = {
  provider: DetectedProvider;
  label: string;
  defaultModel: string | null;
  models: string[];
  /** Providers this key format could belong to (empty when unambiguous). */
  candidates: { provider: ProviderId; label: string }[];
  /** Shown instead of a label for unsupported key formats. */
  message: string | null;
};

const DISTINCT: [ProviderId, RegExp][] = [
  ["anthropic", /^sk-ant-[a-zA-Z0-9_-]{40,120}$/],
  ["openai", /^sk-(?:proj|svcacct|admin)-[a-zA-Z0-9_-]{32,}$/],
  ["openai", /^sk-[a-zA-Z0-9]{20}T3BlbkFJ[a-zA-Z0-9]{20}$/],
  ["gemini", /^AIza[0-9A-Za-z_-]{35}$/],
  ["gemini", /^AQ\.[0-9A-Za-z._-]{20,}$/],
  ["groq", /^gsk_[a-zA-Z0-9]{48,56}$/],
  ["openrouter", /^sk-or-v1-[a-f0-9]{64}$/],
  ["xai", /^xai-[a-zA-Z0-9]{48,}$/],
  ["perplexity", /^pplx-[a-zA-Z0-9]{48}$/],
  ["huggingface", /^hf_[a-zA-Z0-9]{34}$/],
  ["fireworks", /^fw_[a-zA-Z0-9]{24,}$/],
  ["nvidia", /^nvapi-[a-zA-Z0-9_-]{64}$/],
  ["cerebras", /^csk-[a-zA-Z0-9]{48}$/],
  ["together", /^tgp_v1_[a-zA-Z0-9_-]{32,}$/],
];

// No vendor prefix: the backend never probes these until the user picks a provider.
const AMBIGUOUS: [RegExp, ProviderId, ProviderId[]][] = [
  [/^sk-[a-f0-9]{32}$/, "deepseek", ["deepseek", "moonshot", "dashscope", "minimax"]],
  // Legacy OpenAI keys are also "sk-" + 48 alphanumerics, so OpenAI is offered too.
  [/^sk-[a-zA-Z0-9]{48}$/, "siliconflow", ["siliconflow", "moonshot", "openai"]],
  [/^[a-f0-9]{64}$/, "together", ["together"]], // legacy Together; any 256-bit hex
  [/^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$/, "sambanova", ["sambanova"]],
  [/^[a-zA-Z0-9]{40}$/, "cohere", ["cohere"]],
];

const UNSUPPORTED: [RegExp, string][] = [
  [/^sk_[a-f0-9]{48}$/, "Unsupported for chat (ElevenLabs / Replicate audio-media key)"],
  [/^r8_[a-zA-Z0-9]{37}$/, "Unsupported for chat (ElevenLabs / Replicate audio-media key)"],
  [/^AKIA[0-9A-Z]{16}$/, "AWS Bedrock IAM key requires Secret Key + Region (use OpenRouter or Bearer key)"],
];

function known(provider: ProviderId, candidates: ProviderId[] = []): ProviderInfo {
  const spec = SPECS[provider];
  return {
    provider,
    label: spec.label,
    defaultModel: spec.models[0] ?? null,
    models: [...spec.models],
    candidates: candidates.length > 1 ? candidates.map((p) => ({ provider: p, label: SPECS[p].label })) : [],
    message: null,
  };
}

function blocked(provider: "unknown" | "unsupported", label: string, message: string | null): ProviderInfo {
  return { provider, label, defaultModel: null, models: [], candidates: [], message };
}

export function detectProvider(rawKey: string, override?: string | null): ProviderInfo {
  const key = rawKey.trim();
  if (!key) return known("ollama");
  for (const [provider, rx] of DISTINCT) if (rx.test(key)) return known(provider);
  for (const [rx, fallback, candidates] of AMBIGUOUS) {
    if (rx.test(key)) {
      const chosen = candidates.find((c) => c === override) ?? fallback;
      return known(chosen, candidates);
    }
  }
  if (/^[a-zA-Z0-9]{32}$/.test(key) && !/^[a-f0-9]{32}$/i.test(key)) return known("mistral");
  for (const [rx, message] of UNSUPPORTED) {
    if (rx.test(key)) return blocked("unsupported", message, message);
  }
  return blocked("unknown", "Unrecognized key format", null);
}

/** Providers that authenticate with a pasted key (everything except local Ollama). */
export function isKeyed(provider: DetectedProvider): provider is Exclude<ProviderId, "ollama"> {
  return provider !== "ollama" && provider !== "unknown" && provider !== "unsupported";
}
