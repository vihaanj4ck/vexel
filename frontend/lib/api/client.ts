import { apiBaseUrl } from "./config";
import { errorFromResponseBody } from "./errors";
import type { ProviderId } from "@/lib/providerDetect";
import type { ChatCompletionResponse, SessionCreated } from "./types";

async function parseJson<T>(response: Response): Promise<T> {
  const body = await response.json().catch(() => ({}));
  if (!response.ok) {
    throw errorFromResponseBody(body, response.status);
  }
  return body as T;
}

export async function createSession(label: string): Promise<SessionCreated> {
  const response = await fetch(`${apiBaseUrl()}/v1/sessions`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ label }),
  });
  return parseJson(response);
}

export async function sendChat(payload: {
  session_id: string;
  session_token: string;
  items: {
    id: string;
    role: "system" | "user" | "assistant" | "tool";
    content: string;
    kind?: string;
    step?: number;
  }[];
  provider?: ProviderId;
  main_model?: string;
  api_key?: string;
  base_url?: string;
  comparison_enabled?: boolean;
}): Promise<ChatCompletionResponse> {
  const { session_token, ...body } = payload;
  const response = await fetch(`${apiBaseUrl()}/v1/chat/completions`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
      "X-Session-Token": session_token,
    },
    body: JSON.stringify(body),
  });
  return parseJson(response);
}

export type ProviderProbe = {
  provider: string;
  label: string;
  /** true: verified, false: rejected by the provider, null: could not verify. */
  valid: boolean | null;
  default_model: string | null;
  models: string[];
  source: "live" | "curated";
  candidates: { provider: string; label: string }[];
  message: string | null;
};

export async function probeProviderKey(
  apiKey: string,
  providerOverride?: string | null,
  signal?: AbortSignal,
): Promise<ProviderProbe> {
  const response = await fetch(`${apiBaseUrl()}/v1/providers/detect`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({
      api_key: apiKey,
      ...(providerOverride ? { provider_override: providerOverride } : {}),
    }),
    cache: "no-store",
    signal,
  });
  return parseJson(response);
}

export async function fetchSessionLogs(
  sessionId: string,
  sessionToken: string,
): Promise<{ events: unknown[]; metrics: unknown[] }> {
  const headers = { "X-Session-Token": sessionToken };
  const [eventsRes, metricsRes] = await Promise.all([
    fetch(`${apiBaseUrl()}/v1/sessions/${sessionId}/events`, { headers }),
    fetch(`${apiBaseUrl()}/v1/sessions/${sessionId}/metrics`, { headers }),
  ]);
  const events = await parseJson<{ events: unknown[] }>(eventsRes);
  const metrics = await parseJson<{ metrics: unknown[] }>(metricsRes);
  return { events: events.events, metrics: metrics.metrics };
}

export type LivePruneResponse = {
  mode: "deterministic";
  /** Time the backend spent pruning (server-side, excludes network). */
  latency_ms: number;
  before_tokens: number;
  after_tokens: number;
  saved_tokens: number;
  saved_pct: number;
  counts: { KEEP: number; COMPRESS: number; DROP: number };
  prefix_items: number;
  prefix_preserved: boolean;
  cache_safe: boolean;
  decisions: { id: string; action: "KEEP" | "COMPRESS" | "DROP"; reason: string }[];
};

/** Keyless deterministic prune against the real backend. Nothing is stored. */
export async function livePrune(
  items: { id: string; role: string; content: string; kind?: string; step?: number }[],
): Promise<LivePruneResponse> {
  const response = await fetch(`${apiBaseUrl()}/v1/prune`, {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ items }),
  });
  return parseJson(response);
}
