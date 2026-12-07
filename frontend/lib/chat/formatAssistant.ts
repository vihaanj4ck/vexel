import type { ChatCompletionResponse } from "@/lib/api/types";
import { VexelApiError } from "@/lib/api/errors";

export type AssistantDisplay =
  | { kind: "text"; content: string }
  | { kind: "provider_failure"; title: string; detail: string; status: string };

const FAILURE_COPY: Record<string, { title: string; detail: string }> = {
  empty_response: {
    title: "Model returned no visible response",
    detail:
      "The model finished the request but produced no assistant text. Local reasoning models such as gpt-oss on Ollama can spend the whole completion budget on internal reasoning. Send the prompt again or shorten it.",
  },
  model_not_found: {
    title: "Model not found",
    detail:
      "The provider does not recognize this model. For Ollama, run `ollama pull <model>`. For Gemini, choose a model your API key can access.",
  },
  missing_api_key: {
    title: "API key missing",
    detail: "Add a provider API key and send the prompt again.",
  },
  authentication_failed: {
    title: "Provider rejected the API key",
    detail: "Check that the key is valid for this provider.",
  },
  rate_limited: {
    title: "Provider rate limit reached",
    detail: "Wait a moment, then send the prompt again.",
  },
  quota_exhausted: {
    title: "Provider quota exhausted",
    detail: "This key reached its quota or billing limit.",
  },
  timeout: {
    title: "Main LLM timed out",
    detail:
      "The provider did not answer within Vexel's timeout. Try again or use a shorter prompt.",
  },
  invalid_request: {
    title: "Provider rejected the request",
    detail: "The provider reported an invalid request for this model or input.",
  },
  connection_failed: {
    title: "Cannot reach the provider",
    detail: "Check that the provider is running and reachable.",
  },
  provider_unavailable: {
    title: "Provider unavailable",
    detail: "The main LLM provider could not complete the request.",
  },
};

export function formatAssistantMessage(
  res: ChatCompletionResponse,
): AssistantDisplay {
  const status = res.provider_status ?? "success";
  const text = (res.answer ?? "").trim();

  if (status.startsWith("failed:")) {
    const category = status.slice("failed:".length);
    const copy = FAILURE_COPY[category] ?? FAILURE_COPY.provider_unavailable;
    if (res.upstream_error) {
      // Backend-sanitized "<status>: <hint>"; never a raw provider message.
      return {
        kind: "provider_failure",
        status: `HTTP ${res.upstream_error.upstream_status} · ${category}`,
        title: copy.title,
        detail: res.upstream_error.message,
      };
    }
    if (category === "model_not_found" && res.main_model) {
      const fix =
        res.provider === "ollama"
          ? `Run \`ollama pull ${res.main_model}\` or pick an installed model.`
          : "Choose a model your API key can access, for example gemini-3.5-flash-lite.";
      return {
        kind: "provider_failure",
        status,
        title: copy.title,
        detail: `${res.provider === "gemini" ? "Gemini" : (res.provider ?? "The provider")} does not recognize the model "${res.main_model}". ${fix}`,
      };
    }
    return { kind: "provider_failure", status, ...copy };
  }
  if (!text) {
    return {
      kind: "provider_failure",
      status,
      title: "No assistant content",
      detail:
        "The API reported success but returned no answer text. Send the prompt again.",
    };
  }
  return { kind: "text", content: text };
}

export function formatRequestError(error: unknown): AssistantDisplay {
  if (error instanceof VexelApiError) {
    const title =
      error.provider === "ollama"
        ? error.code === "model_not_found"
          ? "Ollama model not found"
          : "Ollama unavailable"
        : "Request failed";
    return {
      kind: "provider_failure",
      title,
      detail: error.message,
      status: `HTTP ${error.status}${error.code ? ` · ${error.code}` : ""}`,
    };
  }
  return {
    kind: "provider_failure",
    title: "Cannot reach the Vexel API",
    detail: "Start the FastAPI backend on 127.0.0.1:8000, then try again.",
    status: "network_error",
  };
}
