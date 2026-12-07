/** Canonical input-context fields come from backend tiktoken before/after optimization. */
export type PromptSavingsTelemetry = {
  input_tokens_original?: number | null;
  input_tokens_pruned?: number | null;
  input_tokens_saved?: number | null;
  input_reduction_pct?: number | null;
  cumulative_input_tokens_saved?: number | null;
  output_tokens_baseline?: number | null;
  output_tokens_vexel?: number | null;
  /** Provider baseline vs Vexel total tokens (comparison mode). */
  saved_tokens?: number | null;
  savings_percent?: number | null;
  cumulative_saved_tokens?: number | null;
  /** Legacy aliases (same values as canonical input fields when present). */
  estimated_before_tokens?: number | null;
  estimated_after_tokens?: number | null;
  estimated_context_reduction?: number | null;
  baseline_output_tokens?: number | null;
  vexel_output_tokens?: number | null;
  baseline_input_tokens?: number | null;
  baseline_total_tokens?: number | null;
  vexel_input_tokens?: number | null;
  vexel_total_tokens?: number | null;
  provider_comparison?: {
    enabled?: boolean;
    provider_usage_available?: boolean;
    baseline?: {
      input_tokens?: number | null;
      output_tokens?: number | null;
      total_tokens?: number | null;
    };
    vexel?: {
      input_tokens?: number | null;
      output_tokens?: number | null;
      total_tokens?: number | null;
    };
    input_tokens_saved?: number | null;
    total_tokens_saved?: number | null;
    input_savings_percent?: number | null;
    total_savings_percent?: number | null;
  } | null;
  analyzer?: {
    input_tokens?: number | null;
    output_tokens?: number | null;
    total_tokens?: number | null;
    status?: string;
    calls?: number;
  } | null;
  keep_count?: number;
  compress_count?: number;
  drop_count?: number;
};

export type SessionCreated = { id: string; session_token: string };

export type ContextItemInput = {
  id: string;
  role: "system" | "user" | "assistant" | "tool";
  content: string;
  kind?: "message" | "constraint" | "error" | "file" | "observation";
  step?: number;
};

export type VexelDecision = {
  id: string;
  action: "KEEP" | "COMPRESS" | "DROP";
  reason: string;
  score?: number;
  original_tokens?: number;
  resulting_tokens?: number;
};

export type ChatCompletionResponse = {
  answer: string | null;
  provider?: string;
  main_model?: string;
  provider_status?: string;
  /** Sanitized hosted-provider failure (status + hint); never raw provider text. */
  upstream_error?: {
    message: string;
    upstream_status: number;
    category: string;
  };
  comparison_enabled: boolean;
  comparison?: {
    enabled: boolean;
    baseline_status: string;
    vexel_status: string;
  };
  prompt_savings: PromptSavingsTelemetry;
  optimization: {
    before_tokens: number;
    after_tokens: number;
    decisions: VexelDecision[];
  };
  usage?: {
    main_total_tokens?: number | null;
    main_input_tokens?: number | null;
    main_output_tokens?: number | null;
    /** Provider-reported prompt-cache hits; absent/null when not reported. */
    main_cached_input_tokens?: number | null;
    main_cache_creation_tokens?: number | null;
  } | null;
};
