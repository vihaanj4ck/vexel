export function providerLabel(provider: string | undefined | null): string {
  if (provider === "ollama") return "Local Ollama";
  if (provider === "gemini") return "Gemini";
  if (provider === "openai") return "OpenAI";
  if (provider === "anthropic") return "Anthropic";
  if (provider === "groq") return "Groq";
  return provider || "—";
}

export function ChatHeader({
  title,
  provider,
  model,
}: {
  title: string;
  provider: string;
  model: string;
}) {
  return (
    <>
      <h1 className="font-mono text-[12px] font-semibold tracking-[0.16em] text-ink">{title}</h1>
      <p className="ml-auto min-w-0 truncate font-mono text-[11px] text-muted">
        <span className="text-ink/80">{provider}</span>
        <span className="px-1.5 text-subtle">·</span>
        {model}
      </p>
    </>
  );
}
