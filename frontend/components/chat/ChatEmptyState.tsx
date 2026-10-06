"use client";

const SUGGESTIONS = [
  "Explain how context windows work",
  "Debug this Python function",
  "Summarize these repeated tool outputs",
] as const;

export function ChatEmptyState({ onSuggest }: { onSuggest: (text: string) => void }) {
  return (
    <div className="flex h-full flex-col items-center justify-center px-6 py-10 text-center">
      <p className="font-mono text-[13px] font-semibold tracking-[0.22em] text-primary">MEMORA</p>
      <h2 className="mt-3 text-xl font-medium text-ink sm:text-2xl">
        Context optimization for long LLM conversations
      </h2>
      <p className="mt-3 max-w-md text-[14px] leading-relaxed text-muted">
        Memora removes redundant context before it reaches the model while showing exactly what
        changed.
      </p>
      <ul className="mt-8 flex max-w-xl flex-wrap justify-center gap-2">
        {SUGGESTIONS.map((s) => (
          <li key={s}>
            <button
              type="button"
              onClick={() => onSuggest(s)}
              className="min-h-10 rounded-full border border-line-strong bg-white/[0.02] px-4 py-2 text-[13px] text-ink/85 transition-colors hover:border-primary/40 hover:text-primary"
            >
              {s}
            </button>
          </li>
        ))}
      </ul>
    </div>
  );
}
