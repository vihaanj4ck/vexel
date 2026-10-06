"use client";

import { useEffect, useRef, useState, type ReactNode } from "react";
import { MessageBubble, type ChatMessage } from "./MessageBubble";
import { ChatEmptyState } from "./ChatEmptyState";
import { Composer } from "./Composer";

export function ChatShell({
  messages,
  busy,
  busyHint,
  header,
  onSend,
  sendDisabledReason,
}: {
  messages: ChatMessage[];
  busy: boolean;
  busyHint: string;
  header: ReactNode;
  onSend: (text: string) => void;
  /** When set, sending is disabled and this explains why. */
  sendDisabledReason?: string | null;
}) {
  const [draft, setDraft] = useState("");
  const scrollRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const el = scrollRef.current;
    if (el) el.scrollTo({ top: el.scrollHeight, behavior: "smooth" });
  }, [messages.length, busy]);

  const submit = () => {
    if (!draft.trim() || busy || sendDisabledReason) return;
    onSend(draft);
    setDraft("");
  };

  const suggest = (text: string) => {
    setDraft(text);
    document.getElementById("memora-composer")?.focus();
  };

  return (
    <div className="flex min-h-0 flex-1 flex-col">
      <div className="flex h-11 shrink-0 items-center gap-3 border-b border-line px-4">
        {header}
      </div>
      <div ref={scrollRef} className="min-h-0 flex-1 overflow-y-auto" aria-live="polite">
        {messages.length === 0 && !busy ? (
          <ChatEmptyState onSuggest={suggest} />
        ) : (
          <ul className="mx-auto w-full max-w-3xl space-y-5 px-4 py-6 sm:px-6">
            {messages.map((m) => (
              <li key={m.id}>
                <MessageBubble message={m} />
              </li>
            ))}
            {busy && (
              <li role="status" aria-busy="true" className="flex justify-start">
                <div className="rounded-xl border border-line bg-surface-2 px-4 py-3">
                  <p className="flex items-center gap-2 text-[14px] text-ink/90">
                    <span className="flex gap-1" aria-hidden>
                      {[0, 1, 2].map((i) => (
                        <span
                          key={i}
                          className="h-1.5 w-1.5 animate-pulse rounded-full bg-primary"
                          style={{ animationDelay: `${i * 150}ms` }}
                        />
                      ))}
                    </span>
                    Memora is processing…
                  </p>
                  <p className="mt-1 font-mono text-[11px] text-muted">{busyHint}</p>
                </div>
              </li>
            )}
          </ul>
        )}
      </div>
      <Composer
        value={draft}
        onChange={setDraft}
        onSubmit={submit}
        busy={busy}
        disabledReason={sendDisabledReason ?? null}
      />
    </div>
  );
}
