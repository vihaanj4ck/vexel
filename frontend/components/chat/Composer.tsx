"use client";

import { useLayoutEffect, useRef } from "react";

export function Composer({
  value,
  onChange,
  onSubmit,
  busy,
  disabledReason,
}: {
  value: string;
  onChange: (v: string) => void;
  onSubmit: () => void;
  busy: boolean;
  disabledReason: string | null;
}) {
  const ref = useRef<HTMLTextAreaElement>(null);
  const blocked = busy || Boolean(disabledReason);

  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    el.style.height = "auto";
    el.style.height = `${Math.min(el.scrollHeight, 200)}px`;
  }, [value]);

  return (
    <div className="shrink-0 border-t border-line bg-surface px-3 pb-3 pt-3 sm:px-5">
      <div className="mx-auto max-w-3xl">
        <div className="flex items-end gap-2 rounded-xl border border-line-strong bg-canvas/70 p-1.5 focus-within:border-primary/50">
          <label className="sr-only" htmlFor="memora-composer">
            Message Memora
          </label>
          <textarea
            id="memora-composer"
            ref={ref}
            rows={1}
            value={value}
            placeholder="Message Memora..."
            className="max-h-[200px] min-h-[40px] flex-1 resize-none bg-transparent px-2.5 py-2 text-[15px] text-ink placeholder:text-subtle focus:outline-none"
            onChange={(e) => onChange(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                onSubmit();
              }
            }}
          />
          <button
            type="button"
            aria-label="Send message"
            disabled={blocked || !value.trim()}
            onClick={onSubmit}
            className="flex h-10 w-10 shrink-0 items-center justify-center rounded-lg bg-primary text-canvas transition-opacity hover:opacity-90 disabled:bg-white/10 disabled:text-subtle"
          >
            <svg viewBox="0 0 20 20" className="h-4 w-4" fill="currentColor" aria-hidden>
              <path d="M10 3.5a.75.75 0 0 1 .53.22l5 5a.75.75 0 1 1-1.06 1.06l-3.72-3.72v9.69a.75.75 0 0 1-1.5 0V6.06L5.53 9.78a.75.75 0 0 1-1.06-1.06l5-5A.75.75 0 0 1 10 3.5Z" />
            </svg>
          </button>
        </div>
        <p className="mt-1.5 px-1 font-mono text-[11px] text-subtle">
          {disabledReason ?? "Enter to send · Shift+Enter for a new line"}
        </p>
      </div>
    </div>
  );
}
