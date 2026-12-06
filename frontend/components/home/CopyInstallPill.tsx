"use client";

import { useRef, useState } from "react";

export function CopyInstallPill({ command }: { command: string }) {
  const [state, setState] = useState<"idle" | "copied" | "failed">("idle");
  const timer = useRef<ReturnType<typeof setTimeout> | undefined>(undefined);

  async function copy() {
    let ok = false;
    try {
      await navigator.clipboard.writeText(command);
      ok = true;
    } catch {
      ok = false;
    }
    setState(ok ? "copied" : "failed");
    clearTimeout(timer.current);
    timer.current = setTimeout(() => setState("idle"), 1800);
  }

  return (
    <button
      type="button"
      onClick={copy}
      aria-label={`Copy install command: ${command}`}
      className="group inline-flex min-h-11 items-center gap-3 rounded-lg border border-white/[0.08] bg-white/[0.03] px-4 font-mono text-[13px] text-white/80 transition-colors hover:border-[#F59E0B]/50"
    >
      <span aria-hidden className="text-[#F59E0B]">
        $
      </span>
      <span className="tabular-nums">{command}</span>
      <span
        className={`min-w-[3.5rem] text-right text-[11px] font-semibold tracking-[0.1em] ${
          state === "copied" ? "text-[#22D3EE]" : state === "failed" ? "text-[#EF4444]" : "text-white/40 group-hover:text-white/70"
        }`}
        aria-live="polite"
      >
        {state === "copied" ? "COPIED" : state === "failed" ? "FAILED" : "COPY"}
      </span>
    </button>
  );
}
