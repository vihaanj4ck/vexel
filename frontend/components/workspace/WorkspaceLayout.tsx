"use client";

import { useEffect, useRef, type ReactNode } from "react";
import type { HealthState } from "@/lib/api/health";
import { ProductNavbar } from "@/components/layout/ProductNavbar";

/** The single application workspace used by both Demo and BYOK. */
export function WorkspaceLayout({
  active,
  providerLabel,
  modelLabel,
  healthState,
  onLogs,
  logsDisabled,
  toolbar,
  chat,
  insights,
}: {
  active: "demo" | "byok";
  providerLabel: string;
  modelLabel: string;
  healthState: HealthState;
  onLogs: () => void;
  logsDisabled: boolean;
  toolbar: ReactNode;
  chat: ReactNode;
  insights: ReactNode;
}) {
  const rootRef = useRef<HTMLDivElement>(null);
  const topRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    const top = topRef.current;
    const root = rootRef.current;
    if (!top || !root) return;
    const observer = new ResizeObserver(() => {
      root.style.setProperty("--ws-top", `${top.offsetHeight}px`);
    });
    observer.observe(top);
    return () => observer.disconnect();
  }, []);

  return (
    <div ref={rootRef} className="flex min-h-dvh flex-col lg:h-dvh">
      <div ref={topRef} className="shrink-0">
        <ProductNavbar
          active={active}
          providerLabel={providerLabel}
          modelLabel={modelLabel}
          healthState={healthState}
          onLogs={onLogs}
          logsDisabled={logsDisabled}
        />
        <div className="border-b border-line bg-canvas/70 backdrop-blur-sm">
          <div className="mx-auto max-w-[1680px] px-3 py-2.5 sm:px-4">{toolbar}</div>
        </div>
      </div>
      <main className="mx-auto grid w-full max-w-[1680px] flex-1 gap-3 p-3 sm:p-4 lg:min-h-0 lg:grid-cols-[minmax(0,7fr)_minmax(320px,3fr)] lg:grid-rows-[minmax(0,1fr)]">
        <section
          aria-label="Chat"
          className="flex h-[max(420px,calc(100dvh-var(--ws-top,7rem)-1.5rem))] flex-col overflow-hidden rounded-xl border border-line bg-surface/95 sm:h-[max(420px,calc(100dvh-var(--ws-top,7rem)-2rem))] lg:h-auto lg:min-h-0"
        >
          {chat}
        </section>
        <aside
          aria-label="Memora insights"
          className="rounded-xl border border-line bg-surface/90 lg:min-h-0 lg:overflow-y-auto"
        >
          {insights}
        </aside>
      </main>
    </div>
  );
}
