"use client";

import Link from "next/link";
import type { HealthState } from "@/lib/api/health";
import { Brand } from "./Navbar";

const TABS = [
  { href: "/demo", key: "demo", label: "Demo" },
  { href: "/byok", key: "byok", label: "BYOK" },
] as const;

const STATUS_COPY: Record<HealthState, { label: string; dot: string }> = {
  checking: { label: "Checking API", dot: "bg-subtle" },
  ok: { label: "System operational", dot: "bg-primary" },
  unreachable: { label: "API unreachable", dot: "bg-danger" },
};

/** Compact navigation shared by the Demo and BYOK workspaces. */
export function ProductNavbar({
  active,
  providerLabel,
  modelLabel,
  healthState,
  onLogs,
  logsDisabled,
}: {
  active: "demo" | "byok";
  providerLabel: string;
  modelLabel: string;
  healthState: HealthState;
  onLogs: () => void;
  logsDisabled: boolean;
}) {
  const status = STATUS_COPY[healthState];
  return (
    <header className="relative z-50 border-b border-line bg-canvas/90 backdrop-blur-md">
      <div className="mx-auto flex h-12 max-w-[1680px] items-center gap-3 px-3 sm:gap-5 sm:px-4">
        <Brand />
        <nav aria-label="Workspace" className="flex items-center gap-1">
          {TABS.map((t) => (
            <Link
              key={t.key}
              href={t.href}
              aria-current={active === t.key ? "page" : undefined}
              className={`rounded-md px-2.5 py-1 text-[13px] transition-colors ${
                active === t.key
                  ? "bg-primary/10 text-primary"
                  : "text-muted hover:bg-white/5 hover:text-ink"
              }`}
            >
              {t.label}
            </Link>
          ))}
        </nav>
        <div className="ml-auto flex min-w-0 items-center gap-3 sm:gap-4">
          <p className="hidden min-w-0 truncate font-mono text-[12px] text-muted md:block">
            <span className="text-ink/90">{providerLabel}</span>
            <span className="px-1.5 text-subtle">/</span>
            {modelLabel}
          </p>
          <p
            className="flex items-center gap-1.5 text-[12px] text-muted"
            role="status"
            aria-label={status.label}
          >
            <span className={`h-2 w-2 rounded-full ${status.dot}`} />
            <span className="hidden lg:inline">{status.label}</span>
          </p>
          <button
            type="button"
            onClick={onLogs}
            disabled={logsDisabled}
            title={logsDisabled ? "Logs are available after the first prompt" : "Download session logs"}
            className="rounded-md border border-line-strong px-2.5 py-1 text-[12px] text-ink/90 transition-colors hover:border-primary/40 hover:text-primary disabled:cursor-not-allowed disabled:opacity-40"
          >
            Logs
          </button>
        </div>
      </div>
    </header>
  );
}
