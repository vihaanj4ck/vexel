import type { MemoraDecision } from "@/lib/api/types";
import { DecisionBadge } from "@/components/memora/DecisionStream";

const INCOMING: { action: MemoraDecision["action"]; label: string; tilt: string }[] = [
  { action: "KEEP", label: "Useful user request", tilt: "sm:-rotate-[0.6deg]" },
  { action: "DROP", label: "Repeated tool output", tilt: "sm:translate-x-2 sm:rotate-[0.8deg]" },
  { action: "KEEP", label: "Important previous answer", tilt: "sm:-translate-x-1" },
  { action: "DROP", label: "Stale stack trace", tilt: "sm:translate-x-3 sm:-rotate-[0.9deg]" },
  { action: "COMPRESS", label: "Long repeated explanation", tilt: "sm:rotate-[0.5deg]" },
];

const OUTGOING: { action: MemoraDecision["action"]; label: string }[] = [
  { action: "KEEP", label: "Useful user request" },
  { action: "KEEP", label: "Important previous answer" },
  { action: "COMPRESS", label: "Short summary of the explanation" },
];

function ColumnTitle({ children }: { children: string }) {
  return <p className="font-mono text-[11px] font-semibold tracking-[0.14em] text-muted">{children}</p>;
}

/** Illustrative diagram of a Memora pass. Contains no measured values. */
export function ContextFlowVisual() {
  return (
    <figure className="rounded-2xl border border-line bg-surface/90 p-4 shadow-[0_30px_80px_-40px_rgba(34,197,94,0.35)] sm:p-5">
      <div className="grid gap-4 sm:grid-cols-[minmax(0,1fr)_auto_minmax(0,1fr)] sm:items-center">
        <div>
          <ColumnTitle>CONVERSATION CONTEXT</ColumnTitle>
          <ul className="mt-3 space-y-2">
            {INCOMING.map((item) => {
              const dropped = item.action === "DROP";
              return (
                <li
                  key={item.label}
                  className={`flex items-center gap-2 rounded-lg border px-2.5 py-2 text-[13px] ${item.tilt} ${
                    dropped
                      ? "border-dashed border-line-strong bg-white/[0.015] text-subtle"
                      : "border-line bg-surface-2 text-ink/90"
                  }`}
                >
                  <DecisionBadge action={item.action} />
                  <span className={`min-w-0 leading-snug ${dropped ? "line-through decoration-warn/60" : ""}`}>
                    {item.label}
                  </span>
                </li>
              );
            })}
          </ul>
        </div>

        <div className="flex items-center justify-center gap-2 sm:flex-col">
          <span aria-hidden className="h-px w-8 bg-gradient-to-r from-transparent to-primary/60 sm:h-8 sm:w-px sm:bg-gradient-to-b" />
          <span className="rounded-lg border border-primary/40 bg-primary/10 px-3 py-2 font-mono text-[12px] font-semibold tracking-[0.18em] text-primary">
            MEMORA
          </span>
          <span aria-hidden className="h-px w-8 bg-gradient-to-r from-primary/60 to-transparent sm:h-8 sm:w-px sm:bg-gradient-to-b" />
        </div>

        <div>
          <ColumnTitle>OPTIMIZED CONTEXT</ColumnTitle>
          <ul className="mt-3 space-y-2">
            {OUTGOING.map((item) => (
              <li
                key={item.label}
                className="flex items-center gap-2 rounded-lg border border-primary/25 bg-primary/[0.06] px-2.5 py-2 text-[13px] text-ink"
              >
                <DecisionBadge action={item.action} />
                <span className="min-w-0 leading-snug">{item.label}</span>
              </li>
            ))}
          </ul>
          <p className="mt-3 text-[12px] text-muted">Only the signal reaches the model.</p>
        </div>
      </div>
      <figcaption className="mt-4 border-t border-line pt-3 font-mono text-[11px] text-subtle">
        CHAOS → MEMORA → SIGNAL · illustrative example
      </figcaption>
    </figure>
  );
}
