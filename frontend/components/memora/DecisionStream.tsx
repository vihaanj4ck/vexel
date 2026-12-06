"use client";

import { useState } from "react";
import type { ContextItemInput, MemoraDecision } from "@/lib/api/types";
import { fmtTokens } from "./format";
import { PanelHeading } from "./PanelHeading";

export const ACTION_META = {
  KEEP: { symbol: "✓", className: "text-secondary bg-secondary/10 ring-secondary/30" },
  COMPRESS: { symbol: "↔", className: "text-primary bg-primary/10 ring-primary/30" },
  DROP: { symbol: "↓", className: "text-danger bg-danger/10 ring-danger/30" },
} as const;

export function DecisionBadge({ action }: { action: MemoraDecision["action"] }) {
  const meta = ACTION_META[action];
  return (
    <span
      className={`inline-flex shrink-0 items-center gap-1 rounded px-1.5 py-0.5 font-mono text-[11px] font-semibold ring-1 ${meta.className}`}
    >
      <span aria-hidden>{meta.symbol}</span>
      {action}
    </span>
  );
}

function snippet(text: string | undefined): string | null {
  if (!text) return null;
  const flat = text.replace(/\s+/g, " ").trim();
  return flat.length > 90 ? `${flat.slice(0, 90)}…` : flat;
}

export function DecisionStream({
  decisions,
  itemsById,
}: {
  decisions: MemoraDecision[];
  itemsById: Record<string, ContextItemInput>;
}) {
  const [open, setOpen] = useState(true);
  const counts = decisions.reduce(
    (acc, d) => ({ ...acc, [d.action]: acc[d.action] + 1 }),
    { KEEP: 0, COMPRESS: 0, DROP: 0 } as Record<MemoraDecision["action"], number>,
  );

  return (
    <section className="rounded-xl border border-line bg-surface-2/60">
      <button
        type="button"
        onClick={() => setOpen((v) => !v)}
        aria-expanded={open}
        aria-controls="vexel-decisions"
        className="w-full px-4 py-3 text-left"
      >
        <PanelHeading
          title="VEXEL DECISIONS"
          aside={
            <span className="flex items-center gap-2 font-mono text-[11px] text-muted">
              {decisions.length > 0 && (
                <span>
                  <span className="text-secondary">{counts.KEEP}</span> ·{" "}
                  <span className="text-primary">{counts.COMPRESS}</span> ·{" "}
                  <span className="text-danger">{counts.DROP}</span>
                </span>
              )}
              <span aria-hidden>{open ? "−" : "+"}</span>
            </span>
          }
        />
      </button>
      {open && (
        <div id="vexel-decisions" className="border-t border-line px-4 py-3">
          {decisions.length === 0 ? (
            <p className="text-[12px] text-muted">
              Each context item Vexel keeps, compresses or drops will be listed here.
            </p>
          ) : (
            <ul className="space-y-3">
              {decisions.map((d, index) => {
                const item = itemsById[d.id];
                const text = snippet(item?.content);
                return (
                  <li key={`${d.id}-${d.action}-${index}`} className="text-[12px]">
                    <div className="flex flex-wrap items-center gap-2">
                      <DecisionBadge action={d.action} />
                      <span className="truncate font-mono text-[11px] text-ink/80">
                        {item ? `${item.role}${item.kind ? ` · ${item.kind}` : ""}` : d.id}
                      </span>
                      {d.original_tokens != null && (
                        <span className="ml-auto font-mono text-[11px] tabular-nums text-subtle">
                          {fmtTokens(d.original_tokens)} → {fmtTokens(d.resulting_tokens)} tok
                        </span>
                      )}
                    </div>
                    {text && <p className="mt-1 break-words text-ink/75">{text}</p>}
                    <p className="mt-0.5 break-words text-muted">{d.reason}</p>
                  </li>
                );
              })}
            </ul>
          )}
        </div>
      )}
    </section>
  );
}
