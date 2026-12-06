"use client";

import { useState } from "react";
import { livePrune, type LivePruneResponse } from "@/lib/api/client";
import { apiBaseUrl } from "@/lib/api/config";
import type { ContextItemInput } from "@/lib/api/types";
import { BorderGlow } from "@/components/effects/BorderGlow";
import { fmtPct, fmtTokens } from "@/components/memora/format";
import { PanelHeading } from "@/components/memora/PanelHeading";

type Measured = LivePruneResponse & { roundTripMs: number };

/**
 * Sends the demo context to the real backend's keyless deterministic pruner and
 * shows what it actually measured, next to the simulated stream above it.
 */
export function LivePrunePanel({ items }: { items: ContextItemInput[] }) {
  const [on, setOn] = useState(false);
  const [busy, setBusy] = useState(false);
  const [result, setResult] = useState<Measured | null>(null);
  const [error, setError] = useState<string | null>(null);

  const run = async () => {
    setBusy(true);
    setError(null);
    try {
      const started = performance.now();
      const data = await livePrune(items);
      setResult({ ...data, roundTripMs: performance.now() - started });
    } catch (e) {
      setResult(null);
      setError(e instanceof Error ? e.message : "Live prune failed");
    } finally {
      setBusy(false);
    }
  };

  const rows = result
    ? [
        { label: "Backend prune time", value: `${result.latency_ms.toFixed(2)} ms` },
        { label: "Round trip (incl. network)", value: `${Math.round(result.roundTripMs)} ms` },
        { label: "Tokens before", value: fmtTokens(result.before_tokens) },
        { label: "Tokens after", value: fmtTokens(result.after_tokens) },
        { label: "Keep / Compress / Drop", value: `${result.counts.KEEP} / ${result.counts.COMPRESS} / ${result.counts.DROP}` },
        { label: "Cache safe", value: result.cache_safe ? "yes" : "no" },
      ]
    : [];

  return (
    <BorderGlow>
      <div className="p-4" data-testid="live-prune">
        <PanelHeading
          title="LIVE PRUNE"
          aside={
            <button
              type="button"
              role="switch"
              aria-checked={on}
              onClick={() => setOn((v) => !v)}
              className={`rounded-md border px-2 py-0.5 font-mono text-[11px] transition-colors ${
                on ? "border-primary/50 text-primary" : "border-line text-muted hover:text-ink"
              }`}
            >
              {on ? "ON" : "OFF"}
            </button>
          }
        />
        {!on ? (
          <p className="mt-2 text-[12px] text-muted">
            The stream above is simulated. Turn this on to run a real deterministic prune on the
            backend, no API key needed.
          </p>
        ) : (
          <>
            <p className="mt-2 text-[12px] text-muted">
              Sends {items.length} demo items to <span className="font-mono">{apiBaseUrl()}</span>.
              The first call can be slow if the server is waking up.
            </p>
            <button
              type="button"
              onClick={() => void run()}
              disabled={busy}
              className="mt-3 min-h-8 rounded-md border border-line-strong px-3 py-1 text-[12px] text-ink hover:border-primary/50 hover:text-primary disabled:opacity-50"
            >
              {busy ? "Pruning…" : "Run Live Prune"}
            </button>
            {error && (
              <p role="alert" className="mt-2 text-[12px] text-danger">
                {error}
              </p>
            )}
            {result && (
              <>
                <div className="mt-3 flex items-baseline gap-2">
                  <span className="font-mono text-2xl font-semibold tabular-nums text-primary">
                    {fmtPct(result.saved_pct)}
                  </span>
                  <span className="text-[13px] text-muted">reduction (measured)</span>
                </div>
                <dl className="mt-3 grid grid-cols-2 gap-x-4 gap-y-2.5">
                  {rows.map((r) => (
                    <div key={r.label}>
                      <dt className="text-[11px] text-muted">{r.label}</dt>
                      <dd className="font-mono text-[13px] tabular-nums text-ink">{r.value}</dd>
                    </div>
                  ))}
                </dl>
              </>
            )}
          </>
        )}
      </div>
    </BorderGlow>
  );
}
