import { DecisionBadge } from "@/components/memora/DecisionStream";

type Row = {
  turn: string;
  label: string;
  before: number;
  after: number;
  action: "KEEP" | "COMPRESS" | "DROP";
};

// Illustrative 5-turn debugging payload. Totals are derived from the rows.
const ROWS: Row[] = [
  { turn: "01", label: "User task + auth constraint", before: 96, after: 96, action: "KEEP" },
  { turn: "02", label: "Stack trace, attempt #1", before: 380, after: 110, action: "COMPRESS" },
  { turn: "03", label: "Stack trace, attempt #2 (identical)", before: 380, after: 0, action: "DROP" },
  { turn: "04", label: "Assistant restates the same fix", before: 457, after: 65, action: "COMPRESS" },
  { turn: "05", label: "Test run output", before: 300, after: 100, action: "COMPRESS" },
];

const fmt = (n: number) => n.toLocaleString("en-US");

export function BeforeAfterStrip() {
  const before = ROWS.reduce((s, r) => s + r.before, 0);
  const after = ROWS.reduce((s, r) => s + r.after, 0);
  const pct = Math.round(((before - after) / before) * 100);

  return (
    <div className="grid gap-px overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.08] lg:grid-cols-2">
      <div className="bg-[#0C0E15] p-5">
        <div className="flex items-baseline justify-between">
          <p className="font-mono text-[11px] font-semibold tracking-[0.14em] text-white/50">BEFORE VEXEL</p>
          <p className="font-mono text-lg font-semibold tabular-nums text-[#EF4444]">{fmt(before)} tokens</p>
        </div>
        <ul className="mt-4 space-y-1.5">
          {ROWS.map((r) => (
            <li key={r.turn} className="flex items-center gap-3 rounded-md bg-white/[0.03] px-3 py-2">
              <span className="font-mono text-[11px] text-white/35">{r.turn}</span>
              <span className="min-w-0 flex-1 truncate text-[13px] text-white/75">{r.label}</span>
              <span className="font-mono text-[12px] tabular-nums text-white/50">{fmt(r.before)}</span>
            </li>
          ))}
        </ul>
      </div>
      <div className="bg-[#0C0E15] p-5">
        <div className="flex items-baseline justify-between">
          <p className="font-mono text-[11px] font-semibold tracking-[0.14em] text-[#22D3EE]">AFTER VEXEL</p>
          <p className="font-mono text-lg font-semibold tabular-nums text-[#F59E0B]">
            {fmt(after)} tokens · -{pct}%
          </p>
        </div>
        <ul className="mt-4 space-y-1.5">
          {ROWS.map((r) => (
            <li
              key={r.turn}
              className={`flex items-center gap-3 rounded-md bg-white/[0.03] px-3 py-2 ${
                r.action === "DROP" ? "opacity-60" : ""
              }`}
            >
              <DecisionBadge action={r.action} />
              <span
                className={`min-w-0 flex-1 truncate text-[13px] text-white/75 ${
                  r.action === "DROP" ? "line-through decoration-white/30" : ""
                }`}
              >
                {r.label}
              </span>
              <span className="font-mono text-[12px] tabular-nums text-white/50">{fmt(r.after)}</span>
            </li>
          ))}
        </ul>
      </div>
    </div>
  );
}
