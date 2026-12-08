type Stage = {
  turns: string;
  name: string;
  /** Illustrative bar proportions, as % of the raw (unpruned) request at this stage. */
  prefix: number;
  tail: number;
  stat: string | null;
  statLabel: string;
  text: string;
};

const STAGES: readonly Stage[] = [
  {
    turns: "TURNS 1–5",
    name: "Warm-up",
    prefix: 78,
    tail: 14,
    stat: "−9.4%",
    statLabel: "tokens · −13.2% cost",
    text: "The fixed prefix dominates every request. There is little history yet, so there is little to prune.",
  },
  {
    turns: "TURNS 6–20",
    name: "Compounding",
    prefix: 45,
    tail: 22,
    stat: null,
    statLabel: "savings grow each turn",
    text: "Retried stack traces, repeated file reads and stale tool output pile up in the tail. That is where pruning starts to bite.",
  },
  {
    turns: "TURNS 20+",
    name: "Deep sessions",
    prefix: 24,
    tail: 37,
    stat: "−51.2%",
    statLabel: "tail tokens · −55.0% cost",
    text: "Long, tool-heavy debugging loops are mostly redundant tail. The prefix stays untouched: 0 rewrites.",
  },
];

function StageBar({ prefix, tail }: { prefix: number; tail: number }) {
  const bloat = 100 - prefix - tail;
  return (
    <div
      className="flex h-2 w-full overflow-hidden rounded-full bg-white/[0.04]"
      role="img"
      aria-label={`Fixed prefix ${prefix}%, pruned tail ${tail}%, removed bloat ${bloat}% of the raw request`}
    >
      <span className="h-full bg-white/30" style={{ width: `${prefix}%` }} />
      <span className="h-full bg-[#F59E0B]" style={{ width: `${tail}%` }} />
      <span
        className="h-full bg-[repeating-linear-gradient(135deg,rgba(34,211,238,0.35)_0_2px,transparent_2px_5px)]"
        style={{ width: `${bloat}%` }}
      />
    </div>
  );
}

function Legend({ swatch, label }: { swatch: string; label: string }) {
  return (
    <span className="inline-flex items-center gap-2">
      <span aria-hidden className={`h-2 w-4 rounded-full ${swatch}`} />
      {label}
    </span>
  );
}

/** Landing-page section: why savings scale with session length. */
export function SessionEconomics() {
  return (
    <div>
      <div className="grid gap-6 lg:grid-cols-[minmax(0,1fr)_minmax(0,1fr)] lg:gap-14">
        <h2 className="max-w-xl text-2xl font-semibold text-white sm:text-3xl">
          Built for long sessions, not one-off prompts.
        </h2>
        <div className="space-y-3 text-[15px] leading-relaxed text-white/65">
          <p>
            Coding agents resend a ~15k-token system and tool prefix on every turn. Vexel never mutates it,
            so the provider keeps serving it from prompt cache at a 90% discount.
          </p>
          <p>
            That fixed floor means a short 2–5 turn chat sees modest savings. The pruned tail is what
            grows, so the longer and more tool-heavy the session, the larger the share Vexel removes.
          </p>
        </div>
      </div>

      <ol className="relative mt-12 grid gap-10 md:grid-cols-3 md:gap-8">
        <span
          aria-hidden
          className="absolute left-0 right-0 top-[5px] hidden h-px bg-gradient-to-r from-white/15 via-[#F59E0B]/40 to-[#F59E0B] md:block"
        />
        {STAGES.map((s, i) => (
          <li key={s.turns} className="relative">
            <span
              aria-hidden
              className={`relative block size-[11px] rounded-full border-2 border-[#090A0F] ${
                i === STAGES.length - 1 ? "bg-[#F59E0B]" : i === 1 ? "bg-[#F59E0B]/60" : "bg-white/40"
              }`}
            />
            <p className="mt-5 font-mono text-[11px] font-semibold tracking-[0.16em] text-[#22D3EE]">{s.turns}</p>
            <h3 className="mt-1 text-[17px] font-semibold text-white">{s.name}</h3>

            <p className="mt-4 flex items-baseline gap-2">
              <span
                className={`font-mono text-3xl font-semibold tracking-tight ${
                  s.stat ? "text-[#F59E0B]" : "text-white/30"
                }`}
              >
                {s.stat ?? "↗"}
              </span>
              <span className="font-mono text-[12px] text-white/50">{s.statLabel}</span>
            </p>

            <div className="mt-4">
              <StageBar prefix={s.prefix} tail={s.tail} />
            </div>
            <p className="mt-4 max-w-xs text-[14px] leading-relaxed text-white/60">{s.text}</p>
          </li>
        ))}
      </ol>

      <div className="mt-10 flex flex-wrap items-center gap-x-6 gap-y-2 border-t border-white/[0.08] pt-4 font-mono text-[11px] text-white/50">
        <Legend swatch="bg-white/30" label="Fixed prefix (cached, 0 rewrites)" />
        <Legend swatch="bg-[#F59E0B]" label="Pruned tail (sent)" />
        <Legend
          swatch="bg-[repeating-linear-gradient(135deg,rgba(34,211,238,0.5)_0_2px,transparent_2px_5px)]"
          label="Raw bloat (removed)"
        />
        <span className="text-white/35 sm:ml-auto">
          Figures from scripted benchmark runs. Bar proportions are illustrative.
        </span>
      </div>
    </div>
  );
}
