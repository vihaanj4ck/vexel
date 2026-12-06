"use client";

import { useEffect, useState, useSyncExternalStore } from "react";

/**
 * Self-contained, simulated debugging stream. Nothing here talks to the API:
 * the numbers come from a deterministic model of a 5-attempt retry loop, so the
 * HUD is an illustration of the behaviour, and is labelled as such.
 */

const AMBER = "#F59E0B";
const CYAN = "#22D3EE";
const RED = "#EF4444";

const TURN_MS = 1200; // one simulated debugging turn
const HOLD_MS = 1800; // final state is held before the session restarts
const SAMPLE_MS = 60; // scope resolution
const WINDOW = 64; // samples visible on the scope
const REDUCED_STEP_MS = 400; // reduced motion: discrete state steps, no scrolling

type Mode = "off" | "on";
type Action = "KEEP" | "COMPRESS" | "DROP";

type Turn = {
  label: string;
  raw: number; // tokens this turn adds to an unpruned prompt
  kept: number; // tokens it adds after Vexel
  action: Action;
  trace: boolean;
  note: string;
};

// 5 retry stack traces of 880 tok, one 704 tok explanation: 6,104 raw vs 1,410 pruned (-76.9%).
const TURNS: Turn[] = [
  { label: "user prompt", raw: 820, kept: 820, action: "KEEP", trace: false, note: "user prompt" },
  { label: "stack trace #1", raw: 880, kept: 320, action: "COMPRESS", trace: true, note: "stack trace (attempt #1)" },
  { label: "retry stack trace #2", raw: 880, kept: 0, action: "DROP", trace: true, note: "duplicate stack trace (attempt #2)" },
  { label: "retry stack trace #3", raw: 880, kept: 0, action: "DROP", trace: true, note: "duplicate stack trace (attempt #3)" },
  { label: "verbose explanation", raw: 704, kept: 90, action: "COMPRESS", trace: false, note: "verbose assistant reply" },
  { label: "auth constraint", raw: 180, kept: 180, action: "KEEP", trace: false, note: "auth constraint" },
  { label: "retry stack trace #4", raw: 880, kept: 0, action: "DROP", trace: true, note: "duplicate stack trace (attempt #4)" },
  { label: "retry stack trace #5", raw: 880, kept: 0, action: "DROP", trace: true, note: "duplicate stack trace (attempt #5)" },
];
const CYCLE_MS = TURNS.length * TURN_MS + HOLD_MS;

const cumRaw: number[] = [0];
const cumKept: number[] = [0];
for (const t of TURNS) {
  cumRaw.push(cumRaw[cumRaw.length - 1] + t.raw);
  cumKept.push(cumKept[cumKept.length - 1] + t.kept);
}

const smooth = (x: number) => {
  const c = Math.min(1, Math.max(0, x));
  return c * c * (3 - 2 * c);
};

function position(ms: number): { turn: number; u: number } {
  const c = ((ms % CYCLE_MS) + CYCLE_MS) % CYCLE_MS;
  const turn = Math.min(TURNS.length - 1, Math.floor(c / TURN_MS));
  const u = c >= TURNS.length * TURN_MS ? 1 : (c - turn * TURN_MS) / TURN_MS;
  return { turn, u };
}

/** Prompt tokens at time ms. Unpruned retries ramp in with a transient overshoot. */
function levelAt(ms: number, mode: Mode): number {
  const { turn, u } = position(ms);
  const t = TURNS[turn];
  const cum = mode === "on" ? cumKept : cumRaw;
  const delta = mode === "on" ? t.kept : t.raw;
  const ramp = smooth(u / 0.3);
  let v = cum[turn] + delta * ramp;
  if (t.trace && mode === "off") v += delta * 0.45 * Math.exp(-u * 7) * ramp;
  if (t.trace && mode === "on" && t.kept === 0) v += 38 * Math.exp(-u * 9) * smooth(u / 0.1);
  return v + Math.sin(ms / 170) * (mode === "on" ? 7 : 14);
}

const REDUCED_QUERY = "(prefers-reduced-motion: reduce)";

function subscribeReduced(cb: () => void) {
  const mq = window.matchMedia(REDUCED_QUERY);
  mq.addEventListener("change", cb);
  return () => mq.removeEventListener("change", cb);
}

function usePrefersReducedMotion(): boolean {
  return useSyncExternalStore(
    subscribeReduced,
    () => window.matchMedia(REDUCED_QUERY).matches,
    () => false,
  );
}

const fmt = (n: number) => Math.round(n).toLocaleString("en-US");

function Row({
  label,
  value,
  tone,
}: {
  label: string;
  value: string;
  tone: "ok" | "bad" | "idle";
}) {
  const color = tone === "ok" ? "text-[#22D3EE]" : tone === "bad" ? "text-[#EF4444]" : "text-white/40";
  return (
    <div className="flex items-baseline justify-between gap-3 border-t border-white/[0.08] py-2.5 first:border-t-0">
      <dt className="font-mono text-[11px] tracking-[0.14em] text-white/50">{label}</dt>
      <dd className={`font-mono text-[15px] font-medium tabular-nums ${color}`}>{value}</dd>
    </div>
  );
}

const SCOPE_W = 480;
const SCOPE_H = 132;
const SCOPE_TOP = 10;
const SCOPE_MAX = 6800;

function Scope({ ms, mode, scroll }: { ms: number; mode: Mode; scroll: boolean }) {
  // Continuous scroll while motion is allowed; otherwise the trace advances in
  // whole-sample state steps (the stream still moves, it just doesn't glide).
  const pos = ms / SAMPLE_MS;
  const head = Math.floor(pos);
  const frac = scroll ? pos - head : 0;
  const dx = SCOPE_W / (WINDOW - 1);
  const y = (v: number) => SCOPE_TOP + (SCOPE_H - SCOPE_TOP) * (1 - Math.min(Math.max(v, 0), SCOPE_MAX) / SCOPE_MAX);
  const floorY = SCOPE_H;

  const samples = Array.from({ length: WINDOW + 1 }, (_, k) => {
    const idx = head - (WINDOW - 1) + k;
    const t = idx * SAMPLE_MS;
    const level = levelAt(t, mode);
    return {
      x: (k - frac) * dx,
      level,
      raw: levelAt(t, "off"),
      jump: Math.max(0, level - levelAt(t - SAMPLE_MS, mode)),
    };
  });

  const line = samples.map((s, i) => `${i ? "L" : "M"}${s.x.toFixed(1)},${y(s.level).toFixed(1)}`).join(" ");
  const ghost = samples.map((s, i) => `${i ? "L" : "M"}${s.x.toFixed(1)},${y(s.raw).toFixed(1)}`).join(" ");
  const stroke = mode === "on" ? CYAN : RED;
  const barColor = (jump: number) => (mode === "on" ? CYAN : jump > 60 ? RED : AMBER);
  const last = samples[samples.length - 2];

  return (
    <svg
      viewBox={`0 0 ${SCOPE_W} ${SCOPE_H}`}
      preserveAspectRatio="none"
      className="h-36 w-full"
      role="img"
      aria-label={
        mode === "on"
          ? "Token level over time with Vexel on: retry spikes are clipped to a low steady baseline"
          : "Token level over time with Vexel off: every retry stack trace climbs the token count"
      }
    >
      <defs>
        <linearGradient id="vx-fill-on" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={CYAN} stopOpacity="0.22" />
          <stop offset="1" stopColor={CYAN} stopOpacity="0" />
        </linearGradient>
        <linearGradient id="vx-fill-off" x1="0" y1="0" x2="0" y2="1">
          <stop offset="0" stopColor={RED} stopOpacity="0.22" />
          <stop offset="1" stopColor={RED} stopOpacity="0" />
        </linearGradient>
      </defs>
      {[0.25, 0.5, 0.75].map((g) => (
        <line
          key={g}
          x1="0"
          x2={SCOPE_W}
          y1={SCOPE_TOP + (SCOPE_H - SCOPE_TOP) * g}
          y2={SCOPE_TOP + (SCOPE_H - SCOPE_TOP) * g}
          stroke="rgba(255,255,255,0.06)"
          strokeWidth="1"
          vectorEffect="non-scaling-stroke"
        />
      ))}
      {samples.map((s, i) =>
        s.jump > 6 ? (
          <rect
            key={i}
            x={s.x - 1.5}
            width="3"
            y={y(s.level)}
            height={Math.max(0, floorY - y(s.level))}
            fill={barColor(s.jump)}
            opacity={Math.min(0.6, 0.12 + s.jump / 160)}
          />
        ) : null,
      )}
      {mode === "on" && (
        <path
          d={ghost}
          fill="none"
          stroke={RED}
          strokeOpacity="0.35"
          strokeWidth="1"
          strokeDasharray="3 4"
          vectorEffect="non-scaling-stroke"
        />
      )}
      <path
        d={`${line} L${samples[samples.length - 1].x.toFixed(1)},${floorY} L${samples[0].x.toFixed(1)},${floorY} Z`}
        fill={`url(#vx-fill-${mode})`}
      />
      <path d={line} fill="none" stroke={stroke} strokeWidth="1.75" strokeLinejoin="round" vectorEffect="non-scaling-stroke" />
      <circle cx={last.x} cy={y(last.level)} r="3" fill={mode === "on" ? AMBER : RED} />
    </svg>
  );
}

function tickerFor(turn: number, mode: Mode): { text: string; tone: "ok" | "bad" | "idle" } {
  const t = TURNS[turn];
  if (mode === "off") {
    return t.trace
      ? { text: `PASS-THROUGH: ${t.note} +${fmt(t.raw)} tok · no pruning`, tone: "bad" }
      : { text: `PASS-THROUGH: ${t.note} +${fmt(t.raw)} tok`, tone: "idle" };
  }
  const verb = t.action === "KEEP" ? "KEEP" : t.action;
  const head = `${verb}: ${t.note}`;
  return {
    text: t.action === "KEEP" ? `${head} · locked` : `${head} · ${fmt(t.raw)} → ${fmt(t.kept)} tok`,
    tone: "ok",
  };
}

const ACTION_TONE: Record<Action, string> = {
  KEEP: CYAN,
  COMPRESS: AMBER,
  DROP: RED,
};

export function LiveTelemetryHud() {
  const reduced = usePrefersReducedMotion();
  const [mode, setMode] = useState<Mode>("on");
  const [touched, setTouched] = useState(false);
  const [clock, setClock] = useState(0);

  // Always running. With reduced motion the clock advances in coarse steps, so
  // the numbers and trace still change in real time but nothing glides.
  useEffect(() => {
    const origin = performance.now();
    if (reduced) {
      const id = window.setInterval(
        () => setClock(Math.floor((performance.now() - origin) / REDUCED_STEP_MS) * REDUCED_STEP_MS),
        REDUCED_STEP_MS,
      );
      return () => window.clearInterval(id);
    }
    let raf = 0;
    const loop = (now: number) => {
      setClock(now - origin);
      raf = requestAnimationFrame(loop);
    };
    raf = requestAnimationFrame(loop);
    return () => cancelAnimationFrame(raf);
  }, [reduced]);

  const ms = clock;
  const { turn } = position(ms);
  const on = mode === "on";
  const current = TURNS[turn];

  const rawNow = levelAt(ms, "off");
  const live = levelAt(ms, on ? "on" : "off");
  const reduction = rawNow > 0 ? Math.max(0, ((rawNow - live) / rawNow) * 100) : 0;
  const tracesSeen = TURNS.slice(0, turn + 1).filter((t) => t.trace).length;
  const dropped = on ? TURNS.slice(0, turn + 1).filter((t) => t.action === "DROP").length : 0;
  const latency = 0.5 + ((Math.sin(Math.floor(ms / 240) * 12.9898) + 1) / 2) * 0.4; // 0.5-0.9 ms
  const ticker = tickerFor(turn, mode);
  const bloated = !on && live > 3500;

  const choose = (next: Mode) => {
    setMode(next);
    setTouched(true);
  };

  return (
    <div
      className="overflow-hidden rounded-2xl border border-white/[0.08] bg-[#0C0E15] shadow-[0_0_80px_-30px_rgba(34,211,238,0.35)]"
      data-testid="vexel-live-hud"
    >
      <div className="flex items-center justify-between gap-3 border-b border-white/[0.08] px-4 py-3">
        <div
          role="group"
          aria-label="Vexel pruning"
          className={`relative inline-flex rounded-full border border-white/[0.1] bg-black/40 p-0.5 ${
            touched ? "" : "animate-[vx-pulse_2.4s_ease-in-out_infinite]"
          }`}
        >
          {(["off", "on"] as const).map((m) => {
            const active = mode === m;
            const activeStyle = m === "on" ? "bg-[#F59E0B] text-[#090A0F]" : "bg-white/15 text-white";
            return (
              <button
                key={m}
                type="button"
                aria-pressed={active}
                onClick={() => choose(m)}
                className={`min-h-9 rounded-full px-3.5 font-mono text-[11px] font-bold tracking-[0.12em] transition-colors ${
                  active ? activeStyle : "text-white/45 hover:text-white/80"
                }`}
              >
                {m === "on" ? "VEXEL ON" : "VEXEL OFF"}
              </button>
            );
          })}
        </div>
        <span className="flex items-center gap-2 font-mono text-[10px] tracking-[0.14em] text-white/40">
          <span
            aria-hidden
            className="size-1.5 rounded-full"
            style={{ backgroundColor: on ? CYAN : RED, boxShadow: `0 0 8px ${on ? CYAN : RED}` }}
          />
          SIMULATED STREAM
        </span>
      </div>

      <div className="px-5 pb-1 pt-5">
        <p className="font-mono text-[11px] tracking-[0.14em] text-white/50">
          {on ? "TOKEN REDUCTION · LIVE" : "ACTIVE PROMPT · UNPRUNED"}
        </p>
        <p
          className={`mt-1 font-mono text-5xl font-semibold tabular-nums leading-none sm:text-6xl ${
            on ? "text-[#F59E0B]" : bloated ? "text-[#EF4444]" : "text-white"
          }`}
        >
          {on ? `${reduction >= 0.05 ? "-" : ""}${reduction.toFixed(1)}%` : `${fmt(live)} tok`}
        </p>
        <p className="mt-2 font-mono text-[12px] tabular-nums text-white/50">
          {on ? (
            <>
              <span className="text-[#22D3EE]">{fmt(live)} tok</span> sent · raw would be {fmt(rawNow)} tok
            </>
          ) : (
            <>retries pile into context · {fmt(rawNow - TURNS[0].raw)} tok added since the first prompt</>
          )}
        </p>
      </div>

      <dl className="mx-5 mt-4 rounded-lg border border-white/[0.08] bg-black/25 px-4">
        <Row label="PROMPT TOKENS" value={fmt(live)} tone={on ? "ok" : bloated ? "bad" : "idle"} />
        <Row label="PRUNE LATENCY" value={on ? `${latency.toFixed(1)} ms` : "—"} tone={on ? "ok" : "idle"} />
        <Row
          label="RETRY COLLAPSE"
          value={on ? `${dropped}/${tracesSeen} traces dropped` : "0 dropped"}
          tone={on ? "ok" : "bad"}
        />
        <Row label="FACT RETENTION" value={on ? "100% locked" : "100% (nothing pruned)"} tone={on ? "ok" : "idle"} />
      </dl>

      <div className="mt-4 border-t border-white/[0.08] bg-black/30 pt-3">
        <div className="flex items-center justify-between px-5 font-mono text-[10px] tracking-[0.14em] text-white/40">
          <span>TOKENS SENT OVER TIME</span>
          <span className="flex items-center gap-3">
            <span className="flex items-center gap-1.5">
              <i aria-hidden className="inline-block h-px w-3" style={{ backgroundColor: on ? CYAN : RED }} />
              {on ? "WITH VEXEL" : "UNPRUNED"}
            </span>
            {on && (
              <span className="flex items-center gap-1.5">
                <i aria-hidden className="inline-block h-px w-3 border-t border-dashed" style={{ borderColor: `${RED}80` }} />
                RAW
              </span>
            )}
          </span>
        </div>
        <Scope ms={ms} mode={mode} scroll={!reduced} />
        <div className="flex items-center gap-1 px-5 pb-2" aria-hidden>
          {TURNS.map((t, i) => (
            <span
              key={i}
              className="h-1 flex-1 rounded-full"
              style={{
                backgroundColor: i <= turn ? (on ? ACTION_TONE[t.action] : "rgba(255,255,255,0.35)") : "rgba(255,255,255,0.08)",
                opacity: i === turn ? 1 : 0.55,
              }}
            />
          ))}
        </div>
        <p
          role="status"
          aria-live="off"
          className="flex flex-col gap-0.5 border-t border-white/[0.08] px-5 py-2.5 font-mono text-[11px] tabular-nums"
          style={{ color: ticker.tone === "ok" ? CYAN : ticker.tone === "bad" ? "#F87171" : "rgba(255,255,255,0.5)" }}
        >
          <span className="text-[10px] tracking-[0.12em] text-white/35">
            TURN {turn + 1}/{TURNS.length} · {current.label.toUpperCase()}
          </span>
          <span className="truncate">
            <span aria-hidden className="mr-2 text-white/30">
              ▸
            </span>
            {ticker.text}
          </span>
        </p>
      </div>
    </div>
  );
}
