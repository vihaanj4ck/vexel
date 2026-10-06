import Link from "next/link";
import { ContextFlowVisual } from "@/components/home/ContextFlowVisual";

const STEPS = [
  {
    n: "01",
    title: "CAPTURE",
    text: "Memora receives the conversation context your application would normally send to the model.",
  },
  {
    n: "02",
    title: "ANALYZE",
    text: "Each item is scored for relevance, redundancy and staleness. An analyzer model is called only when it is worth the cost.",
  },
  {
    n: "03",
    title: "OPTIMIZE",
    text: "Redundant items are dropped, long ones compressed, and anything uncertain is kept. Every decision is logged.",
  },
  {
    n: "04",
    title: "FORWARD",
    text: "The optimized context goes to your main model, and Memora reports exactly how many tokens it removed.",
  },
];

const WHY = [
  {
    title: "LESS CONTEXT",
    text: "Repeated tool output, stale stack traces and duplicate explanations are removed before they reach the model.",
  },
  {
    title: "LOWER TOKEN WASTE",
    text: "Fewer input tokens on every turn of a long conversation, with provider-reported usage shown side by side when you want proof.",
  },
  {
    title: "NO AGENT REWRITE",
    text: "Memora sits between your application and the model. Your prompts, tools and agent logic stay the same.",
  },
];

const SAFETY = [
  {
    title: "Uncertain context is kept",
    text: "Constraints, errors and file paths are protected from removal. When Memora is unsure about an item, it keeps it.",
  },
  {
    title: "Every decision is logged",
    text: "Each keep, compress and drop is recorded per session, and the original of a dropped or compressed item can be retrieved, with secrets redacted.",
  },
  {
    title: "Keys stay request-scoped",
    text: "Bring-your-own keys are used only for that request and are redacted from stored events.",
  },
];

const METRICS = [
  {
    title: "Context reduction",
    text: "Input tokens before and after Memora, counted locally with a tokenizer before the model is called.",
  },
  {
    title: "Provider-reported usage",
    text: "With comparison on, Memora also sends the unoptimized request and shows the token counts each call reported.",
  },
  {
    title: "Analyzer overhead",
    text: "When the analyzer runs, its own token usage is reported separately so savings are never overstated.",
  },
];

function Eyebrow({ children }: { children: string }) {
  return <p className="font-mono text-[12px] font-medium tracking-[0.16em] text-primary">{children}</p>;
}

function PrimaryLink({ href, children }: { href: string; children: string }) {
  return (
    <Link
      href={href}
      className="inline-flex min-h-11 items-center rounded-lg bg-primary px-5 font-mono text-[13px] font-semibold tracking-[0.08em] text-canvas transition-opacity hover:opacity-90"
    >
      {children}
    </Link>
  );
}

function SecondaryLink({ href, children }: { href: string; children: string }) {
  return (
    <Link
      href={href}
      className="inline-flex min-h-11 items-center rounded-lg border border-line-strong bg-white/[0.03] px-5 font-mono text-[13px] font-semibold tracking-[0.08em] text-ink transition-colors hover:border-primary/50 hover:text-primary"
    >
      {children}
    </Link>
  );
}

function Card({ title, text, kicker }: { title: string; text: string; kicker?: string }) {
  return (
    <div className="rounded-xl border border-line bg-surface/80 p-5">
      {kicker && <p className="font-mono text-[12px] text-primary">{kicker}</p>}
      <h3 className={`font-mono text-[14px] font-semibold tracking-[0.08em] text-ink ${kicker ? "mt-2" : ""}`}>
        {title}
      </h3>
      <p className="mt-2 text-[14px] leading-relaxed text-muted">{text}</p>
    </div>
  );
}

function Section({
  id,
  eyebrow,
  title,
  children,
}: {
  id?: string;
  eyebrow: string;
  title: string;
  children: React.ReactNode;
}) {
  return (
    <section id={id} className="border-t border-line py-16 sm:py-20">
      <div className="mx-auto max-w-6xl px-4 sm:px-6">
        <Eyebrow>{eyebrow}</Eyebrow>
        <h2 className="mt-3 max-w-2xl text-2xl font-semibold text-ink sm:text-3xl">{title}</h2>
        <div className="mt-8">{children}</div>
      </div>
    </section>
  );
}

export default function Home() {
  return (
    <main className="overflow-x-hidden">
      <section className="mx-auto grid max-w-6xl items-center gap-10 px-4 pb-16 pt-12 sm:px-6 sm:pt-16 lg:grid-cols-[minmax(0,0.85fr)_minmax(0,1.15fr)] lg:gap-12 lg:pb-24 lg:pt-20">
        <div>
          <Eyebrow>CONTEXT INTELLIGENCE FOR LONG LLM CONVERSATIONS</Eyebrow>
          <h1 className="mt-4 text-balance font-mono text-[2.1rem] font-bold leading-[1.08] tracking-tight text-ink sm:text-5xl lg:text-[2.75rem] xl:text-5xl">
            KEEP THE SIGNAL.
            <br />
            <span className="text-primary">LOSE THE CONTEXT BLOAT.</span>
          </h1>
          <p className="mt-5 max-w-lg text-[17px] leading-relaxed text-ink/80">
            Memora sits between your application and the model, removing redundant context before
            it consumes tokens.
          </p>
          <p className="mt-3 max-w-lg text-[15px] leading-relaxed text-muted">
            Long conversations fill up with repeated tool output, stale stack traces and duplicate
            explanations. Memora shows exactly what it kept, compressed and dropped.
          </p>
          <div className="mt-8 flex flex-wrap gap-3">
            <PrimaryLink href="/demo">TRY MEMORA</PrimaryLink>
            <SecondaryLink href="/byok">TRY WITH YOUR KEY</SecondaryLink>
          </div>
        </div>
        <ContextFlowVisual />
      </section>

      <Section id="how-it-works" eyebrow="HOW IT WORKS" title="Four steps between your app and the model.">
        <ol className="grid gap-4 sm:grid-cols-2 lg:grid-cols-4">
          {STEPS.map((s) => (
            <li key={s.n}>
              <Card kicker={s.n} title={s.title} text={s.text} />
            </li>
          ))}
        </ol>
      </Section>

      <Section id="architecture" eyebrow="ARCHITECTURE" title="A context layer, not a new agent framework.">
        <div className="grid items-stretch gap-3 lg:grid-cols-[1fr_auto_1.4fr_auto_1fr]">
          <div className="rounded-xl border border-line bg-surface/80 p-5">
            <p className="font-mono text-[12px] text-muted">INPUT</p>
            <p className="mt-2 font-mono text-[14px] font-semibold text-ink">Your application</p>
            <p className="mt-2 text-[14px] text-muted">Sends conversation context over an HTTP API.</p>
          </div>
          <span aria-hidden className="hidden self-center font-mono text-primary lg:block">→</span>
          <div className="rounded-xl border border-primary/30 bg-primary/[0.05] p-5">
            <p className="font-mono text-[12px] text-primary">MEMORA</p>
            <ul className="mt-2 space-y-1.5 text-[14px] text-ink/85">
              <li>Optimizer: keep, compress or drop each item</li>
              <li>Analyzer: called only when the ROI gate allows it</li>
              <li>Telemetry: token accounting per prompt and session</li>
              <li>Persistence: session events in Supabase when configured</li>
            </ul>
          </div>
          <span aria-hidden className="hidden self-center font-mono text-primary lg:block">→</span>
          <div className="rounded-xl border border-line bg-surface/80 p-5">
            <p className="font-mono text-[12px] text-muted">MAIN LLM</p>
            <p className="mt-2 font-mono text-[14px] font-semibold text-ink">Local Ollama or Gemini</p>
            <p className="mt-2 text-[14px] text-muted">Receives the optimized context only.</p>
          </div>
        </div>
      </Section>

      <Section eyebrow="WHY MEMORA" title="Built for conversations that keep growing.">
        <div className="grid gap-4 md:grid-cols-3">
          {WHY.map((w) => (
            <Card key={w.title} title={w.title} text={w.text} />
          ))}
        </div>
      </Section>

      <Section id="safety" eyebrow="SAFETY" title="Conservative by default.">
        <div className="grid gap-4 md:grid-cols-3">
          {SAFETY.map((s) => (
            <Card key={s.title} title={s.title} text={s.text} />
          ))}
        </div>
      </Section>

      <Section id="metrics" eyebrow="METRICS" title="Three numbers, never mixed together.">
        <div className="grid gap-4 md:grid-cols-3">
          {METRICS.map((m) => (
            <Card key={m.title} title={m.title} text={m.text} />
          ))}
        </div>
      </Section>

      <section className="border-t border-line py-20">
        <div className="mx-auto max-w-3xl px-4 text-center sm:px-6">
          <h2 className="text-balance font-mono text-2xl font-bold tracking-tight text-ink sm:text-3xl">
            READY TO SEE MEMORA OPTIMIZE A REAL CONVERSATION?
          </h2>
          <div className="mt-8 flex flex-wrap justify-center gap-3">
            <PrimaryLink href="/demo">TRY DEMO</PrimaryLink>
            <SecondaryLink href="/byok">USE YOUR MODEL</SecondaryLink>
          </div>
        </div>
      </section>

      <footer className="border-t border-line py-6">
        <p className="mx-auto max-w-6xl px-4 font-mono text-[12px] text-subtle sm:px-6">MEMORA</p>
      </footer>
    </main>
  );
}
