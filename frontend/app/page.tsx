import Link from "next/link";
import { BeforeAfterStrip } from "@/components/home/BeforeAfterStrip";
import { CopyInstallPill } from "@/components/home/CopyInstallPill";
import { SessionEconomics } from "@/components/home/SessionEconomics";
import { VexelLogo } from "@/components/brand/VexelLogo";
import { LiveTelemetryHud } from "@/components/LiveTelemetryHud";

const MODES = [
  {
    tag: "LOCAL",
    title: "Local / Ollama Demo",
    route: "/demo",
    text: "Runs against your local Ollama model. No key, nothing leaves your machine.",
    cta: "Open demo",
    href: "/demo",
  },
  {
    tag: "CLOUD",
    title: "BYOK Cloud Workspace",
    route: "/byok",
    text: "Bring your own API key. It is used for that request only and redacted from stored events.",
    cta: "Open workspace",
    href: "/byok",
  },
  {
    tag: "CLI",
    title: "Standalone IDE CLI",
    route: "vexel install",
    text: "Prune context inside your editor's agent loop, without opening the web app.",
    cta: null,
    href: null,
  },
] as const;

function Eyebrow({ children }: { children: string }) {
  return <p className="font-mono text-[11px] font-semibold tracking-[0.18em] text-[#F59E0B]">{children}</p>;
}

export default function Home() {
  return (
    <main className="relative overflow-x-hidden bg-[#090A0F]">
      <section className="mx-auto grid max-w-6xl items-center gap-12 px-4 pb-16 pt-10 sm:px-6 sm:pt-14 lg:grid-cols-[minmax(0,1fr)_minmax(0,1.05fr)] lg:gap-14 lg:pb-24 lg:pt-16">
        <div>
          <span className="inline-flex items-center gap-2 rounded-full border border-[#F59E0B]/30 bg-[#F59E0B]/[0.07] px-3 py-1 font-mono text-[11px] font-semibold tracking-[0.16em] text-[#F59E0B]">
            <span aria-hidden className="size-1.5 rounded-full bg-[#F59E0B]" />
            DETERMINISTIC CONTEXT PRUNING ENGINE
          </span>
          <h1 className="mt-5 text-balance text-[2.5rem] font-bold leading-[1.04] tracking-tight text-white sm:text-6xl">
            Kill context bloat <span className="text-[#F59E0B]">before you infer.</span>
          </h1>
          <p className="mt-5 max-w-lg text-[17px] leading-relaxed text-white/70">
            Vexel deterministically strips duplicate retry stack traces, compresses verbose history, and
            preserves critical constraints in under 1 ms. It does this before tokens ever hit your LLM.
          </p>

          <div className="mt-8 flex flex-wrap items-center gap-3">
            <Link
              href="/demo"
              className="inline-flex min-h-11 items-center rounded-lg bg-[#F59E0B] px-5 text-[14px] font-semibold text-[#090A0F] transition-opacity hover:opacity-90"
            >
              Launch Live Demo
            </Link>
            <Link
              href="/byok"
              className="inline-flex min-h-11 items-center rounded-lg border border-white/[0.14] bg-white/[0.03] px-5 text-[14px] font-semibold text-white transition-colors hover:border-[#22D3EE]/60 hover:text-[#22D3EE]"
            >
              BYOK Workspace
            </Link>
          </div>
          <div className="mt-3">
            <CopyInstallPill command="uv tool install vexel-cli" />
          </div>

          <p className="mt-10 border-t border-white/[0.08] pt-4 font-mono text-[12px] tracking-wide text-white/50">
            Deterministic &lt;1 ms <span className="text-white/20">·</span> Zero-API Pruning{" "}
            <span className="text-white/20">·</span> Ollama Local + Multi-Provider BYOK
          </p>
        </div>

        <LiveTelemetryHud />
      </section>

      <section id="how-it-works" className="border-t border-white/[0.08] py-16 sm:py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <Eyebrow>BEFORE / AFTER</Eyebrow>
          <h2 className="mt-3 max-w-xl text-2xl font-semibold text-white sm:text-3xl">
            Same five turns. A quarter of the tokens.
          </h2>
          <div className="mt-8">
            <BeforeAfterStrip />
          </div>
          <p className="mt-3 font-mono text-[11px] text-white/40">
            Illustrative payload. Every KEEP, COMPRESS and DROP is logged per session in the live product.
          </p>
        </div>
      </section>

      <section id="session-economics" className="border-t border-white/[0.08] py-16 sm:py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <Eyebrow>SESSION ECONOMICS</Eyebrow>
          <div className="mt-3">
            <SessionEconomics />
          </div>
        </div>
      </section>

      <section id="architecture" className="border-t border-white/[0.08] py-16 sm:py-20">
        <div className="mx-auto max-w-6xl px-4 sm:px-6">
          <Eyebrow>THREE WAYS IN</Eyebrow>
          <h2 className="mt-3 max-w-xl text-2xl font-semibold text-white sm:text-3xl">
            One pruning layer, three entry points.
          </h2>
          <div className="mt-8 grid gap-px overflow-hidden rounded-xl border border-white/[0.08] bg-white/[0.08] md:grid-cols-3">
            {MODES.map((m) => (
              <div key={m.tag} className="flex flex-col bg-[#0C0E15] p-5">
                <div className="flex items-center justify-between">
                  <span className="font-mono text-[11px] font-semibold tracking-[0.16em] text-[#22D3EE]">{m.tag}</span>
                  <code className="rounded bg-white/[0.05] px-2 py-0.5 font-mono text-[12px] text-white/70">
                    {m.route}
                  </code>
                </div>
                <h3 className="mt-4 text-[17px] font-semibold text-white">{m.title}</h3>
                <p className="mt-2 flex-1 text-[14px] leading-relaxed text-white/60">{m.text}</p>
                {m.href ? (
                  <Link
                    href={m.href}
                    className="mt-5 inline-flex font-mono text-[12px] font-semibold tracking-[0.1em] text-[#F59E0B] hover:underline"
                  >
                    {m.cta.toUpperCase()} →
                  </Link>
                ) : (
                  <p className="mt-5 font-mono text-[12px] font-semibold tracking-[0.1em] text-white/40">
                    COMMAND LINE
                  </p>
                )}
              </div>
            ))}
          </div>
        </div>
      </section>

      <footer className="border-t border-white/[0.08] py-6">
        <p className="mx-auto flex max-w-6xl items-center gap-2 px-4 font-mono text-[12px] tracking-[0.18em] text-white/40 sm:px-6">
          <VexelLogo size={18} />
          VEXEL
        </p>
      </footer>
    </main>
  );
}
