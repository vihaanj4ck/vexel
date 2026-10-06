"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { MemoraLogo } from "@/components/brand/MemoraLogo";

const SECTIONS = [
  { hash: "how-it-works", label: "How it works" },
  { hash: "architecture", label: "Architecture" },
  { hash: "safety", label: "Safety" },
  { hash: "metrics", label: "Metrics" },
] as const;

export function Brand() {
  return (
    <Link href="/" className="flex shrink-0 items-center gap-2 text-ink" aria-label="Memora home">
      <MemoraLogo className="text-primary" />
      <span className="font-mono text-[13px] font-semibold tracking-[0.18em]">MEMORA</span>
    </Link>
  );
}

/** Marketing navigation for the home page. */
export function Navbar() {
  const home = usePathname() === "/";
  return (
    <header className="sticky top-0 z-50 border-b border-line bg-canvas/85 backdrop-blur-md">
      <div className="mx-auto flex h-12 max-w-6xl items-center justify-between gap-4 px-4 sm:px-6">
        <Brand />
        <nav aria-label="Sections" className="hidden items-center gap-6 md:flex">
          {SECTIONS.map((s) => (
            <Link
              key={s.hash}
              href={home ? `#${s.hash}` : `/#${s.hash}`}
              className="text-[13px] text-muted transition-colors hover:text-ink"
            >
              {s.label}
            </Link>
          ))}
        </nav>
        <nav aria-label="Product" className="flex items-center gap-2">
          <Link
            href="/demo"
            className="rounded-md px-3 py-1.5 text-[13px] text-ink/90 transition-colors hover:bg-white/5"
          >
            Demo
          </Link>
          <Link
            href="/byok"
            className="rounded-md border border-primary/40 bg-primary/10 px-3 py-1.5 text-[13px] text-primary transition-colors hover:bg-primary/15"
          >
            BYOK
          </Link>
        </nav>
      </div>
    </header>
  );
}
