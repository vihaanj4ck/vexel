"use client";

import { usePathname } from "next/navigation";
import { GradientWaves } from "@/components/effects/GradientWaves";
import { Navbar } from "./Navbar";

export function SiteChrome({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const workspace = pathname === "/demo" || pathname === "/byok";
  return (
    <>
      <GradientWaves opacity={workspace ? 0.22 : 0.32} />
      {!workspace && <Navbar />}
      {children}
    </>
  );
}
