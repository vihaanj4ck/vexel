"use client";

import { useEffect, useState } from "react";
import { apiBaseUrl } from "./config";

export type HealthResponse = {
  status: string;
  persistence: string;
  main_provider: string;
  main_model: string;
};

export type HealthState = "checking" | "ok" | "unreachable";

export async function fetchHealth(): Promise<HealthResponse> {
  const res = await fetch(`${apiBaseUrl()}/v1/health`, { cache: "no-store" });
  if (!res.ok) throw new Error("Health check failed");
  return res.json() as Promise<HealthResponse>;
}

export function useHealth(): { health: HealthResponse | null; state: HealthState } {
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [state, setState] = useState<HealthState>("checking");

  useEffect(() => {
    let cancelled = false;
    fetchHealth()
      .then((h) => {
        if (cancelled) return;
        setHealth(h);
        setState(h.status === "ok" ? "ok" : "unreachable");
      })
      .catch(() => {
        if (!cancelled) setState("unreachable");
      });
    return () => {
      cancelled = true;
    };
  }, []);

  return { health, state };
}
