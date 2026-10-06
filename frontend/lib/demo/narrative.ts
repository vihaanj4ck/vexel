import type { ContextItemInput } from "@/lib/api/types";

export const DEMO_STEPS = [
  {
    step: 1,
    title: "Debugging auth",
    prompt:
      "Users get 401 after login — trace auth middleware and JWT validation.",
    items: [
      {
        id: "d1-err",
        role: "tool" as const,
        kind: "error" as const,
        content:
          "auth/middleware.ts: JWT verify failed — clock skew 120s on token iat.",
        step: 1,
      },
      {
        id: "d1-log",
        role: "tool" as const,
        kind: "observation" as const,
        content: "POST /login 200 → GET /dashboard 401 within 400ms.",
        step: 1,
      },
    ],
  },
  {
    step: 2,
    title: "Session cookie / middleware",
    prompt:
      "Are session cookies stripped between edge and app? Check middleware order.",
    items: [
      {
        id: "d2-cookie",
        role: "tool" as const,
        kind: "error" as const,
        content: "edge/proxy: Set-Cookie missing Secure on staging.",
        step: 2,
      },
      {
        id: "d2-dup-a",
        role: "tool" as const,
        kind: "observation" as const,
        content: "Duplicate probe: identical cookie header in 4 tool dumps.",
        step: 2,
      },
      {
        id: "d2-dup-b",
        role: "tool" as const,
        kind: "observation" as const,
        content: "Duplicate probe: identical cookie header in 4 tool dumps.",
        step: 2,
      },
    ],
  },
  {
    step: 3,
    title: "Middleware initialized twice",
    prompt: "Why is AuthMiddleware registered twice on cold start?",
    items: [
      {
        id: "d3-init",
        role: "tool" as const,
        kind: "error" as const,
        content: "bootstrap: AuthMiddleware.init() from app.ts and server.ts.",
        step: 3,
      },
      {
        id: "d3-red-a",
        role: "tool" as const,
        kind: "observation" as const,
        content: "Stack trace block repeated 6× across tool messages.",
        step: 3,
      },
      {
        id: "d3-red-b",
        role: "tool" as const,
        kind: "observation" as const,
        content: "Stack trace block repeated 6× across tool messages.",
        step: 3,
      },
      {
        id: "d3-red-c",
        role: "tool" as const,
        kind: "observation" as const,
        content: "Stack trace block repeated 6× across tool messages.",
        step: 3,
      },
    ],
  },
];

export const DEMO_SYSTEM_ITEMS: ContextItemInput[] = [
  {
    id: "policy",
    role: "system",
    content: "Preserve errors and paths; do not invent fixes.",
  },
];
