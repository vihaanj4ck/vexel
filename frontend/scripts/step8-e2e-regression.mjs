/**
 * Step 8 — full browser E2E regression (Edge + playwright-core).
 * Run from repo root: node frontend/scripts/step8-e2e-regression.mjs
 */
import { chromium } from "playwright-core";
import fs from "fs";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";
const API = (process.env.VEXEL_API_URL || process.env.MEMORA_API_URL) || "http://127.0.0.1:8000";
/** Fail fast on stale UI selectors instead of waiting 420s on network. */
const CLICK_TIMEOUT = 15000;

async function chatViaButton(page, name) {
  await Promise.all([
    page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
    page.getByRole("button", { name }).click({ timeout: CLICK_TIMEOUT }),
  ]);
}

async function sendComposer(page, statusFilter) {
  const wait = statusFilter
    ? page.waitForResponse(
        (r) => r.url().includes("/v1/chat/completions") && r.status() === statusFilter,
      )
    : page.waitForResponse((r) => r.url().includes("/v1/chat/completions"));
  await Promise.all([
    wait,
    page.getByRole("button", { name: "Send message" }).click({ timeout: CLICK_TIMEOUT }),
  ]);
}

/** Wait until demo guided step N+1 is enabled (prior step done) or a failure alert path. */
async function waitDemoStepDone(page, nextStepTitlePattern) {
  await page.waitForFunction(
    (pattern) => {
      const t = document.body.innerText;
      if (/Cannot reach Ollama/i.test(t) || /failed:empty_response/i.test(t)) return true;
      if (document.querySelector('[aria-busy="true"]')) return false;
      const re = new RegExp(pattern, "i");
      const next = [...document.querySelectorAll("button")].find((b) =>
        re.test(b.textContent || ""),
      );
      return Boolean(next && !next.disabled);
    },
    nextStepTitlePattern,
    { timeout: 420000 },
  );
}

/** Insights column settled after a chat turn (success or provider failure card). */
async function waitInsightsAfterChat(page) {
  await page.waitForFunction(
    () => {
      if (document.querySelector('[aria-busy="true"]')) return false;
      const t = document.body.innerText;
      return (
        t.includes("PROVIDER COMPARISON") ||
        t.includes("Provider usage unavailable") ||
        t.includes("OPTIMIZATION") ||
        t.includes("Comparison is off") ||
        /Model returned no visible response/i.test(t) ||
        /Cannot reach/i.test(t) ||
        document.querySelector('[role="alert"]') != null
      );
    },
    { timeout: 420000 },
  );
}

const report = {
  services: {},
  demo: {},
  optimization: {},
  comparison: {},
  byok: {},
  comparisonOff: {},
  persistence: {},
  consoleErrors: [],
  failedRequests: [],
  networkIssues: [],
};

function hudFromApi(ps) {
  if (!ps) return null;
  const original = ps.input_tokens_original ?? ps.estimated_before_tokens;
  const pruned = ps.input_tokens_pruned ?? ps.estimated_after_tokens;
  const saved = ps.input_tokens_saved ?? (original != null && pruned != null ? original - pruned : null);
  let pct = ps.input_reduction_pct;
  if (pct == null && saved != null && original > 0) pct = (saved / original) * 100;
  return {
    original,
    pruned,
    saved,
    reductionPct: pct != null ? Number(pct.toFixed(1)) : null,
    cumulative: ps.cumulative_input_tokens_saved ?? null,
    provider_comparison: ps.provider_comparison ?? null,
  };
}

function parseHudText(text) {
  const block = text.match(/Input reduction[\s\S]*?Decision stream/i)?.[0] ?? text;
  const pct = block.match(/Input reduction[\s\S]*?(\d+\.\d)%/);
  const pick = (label) => {
    const m = block.match(new RegExp(`${label}[\\s\\S]*?(\\d+|—)`, "i"));
    return m?.[1] ?? null;
  };
  return {
    reductionPct: pct?.[1] ?? null,
    original: pick("Original"),
    pruned: pick("Pruned"),
    saved: pick("Saved"),
    cumulative: pick("Cumulative"),
  };
}

function isNoiseConsole(msg) {
  return (
    msg.includes("WebSocket") ||
    msg.includes("HMR") ||
    msg.includes("hot-update") ||
    msg.includes("Download the React DevTools")
  );
}

const browser = await chromium.launch({ executablePath: EDGE, headless: true });
const page = await browser.newPage();
page.setDefaultTimeout(420000);

const sessions = [];
const chats = [];

page.on("console", (msg) => {
  if (msg.type() === "error" && !isNoiseConsole(msg.text())) {
    report.consoleErrors.push(msg.text().slice(0, 300));
  }
});
page.on("requestfailed", (req) => {
  report.failedRequests.push({
    method: req.method(),
    url: req.url(),
    error: req.failure()?.errorText,
  });
});
page.on("response", async (res) => {
  const url = res.url();
  if (url.includes("/v1/sessions") && res.request().method() === "POST") {
    try {
      sessions.push({ status: res.status(), body: await res.json() });
    } catch {
      sessions.push({ status: res.status(), body: null });
    }
  }
  if (url.includes("/v1/chat/completions")) {
    let body = null;
    try {
      body = await res.json();
    } catch {
      body = await res.text();
    }
    chats.push({
      status: res.status(),
      request: res.request().postDataJSON(),
      body,
    });
  }
});

// --- Services (browser-side probe) ---
try {
  const health = await page.request.get(`${API}/v1/health`);
  report.services.health = { status: health.status(), body: await health.json() };
} catch (e) {
  report.services.health = { error: String(e) };
}
try {
  const next = await page.request.get(BASE);
  report.services.next = next.status();
} catch (e) {
  report.services.next = { error: String(e) };
}

// --- DEMO ---
await page.goto(`${BASE}/demo`, { waitUntil: "domcontentloaded", timeout: 60000 });
await page.waitForTimeout(1500);
report.demo.pageLoaded = true;

await chatViaButton(page, /Debugging auth/);
await waitDemoStepDone(page, "Session cookie");
const after1Text = await page.locator("body").innerText();
const chat1 = chats[chats.length - 1];
report.demo.step1 = {
  sessionPost: sessions[0] ?? null,
  chatStatus: chat1?.status,
  provider: chat1?.body?.provider,
  main_model: chat1?.body?.main_model,
  provider_status: chat1?.body?.provider_status,
  comparison: chat1?.body?.comparison,
  answerLen: (chat1?.body?.answer ?? "").length,
  hudApi: hudFromApi(chat1?.body?.prompt_savings),
  hudUi: parseHudText(after1Text),
  hudMatch:
    chat1?.body?.prompt_savings &&
    parseHudText(after1Text).original ===
      String(hudFromApi(chat1.body.prompt_savings).original),
};

// Step 2 — optimization case
await chatViaButton(page, /Session cookie/);
await waitDemoStepDone(page, "Middleware initialized twice");
const after2Text = await page.locator("body").innerText();
const chat2 = chats[chats.length - 1];
const ps2 = chat2?.body?.prompt_savings;
const hud2 = hudFromApi(ps2);
const decisions2 = chat2?.body?.optimization?.decisions ?? [];
report.optimization = {
  chatStatus: chat2?.status,
  provider_status: chat2?.body?.provider_status,
  decisions: decisions2.map((d) => ({ action: d.action, reason: d.reason })),
  hasDropOrCompress: decisions2.some((d) => d.action === "DROP" || d.action === "COMPRESS"),
  hudApi: hud2,
  hudUi: parseHudText(after2Text),
  originalGtPruned:
    hud2?.original != null && hud2?.pruned != null && hud2.original > hud2.pruned,
  savedGt0: (hud2?.saved ?? 0) > 0,
  uiShowsDrop: after2Text.includes("DROP") || after2Text.includes("COMPRESS"),
};

report.comparison = {
  note: "Demo UI has no ProviderComparisonCard; backend comparison_enabled is true on every demo chat.",
  chat1_comparison_enabled: chats[0]?.request?.comparison_enabled,
  chat2_api_pc: ps2?.provider_comparison ?? chat2?.body?.prompt_savings?.provider_comparison,
  chat2_analyzer: {
    input: ps2?.analyzer_input_tokens,
    output: ps2?.analyzer_output_tokens,
    status: ps2?.analyzer_usage_status,
  },
  memora_main_only:
    ps2?.provider_comparison?.memora?.input_tokens != null
      ? "check totals exclude analyzer in provider_comparison.memora"
      : null,
};

// --- BYOK comparison ON ---
await page.goto(`${BASE}/byok`, { waitUntil: "domcontentloaded", timeout: 60000 });
await page.waitForTimeout(1000);
report.byok.pageLoaded = true;
// Provider is auto-detected from the API key field: empty key means local Ollama.
await page.getByTestId("byok-detected").filter({ hasText: "Ollama" }).waitFor({ timeout: CLICK_TIMEOUT });
await page.locator('input[list="byok-models"]').fill("gpt-oss:20b", { timeout: CLICK_TIMEOUT });
const byokPrompt =
  "One-line summary: deduplicate tool logs. " +
  "Duplicate probe: identical cookie header. Duplicate probe: identical cookie header.";
await page.locator("#vexel-composer").fill(byokPrompt, { timeout: CLICK_TIMEOUT });
await page.getByRole("button", { name: /^ON$/i }).click({ timeout: CLICK_TIMEOUT });
await sendComposer(page);
await waitInsightsAfterChat(page);
const byokChat = chats[chats.length - 1];
const byokText = await page.locator("body").innerText();
report.byok.comparisonOn = {
  request: byokChat?.request,
  status: byokChat?.status,
  main_model: byokChat?.request?.main_model,
  provider: byokChat?.request?.provider,
  comparison_enabled: byokChat?.request?.comparison_enabled,
  provider_status: byokChat?.body?.provider_status,
  answerLen: (byokChat?.body?.answer ?? "").length,
  provider_comparison: byokChat?.body?.prompt_savings?.provider_comparison,
  hudUi: parseHudText(byokText),
  hasProviderTable:
    byokText.includes("PROVIDER COMPARISON") &&
    byokText.includes("Baseline") &&
    byokText.includes("Vexel"),
  geminiLive: "deferred",
};

// BYOK comparison OFF
await page.getByRole("button", { name: /^OFF$/i }).click({ timeout: CLICK_TIMEOUT });
await page
  .locator("#vexel-composer")
  .fill("Short follow-up: one benefit of Vexel.", { timeout: CLICK_TIMEOUT });
const offStart = chats.length;
await sendComposer(page, 200);
await page.waitForTimeout(1000);
const offChats = chats.slice(offStart);
report.comparisonOff = {
  chatCount: offChats.length,
  comparison_enabled: offChats[0]?.request?.comparison_enabled,
  provider_comparison_null: offChats[0]?.body?.prompt_savings?.provider_comparison == null,
  hudPresent: (await page.locator("body").innerText()).includes("OPTIMIZATION"),
  uiDisabled:
    (await page.locator("body").innerText()).includes("Comparison is off") ||
    !(await page.locator("body").innerText()).includes("Baseline"),
};

// Persistence — session from demo
const demoSession = sessions[0]?.body;
if (demoSession?.id && demoSession?.session_token) {
  const sid = demoSession.id;
  const token = demoSession.session_token;
  try {
    const ev = await page.request.get(`${API}/v1/sessions/${sid}/events`, {
      headers: { "X-Session-Token": token },
    });
    const me = await page.request.get(`${API}/v1/sessions/${sid}/metrics`, {
      headers: { "X-Session-Token": token },
    });
    report.persistence = {
      sessionIdPrefix: sid.slice(0, 8),
      eventsStatus: ev.status(),
      eventsCount: (await ev.json()).events?.length ?? 0,
      metricsStatus: me.status(),
      metricsCount: (await me.json()).metrics?.length ?? 0,
      healthPersistence: report.services.health?.body?.persistence,
    };
  } catch (e) {
    report.persistence = { error: String(e) };
  }
}

await browser.close();

const outPath = "frontend/scripts/step8-e2e-report.json";
fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
