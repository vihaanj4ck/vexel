/**
 * One-off browser smoke (Step 4). Uses system Edge — Playwright MCP expects Chrome.
 * Run from repo root: node frontend/scripts/e2e-demo-smoke.mjs
 */
import { chromium } from "playwright-core";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";

function extractHud(text) {
  const pct = text.match(/Input reduction[\s\S]*?(\d+\.\d)%/);
  const original = text.match(/Original[\s\S]*?(\d+|—)/);
  const pruned = text.match(/Pruned[\s\S]*?(\d+|—)/);
  const saved = text.match(/Saved[\s\S]*?(\d+|—)/);
  const cumulative = text.match(/Cumulative[\s\S]*?(\d+|—)/);
  return {
    reductionPct: pct?.[1] ?? null,
    original: original?.[1] ?? null,
    pruned: pruned?.[1] ?? null,
    saved: saved?.[1] ?? null,
    cumulative: cumulative?.[1] ?? null,
  };
}

const browser = await chromium.launch({
  executablePath: EDGE,
  headless: true,
});
const page = await browser.newPage();
page.setDefaultTimeout(360000);
const consoleErrors = [];
page.on("console", (msg) => {
  if (msg.type() === "error") consoleErrors.push(msg.text());
});
const failedRequests = [];
page.on("requestfailed", (req) => {
  failedRequests.push(`${req.method()} ${req.url()} ${req.failure()?.errorText}`);
});

const report = { demo: {}, byok: {}, consoleErrors, failedRequests };

try {
  await page.goto(`${BASE}/demo`, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForTimeout(2000);
  report.demo.pageLoaded = true;
  const bodyText = await page.locator("body").innerText();
  report.demo.hasTelemetry = /telemetry/i.test(bodyText);
  report.demo.hasSubmit =
    (await page.getByRole("button", { name: /Submit prompt 1/i }).count()) > 0;

  const step1Response = await Promise.all([
    page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
    page.getByRole("button", { name: /Submit prompt 1/i }).click(),
  ]).then(([response]) => response);
  report.demo.step1HttpStatus = step1Response.status();
  await page.waitForFunction(
    () => {
      const t = document.body.innerText;
      return (
        /Submit prompt 2/i.test(t) ||
        /Submit prompt 3/i.test(t) ||
        /Cannot reach Ollama/i.test(t) ||
        /Request failed/i.test(t)
      );
    },
    { timeout: 360000 },
  );
  const midText = await page.locator("body").innerText();
  report.demo.chatCompleted = /Submit prompt [23]/i.test(midText);
  report.demo.errorVisible =
    /Cannot reach Ollama/i.test(midText) ||
    midText.includes("failed:empty_response");
  const after1 = await page.locator("body").innerText();
  report.demo.hudAfterStep1 = extractHud(after1);
  report.demo.assistantSnippet = (
    await page.locator("body").innerText()
  ).includes("assistant")
    ? "has assistant content"
    : after1.slice(0, 500);

  await Promise.all([
    page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
    page.getByRole("button", { name: /Submit prompt 2/i }).click(),
  ]);
  await page.waitForFunction(
    () => /Submit prompt 3/i.test(document.body.innerText),
    { timeout: 360000 },
  );
  report.demo.step2Completed = true;
  const after2 = await page.locator("body").innerText();
  report.demo.hudAfterStep2 = extractHud(after2);
  report.demo.step2HasDrop =
    after2.includes("DROP") || after2.includes("Decision stream");

  // Ollama-unavailable UX (frontend path; structured 503 from Step 3)
  await page.goto(`${BASE}/demo`, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForTimeout(1000);
  await page.route("**/v1/chat/completions", async (route) => {
    await route.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({
        error: {
          code: "provider_unavailable",
          message:
            "Cannot reach Ollama at http://127.0.0.1:9/v1. Start Ollama (for example `ollama serve`) and verify the URL.",
          provider: "ollama",
          model: "gpt-oss:20b",
          category: "connection_failed",
        },
      }),
    });
  });
  await page.getByRole("button", { name: /Submit prompt 1/i }).click();
  await page.waitForFunction(
    () =>
      document.body.innerText.includes("Cannot reach Ollama") ||
      document.body.innerText.includes("127.0.0.1:9"),
    { timeout: 60000 },
  );
  report.demo.ollamaFailureMessageVisible = (
    await page.locator("body").innerText()
  ).includes("Cannot reach Ollama");
  await page.unroute("**/v1/chat/completions");

  await page.goto(`${BASE}/byok`, { waitUntil: "domcontentloaded", timeout: 60000 });
  await page.waitForTimeout(1000);
  report.byok.pageLoaded = true;
  const byokText = await page.locator("body").innerText();
  report.byok.hasProvider = byokText.includes("Provider");
  report.byok.hasComparison = byokText.includes("Comparison");
  report.byok.hasRun = (await page.getByRole("button", { name: /Run with Vexel/i }).count()) > 0;

  await page.getByRole("button", { name: /^OFF$/i }).click();
  report.byok.comparisonOff = true;
} finally {
  await browser.close();
}

console.log(JSON.stringify(report, null, 2));
if (!report.demo.pageLoaded || !report.demo.chatCompleted) {
  process.exit(1);
}
