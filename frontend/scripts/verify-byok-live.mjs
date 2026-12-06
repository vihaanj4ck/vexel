/**
 * Live Step 5 BYOK verification (browser + captured requests).
 * Run: node frontend/scripts/verify-byok-live.mjs
 */
import { chromium } from "playwright-core";
import fs from "fs";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://127.0.0.1:3001";

const report = {
  pageLoaded: false,
  requests: [],
  responses: [],
  consoleErrors: [],
  comparisonOn: {},
  comparisonOff: {},
};

const browser = await chromium.launch({
  executablePath: EDGE,
  headless: true,
});
const page = await browser.newPage();
page.setDefaultTimeout(420000);

page.on("console", (msg) => {
  if (msg.type() === "error" && !msg.text().includes("WebSocket")) {
    report.consoleErrors.push(msg.text());
  }
});
page.on("request", (req) => {
  if (req.url().includes("/v1/chat/completions")) {
    report.requests.push({
      url: req.url(),
      body: req.postDataJSON(),
    });
  }
});
page.on("response", async (res) => {
  if (res.url().includes("/v1/chat/completions")) {
    let body = null;
    try {
      body = await res.json();
    } catch {
      body = await res.text();
    }
    report.responses.push({ status: res.status(), body });
  }
});

await page.goto(`${BASE}/byok`, { waitUntil: "domcontentloaded", timeout: 60000 });
await page.waitForTimeout(2000);
report.pageLoaded = true;

// Provider is auto-detected from the API key field: empty key means local Ollama.
await page.getByTestId("byok-detected").filter({ hasText: "Ollama" }).waitFor();
await page.locator('input[list="byok-models"]').fill("gpt-oss:20b");
const prompt =
  "Summarize in one sentence: why deduplicate repeated tool logs? " +
  "Context: Duplicate probe: identical cookie header in 4 tool dumps. " +
  "Duplicate probe: identical cookie header in 4 tool dumps.";
await page.locator("textarea").fill(prompt);
await page.getByRole("button", { name: /^ON$/i }).click();
await page.getByRole("button", { name: /Run with Vexel/i }).click();
await page.waitForFunction(
  () =>
    document.body.innerText.includes("Main LLM provider usage") ||
    document.body.innerText.includes("Provider token usage unavailable") ||
    document.body.innerText.includes("rose-400"),
  { timeout: 420000 },
);
const onText = await page.locator("body").innerText();
report.comparisonOn.uiHasProviderCard =
  onText.includes("Main LLM provider usage") ||
  onText.includes("Provider token usage unavailable");
report.comparisonOn.uiSnippet = onText.match(
  /Main LLM provider usage[\s\S]{0,800}/,
)?.[0];
report.comparisonOn.hudSnippet = onText.match(
  /INPUT REDUCTION[\s\S]{0,120}/,
)?.[0];

await page.getByRole("button", { name: /^OFF$/i }).click();
await page.locator("textarea").fill("Short follow-up: list one benefit of Vexel.");
await page.getByRole("button", { name: /Run with Vexel/i }).click();
await page.waitForFunction(
  () =>
    document.body.innerText.includes("Provider comparison disabled") ||
    document.body.innerText.includes("INPUT REDUCTION"),
  { timeout: 420000 },
);
report.comparisonOff.uiDisabled =
  (await page.locator("body").innerText()).includes(
    "Provider comparison disabled",
  ) ||
  !(await page.locator("body").innerText()).includes("Without Vexel");

await browser.close();

const outPath = "frontend/scripts/verify-byok-live-report.json";
fs.writeFileSync(outPath, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
