/**
 * Step 9 browser verification
 */
import { chromium } from "playwright-core";
import fs from "fs";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";

const report = { demo: {}, byok: {}, consoleErrors: [], duplicateKeyWarnings: 0 };

const browser = await chromium.launch({ executablePath: EDGE, headless: true });
const page = await browser.newPage();
page.setDefaultTimeout(420000);

page.on("console", (msg) => {
  const t = msg.text();
  if (msg.type() === "error" && !t.includes("WebSocket")) {
    report.consoleErrors.push(t.slice(0, 200));
  }
  if (t.includes("same key")) report.duplicateKeyWarnings += 1;
});

await page.goto(`${BASE}/demo`, { waitUntil: "domcontentloaded" });
report.demo.pageLoaded = true;
report.demo.hasNavbar = (await page.getByText("Demo").count()) > 0;
report.demo.hasOptimizationLabel = (await page.getByText(/Vexel context optimization/i).count()) > 0;
report.demo.hasEmptyState = (await page.getByText(/Context optimization for long/i).count()) > 0;

await Promise.all([
  page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
  page.getByRole("button", { name: /Submit prompt 1/i }).click(),
]);
await page.waitForFunction(
  () =>
    document.body.innerText.includes("Submit prompt 2") ||
    document.body.innerText.includes("Model returned no visible response"),
  { timeout: 420000 },
);
const demoText = await page.locator("body").innerText();
report.demo.step1Done = /Submit prompt 2|prompt 2/i.test(demoText);
report.demo.emptyResponseHandled = demoText.includes("Model returned no visible response");
report.demo.hasOriginal = demoText.includes("Original");

await Promise.all([
  page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
  page.getByRole("button", { name: /Submit prompt 2/i }).click(),
]);
await page.waitForFunction(
  () => document.body.innerText.includes("Submit prompt 3"),
  { timeout: 420000 },
);
report.demo.step2Done = true;
report.demo.hasDrop = demoText.includes("DROP") || (await page.locator("body").innerText()).includes("DROP");

await page.goto(`${BASE}/byok`, { waitUntil: "domcontentloaded" });
report.byok.pageLoaded = true;
report.byok.hasComposer = (await page.getByLabel(/Message/i).count()) > 0;
// Provider is auto-detected from the API key field: empty key means local Ollama.
await page.getByTestId("byok-detected").filter({ hasText: "Ollama" }).waitFor();
await page.locator('input[list="byok-models"]').fill("gpt-oss:20b");
await page.getByRole("button", { name: /^OFF$/i }).click();
await page.getByLabel(/Message/i).fill("Hi");
await Promise.all([
  page.waitForResponse((r) => r.url().includes("/v1/chat/completions")),
  page.getByRole("button", { name: /^Send$/i }).click(),
]);
report.byok.comparisonOffSent = true;
report.byok.text = (await page.locator("body").innerText()).slice(0, 400);

await browser.close();
fs.writeFileSync("frontend/scripts/step9-e2e-report.json", JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
