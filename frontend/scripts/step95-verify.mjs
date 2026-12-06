/**
 * Step 9.5 browser verification: real prompt flows on /demo and /byok,
 * screenshots at desktop/tablet/mobile, console + blank-bubble + key-leak checks.
 * Run from repo root: node frontend/scripts/step95-verify.mjs [demo|byok|all]
 * The Gemini key is read from ./.env and is never printed.
 */
import { chromium } from "playwright-core";
import fs from "fs";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";
const which = process.argv[2] || "all";
const outDir = "frontend/scripts/screens/flow";
fs.mkdirSync(outDir, { recursive: true });

const VIEWPORTS = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 820, height: 1100 },
  { name: "mobile", width: 390, height: 844 },
];

function envKey() {
  const text = fs.existsSync(".env") ? fs.readFileSync(".env", "utf8") : "";
  for (const name of ["GEMINI_API_KEY", "GOOGLE_API_KEY"]) {
    const m = text.match(new RegExp(`^${name}=(.*)$`, "m"));
    const v = m?.[1]?.trim().replace(/^["']|["']$/g, "");
    if (v) return v;
  }
  return null;
}

const report = {};

async function inspect(page, label, key) {
  return page.evaluate(
    ({ label, key }) => {
      const bubbles = [...document.querySelectorAll('section[aria-label="Chat"] li')];
      const blank = bubbles.filter((li) => !li.textContent?.trim()).length;
      const body = document.body.innerText;
      return {
        label,
        overflowX: document.documentElement.scrollWidth > window.innerWidth,
        bubbles: bubbles.length,
        blankBubbles: blank,
        alerts: [...document.querySelectorAll('[role="alert"]')].map((a) => a.textContent?.slice(0, 200)),
        keyInPageText: key ? body.includes(key) : false,
        composerVisible: (() => {
          const r = document.getElementById("vexel-composer")?.getBoundingClientRect();
          return r ? r.bottom <= window.innerHeight + 1 && r.top >= 0 : false;
        })(),
      };
    },
    { label, key },
  );
}

async function shootAll(page, slug, key) {
  const results = [];
  for (const vp of VIEWPORTS) {
    await page.setViewportSize({ width: vp.width, height: vp.height });
    await page.waitForTimeout(500);
    await page.evaluate(() => window.scrollTo(0, 0));
    await page.screenshot({ path: `${outDir}/${slug}-${vp.name}.png` });
    if (vp.name !== "desktop") {
      await page.screenshot({ path: `${outDir}/${slug}-${vp.name}-full.png`, fullPage: true });
    }
    results.push(await inspect(page, `${slug}-${vp.name}`, key));
  }
  await page.setViewportSize({ width: 1440, height: 900 });
  return results;
}

async function waitForReply(page, expectedBubbles, timeout = 300000) {
  await page.waitForFunction(
    (n) =>
      document.querySelectorAll('section[aria-label="Chat"] li').length >= n &&
      !document.querySelector('[aria-busy="true"]'),
    expectedBubbles,
    { timeout },
  );
}

const browser = await chromium.launch({ executablePath: EDGE, headless: true });
const context = await browser.newContext({ viewport: { width: 1440, height: 900 }, acceptDownloads: true });

if (which === "all" || which === "demo") {
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("console", (m) => {
    if (["error", "warning"].includes(m.type()) && !m.text().includes("WebSocket"))
      consoleErrors.push(m.text().slice(0, 200));
  });
  await page.goto(`${BASE}/demo`, { waitUntil: "networkidle" });
  const logsDisabledBefore = await page.getByRole("button", { name: "Logs" }).isDisabled();

  await page.getByRole("button", { name: "Explain how context windows work" }).click();
  const chip = {
    composer: await page.locator("#vexel-composer").inputValue(),
    focused: await page.evaluate(() => document.activeElement?.id),
    bubblesAfterChip: await page.locator('section[aria-label="Chat"] li').count(),
  };
  await page.locator("#vexel-composer").fill("");

  await page.getByRole("button", { name: /Debugging auth/ }).click();
  await page.waitForSelector('[aria-busy="true"]', { timeout: 10000 });
  await page.screenshot({ path: `${outDir}/demo-loading-desktop.png` });
  const t0 = Date.now();
  await waitForReply(page, 2);
  const firstMs = Date.now() - t0;

  await page.getByRole("button", { name: /Session cookie/ }).click();
  await waitForReply(page, 4);

  const logsDisabledAfter = await page.getByRole("button", { name: "Logs" }).isDisabled();
  let logs = null;
  if (!logsDisabledAfter) {
    const [dl] = await Promise.all([
      page.waitForEvent("download", { timeout: 20000 }),
      page.getByRole("button", { name: "Logs" }).click(),
    ]);
    const p = await dl.path();
    const json = JSON.parse(fs.readFileSync(p, "utf8"));
    logs = { file: dl.suggestedFilename(), events: json.events?.length, metrics: json.metrics?.length };
  }

  const insights = await page.locator('aside[aria-label="Vexel insights"]').innerText();
  report.demo = {
    logsDisabledBefore,
    chip,
    firstReplyMs: firstMs,
    logsDisabledAfter,
    logs,
    insightsText: insights.slice(0, 1500),
    screens: await shootAll(page, "demo-after", null),
    consoleErrors,
  };
  await page.close();
}

if (which === "all" || which === "byok") {
  const key = envKey();
  const page = await context.newPage();
  const consoleErrors = [];
  page.on("console", (m) => {
    if (["error", "warning"].includes(m.type()) && !m.text().includes("WebSocket"))
      consoleErrors.push(m.text().slice(0, 200));
  });
  await page.goto(`${BASE}/byok`, { waitUntil: "networkidle" });
  await page.locator("#vexel-composer").fill("hello");
  const sendDisabledWithoutKey = await page.getByRole("button", { name: "Send message" }).isDisabled();
  report.byok = { keyAvailable: Boolean(key), sendDisabledWithoutKey };

  if (key) {
    await page.getByPlaceholder(/Paste key/).fill(key);
    const prompts = [
      "In two sentences, what is a context window in an LLM?",
      "Now give one practical tip for keeping long conversations within that window.",
    ];
    for (let i = 0; i < prompts.length; i += 1) {
      await page.locator("#vexel-composer").fill(prompts[i]);
      await page.locator("#vexel-composer").press("Enter");
      await waitForReply(page, (i + 1) * 2, 180000);
    }
    let logsLeak = null;
    const [dl] = await Promise.all([
      page.waitForEvent("download", { timeout: 20000 }),
      page.getByRole("button", { name: "Logs" }).click(),
    ]);
    logsLeak = fs.readFileSync(await dl.path(), "utf8").includes(key);

    report.byok.insightsText = (
      await page.locator('aside[aria-label="Vexel insights"]').innerText()
    ).slice(0, 1500);
    report.byok.logsContainKey = logsLeak;
    report.byok.screens = await shootAll(page, "byok-after", key);
  }

  // Invalid model surfaces the backend error instead of failing silently.
  if (key) {
    await page.getByRole("button", { name: "New session" }).click();
    await page.locator("input[list=byok-models]").fill("gemini-not-a-real-model");
    await page.locator("#vexel-composer").fill("ping");
    await page.locator("#vexel-composer").press("Enter");
    await waitForReply(page, 2, 120000);
    report.byok.invalidModel = await inspect(page, "byok-invalid-model", key);
    await page.screenshot({ path: `${outDir}/byok-invalid-model-desktop.png` });
  }
  report.byok.consoleErrors = consoleErrors;
  await page.close();
}

if (which === "all" || which === "errors") {
  const page = await context.newPage();
  await page.route("**/v1/health", (r) => r.abort());
  await page.route("**/v1/chat/completions", (r) => r.abort());
  await page.goto(`${BASE}/demo`, { waitUntil: "networkidle" });
  const status = await page.getByRole("status").first().getAttribute("aria-label");
  await page.locator("#vexel-composer").fill("network check");
  await page.locator("#vexel-composer").press("Enter");
  await waitForReply(page, 2, 30000);
  const network = await inspect(page, "api-unreachable", null);

  await page.unroute("**/v1/chat/completions");
  await page.route("**/v1/chat/completions", (r) =>
    r.fulfill({
      status: 503,
      contentType: "application/json",
      body: JSON.stringify({
        error: {
          code: "provider_unavailable",
          message:
            "Cannot reach Ollama at http://localhost:11434. Start Ollama (for example `ollama serve`) and try again.",
          provider: "ollama",
          model: "gpt-oss:20b",
          category: "connection_failed",
        },
      }),
    }),
  );
  await page.locator("#vexel-composer").fill("ollama check");
  await page.locator("#vexel-composer").press("Enter");
  await waitForReply(page, 4, 30000);
  report.errors = { navbarStatus: status, network, ollama503: await inspect(page, "ollama-503", null) };
  await page.screenshot({ path: `${outDir}/error-states-desktop.png` });
  await page.close();
}

await browser.close();
fs.writeFileSync(`${outDir}/report.json`, JSON.stringify(report, null, 2));
console.log(JSON.stringify(report, null, 2));
