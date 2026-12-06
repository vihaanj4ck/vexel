/**
 * Loads each page and reports console errors, CSP violations, failed requests,
 * response security headers and whether a WebGL context was created.
 * Usage (repo root): VEXEL_FRONTEND_URL=http://localhost:3001 node frontend/scripts/csp-check.mjs
 */
import { chromium } from "playwright-core";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";

const browser = await chromium.launch({ executablePath: EDGE, headless: true });
const results = [];
for (const path of ["/", "/demo", "/byok", "/try"]) {
  const page = await browser.newPage();
  const consoleErrors = [];
  const failed = [];
  page.on("console", (m) => m.type() === "error" && consoleErrors.push(m.text().slice(0, 220)));
  page.on("requestfailed", (r) => failed.push(`${r.url().slice(0, 100)} ${r.failure()?.errorText}`));
  await page.addInitScript(() => {
    window.__csp = [];
    document.addEventListener("securitypolicyviolation", (e) =>
      window.__csp.push(`${e.violatedDirective} ${e.blockedURI}`),
    );
  });
  const response = await page.goto(BASE + path, { waitUntil: "networkidle" });
  await page.waitForTimeout(1500);
  const info = await page.evaluate(() => {
    const canvases = [...document.querySelectorAll("canvas")];
    const webgl = canvases.some((c) => {
      try {
        return !!(c.getContext("webgl2") || c.getContext("webgl"));
      } catch {
        return false;
      }
    });
    return { canvases: canvases.length, webgl, violations: window.__csp };
  });
  const h = response.headers();
  results.push({
    path,
    status: response.status(),
    csp: !!h["content-security-policy"],
    nosniff: h["x-content-type-options"],
    hsts: h["strict-transport-security"] ?? null,
    poweredBy: h["x-powered-by"] ?? null,
    ...info,
    consoleErrors,
    failed,
  });
  await page.close();
}
await browser.close();
console.log(JSON.stringify({ base: BASE, results }, null, 2));
