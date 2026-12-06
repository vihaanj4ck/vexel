/**
 * Visual audit: full-page + viewport screenshots of /, /demo, /byok.
 * Run from repo root: node frontend/scripts/ui-screens.mjs [label]
 */
import { chromium } from "playwright-core";
import fs from "fs";

const EDGE =
  process.env.PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH ||
  "C:\\Program Files (x86)\\Microsoft\\Edge\\Application\\msedge.exe";
const BASE = (process.env.VEXEL_FRONTEND_URL || process.env.MEMORA_FRONTEND_URL) || "http://localhost:3000";
const label = process.argv[2] || "audit";
const outDir = `frontend/scripts/screens/${label}`;
fs.mkdirSync(outDir, { recursive: true });

const viewports = [
  { name: "desktop", width: 1440, height: 900 },
  { name: "tablet", width: 820, height: 1100 },
  { name: "mobile", width: 390, height: 844 },
];
const routes = ["/", "/demo", "/byok"];
const findings = [];

const browser = await chromium.launch({ executablePath: EDGE, headless: true });
for (const vp of viewports) {
  const page = await browser.newPage({ viewport: { width: vp.width, height: vp.height } });
  const errors = [];
  page.on("console", (m) => {
    if (m.type() === "error" && !m.text().includes("WebSocket")) errors.push(m.text().slice(0, 160));
  });
  for (const route of routes) {
    await page.goto(`${BASE}${route}`, { waitUntil: "networkidle", timeout: 60000 });
    await page.waitForTimeout(800);
    const slug = route === "/" ? "home" : route.slice(1);
    await page.screenshot({ path: `${outDir}/${slug}-${vp.name}.png` });
    const metrics = await page.evaluate(() => ({
      scrollHeight: document.documentElement.scrollHeight,
      overflowX: document.documentElement.scrollWidth > window.innerWidth,
      scrollWidth: document.documentElement.scrollWidth,
    }));
    findings.push({ viewport: vp.name, route, ...metrics });
  }
  findings.push({ viewport: vp.name, consoleErrors: errors });
  await page.close();
}
await browser.close();
fs.writeFileSync(`${outDir}/findings.json`, JSON.stringify(findings, null, 2));
console.log(JSON.stringify(findings, null, 2));
