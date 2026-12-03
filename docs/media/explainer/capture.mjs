// Renders explainer.html frame by frame through headless Chrome (DevTools protocol, no npm deps).
// Usage: node capture.mjs <outDir> [fps] [scale]   (Node 22+; CHROME=<path to chrome/msedge> if not default)
// The scene is 1280x720 CSS px; scale 0.75 gives 960x540 frames (GIF), 1.5 gives 1920x1080 (MP4).
import { spawn } from "node:child_process";
import { mkdirSync, writeFileSync } from "node:fs";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const here = dirname(fileURLToPath(import.meta.url));
const outDir = resolve(process.argv[2] || "frames");
const fps = Number(process.argv[3] || 12);
const scale = Number(process.argv[4] || 0.75);
const chromePath = process.env.CHROME || "C:/Program Files/Google/Chrome/Application/chrome.exe";
mkdirSync(outDir, { recursive: true });
const sleep = ms => new Promise(r => setTimeout(r, ms));
const port = 9400 + Math.floor(Math.random() * 400);
const chrome = spawn(chromePath, ["--headless=new", `--remote-debugging-port=${port}`,
  `--user-data-dir=${join(outDir, ".profile")}`, "--no-first-run", "--disable-gpu",
  "--hide-scrollbars", "--window-size=1280,720", "about:blank"], { stdio: "ignore" });

let target;
for (let i = 0; i < 100 && !target; i++) {
  try { target = (await (await fetch(`http://127.0.0.1:${port}/json`)).json()).find(t => t.type === "page"); } catch {}
  await sleep(200);
}
const ws = new WebSocket(target.webSocketDebuggerUrl);
await new Promise(r => ws.addEventListener("open", r));
let id = 0; const pending = new Map();
ws.addEventListener("message", ev => { const m = JSON.parse(ev.data); if (m.id && pending.has(m.id)) { pending.get(m.id)(m); pending.delete(m.id); } });
const send = (method, params = {}) => new Promise(r => { const i = ++id; pending.set(i, r); ws.send(JSON.stringify({ id: i, method, params })); });

await send("Page.enable");
await send("Emulation.setDeviceMetricsOverride", { width: 1280, height: 720, deviceScaleFactor: scale, mobile: false });
await send("Page.navigate", { url: pathToFileURL(join(here, "explainer.html")).href });
await sleep(1500);
const dur = (await send("Runtime.evaluate", { expression: "window.DURATION", returnByValue: true })).result.result.value;
const total = Math.round(dur * fps);
for (let f = 0; f <= total; f++) {
  await send("Runtime.evaluate", { expression: `render(${(f / fps).toFixed(4)})` });
  const shot = await send("Page.captureScreenshot", { format: "png" });
  writeFileSync(join(outDir, `f${String(f).padStart(4, "0")}.png`), Buffer.from(shot.result.data, "base64"));
}
console.log(`${total + 1} frames at ${fps} fps -> ${outDir}`);
ws.close(); chrome.kill(); process.exit(0);
