import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createVgmServer } from '../server/index.mjs';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const OUT_DIR = path.join(__dirname, 'results');
fs.mkdirSync(OUT_DIR, { recursive: true });

function findChromium() {
  const candidates = [
    process.env.CHROMIUM_PATH,
    '/home/ericflo/.cache/ms-playwright/chromium-1255/chrome-linux64/chrome',
    '/home/ericflo/.cache/ms-playwright/chromium-1243/chrome-linux64/chrome',
  ].filter(Boolean);
  for (const p of candidates) if (fs.existsSync(p)) return p;
  return undefined;
}

async function run() {
  const server = createVgmServer({ distDir: path.join(ROOT_DIR, 'dist') });
  await new Promise((r) => server.listen(0, '127.0.0.1', r));
  const port = server.address().port;
  const baseUrl = `http://127.0.0.1:${port}`;

  const browser = await chromium.launch({
    executablePath: findChromium(),
    headless: true,
    args: [
      '--headless=new',
      '--enable-unsafe-webgpu',
      '--enable-features=Vulkan',
      '--use-gl=angle',
      '--use-angle=gl',
      '--ignore-gpu-blocklist',
      '--no-sandbox',
    ],
    ignoreDefaultArgs: ['--use-gl=angle', '--use-angle=swiftshader', '--disable-gpu'],
  });

  const page = await browser.newPage({ viewport: { width: 1440, height: 840 } });
  const errors = [];
  page.on('console', (m) => { if (m.type() === 'error') errors.push(m.text()); });
  page.on('pageerror', (e) => errors.push(e.message));

  await page.goto(`${baseUrl}/`, { waitUntil: 'networkidle' });
  await page.waitForFunction(() => Boolean(window.__vgmBench), { timeout: 15000 });

  const settle = async (ms = 1400) => {
    await page.waitForTimeout(ms);
  };

  // 1. Hero Basalt Citadel — Studio PBR
  await settle(1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_citadel_pbr.png') });
  console.log('Saved demo_citadel_pbr.png');

  // 2. Micro-LOD Clusters mode on Spire Close-Up
  await page.click('#camera-presets button:nth-child(2)');
  await page.click('#vis-pills button[data-vis="1"]');
  await settle(1400);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_citadel_clusters.png') });
  console.log('Saved demo_citadel_clusters.png');

  // 3. LOD Depth Heatmap + Freeze LOD + Orbit to side so user sees localized LOD cut in 3D!
  await page.click('#vis-pills button[data-vis="2"]');
  await settle(600);
  await page.click('#chk-freeze');
  await page.evaluate(() => {
    window.__vgmBench.renderer.camera.setPoseImmediate({
      distance: 11.2,
      azimuth: 2.15,
      elevation: 0.32,
      target: [0, 1.8, 0],
    });
  });
  await settle(400);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_citadel_lod_freeze.png') });
  console.log('Saved demo_citadel_lod_freeze.png');
  await page.click('#chk-freeze');

  // 4. Split-screen Compare vs Full-Fidelity Ground Truth on Terrace Grazing
  await page.click('#vis-pills button[data-vis="0"]');
  await page.click('#camera-presets button:nth-child(3)');
  await settle(1500);
  await page.click('#btn-compare');
  await page.waitForSelector('#compare-overlay:not(.hidden)', { timeout: 15000 });
  await settle(300);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_compare_split.png') });
  console.log('Saved demo_compare_split.png');
  await page.click('#btn-compare');

  // 5. Obsidian Reliquary — Hero Studio PBR
  await page.selectOption('#sel-asset', 'obsidian_reliquary');
  await settle(1800);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_reliquary_pbr.png') });
  console.log('Saved demo_reliquary_pbr.png');

  // 6. Wireframe / Density overlay on Reliquary Filigree Macro
  await page.click('#camera-presets button:nth-child(2)');
  await page.click('#vis-pills button[data-vis="3"]');
  await settle(1400);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_reliquary_wireframe.png') });
  console.log('Saved demo_reliquary_wireframe.png');

  console.log('Console/Page errors:', errors.length, errors);
  await browser.close();
  server.close();
  if (errors.length > 0) process.exit(1);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
