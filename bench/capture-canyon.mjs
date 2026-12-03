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
  page.on('console', (m) => {
    if (m.type() === 'error') errors.push(m.text());
  });
  page.on('pageerror', (e) => errors.push(e.message));

  await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__vgmBench), { timeout: 30000 });

  // Wait for initial 13-asset Sanctum of the Sun Canyon streaming convergence
  const settle = async (label, ms = 2200) => {
    await page.waitForTimeout(ms);
    const tel = await page.evaluate(() => window.__vgmBench.getTelemetry());
    const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors());
    console.log(
      `[${label}] visTris=${tel?.gpuStats?.visibleTriangles?.toLocaleString()}/${tel?.sourceTriangles?.toLocaleString()} ` +
        `visCl=${tel?.gpuStats?.visibleClusters} fb=${tel?.gpuStats?.fallbackClusters} ` +
        `pool=${((tel?.pool?.residentGeometryBytes ?? 0) / 1048576).toFixed(1)}/${((tel?.pool?.poolAllocatedBytes ?? 0) / 1048576).toFixed(0)}MB ` +
        `wire=${((tel?.streaming?.totalWireBytes ?? 0) / 1048576).toFixed(1)}MB ` +
        `gpu=${tel?.gpuTiming?.totalGpuMs?.toFixed(2)}ms (cull=${tel?.gpuTiming?.cullMs?.toFixed(2)} gtao=${tel?.gpuTiming?.hizMs?.toFixed(2)} draw=${tel?.gpuTiming?.renderMs?.toFixed(2)}) ` +
        `valErrs=${valErrs.length}`
    );
  };

  // 1. Default Hero Opening Frame: The Sunlit Cavern Sanctum!
  await settle('01_sanctum_hero', 3000);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_01_sanctum_hero.png') });

  // 2. Intimate Museum Statue Close-Up (1.35M-tri Zenobia in raking golden skylight!)
  await page.evaluate(() => window.__vgmBench.setCanyonBookmark('statue_closeup'));
  await settle('02_statue_closeup', 2200);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_02_statue_closeup.png') });

  // 3. Looking Out Through the Grand Canyon Portal past Twin 2.07M-Tri Theodoric Sentinels!
  await page.evaluate(() => window.__vgmBench.setCanyonBookmark('canyon_gate'));
  await settle('03_canyon_gate', 2400);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_03_canyon_gate.png') });

  // 4. Epic Sweeping Vista Over the 100M+ Tri Sun Canyon Amphitheater!
  await page.evaluate(() => window.__vgmBench.setCanyonBookmark('valley_aerial'));
  await settle('04_valley_aerial', 2600);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_04_valley_aerial.png') });

  // 5. X-Ray 128-Tri Rainbow Micro-LOD Cluster Mosaic (in the Sunlit Sanctum!)
  await page.evaluate(() => {
    window.__vgmBench.setCanyonBookmark('sanctum');
    window.__vgmBench.setVisMode(1);
  });
  await settle('05_meshlet_mosaic', 1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_05_meshlet_mosaic.png') });

  // 6. X-Ray Analytical Triangle Density Wireframe on the 1.35M-Tri Statue!
  await page.evaluate(() => {
    window.__vgmBench.setCanyonBookmark('statue_closeup');
    window.__vgmBench.setVisMode(3);
  });
  await settle('06_wireframe_statue', 1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_06_wireframe_statue.png') });

  // 7. Signature "AHA!" Shot: Freeze Camera & Inspect Cut over the 100M+ Tri Canyon!
  await page.evaluate(() => {
    window.__vgmBench.setVisMode(0);
    window.__vgmBench.setCanyonBookmark('canyon_gate');
  });
  await settle('07_pre_freeze', 1600);
  await page.click('#btn-canyon-freeze');
  await settle('07_freeze_frustum', 1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'canyon_07_freeze_frustum.png') });
  await page.click('#btn-canyon-freeze');

  const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors());
  console.log('TOTAL WebGPU Validation Errors:', valErrs.length, valErrs);
  console.log('TOTAL Console/Page Errors:', errors.length, errors);

  await browser.close();
  server.close();
  if (errors.length > 0 || valErrs.length > 0) process.exit(1);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
