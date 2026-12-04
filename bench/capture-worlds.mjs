import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';
import { chromium } from 'playwright-core';
import { createStaticServer } from '../tools/static-server.mjs';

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

const WORLDS = [
  {
    id: 'sanctum_canyon',
    shots: [
      { bm: 'sanctum', file: 'canyon_01_sanctum_hero.png' },
      { bm: 'statue_closeup', file: 'canyon_02_statue_closeup.png' },
      { bm: 'valley_aerial', file: 'canyon_04_valley_aerial.png' },
    ],
  },
  {
    id: 'rimefrost_fjord',
    shots: [
      { bm: 'fjord_sanctum', file: 'fjord_01_aurora_hero.png' },
      { bm: 'neptune_macro', file: 'fjord_02_neptune_macro.png' },
      { bm: 'titan_channel', file: 'fjord_03_titan_channel.png' },
      { bm: 'eagle_crag', file: 'fjord_04_eagle_crag.png' },
      { bm: 'arctic_aerial', file: 'fjord_05_polar_aerial.png' },
    ],
  },
  {
    id: 'emerald_cloister',
    shots: [
      { bm: 'cloister_pool', file: 'cloister_01_mirror_hero.png' },
      { bm: 'ta_prohm_macro', file: 'cloister_02_ta_prohm_macro.png' },
      { bm: 'panther_lair', file: 'cloister_03_panther_lair.png' },
      { bm: 'root_archway', file: 'cloister_04_root_archway.png' },
      { bm: 'canopy_aerial', file: 'cloister_05_canopy_aerial.png' },
    ],
  },
  {
    id: 'spire_archipelago',
    shots: [
      { bm: 'archipelago_harbor', file: 'archipelago_01_bay_hero.png' },
      { bm: 'athena_macro', file: 'archipelago_02_athena_macro.png' },
      { bm: 'triton_strait', file: 'archipelago_03_triton_strait.png' },
      { bm: 'mercury_arch', file: 'archipelago_04_mercury_arch.png' },
      { bm: 'aegean_aerial', file: 'archipelago_05_aegean_aerial.png' },
    ],
  },
  {
    id: 'amberwood_forest',
    shots: [
      { bm: 'amberwood_nave', file: 'amberwood_01_nave_hero.png' },
      { bm: 'retable_macro', file: 'amberwood_02_retable_macro.png' },
      { bm: 'greyhounds_glade', file: 'amberwood_03_hounds_glade.png' },
      { bm: 'abbey_portal', file: 'amberwood_04_abbey_portal.png' },
      { bm: 'alpine_aerial', file: 'amberwood_05_alpine_aerial.png' },
    ],
  },
];

async function run() {
  const server = createStaticServer(path.join(ROOT_DIR, 'dist-static'));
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

  const settle = async (label, ms = 2400) => {
    await page.waitForTimeout(ms);
    const tel = await page.evaluate(() => window.__vgmBench.getTelemetry());
    const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors());
    console.log(
      `[${label}] visTris=${tel?.gpuStats?.visibleTriangles?.toLocaleString()}/${tel?.sourceTriangles?.toLocaleString()} ` +
        `visCl=${tel?.gpuStats?.visibleClusters} fb=${tel?.gpuStats?.fallbackClusters} ` +
        `pool=${((tel?.pool?.residentGeometryBytes ?? 0) / 1048576).toFixed(1)}/${((tel?.pool?.poolAllocatedBytes ?? 0) / 1048576).toFixed(0)}MB ` +
        `wire=${((tel?.streaming?.totalWireBytes ?? 0) / 1048576).toFixed(1)}MB ` +
        `gpu=${tel?.gpuTiming?.totalGpuMs?.toFixed(2)}ms valErrs=${valErrs.length}`
    );
  };

  for (const w of WORLDS) {
    console.log(`\n=== Capturing World: ${w.id} ===`);
    await page.evaluate(async (id) => {
      await window.__vgmBench.loadAsset(id);
    }, w.id);
    for (let i = 0; i < w.shots.length; i++) {
      const s = w.shots[i];
      await page.evaluate((bm) => window.__vgmBench.setCanyonBookmark(bm), s.bm);
      await settle(`${w.id}:${s.bm}`, i === 0 ? 3200 : 2200);
      await page.screenshot({ path: path.join(OUT_DIR, s.file) });
    }
  }

  const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors());
  console.log('\nTOTAL WebGPU Validation Errors:', valErrs.length, valErrs);
  console.log('TOTAL Console/Page Errors:', errors.length, errors);

  await browser.close();
  server.close();
  if (errors.length > 0 || valErrs.length > 0) process.exit(1);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
