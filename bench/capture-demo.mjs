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

  await page.goto(`${baseUrl}/`, { waitUntil: 'domcontentloaded' });
  await page.waitForFunction(() => Boolean(window.__vgmBench), { timeout: 25000 });

  const settle = async (ms = 1800) => {
    await page.waitForTimeout(ms);
  };

  // Wait for Big Sur 4K ortho + multi-instance photogrammetry + initial streaming to settle
  await settle(2600);

  // 1. Default Hero View: Approaching & crossing iconic Bixby Creek Arch Bridge in Chase Cam!
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    window.__vgmBench.setWorldCarLocation(tr.bixbyBridgeS - 85, 'chase');
  });
  await settle(1600);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_bixby_bridge.png') });
  console.log('Saved demo_bigsur_bixby_bridge.png');

  // 2. Iconic National Geographic Golden-Hour Sunset Postcard Vista of Bixby Creek Arch Bridge!
  //    Frames BOTH canyon-rim Art-Deco towers, the full soaring parabolic arch anchored directly into the towers,
  //    the Carmine Red 203K-tri Khronos Concept Supercar mid-span, Bixby Cove surf & deep golden canyon shadows!
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    const bPt = tr.sampleAtS(tr.bixbyBridgeS);
    window.__vgmBench.setWorldCarLocation(tr.bixbyBridgeS - 6, 'orbit');
    window.__vgmBench.renderer.car.aiDriven = false;
    window.__vgmBench.renderer.car.speedMps = 0;
    window.__vgmBench.setCamera({
      distance: 235,
      azimuth: -2.02, // Northwest coastal overlook looking SE/E across full arch span + canyon + cove!
      elevation: 0.14,
      target: [bPt.x + 6, bPt.y - 16, bPt.z + 12],
      fovYDeg: 48,
    });
  });
  await settle(1800);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_bixby_hero_angle.png') });
  console.log('Saved demo_bigsur_bixby_hero_angle.png');

  // 2b. Blazing Western Pacific Sunset Postcard Angle (open-air north canyon rim looking SW across Bixby Bridge & glowing sunset ocean!)
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    const bPt = tr.sampleAtS(tr.bixbyBridgeS);
    window.__vgmBench.setCamera({
      distance: 215,
      azimuth: 0.42, // Open air just east of Bixby Bridge looking SW straight across the span into blazing golden sunset Pacific!
      elevation: 0.36,
      target: [bPt.x - 35, bPt.y - 24, bPt.z + 18],
      fovYDeg: 54,
    });
  });
  await settle(1800);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_sunset_ocean.png') });
  console.log('Saved demo_bigsur_sunset_ocean.png');

  // 2c. Low-Angle Cinematic 3/4 Hero Glamour Shot of the 203K-Tri Khronos Supercar on Bixby Creek Arch Bridge!
  await page.evaluate(() => {
    const cPos = window.__vgmBench.renderer.car.worldPos;
    window.__vgmBench.renderer.car.braking = true; // Flare glowing HDR crimson LED taillights!
    window.__vgmBench.setCamera({
      distance: 8.6,
      azimuth: -2.52, // Dramatic low 3/4 rear-quarter hero angle with Bixby Bridge towers & golden Pacific Ocean behind!
      elevation: 0.15,
      target: [cPos[0], cPos[1] + 0.72, cPos[2]],
      fovYDeg: 44,
    });
  });
  await settle(1400);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_supercar_hero.png') });
  console.log('Saved demo_bigsur_supercar_hero.png');

  // 3. Hurricane Point — Racing along sheer Big Sur Pacific coastal cliffs!
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    window.__vgmBench.renderer.car.aiDriven = true;
    window.__vgmBench.renderer.car.braking = false;
    window.__vgmBench.setWorldCarLocation(tr.bixbyBridgeS + 340, 'chase');
  });
  await settle(1800);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_hurricane_pt.png') });
  console.log('Saved demo_bigsur_hurricane_pt.png');

  // 4. X-Ray Meshlet Mosaic (showing BOTH 8.39M-tri LiDAR cliffs AND instanced CC0 photogrammetry rocks as live micro-LODs!)
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    const bPt = tr.sampleAtS(tr.bixbyBridgeS);
    window.__vgmBench.setVisMode(1);
    window.__vgmBench.setCamera({
      distance: 255,
      azimuth: -2.02,
      elevation: 0.20,
      target: [bPt.x + 8, bPt.y - 14, bPt.z + 12],
      fovYDeg: 50,
    });
  });
  await settle(1500);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_meshlets.png') });
  console.log('Saved demo_bigsur_meshlets.png');

  // 5. SIGNATURE "AHA!" SHOT: Freeze & Fly Up over Big Sur (15.3M effective tris -> cyan cone slices out visible sliver!)
  await page.evaluate(() => {
    const tr = window.__vgmBench.renderer.car.track;
    window.__vgmBench.setVisMode(0);
    window.__vgmBench.setWorldCarLocation(tr.bixbyBridgeS - 80, 'chase');
  });
  await settle(1800);
  await page.click('#btn-freeze-fly');
  await settle(1400);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_freeze_flyup.png') });
  console.log('Saved demo_bigsur_freeze_flyup.png');
  await page.click('#btn-freeze-fly');

  // 6. Sweeping Big Sur Coastline Aerial Vista (looking along Highway 1 & Bixby Bridge with ocean + Santa Lucia peaks!)
  await page.evaluate(() => {
    window.__vgmBench.setVisMode(0);
    window.__vgmBench.setCamera({
      distance: 680,
      azimuth: -1.48,
      elevation: 0.34,
      target: [-340, 58, -65],
      fovYDeg: 48,
    });
  });
  await settle(2000);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_bigsur_aerial.png') });
  console.log('Saved demo_bigsur_aerial.png');

  // 7. Path 3 Verification: Self-contained C++ Hydraulic & Thermal Erosion Solaris Alpine Island!
  await page.evaluate(async () => {
    await window.__vgmBench.loadAsset('solaris_circuit');
    window.__vgmBench.setCamera({
      distance: 660,
      azimuth: 0.78,
      elevation: 0.46,
      target: [-20, 42, -15],
      fovYDeg: 52,
    });
  });
  await settle(2000);
  await page.screenshot({ path: path.join(OUT_DIR, 'demo_solaris_eroded_aerial.png') });
  console.log('Saved demo_solaris_eroded_aerial.png');

  const valErrs = await page.evaluate(() => window.__vgmBench.getValidationErrors());
  const tel = await page.evaluate(() => window.__vgmBench.getTelemetry());
  console.log('WebGPU Validation Errors:', valErrs.length, valErrs);
  console.log('Console/Page Errors:', errors.length, errors);
  console.log('Final Telemetry GPU:', tel?.gpuTiming, 'sourceTris:', tel?.sourceTriangles);

  await browser.close();
  server.close();
  if (errors.length > 0 || valErrs.length > 0) process.exit(1);
}

run().catch((err) => {
  console.error(err);
  process.exit(1);
});
