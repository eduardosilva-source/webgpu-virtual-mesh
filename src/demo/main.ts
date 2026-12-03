import type { CameraPose } from '../engine/math.ts';
import { VirtualMeshRenderer, type VisMode } from '../engine/renderer.ts';
import type { VgmCatalogEntry } from '../engine/vgm-format.ts';
import type { WorldCameraMode } from '../world/car.ts';

interface CameraPreset {
  name: string;
  pose?: CameraPose;
  trackS?: number; // For Solaris Coast: teleport car right to this scenic track sector!
  camMode?: WorldCameraMode;
  canyonBookmarkId?: string;
}

const ASSET_PRESETS: Record<string, CameraPreset[]> = {
  sanctum_canyon: [
    { name: 'Sunlit Sanctum', canyonBookmarkId: 'sanctum' },
    { name: 'Statue Macro', canyonBookmarkId: 'statue_closeup' },
    { name: 'Canyon Gate', canyonBookmarkId: 'canyon_gate' },
    { name: 'Sun Valley', canyonBookmarkId: 'valley_aerial' },
  ],
  big_sur_pch: [
    { name: 'Bixby Bridge', trackS: 685, camMode: 'chase' },
    { name: 'Hurricane Point', trackS: 1420, camMode: 'chase' },
    { name: 'Old Coast Ridge', trackS: 3850, camMode: 'chase' },
    {
      name: 'Big Sur Aerial',
      pose: { distance: 860, azimuth: -1.18, elevation: 0.44, target: [-340, 65, -80], fovYDeg: 52 },
    },
  ],
  solaris_circuit: [
    { name: 'Coastal Start', trackS: 32, camMode: 'chase' },
    { name: 'Red-Rock Canyon', trackS: 920, camMode: 'chase' },
    { name: 'Alpine Summit', trackS: 1620, camMode: 'chase' },
    {
      name: 'Island Aerial',
      pose: { distance: 660, azimuth: 0.78, elevation: 0.48, target: [-25, 35, -15], fovYDeg: 52 },
    },
  ],
  basalt_citadel: [
    {
      name: 'Hero Overview',
      pose: { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
    },
    {
      name: 'Spire Close-Up',
      pose: { distance: 4.5, azimuth: 0.58, elevation: 0.22, target: [0.0, 3.85, 0.0] },
    },
    {
      name: 'Terrace Grazing',
      pose: { distance: 6.2, azimuth: 2.15, elevation: 0.16, target: [-0.6, 1.4, 0.4] },
    },
    {
      name: 'Micro-Relief',
      pose: { distance: 2.5, azimuth: -0.78, elevation: 0.24, target: [-2.2, 1.05, 2.1] },
    },
  ],
  obsidian_reliquary: [
    {
      name: 'Hero Overview',
      pose: { distance: 10.6, azimuth: 0.65, elevation: 0.50, target: [0, 0.0, 0] },
    },
    {
      name: 'Filigree Macro',
      pose: { distance: 2.6, azimuth: 0.65, elevation: 0.24, target: [2.45, 0.05, 2.2] },
    },
    {
      name: 'Archway Occlusion',
      pose: { distance: 7.4, azimuth: 1.45, elevation: 0.12, target: [0.0, 0.0, 0.0] },
    },
    {
      name: 'Braided Crest',
      pose: { distance: 4.4, azimuth: -1.15, elevation: 0.58, target: [-2.1, 0.15, 1.6] },
    },
  ],
};

function fmtCount(n: number): string {
  if (n >= 1e6) return `${(n / 1e6).toFixed(2)}M`;
  if (n >= 1e3) return `${(n / 1e3).toFixed(1)}K`;
  return String(Math.round(n));
}

function fmtBytes(b: number): string {
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(1)} MB`;
  if (b >= 1024) return `${(b / 1024).toFixed(1)} KB`;
  return `${Math.round(b)} B`;
}

// Accurate PSNR + MAE + Interior Crack calculation for live interactive Full-Fidelity Comparison
function computeQuickDiffMetrics(
  virt: Uint8Array,
  ref: Uint8Array,
  width: number,
  height: number
): { psnr: number; mae: number; interiorCrackPx: number } {
  let mseSum = 0;
  let absSum = 0;
  let interiorCrackPx = 0;
  const nPx = width * height;
  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const i = (y * width + x) * 4;
      const dr = virt[i] - ref[i];
      const dg = virt[i + 1] - ref[i + 1];
      const db = virt[i + 2] - ref[i + 2];
      mseSum += dr * dr + dg * dg + db * db;
      absSum += Math.abs(dr) + Math.abs(dg) + Math.abs(db);
      if (ref[i + 3] > 127 && virt[i + 3] <= 127 && x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
        let allNbrInRef = true;
        for (let dy = -1; dy <= 1 && allNbrInRef; dy++) {
          for (let dx = -1; dx <= 1; dx++) {
            if (ref[((y + dy) * width + (x + dx)) * 4 + 3] <= 127) {
              allNbrInRef = false;
              break;
            }
          }
        }
        if (allNbrInRef) interiorCrackPx++;
      }
    }
  }
  const mse = mseSum / Math.max(1, nPx * 3);
  const psnr = mse <= 1e-9 ? 99.0 : 10 * Math.log10((255 * 255) / mse);
  const mae = absSum / Math.max(1, nPx * 3);
  return { psnr, mae, interiorCrackPx };
}

async function bootstrap() {
  const canvas = document.getElementById('gpu-canvas') as HTMLCanvasElement;
  const errorBanner = document.getElementById('error-banner') as HTMLDivElement;

  const renderer = new VirtualMeshRenderer(canvas);

  const showError = (msg: string) => {
    errorBanner.textContent = msg;
    errorBanner.classList.remove('hidden');
  };

  try {
    await renderer.init();
  } catch (err) {
    showError(`WebGPU initialization failed: ${err instanceof Error ? err.message : String(err)}`);
    return;
  }

  const gpuBadge = document.getElementById('gpu-badge') as HTMLSpanElement;
  gpuBadge.textContent =
    renderer.adapterVendor !== 'unknown'
      ? `WebGPU · ${renderer.adapterVendor.toUpperCase()} ${renderer.adapterArch}`
      : 'WebGPU';

  const urlParams = new URLSearchParams(window.location.search);
  const benchMode = urlParams.get('bench') === '1';

  const resizeCanvas = () => {
    const dpr = benchMode ? 1 : Math.min(window.devicePixelRatio || 1, 2);
    const w = Math.max(1, Math.floor(window.innerWidth * dpr));
    const h = Math.max(1, Math.floor(window.innerHeight * dpr));
    if (canvas.width !== w || canvas.height !== h) {
      canvas.width = w;
      canvas.height = h;
    }
  };
  resizeCanvas();
  window.addEventListener('resize', resizeCanvas);

  // Fetch asset catalog from streaming server
  const catalogResp = await fetch('/api/assets');
  const catalog: VgmCatalogEntry[] = await catalogResp.json();
  if (catalog.length === 0) {
    showError('No compiled .vgm assets found in assets/. Run `npm run build:assets` first.');
    return;
  }

  // UI elements
  const selAsset = document.getElementById('sel-asset') as HTMLSelectElement;
  const assetSubtitle = document.getElementById('asset-subtitle') as HTMLParagraphElement;
  const presetsWrap = document.getElementById('camera-presets') as HTMLDivElement;
  const orbitBtnWrap = document.getElementById('orbit-btn-wrap') as HTMLDivElement;
  const visPills = document.getElementById('vis-pills') as HTMLDivElement;
  const btnVis0 = document.getElementById('btn-vis-0') as HTMLButtonElement;
  const lodLegend = document.getElementById('lod-legend') as HTMLDivElement;
  const hintLine = document.getElementById('hint-line') as HTMLDivElement;
  const rngThresh = document.getElementById('rng-thresh') as HTMLInputElement;
  const valThresh = document.getElementById('val-thresh') as HTMLSpanElement;
  const rngBudget = document.getElementById('rng-budget') as HTMLInputElement;
  const valBudget = document.getElementById('val-budget') as HTMLSpanElement;
  const chkFreeze = document.getElementById('chk-freeze') as HTMLInputElement;
  const chkFrustum = document.getElementById('chk-frustum') as HTMLInputElement;
  const chkBackface = document.getElementById('chk-backface') as HTMLInputElement;
  const chkHiz = document.getElementById('chk-hiz') as HTMLInputElement;
  const selTransport = document.getElementById('sel-transport') as HTMLSelectElement;
  const selThrottle = document.getElementById('sel-throttle') as HTMLSelectElement;
  const btnOrbit = document.getElementById('btn-orbit') as HTMLButtonElement;
  const btnFlush = document.getElementById('btn-flush') as HTMLButtonElement;
  const btnCompare = document.getElementById('btn-compare') as HTMLButtonElement;
  const btnCollapse = document.getElementById('btn-collapse') as HTMLButtonElement;
  const controlPanel = document.getElementById('control-panel') as HTMLElement;
  const panelHeader = controlPanel.querySelector('.panel-header') as HTMLDivElement;
  const panelBody = document.getElementById('panel-body') as HTMLDivElement;

  // Canyon Sanctum Cinema HUD & Racing HUD & Freeze Banner elements
  const canyonHud = document.getElementById('canyon-hud') as HTMLDivElement;
  const canyonBookmarks = document.getElementById('canyon-bookmarks') as HTMLDivElement;
  const btnCanyonTour = document.getElementById('btn-canyon-tour') as HTMLButtonElement;
  const btnCanyonFreeze = document.getElementById('btn-canyon-freeze') as HTMLButtonElement;
  const racingHud = document.getElementById('racing-hud') as HTMLDivElement;
  const freezeBanner = document.getElementById('freeze-banner') as HTMLDivElement;
  const freezeCopy = document.getElementById('freeze-copy') as HTMLDivElement;
  const btnResumeDrive = document.getElementById('btn-resume-drive') as HTMLButtonElement;
  const btnFreezeFly = document.getElementById('btn-freeze-fly') as HTMLButtonElement;
  const worldCamPills = document.getElementById('world-cam-pills') as HTMLDivElement;
  const btnToggleAi = document.getElementById('btn-toggle-ai') as HTMLButtonElement;
  const elCarSpeed = document.getElementById('car-speed') as HTMLSpanElement;
  const elCarGear = document.getElementById('car-gear') as HTMLSpanElement;
  const elCarRpm = document.getElementById('car-rpm') as HTMLDivElement;
  const elCarSector = document.getElementById('car-sector') as HTMLSpanElement;
  const elCarLap = document.getElementById('car-lap') as HTMLSpanElement;
  const elDrivePill = document.getElementById('drive-mode-pill') as HTMLSpanElement;

  // Comparison overlay elements
  const compareOverlay = document.getElementById('compare-overlay') as HTMLDivElement;
  const compareRefCanvas = document.getElementById('compare-ref-canvas') as HTMLCanvasElement;
  const compareDivider = document.getElementById('compare-divider') as HTMLDivElement;
  const compareMetricsPill = document.getElementById('compare-metrics-pill') as HTMLDivElement;

  let compareActive = false;
  let splitRatio = 0.5;
  let autoOrbit = false;
  let currentAssetEntry: VgmCatalogEntry = catalog[0];
  let preFreezeVisMode: VisMode = 0;

  const setPanelCollapsed = (collapsed: boolean) => {
    panelBody.classList.toggle('hidden', collapsed);
    btnCollapse.textContent = collapsed ? '+' : '−';
  };

  const syncWorldCamButtons = () => {
    for (const btn of worldCamPills.querySelectorAll('button[data-cam]')) {
      btn.classList.toggle('active', (btn as HTMLButtonElement).dataset.cam === renderer.worldCameraMode);
    }
  };

  const setVisMode = (mode: VisMode) => {
    renderer.settings.visMode = mode;
    for (const btn of visPills.querySelectorAll('button')) {
      btn.classList.toggle('active', Number(btn.dataset.vis) === mode);
    }
    lodLegend.classList.toggle('hidden', mode !== 2);
  };

  const syncCanyonBookmarkButtons = () => {
    const activeBm = renderer.canyon?.activeBookmarkId ?? 'sanctum';
    const tourOn = Boolean(renderer.canyon?.tourActive);
    for (const btn of canyonBookmarks.querySelectorAll('button[data-bm]')) {
      btn.classList.toggle('active', !tourOn && (btn as HTMLButtonElement).dataset.bm === activeBm);
    }
    btnCanyonTour.classList.toggle('active', tourOn);
    btnCanyonTour.textContent = tourOn ? '❚❚ Pause Tour' : '▶ Guided Tour';
  };

  const syncFreezeUi = (frozen: boolean) => {
    chkFreeze.checked = frozen;
    btnFreezeFly.classList.toggle('active', frozen);
    btnFreezeFly.textContent = frozen
      ? '▶ Resume Driving Behind the Wheel (F)'
      : "⚡ Freeze & Fly Up — See What's Loaded (F)";
    btnCanyonFreeze.classList.toggle('active', frozen);
    btnCanyonFreeze.textContent = frozen
      ? '▶ Return to Sanctum View (F)'
      : '⚡ Freeze Camera & Inspect Cut (F)';
    if (renderer.isCanyonSanctum) {
      freezeCopy.innerHTML =
        '<strong>FROZEN SANCTUM CAMERA CUT</strong> — Everything outside the cyan cone was <b>culled live on the GPU</b> from 108M+ virtualized triangles. Drag to orbit!';
      btnResumeDrive.textContent = 'Resume View (F)';
    } else {
      freezeCopy.innerHTML =
        '<strong>FROZEN WINDSHIELD VIEW</strong> — Everything outside the cyan cone or hidden behind coastal cliffs was <b>culled live on the GPU</b>. Drag to orbit!';
      btnResumeDrive.textContent = 'Resume Driving (F)';
    }
    freezeBanner.classList.toggle('hidden', !(frozen && (renderer.isOpenWorld || renderer.isCanyonSanctum)));
    syncWorldCamButtons();
    syncCanyonBookmarkButtons();
  };

  const toggleFreezeAndFlyUp = (forceState?: boolean) => {
    const next = forceState !== undefined ? forceState : !renderer.settings.freezeLodCamera;
    if (renderer.isOpenWorld || renderer.isCanyonSanctum) {
      if (next) {
        preFreezeVisMode = renderer.settings.visMode;
        renderer.triggerFreezeAndFlyUp(true);
        // Automatically switch to Micro-LOD Cluster mosaic when flying up from normal view so the
        // loaded frustum wedge + LOD granularity immediately blows visitors' minds!
        if (preFreezeVisMode === 0) {
          setVisMode(1);
        }
      } else {
        renderer.triggerFreezeAndFlyUp(false);
        setVisMode(preFreezeVisMode);
      }
    } else {
      renderer.setFreezeLodCamera(next);
    }
    syncFreezeUi(renderer.settings.freezeLodCamera);
  };

  const closeCompare = () => {
    compareActive = false;
    compareOverlay.classList.add('hidden');
    btnCompare.classList.remove('active');
    btnCompare.textContent = 'Compare vs Full-Fidelity Ref';
    renderer.releaseGroundTruthReference();
  };

  for (const item of catalog) {
    const opt = document.createElement('option');
    opt.value = item.id;
    opt.textContent = `${item.title} (${fmtCount(item.sourceTriangleCount)} tris)`;
    selAsset.appendChild(opt);
  }

  const populatePresets = (assetId: string, entry: VgmCatalogEntry) => {
    presetsWrap.innerHTML = '';
    const presets = ASSET_PRESETS[assetId] ?? [{ name: 'Overview', pose: entry.defaultCamera }];
    for (const p of presets) {
      const b = document.createElement('button');
      b.textContent = p.name;
      b.addEventListener('click', () => {
        if (compareActive) closeCompare();
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        autoOrbit = false;
        btnOrbit.classList.remove('active');
        if (p.canyonBookmarkId && renderer.canyon) {
          renderer.canyon.applyBookmark(p.canyonBookmarkId, renderer.camera, false);
          syncCanyonBookmarkButtons();
        } else if (p.trackS !== undefined && renderer.car) {
          renderer.car.setTrackLocation(p.trackS, 54.0);
          renderer.setWorldCameraMode(p.camMode ?? 'chase');
          syncWorldCamButtons();
        } else if (p.pose) {
          renderer.setWorldCameraMode('orbit');
          renderer.camera.animateToPose(p.pose);
          syncWorldCamButtons();
        }
      });
      presetsWrap.appendChild(b);
    }
  };

  const selectAsset = async (assetId: string, explicitPose?: CameraPose) => {
    if (compareActive) closeCompare();
    const entry = catalog.find((c) => c.id === assetId) ?? catalog[0];
    currentAssetEntry = entry;
    selAsset.value = entry.id;
    assetSubtitle.textContent = entry.subtitle;
    populatePresets(entry.id, entry);

    // Choose balanced pool budgets per showcase (56 MB for 13-asset 108M-tri Canyon, 32 MB for open worlds, 24 MB studio)
    const isCanyonAsset = entry.id === 'sanctum_canyon';
    const isWorldAsset = entry.id === 'big_sur_pch' || entry.id === 'solaris_circuit';
    if (!benchMode) {
      const targetMB = isCanyonAsset ? 56 : isWorldAsset ? 32 : 24;
      renderer.settings.memoryBudgetMB = targetMB;
      rngBudget.value = String(targetMB);
      valBudget.textContent = `${targetMB} MB`;
    }

    const defaultPose =
      explicitPose ??
      (isCanyonAsset || (isWorldAsset && !benchMode)
        ? undefined
        : ASSET_PRESETS[entry.id]?.[0]?.pose ?? entry.defaultCamera);
    await renderer.loadAsset(entry.id, defaultPose);

    const isCanyon = renderer.isCanyonSanctum;
    const openWorld = renderer.isOpenWorld;
    canyonHud.classList.toggle('hidden', !isCanyon);
    racingHud.classList.toggle('hidden', !openWorld);
    orbitBtnWrap.classList.toggle('hidden', openWorld || isCanyon);
    btnCompare.classList.toggle('hidden', isCanyon);
    controlPanel.classList.toggle('full-height', !openWorld && !isCanyon);
    btnVis0.textContent = isCanyon
      ? '1 · Sun Canyon'
      : openWorld
      ? '1 · Racing World'
      : '1 · Studio PBR';
    hintLine.innerHTML = isCanyon
      ? 'Drag: Orbit · <code>W A S D</code> + <code>Q E</code>: Fly · <code>Shift</code> Fast · <code>F</code> Freeze &amp; Inspect Cut · <code>1–6</code> X-Ray'
      : openWorld
      ? '<code>W A S D</code> / Arrows: Drive · <code>Shift</code> Nitro · <code>Space</code> Drift · <code>F</code> Freeze &amp; Fly Up · <code>1–6</code> X-Ray'
      : 'Drag: Orbit · Shift+Drag / Right-Drag: Pan · Scroll: Zoom · <code>F</code> Freeze LOD · <code>Space</code> Auto-Orbit';

    // Keep hero showcases clean and full-bleed on load; open Inspector automatically on studio sculpts
    if (!benchMode) {
      setPanelCollapsed(openWorld || isCanyon);
    }
    syncFreezeUi(false);
    syncWorldCamButtons();
    syncCanyonBookmarkButtons();
  };

  const initialAsset = urlParams.get('asset') || catalog[0].id;
  await selectAsset(initialAsset);

  // Wire UI controls
  selAsset.addEventListener('change', () => {
    void selectAsset(selAsset.value);
  });

  visPills.addEventListener('click', (ev) => {
    const target = (ev.target as HTMLElement).closest('button');
    if (!target) return;
    setVisMode(Number(target.dataset.vis) as VisMode);
  });

  worldCamPills.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest('button[data-cam]') as HTMLButtonElement | null;
    if (!btn) return;
    const mode = btn.dataset.cam as WorldCameraMode;
    if (mode !== 'orbit' && renderer.settings.freezeLodCamera) {
      toggleFreezeAndFlyUp(false);
    }
    renderer.setWorldCameraMode(mode);
    syncWorldCamButtons();
  });

  btnToggleAi.addEventListener('click', () => {
    if (!renderer.car) return;
    renderer.car.aiDriven = !renderer.car.aiDriven;
    if (renderer.car.aiDriven && renderer.worldCameraMode === 'orbit' && !renderer.settings.freezeLodCamera) {
      renderer.setWorldCameraMode('chase');
      syncWorldCamButtons();
    }
  });

  canyonBookmarks.addEventListener('click', (ev) => {
    const btn = (ev.target as HTMLElement).closest('button[data-bm]') as HTMLButtonElement | null;
    if (!btn || !renderer.canyon) return;
    if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
    renderer.canyon.applyBookmark(btn.dataset.bm!, renderer.camera, false);
    syncCanyonBookmarkButtons();
  });

  btnCanyonTour.addEventListener('click', () => {
    if (!renderer.canyon) return;
    if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
    renderer.canyon.tourActive = !renderer.canyon.tourActive;
    if (!renderer.canyon.tourActive) {
      renderer.camera.clearDirectLookAt();
    }
    syncCanyonBookmarkButtons();
  });

  btnCanyonFreeze.addEventListener('click', () => {
    toggleFreezeAndFlyUp();
  });

  btnFreezeFly.addEventListener('click', () => {
    toggleFreezeAndFlyUp();
  });
  btnResumeDrive.addEventListener('click', () => {
    toggleFreezeAndFlyUp(false);
  });

  rngThresh.addEventListener('input', () => {
    const v = Number(rngThresh.value);
    renderer.settings.errorThresholdPx = v;
    valThresh.textContent = `${v.toFixed(2)} px`;
  });

  rngBudget.addEventListener('input', () => {
    valBudget.textContent = `${Number(rngBudget.value)} MB`;
  });
  rngBudget.addEventListener('change', () => {
    renderer.rebuildPool(Number(rngBudget.value));
  });

  chkFreeze.addEventListener('change', () => {
    toggleFreezeAndFlyUp(chkFreeze.checked);
  });
  chkFrustum.addEventListener('change', () => {
    renderer.settings.enableFrustumCulling = chkFrustum.checked;
  });
  chkBackface.addEventListener('change', () => {
    renderer.settings.enableBackfaceCulling = chkBackface.checked;
  });
  chkHiz.addEventListener('change', () => {
    renderer.settings.enableOcclusionCulling = chkHiz.checked;
    renderer.invalidateHiZ();
  });

  selTransport.addEventListener('change', () => {
    renderer.settings.transportMode = selTransport.value as 'coalesced' | 'range';
  });

  selThrottle.addEventListener('change', () => {
    if (selThrottle.value === '4g') {
      renderer.settings.netSim = { delayMs: 35, kbps: 25000 };
    } else if (selThrottle.value === '3g') {
      renderer.settings.netSim = { delayMs: 120, kbps: 3000 };
    } else {
      renderer.settings.netSim = { delayMs: 0, kbps: 0 };
    }
  });

  btnOrbit.addEventListener('click', () => {
    autoOrbit = !autoOrbit;
    btnOrbit.classList.toggle('active', autoOrbit);
    if (autoOrbit && compareActive) closeCompare();
  });

  btnFlush.addEventListener('click', () => {
    if (renderer.isCanyonSanctum && renderer.canyon) {
      renderer.canyon.resetPoolsToRoot();
    } else {
      renderer.streaming?.resetCountersAndAbort();
      renderer.pool?.resetToRootOnly();
    }
  });

  panelHeader.addEventListener('click', () => {
    setPanelCollapsed(!panelBody.classList.contains('hidden'));
  });

  btnCompare.addEventListener('click', async () => {
    if (compareActive) {
      closeCompare();
      return;
    }
    autoOrbit = false;
    btnOrbit.classList.remove('active');
    btnCompare.textContent = 'Rendering Full-Fidelity Ref...';
    btnCompare.disabled = true;
    try {
      const w = canvas.width;
      const h = canvas.height;
      const virt = await renderer.captureOffscreenFrame(w, h, false);
      const ref = await renderer.captureOffscreenFrame(w, h, true);
      const diff = computeQuickDiffMetrics(virt.rgba, ref.rgba, w, h);

      compareRefCanvas.width = w;
      compareRefCanvas.height = h;
      const ctx2d = compareRefCanvas.getContext('2d')!;
      const rgbaCopy = new Uint8ClampedArray(ref.rgba.byteLength);
      rgbaCopy.set(ref.rgba);
      const imgData = new ImageData(rgbaCopy, w, h);
      ctx2d.putImageData(imgData, 0, 0);

      splitRatio = 0.5;
      compareRefCanvas.style.clipPath = `inset(0 0 0 ${splitRatio * 100}%)`;
      compareDivider.style.left = `${splitRatio * 100}%`;
      compareMetricsPill.textContent =
        `PSNR ${diff.psnr.toFixed(2)} dB · MAE ${diff.mae.toFixed(2)}/255 · Interior Cracks ${diff.interiorCrackPx} px · ` +
        `Virt ${fmtCount(virt.gpuStats.visibleTriangles)} vs Ref ${fmtCount(ref.gpuStats.visibleTriangles)} tris`;

      compareOverlay.classList.remove('hidden');
      compareActive = true;
      btnCompare.classList.add('active');
      btnCompare.textContent = 'Exit Reference Compare';
    } catch (err) {
      console.error('Compare error:', err);
      btnCompare.textContent = 'Compare Failed (Retry)';
    } finally {
      btnCompare.disabled = false;
    }
  });

  // Draggable split-screen divider
  let draggingDivider = false;
  compareDivider.addEventListener('pointerdown', (ev) => {
    draggingDivider = true;
    compareDivider.setPointerCapture(ev.pointerId);
    ev.stopPropagation();
  });
  window.addEventListener('pointermove', (ev) => {
    if (!draggingDivider) return;
    splitRatio = Math.max(0.05, Math.min(0.95, ev.clientX / window.innerWidth));
    compareRefCanvas.style.clipPath = `inset(0 0 0 ${splitRatio * 100}%)`;
    compareDivider.style.left = `${splitRatio * 100}%`;
  });
  window.addEventListener('pointerup', () => {
    draggingDivider = false;
  });

  // Mouse / Wheel Orbit & Pan interactions (automatically switches to Free Orbit if dragged in Open World!)
  let dragMode: 'none' | 'orbit' | 'pan' = 'none';
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (ev) => {
    if (compareActive) closeCompare();
    autoOrbit = false;
    btnOrbit.classList.remove('active');
    if (renderer.isCanyonSanctum && renderer.canyon && renderer.canyon.tourActive) {
      renderer.canyon.tourActive = false;
      renderer.camera.clearDirectLookAt();
      syncCanyonBookmarkButtons();
    }
    if (renderer.isOpenWorld && renderer.worldCameraMode !== 'orbit') {
      renderer.setWorldCameraMode('orbit');
      syncWorldCamButtons();
    }
    dragMode = ev.button === 2 || ev.shiftKey ? 'pan' : 'orbit';
    lastX = ev.clientX;
    lastY = ev.clientY;
    canvas.setPointerCapture(ev.pointerId);
  });
  canvas.addEventListener('pointermove', (ev) => {
    if (dragMode === 'none') return;
    const dx = ev.clientX - lastX;
    const dy = ev.clientY - lastY;
    lastX = ev.clientX;
    lastY = ev.clientY;
    if (dragMode === 'orbit') {
      renderer.camera.orbitDelta(-dx * 0.0062, dy * 0.0052);
    } else {
      renderer.camera.panDelta(dx, dy);
    }
  });
  canvas.addEventListener('pointerup', () => {
    dragMode = 'none';
  });
  canvas.addEventListener(
    'wheel',
    (ev) => {
      ev.preventDefault();
      if (compareActive) closeCompare();
      if (renderer.isCanyonSanctum && renderer.canyon && renderer.canyon.tourActive) {
        renderer.canyon.tourActive = false;
        renderer.camera.clearDirectLookAt();
        syncCanyonBookmarkButtons();
      }
      if (renderer.isOpenWorld && renderer.worldCameraMode !== 'orbit') {
        renderer.setWorldCameraMode('orbit');
        syncWorldCamButtons();
      }
      const factor = Math.exp(ev.deltaY * 0.0012);
      renderer.camera.zoomFactor(factor);
    },
    { passive: false }
  );

  // Keyboard controls: WASD / Arrows driving + X-Ray lenses 1-6 + F Freeze & Fly Up + C Cycle Cam!
  const updateKeyInput = (code: string, down: boolean): boolean => {
    switch (code) {
      case 'KeyW':
      case 'ArrowUp':
        renderer.setDriveInputs({ throttle: down });
        return true;
      case 'KeyS':
      case 'ArrowDown':
        renderer.setDriveInputs({ brake: down });
        return true;
      case 'KeyA':
      case 'ArrowLeft':
        renderer.setDriveInputs({ left: down });
        return true;
      case 'KeyD':
      case 'ArrowRight':
        renderer.setDriveInputs({ right: down });
        return true;
      case 'ShiftLeft':
      case 'ShiftRight':
        renderer.setDriveInputs({ boost: down });
        return true;
      case 'Space':
        if (renderer.isOpenWorld) {
          renderer.setDriveInputs({ drift: down });
          return true;
        }
        return false;
      default:
        return false;
    }
  };

  const updateFreeFlyInput = (code: string, down: boolean): boolean => {
    switch (code) {
      case 'KeyW':
      case 'ArrowUp':
        renderer.setFreeFlyInputs({ fwd: down });
        return true;
      case 'KeyS':
      case 'ArrowDown':
        renderer.setFreeFlyInputs({ back: down });
        return true;
      case 'KeyA':
      case 'ArrowLeft':
        renderer.setFreeFlyInputs({ left: down });
        return true;
      case 'KeyD':
      case 'ArrowRight':
        renderer.setFreeFlyInputs({ right: down });
        return true;
      case 'KeyE':
        renderer.setFreeFlyInputs({ up: down });
        return true;
      case 'KeyQ':
        renderer.setFreeFlyInputs({ down: down });
        return true;
      case 'ShiftLeft':
      case 'ShiftRight':
        renderer.setFreeFlyInputs({ fast: down });
        return true;
      default:
        return false;
    }
  };

  window.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;

    if (renderer.isCanyonSanctum && updateFreeFlyInput(ev.code, true)) {
      ev.preventDefault();
      if (renderer.canyon?.tourActive) {
        renderer.canyon.tourActive = false;
        renderer.camera.clearDirectLookAt();
        syncCanyonBookmarkButtons();
      }
      return;
    }

    if (renderer.isOpenWorld && updateKeyInput(ev.code, true)) {
      ev.preventDefault();
      if (renderer.settings.freezeLodCamera) {
        toggleFreezeAndFlyUp(false);
      }
      if (renderer.worldCameraMode === 'orbit') {
        renderer.setWorldCameraMode('chase');
        syncWorldCamButtons();
      }
      return;
    }

    if (ev.key >= '1' && ev.key <= '6') {
      setVisMode((Number(ev.key) - 1) as VisMode);
    } else if (ev.key === 'f' || ev.key === 'F') {
      toggleFreezeAndFlyUp();
    } else if (ev.key === 'c' || ev.key === 'C') {
      if (renderer.isOpenWorld) {
        const order: WorldCameraMode[] = ['chase', 'hood', 'helicopter', 'orbit'];
        const next = order[(order.indexOf(renderer.worldCameraMode) + 1) % order.length];
        if (next !== 'orbit' && renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        renderer.setWorldCameraMode(next);
        syncWorldCamButtons();
      }
    } else if (ev.key === ' ' && !renderer.isOpenWorld) {
      ev.preventDefault();
      autoOrbit = !autoOrbit;
      btnOrbit.classList.toggle('active', autoOrbit);
    } else if (ev.key === 'r' || ev.key === 'R') {
      if (renderer.isOpenWorld && renderer.car) {
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        renderer.car.resetToStart(true);
        renderer.setWorldCameraMode('chase');
        syncWorldCamButtons();
      } else {
        const pose = ASSET_PRESETS[currentAssetEntry.id]?.[0]?.pose ?? currentAssetEntry.defaultCamera;
        renderer.camera.animateToPose(pose);
      }
    }
  });

  window.addEventListener('keyup', (ev) => {
    if (renderer.isCanyonSanctum) {
      updateFreeFlyInput(ev.code, false);
    }
    if (renderer.isOpenWorld) {
      updateKeyInput(ev.code, false);
    }
  });

  window.addEventListener('blur', () => {
    renderer.setFreeFlyInputs({
      fwd: false,
      back: false,
      left: false,
      right: false,
      up: false,
      down: false,
      fast: false,
    });
    renderer.setDriveInputs({
      throttle: false,
      brake: false,
      left: false,
      right: false,
      boost: false,
      drift: false,
    });
  });

  // Live HUD update loop (throttled DOM updates to ~15 Hz so DOM never impacts frame time!)
  const elTris = document.getElementById('m-tris') as HTMLDivElement;
  const elTrisSub = document.getElementById('m-tris-sub') as HTMLDivElement;
  const barTris = document.getElementById('bar-tris') as HTMLDivElement;
  const elVram = document.getElementById('m-vram') as HTMLDivElement;
  const elVramSub = document.getElementById('m-vram-sub') as HTMLDivElement;
  const barVram = document.getElementById('bar-vram') as HTMLDivElement;
  const elGpu = document.getElementById('m-gpu') as HTMLDivElement;
  const elGpuSub = document.getElementById('m-gpu-sub') as HTMLDivElement;
  const elStream = document.getElementById('m-stream') as HTMLDivElement;
  const elStreamSub = document.getElementById('m-stream-sub') as HTMLDivElement;

  let lastHudUpdate = 0;
  let lastRafTime = performance.now();

  const tick = (now: number) => {
    const dt = (now - lastRafTime) * 0.001;
    lastRafTime = now;

    if (autoOrbit && !benchMode && !renderer.isOpenWorld) {
      renderer.camera.orbitDelta(dt * 0.28, 0);
    }

    if (!benchMode) {
      renderer.renderFrame(false);
    }

    if (now - lastHudUpdate > 75) {
      lastHudUpdate = now;
      const t = renderer.getTelemetry();
      if (t) {
        const triPct = (t.gpuStats.visibleTriangles / Math.max(1, t.sourceTriangles)) * 100;
        const skippedPct = Math.max(0, 100 - triPct);
        elTris.textContent = `${fmtCount(t.gpuStats.visibleTriangles)} / ${fmtCount(t.sourceTriangles)}`;
        elTrisSub.textContent = renderer.isCanyonSanctum
          ? `${skippedPct.toFixed(2)}% culled live · ${fmtCount(t.gpuStats.visibleClusters)} meshlets`
          : renderer.isOpenWorld
          ? `${skippedPct.toFixed(1)}% culled live · ${fmtCount(t.gpuStats.occludedCulled)} Hi-Z`
          : `${triPct.toFixed(1)}% · ${fmtCount(t.gpuStats.visibleClusters)} cl · ${fmtCount(t.gpuStats.occludedCulled)} Hi-Z`;
        barTris.style.width = `${Math.min(100, triPct * (renderer.isCanyonSanctum ? 40 : renderer.isOpenWorld ? 6 : 3))}%`;

        const poolPct = (t.pool.residentPages / Math.max(1, t.pool.maxSlots)) * 100;
        const fullUncompMB = (t.sourceTriangles * 36) / (1024 * 1024);
        elVram.textContent = `${fmtBytes(t.pool.residentGeometryBytes)} / ${fmtBytes(t.pool.poolAllocatedBytes)}`;
        elVramSub.textContent = renderer.isCanyonSanctum
          ? `vs ~${(fullUncompMB / 1024).toFixed(1)} GB uncompressed · ${t.pool.totalEvictions} evicted`
          : renderer.isOpenWorld
          ? `vs ~${Math.round(fullUncompMB)} MB full · ${t.pool.totalEvictions} evicted`
          : `${t.pool.residentPages}/${t.pool.totalPages} pages · ${t.pool.totalEvictions} evicted`;
        barVram.style.width = `${Math.min(100, poolPct)}%`;

        const gpuStr = t.gpuTiming.supported
          ? `${t.gpuTiming.totalGpuMs.toFixed(2)} ms GPU`
          : `${t.frameTimeMs.toFixed(1)} ms`;
        elGpu.textContent = `${gpuStr} · ${Math.round(t.fps)} FPS`;
        elGpuSub.textContent = t.gpuTiming.supported
          ? renderer.isCanyonSanctum
            ? `cull ${t.gpuTiming.cullMs.toFixed(2)}ms · GTAO ${t.gpuTiming.hizMs.toFixed(2)}ms · draw ${t.gpuTiming.renderMs.toFixed(2)}ms`
            : `cull ${t.gpuTiming.cullMs.toFixed(2)}ms · draw ${t.gpuTiming.renderMs.toFixed(2)}ms · CPU ${t.cpuEncodeMs.toFixed(2)}ms`
          : `CPU encode ${t.cpuEncodeMs.toFixed(2)}ms · ${t.validationErrorCount} errs`;

        const status = t.streaming.isConverged
          ? 'Converged'
          : `${t.streaming.inFlightPages} in-flight`;
        elStream.textContent = `${fmtBytes(t.streaming.totalWireBytes)} · ${status}`;
        elStreamSub.textContent = renderer.isCanyonSanctum || renderer.isOpenWorld
          ? `of ${fmtBytes(currentAssetEntry.fileSizeBytes)} world · ${t.validationErrorCount} GPU errs`
          : `CPU→GPU ${fmtBytes(t.steadyStateBytesPerFrame)}/f · ${t.validationErrorCount} errs`;
      }

      if (renderer.isOpenWorld && renderer.car) {
        const ct = renderer.car.getTelemetry();
        elCarSpeed.textContent = String(Math.round(ct.speedKmh));
        elCarGear.textContent = ct.boosting ? `G${ct.gear}⚡` : `G${ct.gear}`;
        elCarRpm.style.width = `${Math.round(ct.rpm01 * 100)}%`;
        elCarSector.textContent = ct.sectorName;
        elCarLap.textContent = `LAP ${ct.lapCount}`;
        elDrivePill.textContent = ct.aiDriven ? 'AI DEMO LAP' : 'YOU ARE DRIVING';
        elDrivePill.className = `drive-pill ${ct.aiDriven ? 'ai' : 'manual'}`;
        btnToggleAi.textContent = ct.aiDriven ? 'AI On' : 'Drive';
        btnToggleAi.classList.toggle('active', ct.aiDriven);
      }
    }

    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);

  // Expose deterministic automation API for Playwright benchmark & visual QA harness
  (window as unknown as Record<string, unknown>).__vgmBench = {
    renderer,
    catalog,
    presets: ASSET_PRESETS,
    async loadAsset(assetId: string, pose?: CameraPose) {
      await selectAsset(assetId, pose);
      if (pose) renderer.camera.setPoseImmediate(pose);
    },
    setCamera(pose: CameraPose) {
      renderer.setWorldCameraMode('orbit');
      renderer.camera.setPoseImmediate(pose);
      renderer.invalidateHiZ();
    },
    setCanyonBookmark(bookmarkId: string) {
      if (renderer.canyon) {
        if (renderer.settings.freezeLodCamera) toggleFreezeAndFlyUp(false);
        renderer.canyon.applyBookmark(bookmarkId, renderer.camera, true);
        syncCanyonBookmarkButtons();
      }
    },
    setCanyonLookAt(eye: [number, number, number], target: [number, number, number], fovYDeg = 48) {
      if (renderer.canyon) {
        renderer.canyon.setDirectCamera(renderer.camera, eye, target, fovYDeg);
        syncCanyonBookmarkButtons();
      }
    },
    setWorldCarLocation(sMeters: number, mode: WorldCameraMode = 'chase') {
      if (renderer.car) {
        renderer.car.setTrackLocation(sMeters, 58.0);
        renderer.setWorldCameraMode(mode);
        const cam = renderer.car.computeCamera(mode, 0.016);
        renderer.camera.setDirectLookAt(cam.eye, cam.target, cam.up, cam.fovYDeg);
        renderer.invalidateHiZ();
      }
    },
    triggerFreezeAndFlyUp(enable: boolean) {
      toggleFreezeAndFlyUp(enable);
    },
    setVisMode(mode: VisMode) {
      setVisMode(mode);
    },
    setSettings(partial: Partial<typeof renderer.settings>) {
      if (partial.memoryBudgetMB !== undefined && partial.memoryBudgetMB !== renderer.settings.memoryBudgetMB) {
        renderer.rebuildPool(partial.memoryBudgetMB);
      }
      Object.assign(renderer.settings, partial);
    },
    resetPoolToRoot() {
      renderer.streaming?.resetCountersAndAbort();
      renderer.pool?.resetToRootOnly();
      renderer.feedback?.clearLatest();
      renderer.invalidateHiZ();
    },
    stepFrame() {
      renderer.renderFrame(true);
    },
    async streamUntilConverged(maxFrames = 260, maxWaitMs = 15000) {
      const start = performance.now();
      const startFrameIdx = renderer.getTelemetry()?.frameIndex ?? 0;
      let frames = 0;
      let steadyZeroReqStreak = 0;
      while (frames < maxFrames && performance.now() - start < maxWaitMs) {
        renderer.renderFrame(true);
        frames++;
        await new Promise((r) => setTimeout(r, 8));
        if (renderer.isCanyonSanctum && renderer.canyon) {
          if (frames > 14 && renderer.canyon.isAllConverged()) {
            steadyZeroReqStreak++;
            if (steadyZeroReqStreak >= 4) break;
          } else {
            steadyZeroReqStreak = 0;
          }
          continue;
        }
        const fb = renderer.feedback?.getLatest();
        const t = renderer.getTelemetry();
        const idealConverged =
          fb &&
          fb.frameIndex > startFrameIdx + 2 &&
          t &&
          t.streaming.isConverged &&
          fb.stats.fallbackClusters === 0 &&
          fb.stats.requestedPages === 0;
        const budgetConverged =
          fb &&
          fb.frameIndex > startFrameIdx + 6 &&
          t &&
          t.streaming.isConverged &&
          t.pool.residentPages >= t.pool.maxSlots - 2;
        if (idealConverged || budgetConverged) {
          steadyZeroReqStreak++;
          if (steadyZeroReqStreak >= 4) break;
        } else {
          steadyZeroReqStreak = 0;
        }
      }
      return {
        elapsedMs: performance.now() - start,
        frames,
        converged: steadyZeroReqStreak >= 4,
        telemetry: renderer.getTelemetry(),
      };
    },
    async measureSteadyState(numFrames = 45) {
      const frameTimes: number[] = [];
      const cpuTimes: number[] = [];
      const uploadBytes: number[] = [];
      for (let i = 0; i < numFrames; i++) {
        const t0 = performance.now();
        renderer.renderFrame(true);
        const tCpu = performance.now() - t0;
        cpuTimes.push(tCpu);
        const tel = renderer.getTelemetry();
        if (tel) uploadBytes.push(tel.cpuToGpuBytesThisFrame);
        await renderer.device.queue.onSubmittedWorkDone();
        frameTimes.push(performance.now() - t0);
      }
      return {
        frameTimes,
        cpuTimes,
        uploadBytes,
        telemetry: renderer.getTelemetry(),
      };
    },
    async captureFrame(width: number, height: number, referenceMode: boolean) {
      const res = await renderer.captureOffscreenFrame(width, height, referenceMode);
      let bin = '';
      const chunk = 0x8000;
      for (let i = 0; i < res.rgba.length; i += chunk) {
        bin += String.fromCharCode(...res.rgba.subarray(i, i + chunk));
      }
      return {
        width,
        height,
        rgbaBase64: btoa(bin),
        gpuStats: res.gpuStats,
        cullMs: res.cullMs,
        hizMs: res.hizMs,
        renderMs: res.renderMs,
      };
    },
    releaseReference() {
      renderer.releaseGroundTruthReference();
    },
    getTelemetry() {
      return renderer.getTelemetry();
    },
    getValidationErrors() {
      return [...renderer.validationErrors];
    },
  };
}

void bootstrap();
