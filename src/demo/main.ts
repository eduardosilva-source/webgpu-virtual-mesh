import type { CameraPose } from '../engine/math.ts';
import { VirtualMeshRenderer, type VisMode } from '../engine/renderer.ts';
import type { VgmCatalogEntry } from '../engine/vgm-format.ts';

interface CameraPreset {
  name: string;
  pose: CameraPose;
}

const ASSET_PRESETS: Record<string, CameraPreset[]> = {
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
  if (b >= 1024 * 1024) return `${(b / (1024 * 1024)).toFixed(2)} MB`;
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

  // Resize canvas cleanly with capped DPR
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
  const visPills = document.getElementById('vis-pills') as HTMLDivElement;
  const lodLegend = document.getElementById('lod-legend') as HTMLDivElement;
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
  const panelBody = document.getElementById('panel-body') as HTMLDivElement;

  // Comparison overlay elements
  const compareOverlay = document.getElementById('compare-overlay') as HTMLDivElement;
  const compareRefCanvas = document.getElementById('compare-ref-canvas') as HTMLCanvasElement;
  const compareDivider = document.getElementById('compare-divider') as HTMLDivElement;
  const compareMetricsPill = document.getElementById('compare-metrics-pill') as HTMLDivElement;

  let compareActive = false;
  let splitRatio = 0.5;
  let autoOrbit = false;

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
    const presets = ASSET_PRESETS[assetId] ?? [
      { name: 'Overview', pose: entry.defaultCamera },
    ];
    for (const p of presets) {
      const b = document.createElement('button');
      b.textContent = p.name;
      b.addEventListener('click', () => {
        if (compareActive) closeCompare();
        autoOrbit = false;
        btnOrbit.classList.remove('active');
        renderer.camera.animateToPose(p.pose);
      });
      presetsWrap.appendChild(b);
    }
  };

  const selectAsset = async (assetId: string) => {
    if (compareActive) closeCompare();
    const entry = catalog.find((c) => c.id === assetId) ?? catalog[0];
    selAsset.value = entry.id;
    assetSubtitle.textContent = entry.subtitle;
    populatePresets(entry.id, entry);
    const defaultPose = ASSET_PRESETS[entry.id]?.[0]?.pose ?? entry.defaultCamera;
    await renderer.loadAsset(entry.id, defaultPose);
  };

  const initialAsset = urlParams.get('asset') || catalog[0].id;
  await selectAsset(initialAsset);

  // Wire controls
  selAsset.addEventListener('change', () => {
    void selectAsset(selAsset.value);
  });

  const setVisMode = (mode: VisMode) => {
    renderer.settings.visMode = mode;
    for (const btn of visPills.querySelectorAll('button')) {
      btn.classList.toggle('active', Number(btn.dataset.vis) === mode);
    }
    lodLegend.classList.toggle('hidden', mode !== 2);
  };

  visPills.addEventListener('click', (ev) => {
    const target = (ev.target as HTMLElement).closest('button');
    if (!target) return;
    setVisMode(Number(target.dataset.vis) as VisMode);
  });

  rngThresh.addEventListener('input', () => {
    const v = Number(rngThresh.value);
    renderer.settings.errorThresholdPx = v;
    valThresh.textContent = `${v.toFixed(2)} px`;
  });

  rngBudget.addEventListener('input', () => {
    const mb = Number(rngBudget.value);
    valBudget.textContent = `${mb} MB`;
  });
  rngBudget.addEventListener('change', () => {
    renderer.rebuildPool(Number(rngBudget.value));
  });

  chkFreeze.addEventListener('change', () => {
    renderer.setFreezeLodCamera(chkFreeze.checked);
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
    renderer.streaming?.resetCountersAndAbort();
    renderer.pool?.resetToRootOnly();
  });

  btnCollapse.addEventListener('click', () => {
    const collapsed = panelBody.classList.toggle('hidden');
    btnCollapse.textContent = collapsed ? '+' : '−';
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

  // Mouse / Wheel Orbit & Pan interactions
  let dragMode: 'none' | 'orbit' | 'pan' = 'none';
  let lastX = 0;
  let lastY = 0;

  canvas.addEventListener('contextmenu', (e) => e.preventDefault());
  canvas.addEventListener('pointerdown', (ev) => {
    if (compareActive) closeCompare();
    autoOrbit = false;
    btnOrbit.classList.remove('active');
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
      const factor = Math.exp(ev.deltaY * 0.0012);
      renderer.camera.zoomFactor(factor);
    },
    { passive: false }
  );

  // Keyboard shortcuts
  window.addEventListener('keydown', (ev) => {
    if (ev.target instanceof HTMLInputElement || ev.target instanceof HTMLSelectElement) return;
    if (ev.key >= '1' && ev.key <= '6') {
      setVisMode((Number(ev.key) - 1) as VisMode);
    } else if (ev.key === 'f' || ev.key === 'F') {
      chkFreeze.checked = !chkFreeze.checked;
      renderer.setFreezeLodCamera(chkFreeze.checked);
    } else if (ev.key === ' ') {
      ev.preventDefault();
      autoOrbit = !autoOrbit;
      btnOrbit.classList.toggle('active', autoOrbit);
    } else if (ev.key === 'r' || ev.key === 'R') {
      const entry = catalog.find((c) => c.id === selAsset.value);
      if (entry) {
        const pose = ASSET_PRESETS[entry.id]?.[0]?.pose ?? entry.defaultCamera;
        renderer.camera.animateToPose(pose);
      }
    }
  });

  // Live HUD update loop (throttled DOM updates to 10 Hz so DOM never impacts frame time!)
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

    if (autoOrbit && !benchMode) {
      renderer.camera.orbitDelta(dt * 0.28, 0);
    }

    if (!benchMode) {
      renderer.renderFrame(false);
    }

    if (now - lastHudUpdate > 100) {
      lastHudUpdate = now;
      const t = renderer.getTelemetry();
      if (t) {
        const triPct = (t.gpuStats.visibleTriangles / Math.max(1, t.sourceTriangles)) * 100;
        elTris.textContent = `${fmtCount(t.gpuStats.visibleTriangles)} / ${fmtCount(t.sourceTriangles)}`;
        elTrisSub.textContent = `${triPct.toFixed(1)}% · ${fmtCount(t.gpuStats.visibleClusters)} cl · ${fmtCount(t.gpuStats.occludedCulled)} Hi-Z culled`;
        barTris.style.width = `${Math.min(100, triPct * 3)}%`;

        const poolPct = (t.pool.residentPages / Math.max(1, t.pool.maxSlots)) * 100;
        elVram.textContent = `${fmtBytes(t.pool.residentGeometryBytes)} / ${fmtBytes(t.pool.poolAllocatedBytes)}`;
        elVramSub.textContent = `${t.pool.residentPages}/${t.pool.totalPages} pages · ${t.pool.totalEvictions} evicted`;
        barVram.style.width = `${Math.min(100, poolPct)}%`;

        const gpuStr = t.gpuTiming.supported
          ? `${t.gpuTiming.totalGpuMs.toFixed(2)} ms GPU`
          : `${t.frameTimeMs.toFixed(1)} ms`;
        elGpu.textContent = `${gpuStr} · ${Math.round(t.fps)} FPS`;
        elGpuSub.textContent = t.gpuTiming.supported
          ? `cull ${t.gpuTiming.cullMs.toFixed(2)}ms · draw ${t.gpuTiming.renderMs.toFixed(2)}ms · CPU ${t.cpuEncodeMs.toFixed(2)}ms`
          : `CPU encode ${t.cpuEncodeMs.toFixed(2)}ms · ${t.validationErrorCount} GPU errs`;

        const status = t.streaming.isConverged
          ? 'Converged'
          : `${t.streaming.inFlightPages} in-flight`;
        elStream.textContent = `${fmtBytes(t.streaming.totalWireBytes)} wire · ${status}`;
        elStreamSub.textContent = `CPU→GPU ${fmtBytes(t.steadyStateBytesPerFrame)}/f · ${t.validationErrorCount} errs`;
      }
    }

    requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);

  // Expose deterministic automation API for Playwright benchmark & evaluation harness
  (window as unknown as Record<string, unknown>).__vgmBench = {
    renderer,
    catalog,
    presets: ASSET_PRESETS,
    async loadAsset(assetId: string, pose?: CameraPose) {
      await selectAsset(assetId);
      if (pose) renderer.camera.setPoseImmediate(pose);
    },
    setCamera(pose: CameraPose) {
      renderer.camera.setPoseImmediate(pose);
      renderer.invalidateHiZ();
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
      // Encode raw RGBA to base64 cleanly in chunks for fast Playwright transfer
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
