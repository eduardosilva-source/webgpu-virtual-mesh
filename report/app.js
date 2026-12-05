(() => {
  'use strict';

  const D = window.VGM_DATA;
  if (!D) {
    console.error('VGM_DATA not found');
    return;
  }

  // ── Shared Palette & Chart.js Dark Telemetry Defaults ──────────────────────
  const C = {
    gold: '#f5b942',
    cyan: '#38bdf8',
    emerald: '#34d399',
    coral: '#fb7185',
    violet: '#a78bfa',
    amber: '#fb923c',
    slate: '#94a3b8',
    grid: 'rgba(255, 255, 255, 0.065)',
    tick: '#8f9db5',
    tooltipBg: 'rgba(10, 14, 23, 0.96)',
    tooltipBorder: 'rgba(255, 255, 255, 0.16)',
  };

  function rgba(hex, alpha) {
    const m = hex.replace('#', '');
    const n = parseInt(m, 16);
    return `rgba(${(n >> 16) & 255}, ${(n >> 8) & 255}, ${n & 255}, ${alpha})`;
  }

  Chart.defaults.color = C.tick;
  Chart.defaults.font.family = "'Inter', system-ui, sans-serif";
  Chart.defaults.font.size = 11.5;
  Chart.defaults.animation = { duration: 420 };
  Chart.defaults.plugins.legend.labels.usePointStyle = true;
  Chart.defaults.plugins.legend.labels.boxWidth = 8;
  Chart.defaults.plugins.legend.labels.boxHeight = 8;
  Chart.defaults.plugins.legend.labels.padding = 14;
  Chart.defaults.plugins.legend.labels.color = '#c5d1e5';
  Chart.defaults.plugins.tooltip.backgroundColor = C.tooltipBg;
  Chart.defaults.plugins.tooltip.borderColor = C.tooltipBorder;
  Chart.defaults.plugins.tooltip.borderWidth = 1;
  Chart.defaults.plugins.tooltip.padding = 11;
  Chart.defaults.plugins.tooltip.cornerRadius = 10;
  Chart.defaults.plugins.tooltip.titleColor = '#eef2f9';
  Chart.defaults.plugins.tooltip.bodyColor = '#cbd5e1';
  Chart.defaults.plugins.tooltip.titleFont = { family: "'Space Grotesk', sans-serif", size: 13, weight: '700' };
  Chart.defaults.plugins.tooltip.bodyFont = { family: "'JetBrains Mono', monospace", size: 11.5 };

  const fmtInt = (v) => Math.round(v).toLocaleString('en-US');
  const fmt1 = (v) => (v == null ? '—' : Number(v).toFixed(1));
  const fmt2 = (v) => (v == null ? '—' : Number(v).toFixed(2));
  const fmt3 = (v) => (v == null ? '—' : Number(v).toFixed(3));
  const clamp = (v, lo, hi) => Math.max(lo, Math.min(hi, v));

  // ── 1. 8-AXIS PARETO RADAR & ERA EXPLORER ─────────────────────────────────
  const RADAR_LABELS = [
    'Steady GPU FPS',
    'Flight GPU FPS',
    'Zero-Hitch CPU',
    'Perceptual SSIM',
    'Studio Wire Eff.',
    'Flight Wire Eff.',
    '4G Convergence',
    'Stream Reliability',
  ];

  // Normalization helper: maps empirical metric to [5..100] (higher = strictly better; zero 99 dB sentinels!)
  function scoreEra(e) {
    const steady = clamp(((e.steadyFps - 96.0) / (787.2 - 96.0)) * 95 + 5, 5, 100);
    const flight = clamp(((e.flightFps - 115.1) / (712.0 - 115.1)) * 95 + 5, 5, 100);
    // Frame pacing combines CPU p95 reduction (12.5 -> 1.53) + hitch penalty
    const cpuPart = clamp(((12.5 - e.cpuP95) / (12.5 - 1.53)) * 85 + 15, 5, 100);
    const pacing = e.hitch40 > 0 ? clamp(cpuPart * 0.35, 5, 45) : cpuPart;
    // Sentinel-free quality score from windowed SSIM (0.9018 -> 0.9921) + crack penalty
    const ssimPart = clamp(((e.ssim - 0.9018) / (0.9921 - 0.9018)) * 95 + 5, 5, 100);
    const qual = e.cracks > 0 ? clamp(ssimPart * 0.5, 5, 45) : ssimPart;
    const studioWire = clamp(((51.97 - e.studioWire) / (51.97 - 4.14)) * 95 + 5, 5, 100);
    const flightWire = clamp(((127.21 - e.flightWire) / (127.21 - 60.67)) * 95 + 5, 5, 100);
    // Convergence combines S1 + S4 average latency (1407 ms baseline -> 386 ms Cycle 54 Static!)
    const convAvg = (e.s1Conv + e.s4Conv) / 2;
    const conv = clamp(((1407 - convAvg) / (1407 - 386)) * 95 + 5, 5, 100);
    // Streaming reliability combines S2 AvgFB (5873 -> 348) + drop penalty
    const fbScore = clamp(((5873 - e.s2AvgFB) / (5873 - 348)) * 95 + 5, 5, 100);
    const dropPen = e.drops === 0 ? 1.0 : clamp(1 - Math.log10(e.drops + 1) * 0.28, 0.15, 0.85);
    const rel = clamp(fbScore * dropPen, 5, 100);
    return [steady, flight, pacing, qual, studioWire, flightWire, conv, rel].map((x) => Math.round(x));
  }

  const ERAS = [
    {
      id: 'baseline',
      pill: 'C0–C18 · Baseline',
      title: 'Initial Multi-Suite Baseline (Cycles 0 / 8 / 18)',
      subtitle: 'Pre-VisBuffer forward rendering, 52 MB uncompressed Studio wire, 23/1 hitches & 1,837 stream drops',
      steadyFps: 96.0, steadyMs: 10.42,
      flightFps: 115.1, flightMs: '8.79 / 12.12',
      cpuP95: 12.50, cpuMax: 53.3, hitch40: 23, hitch60: 1,
      ssim: 0.9018, qualStr: '0.9018 SSIM · 29.6 dB', cracks: 17,
      studioWire: 51.97, flightWire: 127.21,
      s1Conv: 1084, s4Conv: 1730,
      s2AvgFB: 5873, drops: 1837,
      note: 'Established our three deterministic hardware benchmarks (Studio ground-truth, Fast-4G 6-scenario streaming, and 7-pass 1440×840 GPU/rAF flight profiler). Exposed every bottleneck clearly before optimizing.',
    },
    {
      id: 'c21',
      pill: 'C21 · Zero-Hitch VisBuf',
      title: 'Cycle 21 — Hardware VisBuffer + Zero-Hitch Arena',
      subtitle: 'Single-pass r32uint Visibility Buffer (C20) + O(1) arena eviction & 4 MB staging (C21)',
      steadyFps: 229.2, steadyMs: 4.36,
      flightFps: 204.9, flightMs: '5.16 / 6.82',
      cpuP95: 2.83, cpuMax: 4.5, hitch40: 0, hitch60: 0,
      ssim: 0.9884, qualStr: '0.9884 SSIM · 39.1 dB', cracks: 0,
      studioWire: 11.09, flightWire: 116.55,
      s1Conv: 381, s4Conv: 1258,
      s2AvgFB: 3539, drops: 52,
      note: 'Two landmark architectural leaps: Visibility Buffer slashed mainMs 3.2× (96 → 233 FPS), and O(1) arena eviction + coalesced staging permanently eliminated rAF hitches (23/1 → 0/0, CPU max 53.3 → 4.5 ms).',
    },
    {
      id: 'c35',
      pill: 'C35 · 8×8 Tiles & Cones',
      title: 'Cycle 35 — 8×8 VisBuffer Tiles, Perceptual QEM & S² Cones',
      subtitle: 'Zero-rClusters, 4-mip LDS Hi-Z, SFU-free PBR, Chebyshev normal cones, triplanar prune',
      steadyFps: 381.6, steadyMs: 2.62,
      flightFps: 421.4, flightMs: '2.29 / 3.77',
      cpuP95: 1.93, cpuMax: 3.1, hitch40: 0, hitch60: 0,
      ssim: 0.9897, qualStr: '0.9897 SSIM · 40.4 dB', cracks: 0,
      studioWire: 10.60, flightWire: 108.37,
      s1Conv: 259, s4Conv: 1206,
      s2AvgFB: 3204, drops: 4,
      note: 'Reached 0.9897 SSIM / 40.44 dB ground-truth PSNR via perceptual crease/cavity QEM (C24), broke 420 FPS active flight with zero hitches, and dropped CPU p95 below 2.0 ms.',
    },
    {
      id: 'c41',
      pill: 'C41 · Zero-Drop Engine',
      title: 'Cycle 41 — 100% Generic Engine + Zero-Drop Streaming',
      subtitle: 'Strict engine/demo decoupling (C38), GPU instance Hi-Z (C40), 0 drops across S1–S6 (C41)',
      steadyFps: 393.1, steadyMs: 2.54,
      flightFps: 439.8, flightMs: '2.16 / 3.58',
      cpuP95: 2.17, cpuMax: 3.0, hitch40: 0, hitch60: 0,
      ssim: 0.9897, qualStr: '0.9897 SSIM · 40.4 dB', cracks: 0,
      studioWire: 9.73, flightWire: 115.94,
      s1Conv: 253, s4Conv: 1294,
      s2AvgFB: 899, drops: 0,
      note: 'Eliminated the last streaming drops across all 6 scenarios (1,837 → 0 drops, 1.00× waste) and cut S2 flight fallbacks 70% (2,904 → 899) via smooth-flight Hi-Z.',
    },
    {
      id: 'c45',
      pill: 'C45 · Compute Tri-Cull',
      title: 'Cycle 45 — Compute Per-Triangle Culling + 1-Draw VisBuffer',
      subtitle: 'vis_tri_cull.wgsl compacts ~75–83% of dead triangles into one unified drawIndirect',
      steadyFps: 587.8, steadyMs: 1.70,
      flightFps: 551.0, flightMs: '1.69 / 2.96',
      cpuP95: 1.97, cpuMax: 2.6, hitch40: 0, hitch60: 0,
      ssim: 0.9897, qualStr: '0.9897 SSIM · 40.4 dB', cracks: 0,
      studioWire: 9.73, flightWire: 116.10,
      s1Conv: 259, s4Conv: 970,
      s2AvgFB: 835, drops: 0,
      note: 'Biggest single-cycle FPS surge since VisBuffer: +36% steady FPS (434 → 588 FPS) and +17% flight FPS by eliminating software-dead triangles before rasterization.',
    },
    {
      id: 'c50c',
      pill: 'C50C · O(1) CPU & Ghost DAG',
      title: 'Cycle 50C — 2-Bit Ghost DAG + O(1) Memoized CPU + 672 FPS',
      subtitle: 'C48 ghost-ancestor bypass, C49 specialized Studio PBR, C50 O(1) memoized bypass & cull cache',
      steadyFps: 671.7, steadyMs: 1.49,
      flightFps: 632.7, flightMs: '1.49 / 2.81',
      cpuP95: 1.73, cpuMax: 2.5, hitch40: 0, hitch60: 0,
      ssim: 0.9897, qualStr: '0.9897 SSIM · 36.5 dB pooled', cracks: 0,
      studioWire: 8.56, flightWire: 115.00,
      s1Conv: 252, s4Conv: 855,
      s2AvgFB: 630, drops: 0,
      note: 'Eliminated ancestor page dependency tax via 2-bit ghost bypass (cutting S5/S6 wire -25%) while pushing steady GPU below 1.50 ms and Studio bus traffic to 560 B/frame.',
    },
    {
      id: 'c51b',
      pill: 'C51B · FEM L² + 712 Flight',
      title: 'Cycle 51B — Consistent FEM L² (0.9921 SSIM, 1/6 Exact) + Shadow Cap',
      subtitle: 'Every Studio view improved (+0.8 to +7.4 dB; spire close-up became MSE=0) + 88–93% shadow cut (712 FPS)',
      steadyFps: 680.0, steadyMs: 1.47,
      flightFps: 712.0, flightMs: '1.40 / 1.98',
      cpuP95: 1.70, cpuMax: 3.4, hitch40: 0, hitch60: 0,
      ssim: 0.9921, qualStr: '0.9921 SSIM · 39.8 dB + 1/6 exact', cracks: 0,
      studioWire: 6.94, flightWire: 108.41,
      s1Conv: 254, s4Conv: 796,
      s2AvgFB: 542, drops: 0,
      note: 'Degree-2 consistent FEM L² attribute projection + targetG=8 improved all 6 views (+2.35 dB across the 5 finite views, +1.18 dB pooled-MSE, 1/6 bit-identical close-up) while cutting Studio wire -19%.',
    },
    {
      id: 'c53',
      pill: 'C53 · Dynamic Server',
      title: 'Cycle 53 — Final Dynamic 8-Thread Node Server Peak (4aa44c0)',
      subtitle: '-41% wire via rANS4 + seam-edge zippering (C52) + -31% decode & 0 S3 EndFB (C53)',
      steadyFps: 687.4, steadyMs: 1.46,
      flightFps: 670.1, flightMs: '1.47 / 2.11',
      cpuP95: 1.60, cpuMax: 3.1, hitch40: 0, hitch60: 0,
      ssim: 0.9921, qualStr: '0.9921 SSIM · 39.8 dB + 1/6 exact', cracks: 0,
      studioWire: 4.32, flightWire: 64.39,
      s1Conv: 259, s4Conv: 543,
      s2AvgFB: 348, drops: 0,
      note: 'Final peak of the dynamic 8-thread Node rANS4 server architecture before replacing the entire backend with offline 3D-Hilbert VGS1 static Range streaming.',
    },
    {
      id: 'c54',
      pill: 'C54 · Zero-Server Static',
      title: 'Cycle 54 — Zero-Server Static VGS1 + AVIF 4:4:4 + 5 Worlds',
      subtitle: 'Beats C53 dynamic server on steady FPS (787 vs 687), Studio wire (4.14 MB), VRAM (8.31 MB), flight wire (60.7 MB) & S4 conv (503 ms) — with zero backend server!',
      steadyFps: 787.2, steadyMs: 1.27,
      flightFps: 609.8, flightMs: '1.64 / 2.22',
      cpuP95: 1.70, cpuMax: 5.3, hitch40: 0, hitch60: 0,
      ssim: 0.9921, qualStr: '0.9921 SSIM · 39.8 dB + 1/6 exact', cracks: 0,
      studioWire: 4.14, flightWire: 60.67,
      s1Conv: 270, s4Conv: 503,
      s2AvgFB: 377, drops: 0,
      note: 'Proved zero-server static HTTP/2 Range hosting can outperform a custom multi-threaded streaming backend: offline 3D-Hilbert VMS1 slices tighten rANS4 entropy, eliminate server CPU latency, cut PBR textures -51.2% via BT.709 AVIF 4:4:4, and speed up live WAN world loads 7.7×.',
    },
  ];

  const baseScores = scoreEra(ERAS[0]);
  const peakScores = scoreEra(ERAS[ERAS.length - 1]);
  let selectedEraId = 'c53'; // Default to C53 Dynamic Server vs C54 Zero-Server Static comparison!

  const radarChart = new Chart(document.getElementById('radarChart'), {
    type: 'radar',
    data: {
      labels: RADAR_LABELS,
      datasets: [
        {
          label: 'Baseline (C0–C18)',
          data: baseScores,
          borderColor: C.coral,
          backgroundColor: rgba(C.coral, 0.12),
          borderWidth: 1.8,
          borderDash: [5, 4],
          pointRadius: 3,
          pointBackgroundColor: C.coral,
        },
        {
          label: 'Selected Era',
          data: scoreEra(ERAS.find((x) => x.id === selectedEraId)),
          borderColor: C.cyan,
          backgroundColor: rgba(C.cyan, 0.18),
          borderWidth: 2.2,
          pointRadius: 4,
          pointBackgroundColor: C.cyan,
        },
        {
          label: 'C54 Zero-Server Static (f0f6160)',
          data: peakScores,
          borderColor: C.gold,
          backgroundColor: rgba(C.gold, 0.14),
          borderWidth: 2.5,
          pointRadius: 4,
          pointBackgroundColor: C.gold,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        r: {
          min: 0,
          max: 100,
          ticks: {
            stepSize: 25,
            backdropColor: 'transparent',
            color: '#66738a',
            font: { family: "'JetBrains Mono', monospace", size: 10 },
          },
          grid: { color: 'rgba(255,255,255,0.08)' },
          angleLines: { color: 'rgba(255,255,255,0.08)' },
          pointLabels: {
            color: '#d8e1f0',
            font: { family: "'Inter', sans-serif", size: 11.5, weight: '600' },
          },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => ` ${ctx.dataset.label}: ${ctx.raw}/100`,
          },
        },
      },
    },
  });

  const eraBar = document.getElementById('eraBar');
  const eraTitle = document.getElementById('eraTitle');
  const eraSubtitle = document.getElementById('eraSubtitle');
  const eraStats = document.getElementById('eraStats');
  const eraNote = document.getElementById('eraNote');

  function renderEra(id) {
    selectedEraId = id;
    const e = ERAS.find((x) => x.id === id) || ERAS[ERAS.length - 1];
    eraBar.querySelectorAll('.era-pill').forEach((btn) => {
      btn.classList.toggle('active', btn.dataset.era === id);
    });

    radarChart.data.datasets[1].label = e.pill;
    radarChart.data.datasets[1].data = scoreEra(e);
    radarChart.update();

    eraTitle.textContent = e.title;
    eraSubtitle.textContent = e.subtitle;
    eraNote.textContent = e.note;

    const rows = [
      { k: 'Steady GPU', v: `${fmt1(e.steadyFps)} FPS`, d: `${fmt2(e.steadyMs)} ms/frame` },
      { k: 'Flight GPU', v: `${fmt1(e.flightFps)} FPS`, d: `p50/p95: ${e.flightMs} ms` },
      { k: 'CPU & Hitches', v: `${fmt2(e.cpuP95)} ms p95`, d: `max ${fmt1(e.cpuMax)} ms · ${e.hitch40}/${e.hitch60} hitch` },
      { k: 'Studio Quality', v: e.qualStr, d: `${e.cracks} interior cracks` },
      { k: 'Studio Wire', v: `${fmt2(e.studioWire)} MB`, d: `${Math.round((1 - e.studioWire / 51.97) * 100)}% vs baseline` },
      { k: '3-World Flight Wire', v: `${fmt2(e.flightWire)} MB`, d: `${Math.round((1 - e.flightWire / 127.21) * 100)}% vs baseline` },
      { k: '4G Conv (S1 / S4)', v: `${e.s1Conv} / ${e.s4Conv} ms`, d: `avg ${Math.round((e.s1Conv + e.s4Conv) / 2)} ms` },
      { k: 'Stream Reliability', v: `${fmtInt(e.drops)} drops`, d: `S2 AvgFB: ${fmtInt(e.s2AvgFB)}` },
    ];
    eraStats.innerHTML = rows
      .map(
        (r) => `
      <div class="mini-stat">
        <div class="k">${r.k}</div>
        <div class="v">${r.v}</div>
        <div class="d">${r.d}</div>
      </div>`
      )
      .join('');
  }

  ERAS.forEach((e) => {
    const btn = document.createElement('button');
    btn.className = 'era-pill';
    btn.dataset.era = e.id;
    btn.textContent = e.pill;
    btn.addEventListener('click', () => renderEra(e.id));
    eraBar.appendChild(btn);
  });
  renderEra(selectedEraId);

  // ── 2. GPU TRAJECTORY & 7-PASS STACKED BREAKDOWN ──────────────────────────
  const perf = D.perfSeries;
  const perfLabels = perf.map((p) => p.cycle);

  const gpuCtx = document.getElementById('gpuTrajectoryChart').getContext('2d');
  const gradCyan = gpuCtx.createLinearGradient(0, 0, 0, 320);
  gradCyan.addColorStop(0, rgba(C.cyan, 0.28));
  gradCyan.addColorStop(1, rgba(C.cyan, 0.0));

  const gpuTrajectoryChart = new Chart(gpuCtx, {
    type: 'line',
    data: {
      labels: perfLabels,
      datasets: [
        {
          label: 'Steady GPU FPS (6-view avg)',
          data: perf.map((p) => p.steadyFps),
          borderColor: C.cyan,
          backgroundColor: gradCyan,
          fill: true,
          borderWidth: 2.4,
          tension: 0.22,
          pointRadius: 2.5,
          pointHoverRadius: 5,
        },
        {
          label: 'Active-Flight GPU FPS (3-world avg)',
          data: perf.map((p) => p.flightFps),
          borderColor: C.emerald,
          backgroundColor: 'transparent',
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 2.5,
          pointHoverRadius: 5,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } },
        y: {
          beginAtZero: true,
          grid: { color: C.grid },
          title: { display: true, text: 'GPU Throughput (FPS)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = perf[items[0].dataIndex];
              return `${p.cycle} (${p.sha}) — ${p.title}`;
            },
            afterBody: (items) => {
              const p = perf[items[0].dataIndex];
              return [
                `Steady GPU: ${fmt3(p.steadyGpuMs)} ms (${fmt1(p.steadyFps)} FPS)`,
                `Flight GPU: ${fmt2(p.flightGpuP50)} / ${fmt2(p.flightGpuP95)} ms (${fmt1(p.flightFps)} FPS)`,
              ];
            },
          },
        },
      },
    },
  });

  const gpuChartTitle = document.getElementById('gpuChartTitle');
  document.getElementById('gpuModeToggle').addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (!btn) return;
    const mode = btn.dataset.mode;
    document.querySelectorAll('#gpuModeToggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    if (mode === 'fps') {
      gpuChartTitle.textContent = 'Steady & Active-Flight GPU Throughput (Cycles 18 → 54)';
      gpuTrajectoryChart.data.datasets = [
        {
          label: 'Steady GPU FPS (6-view avg)',
          data: perf.map((p) => p.steadyFps),
          borderColor: C.cyan,
          backgroundColor: gradCyan,
          fill: true,
          borderWidth: 2.4,
          tension: 0.22,
          pointRadius: 2.5,
          pointHoverRadius: 5,
        },
        {
          label: 'Active-Flight GPU FPS (3-world avg)',
          data: perf.map((p) => p.flightFps),
          borderColor: C.emerald,
          backgroundColor: 'transparent',
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 2.5,
          pointHoverRadius: 5,
        },
      ];
      gpuTrajectoryChart.options.scales.y.title.text = 'GPU Throughput (FPS)';
    } else {
      gpuChartTitle.textContent = 'Steady & Active-Flight GPU Frame Time in ms (Lower ↓)';
      gpuTrajectoryChart.data.datasets = [
        {
          label: 'Steady GPU Total (ms)',
          data: perf.map((p) => p.steadyGpuMs),
          borderColor: C.cyan,
          backgroundColor: gradCyan,
          fill: true,
          borderWidth: 2.4,
          tension: 0.22,
          pointRadius: 2.5,
        },
        {
          label: 'Flight GPU p50 (ms)',
          data: perf.map((p) => p.flightGpuP50),
          borderColor: C.emerald,
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 2.5,
        },
        {
          label: 'Flight GPU p95 (ms)',
          data: perf.map((p) => p.flightGpuP95),
          borderColor: C.amber,
          borderDash: [4, 4],
          borderWidth: 1.8,
          tension: 0.22,
          pointRadius: 2,
        },
      ];
      gpuTrajectoryChart.options.scales.y.title.text = 'GPU Frame Time (ms)';
    }
    gpuTrajectoryChart.update();
  });

  // 7-Pass Stacked GPU Bar across 15 landmark milestones (through C54 Zero-Server Static)
  const PASS_LANDMARKS = ['C18', 'C19', 'C20', 'C22', 'C25', 'C28', 'C35', 'C40', 'C42', 'C45', 'C47', 'C50C', 'C51A', 'C53', 'C54'];
  const passRows = PASS_LANDMARKS.map((c) => perf.find((p) => p.cycle === c)).filter(Boolean);

  new Chart(document.getElementById('gpuPassChart'), {
    type: 'bar',
    data: {
      labels: passRows.map((p) => p.cycle),
      datasets: [
        { label: 'Main / Tile Resolve', data: passRows.map((p) => p.pass.mainMs), backgroundColor: C.cyan },
        { label: 'Pre-Z / VisBuffer', data: passRows.map((p) => p.pass.prezMs), backgroundColor: C.violet },
        { label: 'Shadow Map', data: passRows.map((p) => p.pass.shadowMs), backgroundColor: C.coral },
        { label: 'GPU Cull + Hi-Z', data: passRows.map((p) => p.pass.cullMs), backgroundColor: C.amber },
        { label: 'XeGTAO', data: passRows.map((p) => p.pass.gtaoMs), backgroundColor: C.emerald },
        { label: 'Volumetrics', data: passRows.map((p) => p.pass.volMs), backgroundColor: C.gold },
        { label: 'Post + Tonemap', data: passRows.map((p) => p.pass.postMs), backgroundColor: C.slate },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { stacked: true, grid: { display: false } },
        y: {
          stacked: true,
          beginAtZero: true,
          grid: { color: C.grid },
          title: { display: true, text: 'GPU Pass Time (ms)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = passRows[items[0].dataIndex];
              return `${p.cycle} — Total ${fmt3(p.steadyGpuMs)} ms (${fmt1(p.steadyFps)} FPS)`;
            },
            label: (ctx) => ` ${ctx.dataset.label}: ${fmt3(ctx.raw)} ms`,
          },
        },
      },
    },
  });

  // Populate Cycle 53 Steady & Flight Tables
  const WORLD_NAMES = {
    sanctum_canyon: 'Sun Canyon',
    rimefrost_fjord: 'Rimefrost Fjord',
    emerald_cloister: 'Emerald Cloister',
  };
  const VIEW_NAMES = {
    canyon_sanctum: 'Canyon Sanctum Hero',
    canyon_aerial: 'Canyon Valley Aerial',
    fjord_hero: 'Rimefrost Fjord Hero',
    fjord_neptune: 'Fjord Neptune Shrine',
    cloister_hero: 'Emerald Cloister Hero',
    cloister_aerial: 'Cloister Aerial Sweep',
  };

  document.querySelector('#steadyTable tbody').innerHTML = D.latestPerf.steadyResults
    .map(
      (r) => `
    <tr>
      <td><strong>${VIEW_NAMES[r.label] || r.label}</strong></td>
      <td class="r mono">${(r.visTris / 1e6).toFixed(2)}M</td>
      <td class="r mono">${fmt3(r.gpuTotalMs)}</td>
      <td class="r mono" style="color: var(--cyan); font-weight: 600;">${fmt1(r.estGpuFps)}</td>
      <td class="r mono">${fmt2(r.prezMs)} / ${fmt2(r.mainMs)}</td>
      <td class="r mono">${fmt1(r.cpuP50Ms)} ms</td>
    </tr>`
    )
    .join('');

  document.querySelector('#flightTable tbody').innerHTML = D.latestPerf.flightResults
    .map(
      (r) => `
    <tr>
      <td><strong>${WORLD_NAMES[r.world] || r.world}</strong></td>
      <td class="r mono">${fmt2(r.gpuP50Ms)}/${fmt2(r.gpuP95Ms)} ms</td>
      <td class="r mono" style="color: var(--emerald); font-weight: 600;">${fmt1(r.estGpuFps)}</td>
      <td class="r mono">${fmt1(r.cpuP50Ms)}/${fmt1(r.cpuP95Ms)} ms</td>
      <td class="r mono">${fmt1(r.rafMaxMs)} ms</td>
      <td class="r mono"><span class="tag qual">${r.hitch40}/${r.hitch60} · ${r.drops}d</span></td>
    </tr>`
    )
    .join('');

  // ── 3. CPU, HITCHES & rAF CEILING ─────────────────────────────────────────
  const cpuHitchChart = new Chart(document.getElementById('cpuHitchChart'), {
    type: 'line',
    data: {
      labels: perfLabels,
      datasets: [
        {
          type: 'bar',
          label: 'rAF Hitches >40ms (count)',
          data: perf.map((p) => p.hitch40),
          backgroundColor: rgba(C.coral, 0.28),
          borderColor: rgba(C.coral, 0.7),
          borderWidth: 1,
          yAxisID: 'y1',
          order: 4,
        },
        {
          label: 'CPU Max (ms)',
          data: perf.map((p) => p.cpuMax),
          borderColor: C.coral,
          borderWidth: 2,
          tension: 0.2,
          pointRadius: 2,
          yAxisID: 'y',
          order: 1,
        },
        {
          label: 'CPU p95 (ms)',
          data: perf.map((p) => p.cpuP95),
          borderColor: C.amber,
          borderWidth: 2.2,
          tension: 0.2,
          pointRadius: 2.2,
          yAxisID: 'y',
          order: 2,
        },
        {
          label: 'CPU p50 (ms)',
          data: perf.map((p) => p.cpuP50),
          borderColor: C.cyan,
          borderWidth: 2.2,
          tension: 0.2,
          pointRadius: 2.2,
          yAxisID: 'y',
          order: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } },
        y: {
          type: 'linear',
          min: 0,
          grid: { color: C.grid },
          title: { display: true, text: 'Main-Thread CPU (ms)', color: C.tick },
        },
        y1: {
          position: 'right',
          min: 0,
          max: 28,
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'Hitches >40ms', color: C.coral },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = perf[items[0].dataIndex];
              return `${p.cycle} (${p.sha}) — ${p.title}`;
            },
          },
        },
      },
    },
  });

  document.getElementById('cpuScaleToggle').addEventListener('click', (ev) => {
    const btn = ev.target.closest('.seg-btn');
    if (!btn) return;
    const scale = btn.dataset.scale;
    document.querySelectorAll('#cpuScaleToggle .seg-btn').forEach((b) => b.classList.toggle('active', b === btn));
    cpuHitchChart.options.scales.y.type = scale;
    cpuHitchChart.options.scales.y.min = scale === 'logarithmic' ? 0.5 : 0;
    cpuHitchChart.update();
  });

  new Chart(document.getElementById('rafChart'), {
    type: 'line',
    data: {
      labels: perfLabels,
      datasets: [
        {
          label: 'Worst-Frame rAF Max (ms)',
          data: perf.map((p) => p.rafMax),
          borderColor: C.coral,
          backgroundColor: rgba(C.coral, 0.12),
          fill: true,
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 2.4,
        },
        {
          label: 'rAF p95 (ms)',
          data: perf.map((p) => p.rafP95),
          borderColor: C.cyan,
          borderWidth: 2.2,
          tension: 0.22,
          pointRadius: 2.2,
        },
        {
          label: '40ms Hitch Threshold',
          data: perf.map(() => 40),
          borderColor: C.gold,
          borderDash: [6, 4],
          borderWidth: 1.5,
          pointRadius: 0,
        },
        {
          label: '60ms Severe Hitch',
          data: perf.map(() => 60),
          borderColor: rgba(C.coral, 0.65),
          borderDash: [3, 4],
          borderWidth: 1.4,
          pointRadius: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } },
        y: {
          min: 30,
          max: 78,
          grid: { color: C.grid },
          title: { display: true, text: 'rAF Frame Interval (ms)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const p = perf[items[0].dataIndex];
              return `${p.cycle} (${p.sha}) — Hitches: ${p.hitch40}/${p.hitch60}`;
            },
          },
        },
      },
    },
  });

  // ── 4. PERCEPTUAL QUALITY (SENTINEL-FREE SSIM), C51A ABLATION & STUDIO TABLE
  const studio = D.studioSeries;
  new Chart(document.getElementById('qualityChart'), {
    type: 'line',
    data: {
      labels: studio.map((s) => s.cycle),
      datasets: [
        {
          type: 'bar',
          label: 'Interior Cracks (px)',
          data: studio.map((s) => s.cracks),
          backgroundColor: rgba(C.coral, 0.42),
          borderColor: C.coral,
          borderWidth: 1,
          yAxisID: 'y1',
          order: 3,
        },
        {
          label: 'Mean Windowed SSIM (all 6 views)',
          data: studio.map((s) => s.ssim),
          borderColor: C.emerald,
          backgroundColor: rgba(C.emerald, 0.14),
          fill: true,
          borderWidth: 2.6,
          tension: 0.18,
          pointRadius: 3.2,
          yAxisID: 'y',
          order: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 13 } },
        y: {
          min: 0.89,
          max: 1.0,
          grid: { color: C.grid },
          title: { display: true, text: 'Windowed SSIM vs Full LOD-0 (Higher ↑)', color: C.tick },
        },
        y1: {
          position: 'right',
          min: 0,
          max: 20,
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'Interior Cracks (px)', color: C.coral },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const s = studio[items[0].dataIndex];
              return `${s.cycle} — ${s.title}`;
            },
            afterBody: (items) => {
              const s = studio[items[0].dataIndex];
              const psnrNote = s.bitIdentical
                ? `Finite PSNR: ${fmt2(s.psnr)} dB (5 views) + 1/6 exact · Pooled: ${fmt2(s.pooledPsnr)} dB`
                : `Mean PSNR: ${fmt2(s.psnr)} dB (Masked: ${fmt2(s.maskedPsnr)} dB)`;
              return [psnrNote, `Wire: ${fmt2(s.wireMB)} MB · VRAM: ${fmt2(s.vramMB)} MB`];
            },
          },
        },
      },
    },
  });

  // Cycle 51A Scientific Ablation Bar Chart (sentinel-free Windowed SSIM!)
  const abl = D.ablation51A;
  const verdictColor = (v) => (v === 'WINNER' ? C.gold : v === 'KEEP' ? C.emerald : C.coral);

  new Chart(document.getElementById('ablationChart'), {
    type: 'bar',
    data: {
      labels: abl.map((a) => a.name),
      datasets: [
        {
          label: 'Studio Mean SSIM',
          data: abl.map((a) => a.ssim),
          backgroundColor: abl.map((a) => rgba(verdictColor(a.verdict), 0.78)),
          borderColor: abl.map((a) => verdictColor(a.verdict)),
          borderWidth: 1.5,
          borderRadius: 5,
        },
      ],
    },
    options: {
      indexAxis: 'y',
      responsive: true,
      maintainAspectRatio: false,
      scales: {
        x: {
          min: 0.94,
          max: 0.995,
          grid: { color: C.grid },
          title: { display: true, text: 'Mean Windowed SSIM vs Full LOD-0 — Gold=Winner, Green=Keep, Red=Revert', color: C.tick },
        },
        y: {
          grid: { display: false },
          ticks: { font: { family: "'JetBrains Mono', monospace", size: 10.5 }, color: '#cbd5e1' },
        },
      },
      plugins: {
        legend: { display: false },
        tooltip: {
          callbacks: {
            label: (ctx) => {
              const a = abl[ctx.dataIndex];
              const pStr = a.bitIdentical
                ? `${fmt2(a.psnr)} dB (5 finite) + 1/6 exact (${fmt2(a.pooledPsnr)} dB pooled)`
                : `${fmt2(a.psnr)} dB`;
              return [
                ` Verdict: ${a.verdict}`,
                ` SSIM: ${a.ssim.toFixed(5)} · PSNR: ${pStr}`,
                ` Wire: ${fmt2(a.wireMB)} MB · VRAM: ${fmt2(a.vramMB)} MB · Cracks: ${a.cracks}`,
              ];
            },
          },
        },
      },
    },
  });

  // Studio Ground-Truth Per-Viewpoint Table
  const STUDIO_NAMES = {
    citadel_overview: 'Basalt Citadel — Overview',
    citadel_spire_closeup: 'Basalt Citadel — Spire Close-Up',
    citadel_terrace_grazing: 'Basalt Citadel — Terrace Grazing',
    citadel_micro_relief: 'Basalt Citadel — Micro-Relief',
    reliquary_overview: 'Obsidian Reliquary — Overview',
    reliquary_archway_occlusion: 'Obsidian Reliquary — Archway Occlusion',
  };
  const agg = D.latestStudio.aggregates;
  const studioRowsHtml = D.latestStudio.viewpoints
    .map((v) => {
      const isExact = v.bitIdentical || v.psnrFull == null;
      const psnrFullCell = isExact
        ? `<span class="delta-win">Exact (MSE=0)</span>`
        : `${fmt2(v.psnrFull)} dB`;
      const psnrMaskCell = v.psnrMasked == null ? 'Exact' : `${fmt2(v.psnrMasked)} dB`;
      return `
    <tr>
      <td><strong>${STUDIO_NAMES[v.id] || v.id}</strong></td>
      <td class="r mono" style="color: ${!isExact && v.psnrFull >= 50 ? 'var(--gold)' : 'var(--emerald)'}; font-weight: 600;">${psnrFullCell}</td>
      <td class="r mono">${psnrMaskCell}</td>
      <td class="r mono">${v.ssim.toFixed(5)}</td>
      <td class="r mono"><span class="tag qual">${v.interiorCrackPx}</span></td>
      <td class="r mono">${fmt1(v.activeTriPct)}% <span style="color:var(--text-dim)">(${(v.activeTriangles / 1e3).toFixed(0)}k)</span></td>
      <td class="r mono">${fmt2(v.residentMB)} MB</td>
      <td class="r mono">${fmt2(v.wireStreamedMB)} MB</td>
      <td class="r mono">${fmt3(v.gpuTotalMs)} <span style="color:var(--text-dim)">(${fmt2(v.refGpuTotalMs)})</span></td>
      <td class="r mono">${fmt1(v.convergeMs)} ms</td>
    </tr>`;
    })
    .join('');

  const avgRowHtml = `
    <tr style="background: rgba(56, 189, 248, 0.07); font-weight: 600;">
      <td>Aggregate (5 finite views + ${agg.bitIdenticalViews}/${agg.totalViews} exact · 560 B/f bus)</td>
      <td class="r mono" style="color: var(--gold);">${fmt2(agg.avgFinitePsnrFull)} dB <span style="color:var(--text-dim);font-weight:400;">(${fmt2(agg.pooledPsnrFull)} pooled)</span></td>
      <td class="r mono">${fmt2(agg.avgFinitePsnrMasked)} dB</td>
      <td class="r mono">${agg.avgSsim.toFixed(5)}</td>
      <td class="r mono"><span class="tag qual">${agg.totalInteriorCracks} total</span></td>
      <td class="r mono">${fmt1(agg.avgActiveTriPct)}%</td>
      <td class="r mono">${fmt2(agg.avgResidentMB)} MB</td>
      <td class="r mono">${fmt2(agg.avgWireStreamedMB)} MB</td>
      <td class="r mono">${fmt3(agg.avgGpuTotalMs)} <span style="color:var(--emerald)">(${fmt2(agg.gpuSpeedupVsRef)}×)</span></td>
      <td class="r mono">${fmt1(agg.avgConvergeMs)} ms</td>
    </tr>`;

  document.querySelector('#studioTable tbody').innerHTML = studioRowsHtml + avgRowHtml;

  // Head-to-Head Comparison: Dynamic Node Server (C53) vs Zero-Server Static VGS1 (C54)
  if (D.c53Dynamic && document.querySelector('#staticVsDynamicTable tbody')) {
    const c53p = D.c53Dynamic.perf.summary;
    const c54p = D.latestPerf.summary;
    const c53s = D.c53Dynamic.studio.aggregates;
    const c54s = D.latestStudio.aggregates;
    const c53st = D.c53Dynamic.stream;
    const c54st = D.c54SameHarnessStream || D.latestStream;
    const vsRows = [
      {
        dim: 'Steady 6-View GPU Throughput (1440×840)',
        dyn: `${fmt1(c53p.steadyAvgFps)} FPS (${fmt3(c53p.steadyAvgGpuMs)} ms)`,
        sta: `${fmt1(c54p.steadyAvgFps)} FPS (${fmt3(c54p.steadyAvgGpuMs)} ms)`,
        badge: 'win',
        delta: `+${fmt1(((c54p.steadyAvgFps / c53p.steadyAvgFps) - 1) * 100)}% faster`,
        why: 'GPU-mipmapped AVIF textures + leaner static worker/runtime path cut PreZ/VisBuf overhead (-0.18 ms)',
      },
      {
        dim: '3-World Active-Flight Wire Bandwidth',
        dyn: `${fmt2(c53p.flightTotalWireMB)} MB`,
        sta: `${fmt2(c54p.flightTotalWireMB)} MB`,
        badge: 'win',
        delta: `${fmt1(((c54p.flightTotalWireMB / c53p.flightTotalWireMB) - 1) * 100)}% less wire`,
        why: '3D-Hilbert LOD-band VMS1 slices share tighter rANS4 codebooks + VgsGapPageCache hits RAM at 0 B',
      },
      {
        dim: 'Studio Avg Wire & Resident VRAM',
        dyn: `${fmt2(c53s.avgWireStreamedMB)} MB / ${fmt2(c53s.avgResidentMB)} MB`,
        sta: `${fmt2(c54s.avgWireStreamedMB)} MB / ${fmt2(c54s.avgResidentMB)} MB`,
        badge: 'win',
        delta: '-4.2% wire · -4.6% VRAM',
        why: 'Pre-packed 4-page Hilbert VMS1 slices eliminate transient request-batch entropy overhead',
      },
      {
        dim: 'S4 Basalt Citadel 16 MB 4G Convergence (same harness)',
        dyn: `${c53st.scenario4_citadel4G.avgConvergeMs} ms`,
        sta: `${c54st.scenario4_citadel4G.avgConvergeMs} ms`,
        badge: 'win',
        delta: `-${c53st.scenario4_citadel4G.avgConvergeMs - c54st.scenario4_citadel4G.avgConvergeMs} ms (-7.4%)`,
        why: 'Zero server-side rANS4 encoding latency — CDN serves pre-compressed VMS1 bytes immediately',
      },
      {
        dim: 'S6 Emerald Cloister 36 MB Wire & Evictions',
        dyn: `${fmt2(c53st.scenario6_cloisterTight36_4G.wireMB)} MB (${c53st.scenario6_cloisterTight36_4G.evictions} evict)`,
        sta: `${fmt2(c54st.scenario6_cloisterTight36_4G.wireMB)} MB (${c54st.scenario6_cloisterTight36_4G.evictions} evict)`,
        badge: 'win',
        delta: '-1.9% wire · -38% evicts',
        why: 'Tighter Hilbert locality + RAM gap-page cache prevents redundant tight-pool refetch churn',
      },
      {
        dim: 'PBR Texture Footprint & Live WAN World Load',
        dyn: '42.92 MB (149 JPEGs · 21.3s WAN)',
        sta: '20.95 MB (5 WTX1 AVIF 4:4:4 · 2.75s)',
        badge: 'win',
        delta: '-51.2% size · 7.7× WAN',
        why: 'BT.709 Cb-nulled AVIF 4:4:4 (37.5–40.0 dB, 1.91° normal err) + 1-req WTX1 + ?r= parallel HTTP/2',
      },
      {
        dim: 'Perceptual Quality, Hitches & Drops (S1–S6)',
        dyn: `0.9921 SSIM · 39.8 dB (1/6 exact) · 0 drops`,
        sta: `0.9921 SSIM · 39.8 dB (1/6 exact) · 0 drops`,
        badge: 'tie',
        delta: '100% Bit-Exact Parity',
        why: 'Identical VMZ8 lossless meshlet decode, 37.65 dB pooled-MSE PSNR, 0 cracks, 1.00× waste',
      },
      {
        dim: 'S5 Fjord / S6 Cloister 4G Teleport Latency (same harness)',
        dyn: `${c53st.scenario5_fjord4G.avgConvergeMs} / ${c53st.scenario6_cloisterTight36_4G.avgConvergeMs} ms`,
        sta: `${c54st.scenario5_fjord4G.avgConvergeMs} / ${c54st.scenario6_cloisterTight36_4G.avgConvergeMs} ms`,
        badge: 'trade',
        delta: '+90–92 ms Range tax',
        why: 'Expected multi-file HTTP Range overhead vs single cross-asset VGM8 POST — still 0 drops & sub-600ms!',
      },
      {
        dim: 'Active-Flight GPU & Backend Infrastructure',
        dyn: `${fmt1(c53p.flightAvgGpuFps)} FPS · 8-thread Node server`,
        sta: `${fmt1(c54p.flightAvgGpuFps)} FPS · Zero Server (CDN)`,
        badge: 'win',
        delta: '-6,654 LOC · $0 Server',
        why: 'C² simplex water + dis-occlusion ping-pong Hi-Z keeps >600 GPU-FPS while hosting purely statically',
      },
    ];
    document.querySelector('#staticVsDynamicTable tbody').innerHTML = vsRows
      .map(
        (r) => `
      <tr>
        <td><strong>${r.dim}</strong></td>
        <td class="r mono" style="color: var(--text-muted);">${r.dyn}</td>
        <td class="r mono" style="color: var(--text); font-weight: 600;">${r.sta}</td>
        <td class="r mono"><span class="delta-${r.badge}">${r.delta}</span></td>
        <td style="font-size: 12.5px; color: var(--text-muted);">${r.why}</td>
      </tr>`
      )
      .join('');
  }

  // ── 5. WIRE BANDWIDTH COLLAPSE & VRAM/BUS TRAFFIC ─────────────────────────
  const WIRE_AXIS = ['C0', 'C5', 'C8', 'C11', 'C13', 'C14f', 'C15', 'C18', 'C26', 'C32', 'C39', 'C41', 'C48', 'C50', 'C51A', 'C52A', 'C52B', 'C53', 'C54'];
  const findByCycle = (arr, cyc) => {
    if (cyc === 'C50') return arr.find((x) => x.cycle === 'C50' || x.cycle === 'C50C') || null;
    return arr.find((x) => x.cycle === cyc) || null;
  };

  new Chart(document.getElementById('wireChart'), {
    type: 'line',
    data: {
      labels: WIRE_AXIS,
      datasets: [
        {
          label: '3-World Flight Wire (MB)',
          data: WIRE_AXIS.map((c) => findByCycle(perf, c)?.wireMB ?? null),
          borderColor: C.violet,
          backgroundColor: rgba(C.violet, 0.1),
          fill: true,
          borderWidth: 2.5,
          spanGaps: true,
          tension: 0.2,
          pointRadius: 3.2,
        },
        {
          label: 'S5 Fjord 56MB Wire (MB)',
          data: WIRE_AXIS.map((c) => findByCycle(D.streamSeries, c)?.s5Wire ?? null),
          borderColor: C.cyan,
          borderWidth: 2.1,
          spanGaps: true,
          tension: 0.2,
          pointRadius: 3,
        },
        {
          label: 'S6 Cloister 36MB Wire (MB)',
          data: WIRE_AXIS.map((c) => findByCycle(D.streamSeries, c)?.s6Wire ?? null),
          borderColor: C.amber,
          borderWidth: 2.1,
          spanGaps: true,
          tension: 0.2,
          pointRadius: 3,
        },
        {
          label: 'S1 Canyon 6-Stop Wire (MB)',
          data: WIRE_AXIS.map((c) => findByCycle(D.streamSeries, c)?.s1Wire ?? null),
          borderColor: C.gold,
          borderWidth: 2.1,
          spanGaps: true,
          tension: 0.2,
          pointRadius: 3,
        },
        {
          label: 'Studio 2-Asset Wire (MB)',
          data: WIRE_AXIS.map((c) => findByCycle(studio, c)?.wireMB ?? null),
          borderColor: C.emerald,
          borderWidth: 2.3,
          spanGaps: true,
          tension: 0.2,
          pointRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid } },
        y: {
          beginAtZero: true,
          grid: { color: C.grid },
          title: { display: true, text: 'Compressed Wire Streamed (MB)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            label: (ctx) => (ctx.raw == null ? null : ` ${ctx.dataset.label}: ${fmt2(ctx.raw)} MB`),
          },
        },
      },
    },
  });

  new Chart(document.getElementById('vramBusChart'), {
    type: 'line',
    data: {
      labels: studio.map((s) => s.cycle),
      datasets: [
        {
          label: 'Studio Resident VRAM (MB)',
          data: studio.map((s) => s.vramMB),
          borderColor: C.cyan,
          backgroundColor: rgba(C.cyan, 0.14),
          fill: true,
          borderWidth: 2.4,
          tension: 0.2,
          pointRadius: 2.8,
          yAxisID: 'y',
        },
        {
          label: 'Steady Bus Upload (B/frame, log)',
          data: studio.map((s) => s.busB),
          borderColor: C.gold,
          borderDash: [4, 3],
          borderWidth: 2.2,
          tension: 0.15,
          pointRadius: 2.8,
          yAxisID: 'y1',
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 13 } },
        y: {
          min: 0,
          max: 24,
          grid: { color: C.grid },
          title: { display: true, text: 'Resident VRAM (MB)', color: C.cyan },
        },
        y1: {
          type: 'logarithmic',
          position: 'right',
          min: 300,
          max: 100000,
          grid: { drawOnChartArea: false },
          title: { display: true, text: 'Steady Bus Upload (B/frame)', color: C.gold },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const s = studio[items[0].dataIndex];
              return `${s.cycle} — ${s.title}`;
            },
            label: (ctx) =>
              ctx.datasetIndex === 0
                ? ` Resident VRAM: ${fmt2(ctx.raw)} MB`
                : ` Steady Bus: ${fmtInt(ctx.raw)} B/frame`,
          },
        },
      },
    },
  });

  // ── 6. FAST-4G STREAMING CONVERGENCE, SMOOTHNESS & SCENARIO CARDS ─────────
  // Exclude the transient pre-exact-span C18a spike (4,776ms / 28,200 drops) from the clean timeline curves
  // so S1/S4/S5/S6 detail from 250ms–1,750ms is razor-sharp, while citing C18a in the S6 card and ledger.
  const stream = D.streamSeries.filter((s) => s.cycle !== 'C18a');
  const streamLabels = stream.map((s) => s.cycle);

  new Chart(document.getElementById('convChart'), {
    type: 'line',
    data: {
      labels: streamLabels,
      datasets: [
        {
          label: 'S4 Citadel 16MB Tight (ms)',
          data: stream.map((s) => s.s4Conv),
          borderColor: C.coral,
          borderWidth: 2.3,
          tension: 0.22,
          pointRadius: 3,
        },
        {
          label: 'S6 Cloister 36MB Tight (ms)',
          data: stream.map((s) => s.s6Conv),
          borderColor: C.amber,
          borderWidth: 2.3,
          spanGaps: true,
          tension: 0.22,
          pointRadius: 3,
        },
        {
          label: 'S5 Fjord 56MB Teleports (ms)',
          data: stream.map((s) => s.s5Conv),
          borderColor: C.violet,
          borderWidth: 2.2,
          spanGaps: true,
          tension: 0.22,
          pointRadius: 3,
        },
        {
          label: 'S1 Canyon 6-Stop Teleports (ms)',
          data: stream.map((s) => s.s1Conv),
          borderColor: C.cyan,
          backgroundColor: rgba(C.cyan, 0.1),
          fill: true,
          borderWidth: 2.4,
          tension: 0.22,
          pointRadius: 3,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } },
        y: {
          beginAtZero: true,
          grid: { color: C.grid },
          title: { display: true, text: 'Avg Convergence Latency (ms)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const s = stream[items[0].dataIndex];
              return `${s.cycle} — ${s.title}`;
            },
            label: (ctx) => (ctx.raw == null ? null : ` ${ctx.dataset.label}: ${fmtInt(ctx.raw)} ms`),
          },
        },
      },
    },
  });

  new Chart(document.getElementById('smoothnessChart'), {
    type: 'line',
    data: {
      labels: streamLabels,
      datasets: [
        {
          type: 'bar',
          label: 'Total Dropped Pages (S1–S6)',
          data: stream.map((s) => s.totalDrops),
          backgroundColor: rgba(C.coral, 0.35),
          borderColor: C.coral,
          borderWidth: 1,
          yAxisID: 'y',
          order: 4,
        },
        {
          label: 'S3 Tight-32MB EndFB',
          data: stream.map((s) => s.s3EndFB),
          borderColor: C.amber,
          borderWidth: 2.1,
          tension: 0.2,
          pointRadius: 2.6,
          yAxisID: 'y',
          order: 2,
        },
        {
          label: 'S2 4G Flight AvgFB',
          data: stream.map((s) => s.s2AvgFB),
          borderColor: C.cyan,
          borderWidth: 2.3,
          tension: 0.2,
          pointRadius: 2.8,
          yAxisID: 'y',
          order: 1,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      interaction: { mode: 'index', intersect: false },
      scales: {
        x: { grid: { color: C.grid }, ticks: { maxRotation: 0, autoSkip: true, maxTicksLimit: 12 } },
        y: {
          beginAtZero: true,
          grid: { color: C.grid },
          title: { display: true, text: 'Fallback Clusters & Dropped Pages (Lower ↓)', color: C.tick },
        },
      },
      plugins: {
        tooltip: {
          callbacks: {
            title: (items) => {
              const s = stream[items[0].dataIndex];
              return `${s.cycle} — ${s.title}`;
            },
          },
        },
      },
    },
  });

  // Live Pure-Static 6-Scenario Cards (floor-free in-page timing; denominators = hosted static VGS1 + meta.gz packs)
  const ls = D.latestStream;
  const s1Stops = ls.scenario1_canyonTeleports.stops || [];
  const s1Warm = s1Stops.slice(1).map((s) => s.convergeMs);
  const s1WarmStr = s1Warm.length
    ? ` (${Math.round(Math.min(...s1Warm))}–${Math.round(Math.max(...s1Warm))} ms warm)`
    : '';
  const scenarioDefs = [
    {
      id: 'S1 · UNTHROTTLED',
      name: 'Sun Canyon 6-Stop Teleports',
      badge: `${ls.scenario1_canyonTeleports.droppedPages} drops · ${fmt2(ls.scenario1_canyonTeleports.wasteRatio)}×`,
      metrics: [
        ['Avg Conv (in-page)', `${ls.scenario1_canyonTeleports.avgConvergeMs} ms${s1WarmStr}`],
        ['Wire / Hosted', `${fmt2(ls.scenario1_canyonTeleports.totalWireMB)} MB (${ls.scenario1_canyonTeleports.wireVsAssetPct}%)`],
        ['Exact @300ms', `${ls.scenario1_canyonTeleports.exactAt300ms}/6 stops (${ls.scenario1_canyonTeleports.exactAt120ms}/6 @120ms)`],
        ['Stay Flicker', `${ls.scenario1_canyonTeleports.maxFlickerMae} MAE`],
      ],
    },
    {
      id: 'S2 · FAST-4G',
      name: 'Sun Canyon Continuous Flight',
      badge: `${ls.scenario2_canyonFlight4G.droppedPages} drops · ${fmt2(ls.scenario2_canyonFlight4G.wasteRatio)}×`,
      metrics: [
        ['Avg Fallbacks', `${fmtInt(ls.scenario2_canyonFlight4G.avgFallbacks)} (-93%)`],
        ['Wire / Hosted', `${fmt2(ls.scenario2_canyonFlight4G.wireMB)} MB (${ls.scenario2_canyonFlight4G.wireVsAssetPct}%)`],
        ['Avg GPU / CPU', `${fmt2(ls.scenario2_canyonFlight4G.avgGpuMs)} / ${fmt2(ls.scenario2_canyonFlight4G.p95CpuMs)} ms`],
        ['VRAM / Budget', `${fmt1(ls.scenario2_canyonFlight4G.vramMB)} / ${ls.scenario2_canyonFlight4G.budgetMB} MB`],
      ],
    },
    {
      id: 'S3 · TIGHT 32MB',
      name: 'Sun Canyon Tight-Pool Thrash',
      badge: `${ls.scenario3_canyonTightThrash4G.droppedPages} drops · ${fmt2(ls.scenario3_canyonTightThrash4G.wasteRatio)}×`,
      metrics: [
        ['End Fallbacks', `${ls.scenario3_canyonTightThrash4G.avgEndFallbacks} (from 7,851!)`],
        ['Wire / Hosted', `${fmt2(ls.scenario3_canyonTightThrash4G.wireMB)} MB (${ls.scenario3_canyonTightThrash4G.wireVsAssetPct}%)`],
        ['Pages Installed', `${fmtInt(ls.scenario3_canyonTightThrash4G.pagesInstalled)}`],
        ['VRAM / Budget', `${fmt1(ls.scenario3_canyonTightThrash4G.vramMB)} / ${ls.scenario3_canyonTightThrash4G.budgetMB} MB`],
      ],
    },
    {
      id: 'S4 · TIGHT 16MB',
      name: 'Basalt Citadel 16 MB Stress',
      badge: `${ls.scenario4_citadel4G.droppedPages} drops · ${fmt2(ls.scenario4_citadel4G.wasteRatio)}×`,
      metrics: [
        ['Avg Conv (in-page)', `${ls.scenario4_citadel4G.avgConvergeMs} ms`],
        ['PSNR @250ms', `${fmt1(ls.scenario4_citadel4G.pooledPsnr250ms)} dB (${ls.scenario4_citadel4G.exactAt250ms}/5 exact)`],
        ['Wire / Hosted', `${fmt2(ls.scenario4_citadel4G.wireMB)} MB (${ls.scenario4_citadel4G.wireVsAssetPct}%)`],
        ['Clean Evictions', `${fmtInt(ls.scenario4_citadel4G.evictions)}`],
      ],
    },
    {
      id: 'S5 · FAST-4G',
      name: 'Rimefrost Fjord 56 MB World',
      badge: `${ls.scenario5_fjord4G.droppedPages} drops · ${fmt2(ls.scenario5_fjord4G.wasteRatio)}×`,
      metrics: [
        ['Avg Conv (in-page)', `${ls.scenario5_fjord4G.avgConvergeMs} ms`],
        ['End Fallbacks', `${ls.scenario5_fjord4G.avgEndFallbacks}`],
        ['Wire / Hosted', `${fmt2(ls.scenario5_fjord4G.wireMB)} MB (${ls.scenario5_fjord4G.wireVsAssetPct}%)`],
        ['VRAM / Budget', `${fmt1(ls.scenario5_fjord4G.vramMB)} / ${ls.scenario5_fjord4G.budgetMB} MB`],
      ],
    },
    {
      id: 'S6 · TIGHT 36MB',
      name: 'Emerald Cloister 36 MB Tight',
      badge: `${ls.scenario6_cloisterTight36_4G.droppedPages} drops · ${fmt2(ls.scenario6_cloisterTight36_4G.wasteRatio)}×`,
      metrics: [
        ['Avg Conv (in-page)', `${ls.scenario6_cloisterTight36_4G.avgConvergeMs} ms`],
        ['End Fallbacks', `${fmt1(ls.scenario6_cloisterTight36_4G.avgEndFallbacks)}`],
        ['Wire / Hosted', `${fmt2(ls.scenario6_cloisterTight36_4G.wireMB)} MB (${ls.scenario6_cloisterTight36_4G.wireVsAssetPct}%)`],
        ['VRAM / Budget', `${fmt1(ls.scenario6_cloisterTight36_4G.vramMB)} / ${ls.scenario6_cloisterTight36_4G.budgetMB} MB`],
      ],
    },
  ];

  document.getElementById('scenarioCards').innerHTML = scenarioDefs
    .map(
      (s) => `
    <div class="scenario-card">
      <div class="scenario-top">
        <span class="scenario-id">${s.id}</span>
        <span class="tag qual">${s.badge}</span>
      </div>
      <div class="scenario-name">${s.name}</div>
      <div class="scenario-metrics">
        ${s.metrics.map(([k, v]) => `<div>${k}<br/><strong>${v}</strong></div>`).join('')}
      </div>
    </div>`
    )
    .join('');

  // ── 7. FIVE WORLDS + X-RAY & STUDIO GALLERY + LIGHTBOX ────────────────────
  const GALLERY = [
    {
      id: 'canyon',
      label: '1 · Sun Canyon (107.5M)',
      shots: [
        {
          img: 'images/canyon_hero.jpg',
          title: 'Sanctum of the Sun — Hero Vista',
          meta: '2.69M / 107.48M tris · 1.13–1.20 ms GPU (837 FPS) · 8.2 MB static wire · 0 cracks',
          desc: 'Instanced CC0 Poly Haven sandstone cliff walls framing sunlit temple masonry with 2-mip XeGTAO, volumetric dust shafts, and warm atmospheric scattering.',
        },
        {
          img: 'images/canyon_statue.jpg',
          title: 'Inner Sanctum — Hero Laser-Scan Statue',
          meta: '2.16M vis tris · 0.98 ms GPU · 9.90 MB total 6-stop Canyon static wire',
          desc: 'High-density museum laser scan seamlessly streaming over HTTP/2 Range requests inside the shared 4 KB GPU arena alongside photogrammetry terrain cliffs.',
        },
        {
          img: 'images/canyon_aerial.jpg',
          title: 'Valley Aerial Sweep — Full 107.48M Effective Scale',
          meta: '5.92M vis tris · 56,201 active clusters · 1.46 ms GPU (686 FPS)',
          desc: 'Extreme draw-distance overview exercising continuous DAG LOD transitions, Chebyshev normal-cone culling, and compute per-triangle compaction.',
        },
      ],
    },
    {
      id: 'fjord',
      label: '2 · Rimefrost Fjord (34.9M)',
      shots: [
        {
          img: 'images/fjord_hero.jpg',
          title: 'Rimefrost Fjord — Aurora Borealis & C² Simplex Water',
          meta: '3.12M / 34.88M tris · 1.09–1.21 ms GPU (830 FPS) · 15.1 MB static wire',
          desc: 'Pluggable WGSL fjord biome hook with Aurora Borealis sky curtains, PCG2D starfield, C² 2D simplex gradient water ripples, and snow-capped basalt cliffs.',
        },
        {
          img: 'images/fjord_neptune.jpg',
          title: 'Neptune Shrine — 2.69M-Tri Laser-Scan Macro',
          meta: '2.40M vis tris · 1.12–1.19 ms GPU (839 FPS) · 668 FPS active flight',
          desc: 'Museum-grade Neptune scan rendered over dark wet basalt under crisp low-angle Arctic twilight with watertight orthographic shadows.',
        },
        {
          img: 'images/fjord_aerial.jpg',
          title: 'Rimefrost Polar Aerial',
          meta: '20.45 MB S5 static wire (34.7% of 58.9 MB hosted pack) · 0 EndFB · 0 drops',
          desc: 'Wide fjord sweep demonstrating 56 MB shared-arena residency and 0 dropped pages across multi-asset VGS1 HTTP/2 Range streaming.',
        },
      ],
    },
    {
      id: 'cloister',
      label: '3 · Emerald Cloister (44.0M)',
      shots: [
        {
          img: 'images/cloister_hero.jpg',
          title: 'Emerald Cloister — Flooded Jade Mirror Pool',
          meta: '2.13M / 44.00M tris · 1.08–1.20 ms GPU (833 FPS) · 12.2 MB static wire',
          desc: 'Weathered Khmer Angkor ruins over a dark flooded jade mirror-pool with analytic simplex ripples, emerald canopy shafts, and 2-mip XeGTAO.',
        },
        {
          img: 'images/cloister_ta_prohm.jpg',
          title: 'Ta Prohm Relief — Dense Carved Photogrammetry',
          meta: '1.12M vis tris · 1.21 ms GPU · FEM L² degree-2 normal preservation · 0 cracks',
          desc: 'Intricate carved stone relief highlighting seamless continuous LOD transitions without visible popping or silhouette tearing.',
        },
        {
          img: 'images/cloister_archway.jpg',
          title: 'Strangler-Root Archway — Tight 36 MB VRAM View',
          meta: '1.72M vis tris · 0.92 ms GPU · 18.84 MB S6 static wire (beat C53 server!)',
          desc: 'Deep occlusion corridors validating ping-pong Hi-Z dis-occlusion rescue and camera+LOD tiered LRU eviction under a 36 MB VRAM ceiling.',
        },
      ],
    },
    {
      id: 'archipelago',
      label: '4 · Aurelian Archipelago (25.5M)',
      shots: [
        {
          img: 'images/archipelago_hero.jpg',
          title: 'Aurelian Bay — Coral Sunset & Turquoise Reef',
          meta: '2.19M / 25.50M tris · 1.06 ms GPU · 9.9 MB static wire · 17.4 MB VRAM',
          desc: 'Warm Aegean coral-gold sunset archipelago built from CC0 limestone headlands, weathered timber harbor pier, coastal palms, and C² simplex reef waves.',
        },
        {
          img: 'images/archipelago_athena.jpg',
          title: 'Athena Acropolis — 2.61M-Tri Laser-Scan Macro',
          meta: '1.58M vis tris · 1.03 ms GPU · 12.7 MB cumulative wire · 0 fallbacks',
          desc: 'Monumental 2.61M-triangle Athena museum laser scan sculpted by low-angle sunset light alongside Griffin-Sphinx guardians and multi-component coastal palms.',
        },
        {
          img: 'images/archipelago_aerial.jpg',
          title: 'Aegean Sea-Arch & Outer Lagoon Aerial',
          meta: '1.57M vis tris · 1.13 ms GPU · 14.6 MB total 5-stop wire · 0 drops',
          desc: 'Full archipelago vista spanning Triton Strait, the towering natural limestone sea-arch, and the outer Mercury beacon spire streamed via VGS1 Range.',
        },
      ],
    },
    {
      id: 'amberwood',
      label: '5 · Amberwood Cathedral (41.4M)',
      shots: [
        {
          img: 'images/amberwood_hero.jpg',
          title: 'Amberwood Alpine Cathedral — 3D-Needle Conifer Nave',
          meta: '6.16M / 41.37M tris · 1.71 ms GPU · 10.8 MB static wire · 17.0 MB VRAM',
          desc: 'Solid 3D-needle alpine firs compiled with --merge-disconnected multi-component foliage LOD, golden autumn leaf-litter floor, and lichen-granite cliffs.',
        },
        {
          img: 'images/amberwood_retable.jpg',
          title: 'St. Anna Gothic Retable — 2.25M-Tri Laser-Scan Macro',
          meta: '2.29M vis tris · 1.41 ms GPU · 13.7 MB cumulative wire · 0 cracks',
          desc: 'Ultra-intricate medieval Gothic altar carving flanked by 2.53M-tri Townley Greyhounds and 2.19M-tri Pan & Bacchus sculptures under cerulean alpine sun.',
        },
        {
          img: 'images/amberwood_aerial.jpg',
          title: 'High Alpine Sanctuary & Forest Amphitheater',
          meta: '6.04M vis tris · 69,229 active clusters · 1.75 ms GPU · 15.0 MB total wire',
          desc: '6M+ active triangles/frame rendered cleanly at sub-2 ms GPU with BT.709 AVIF 4:4:4 WTX1 texture pack (4.74 MB, 7.7× faster live WAN load).',
        },
      ],
    },
    {
      id: 'xray',
      label: 'X-Ray & Studio Ground Truth',
      shots: [
        {
          img: 'images/canyon_meshlets.jpg',
          title: 'X-Ray — Per-Cluster Meshlet Coloring',
          meta: 'targetG=8 watertight cluster DAG · ~100 tris/cluster',
          desc: 'Each unique hue represents an individual GPU-culled micro-cluster selected dynamically on the continuous screen-space error cut.',
        },
        {
          img: 'images/canyon_frustum.jpg',
          title: 'X-Ray — Instance + Cluster Frustum & Hi-Z Culling',
          meta: 'Two-phase ping-pong Hi-Z + vis_tri_cull.wgsl (~75–83% tri compaction)',
          desc: 'Visualizes live GPU occlusion culling discarding backfacing, sub-pixel, and Hi-Z-occluded clusters and triangles before rasterization.',
        },
        {
          img: 'images/canyon_wireframe.jpg',
          title: 'X-Ray — Continuous Screen-Space Triangle Density',
          meta: 'τ = 1.0 px screen-space error · 1-draw r32uint VisBuffer',
          desc: 'Uniform screen-space triangle density from foreground statue details to distant sandstone mesas without abrupt LOD rings.',
        },
        {
          img: 'images/studio_citadel.jpg',
          title: 'Studio Ground Truth — Basalt Citadel (3.15M Tris)',
          meta: 'Bit-identical (MSE=0) close-up · 52.83 dB grazing · 0 cracks · 4.14 MB static wire',
          desc: 'Pixel-for-pixel verified against 100% uncompressed LOD-0 reference using degree-2 FEM L² projection and VGS1/VMZ8 seam zippering.',
        },
        {
          img: 'images/studio_reliquary.jpg',
          title: 'Studio Ground Truth — Obsidian Reliquary (2.36M Tris)',
          meta: '39.63 dB archway · 0.99564 SSIM · 0.26–0.37 ms GPU · 0 interior cracks',
          desc: 'Complex interior archways exercising Hi-Z occlusion culling and watertight shared boundary lattice locking.',
        },
        {
          img: 'images/studio_split.jpg',
          title: 'Studio Split — Virtualized vs Full LOD-0 Reference',
          meta: '0.99210 SSIM · 39.80 dB (5 finite views) + 1/6 exact · 37.65 dB pooled · 8.31 MB VRAM',
          desc: 'Side-by-side comparison proving static HTTP Range virtualized rendering at 15.2% active triangles is visually indistinguishable from full LOD-0.',
        },
      ],
    },
  ];

  const galleryTabs = document.getElementById('galleryTabs');
  const galleryGrid = document.getElementById('galleryGrid');
  let activeGalleryId = 'canyon';
  let activeShots = GALLERY[0].shots;
  let lbIndex = 0;

  const lb = document.getElementById('lightbox');
  const lbImg = document.getElementById('lbImg');
  const lbTitle = document.getElementById('lbTitle');
  const lbMeta = document.getElementById('lbMeta');
  const lbDesc = document.getElementById('lbDesc');

  function openLightbox(idx) {
    lbIndex = idx;
    const s = activeShots[idx];
    if (!s) return;
    lbImg.src = s.img;
    lbImg.alt = s.title;
    lbTitle.textContent = s.title;
    lbMeta.textContent = s.meta;
    lbDesc.textContent = s.desc;
    lb.classList.add('open');
  }

  function closeLightbox() {
    lb.classList.remove('open');
  }

  document.getElementById('lbClose').addEventListener('click', closeLightbox);
  lb.addEventListener('click', (ev) => {
    if (ev.target === lb) closeLightbox();
  });
  document.addEventListener('keydown', (ev) => {
    if (!lb.classList.contains('open')) return;
    if (ev.key === 'Escape') closeLightbox();
    if (ev.key === 'ArrowRight') openLightbox((lbIndex + 1) % activeShots.length);
    if (ev.key === 'ArrowLeft') openLightbox((lbIndex - 1 + activeShots.length) % activeShots.length);
  });

  function renderGallery(id) {
    activeGalleryId = id;
    const g = GALLERY.find((x) => x.id === id) || GALLERY[0];
    activeShots = g.shots;
    galleryTabs.querySelectorAll('.gallery-tab').forEach((b) => {
      b.classList.toggle('active', b.dataset.gal === id);
    });
    galleryGrid.innerHTML = g.shots
      .map(
        (s, idx) => `
      <article class="shot-card" data-idx="${idx}">
        <img src="${s.img}" alt="${s.title}" loading="lazy" />
        <div class="shot-meta">
          <h4>${s.title}</h4>
          <div class="telemetry">${s.meta}</div>
          <p>${s.desc}</p>
        </div>
      </article>`
      )
      .join('');
    galleryGrid.querySelectorAll('.shot-card').forEach((card) => {
      card.addEventListener('click', () => openLightbox(Number(card.dataset.idx)));
    });
  }

  GALLERY.forEach((g) => {
    const btn = document.createElement('button');
    btn.className = 'gallery-tab';
    btn.dataset.gal = g.id;
    btn.textContent = g.label;
    btn.addEventListener('click', () => renderGallery(g.id));
    galleryTabs.appendChild(btn);
  });
  renderGallery(activeGalleryId);

  // ── 8. SEARCHABLE, FILTERABLE 54-CYCLE OPTIMIZATION LEDGER ────────────────
  const LEDGER = [
    { c: 'C54g', sha: 'f0f6160', axes: ['arch', 'fps', 'wire'], title: 'Zero-Server Cleanup + Incremental Static Deployer (Remove Node Server & Legacy Codecs)', impact: '-6,654 LOC, 30 KB worker, Steady 787.2 FPS (1.27 ms), Flight wire 60.67 MB, Studio 4.15 MB / 8.33 MB VRAM' },
    { c: 'C54f', sha: '465d915', axes: ['qual'], title: 'PCG2D Hash + C² 2D Simplex Gradient Noise & 4-Octave Analytic Water Waves', impact: 'Eliminated periodic repeating square grid artifacts in Fjord, Archipelago & Cloister water & sky shaders' },
    { c: 'C54e', sha: '59f188c', axes: ['arch'], title: 'Non-Obstructive Mobile Responsive HUD, Clean View Toggle & Multi-Touch Orbit/Pinch/Pan', impact: '~90% unobstructed 3D viewport on mobile portrait & landscape; 1-finger orbit + 2-finger pinch-zoom/pan' },
    { c: 'C54d', sha: '614ae9a', axes: ['wire', 'conv'], title: 'BT.709 AVIF 4:4:4 PBR Textures (Cb-Nulled Nor/ARM) + 1-Req WTX1 Bundles + GPU Mipgen', impact: 'Textures 42.92→20.95 MB (-51.2%, 37.5–40.0 dB PSNR, 1.91° nor err); live WAN world load 21.3s→2.75s (7.7×!)' },
    { c: 'C54c', sha: '80ea34b', axes: ['conv', 'arch'], title: 'Chromium ?r=start-end HTTP Range Cache-Lock Fix + WAN RTT-Adaptive Gap Bridging', impact: 'Unlocked 20–24× parallel HTTP/2 Range fetches (7.8× faster cold WAN, 7 ms cached revisit) + 0ms RAM gap hits' },
    { c: 'C54b', sha: '2596e20', axes: ['wire', 'arch', 'conv'], title: 'VGS1/VMS1 Zero-Server Static Format (3D-Hilbert LOD Slices + Shared rANS4 + WMT1)', impact: '579.5 MB .vgm → 234.95 MB static .vgs; S4 conv 543→510 ms, Studio wire 4.32→4.15 MB, 0 drops / 1.00× waste' },
    { c: 'C54a', sha: 'e0020a6', axes: ['qual', 'arch'], title: 'Two-Phase Ping-Pong Hi-Z Dis-Occlusion Rescue + Worlds 4 & 5 (Archipelago & Amberwood)', impact: 'Zero dis-occlusion flicker when moving past pillars/arches; added 25.5M Archipelago & 41.4M Amberwood (253M total)' },
    { c: 'C53', sha: '4aa44c0', axes: ['conv', 'cpu'], title: 'Frame-1 Hi-Z + Closed-Form Water-Fill + -31% Decode + Staged-Bytes Cap', impact: 'S2 AvgFB 488→348 (-29%), S3 EndFB 56→0, S4 3/5 exact @250ms, CPU 0.83/1.60 ms, 0/0 hitches' },
    { c: 'C52B', sha: 'cc8e219', axes: ['wire', 'conv'], title: 'VMZ8 Seam-Edge Zippering + Order-1 Edgebreaker Context Coding', impact: 'Flight wire 108→64.1 MB (-41%), Studio wire 6.94→4.32 MB (-38%), S1 9.63 MB, 0 drops' },
    { c: 'C52A', sha: '305106f', axes: ['wire', 'conv'], title: 'VMZ7 Edgebreaker + 11-Bit 4-Way rANS4 + 3D Morton Page Packing', impact: 'Flight wire 108.4→77.4 MB (-29%), Studio VRAM 11.0→8.73 MB (-21%), S6 conv 796→545 ms' },
    { c: 'C51B', sha: '296c967', axes: ['fps', 'conv'], title: 'Watertight Orthographic Shadow Bypass-Cap + Single-Burst Studio Decode', impact: 'Flight GPU 632→712 FPS (1.40/1.98 ms, shadow pass -88% to -93%), S3 EndFB 478→152' },
    { c: 'C51A', sha: '3849afd', axes: ['qual', 'wire', 'fps'], title: 'Degree-2 Consistent FEM L² Projection + targetG=8 Watertight DAG', impact: 'SSIM 0.9897→0.9921, all 6 views improved (39.80 dB finite + 1/6 exact, 37.65 dB pooled), Wire -19%, Steady 695.7 FPS' },
    { c: 'C50C', sha: '6f65d2c', axes: ['fps', 'cpu'], title: 'Idempotent Static Cull Cache + Backface-First Tri-Cull + Camera+LOD LRU', impact: 'Steady 671.7 FPS (1.49 ms), Flight 632.7 FPS, CPU 1.10/1.73 ms, S5 conv 689→653 ms' },
    { c: 'C50A', sha: '77c818d', axes: ['cpu', 'fps'], title: 'O(1) Memoized Hot-Bypass Engine + Zero-Allocation Frame Loop', impact: 'CPU p95 2.53→1.80 ms (-29%), CPU max 4.4→2.8 ms, Steady 638→668.6 FPS' },
    { c: 'C49', sha: 'bc2bb69', axes: ['fps', 'conv'], title: 'Per-Instance Bypass + Lock-Free Tri-Cull + Specialized Studio PBR (560 B/f)', impact: 'Studio GPU 0.556→0.389 ms, Steady bus 656→560 B/f, S4 conv 975→871 ms' },
    { c: 'C48', sha: '517d9cc', axes: ['wire', 'conv', 'arch'], title: '2-Bit Ghost-Ancestor DAG Bypass (Eliminates Forced Ancestor Page Tax)', impact: 'S5 wire 46.6→35.9 MB (-23%), S5 conv 884→692 ms, S6 conv 1,083→775 ms, Studio wire 9.73→8.53 MB' },
    { c: 'C47', sha: 'd8dc889', axes: ['fps'], title: 'Packed NorArm + 20B ClusterMeta + Specialized Tile Resolve + SGPR Loads', impact: 'Steady 570→637.1 FPS (1.57 ms), Flight 552→582.7 FPS (1.62/2.81 ms)' },
    { c: 'C46', sha: '6f00f32', axes: ['cpu'], title: 'TypedArray Arena CPU Sweep + Burst Worker Flush + Zero-GC Queues', impact: 'CPU p50 1.33→1.03 ms, p95 1.97→1.63 ms, max 2.6→2.2 ms, 0/0 hitches' },
    { c: 'C45', sha: '073a974', axes: ['fps'], title: 'Compute vis_tri_cull.wgsl + 1-Draw Unified VisBuffer Compaction', impact: 'Steady 434→587.8 FPS (+36%!), Flight 469→551.0 FPS (+17%), ~75–83% dead tris culled' },
    { c: 'C44', sha: '0790e58', axes: ['conv'], title: 'Pipelined Fetch/Decode Worker Overlap + Subtree Peel Eviction', impact: 'S4 conv 1,294→970 ms (-25%), S5 952→884 ms, S6 1,143→1,083 ms, 0 drops' },
    { c: 'C43', sha: '4c808f2', axes: ['cpu', 'fps'], title: 'Zero-GC O(1) Topological Residency Engine + Flat Active Lists', impact: 'Studio GPU 0.484→0.414 ms, deterministic O(1) eviction scans across all worlds' },
    { c: 'C42', sha: 'b66c187', axes: ['fps'], title: '32B Pre-Cached Cluster Headers + 3-Word Vertex Decode in VisBuffer', impact: 'Steady 393→433.7 FPS (+10.3%), Flight 440→472.4 FPS (1.99/3.31 ms)' },
    { c: 'C41', sha: '3c12466', axes: ['conv', 'arch'], title: 'Zero-Drop S1–S6 Streaming Engine + Smooth-Flight Hi-Z', impact: 'Total drops 37→0 (permanent!), S2 AvgFB 2,904→899 (-69%), 1.00× waste ratio' },
    { c: 'C40', sha: '07da0eb', axes: ['fps'], title: 'GPU Instance Hi-Z + LOD-Prefix Compaction + 4×4 Hi-Z Sampling', impact: 'Steady 375→396.2 FPS, Flight 421→431.5 FPS, Studio wire 10.09→9.73 MB' },
    { c: 'C39', sha: '6efdd31', axes: ['wire'], title: 'VMZ6 Wire Codec (K=160 Adaptive Huffman / Golomb-Rice Prediction)', impact: 'Flight wire 108.3→107.0 MB, Studio conv 216.7→194.2 ms' },
    { c: 'C38', sha: '9c65c70', axes: ['arch'], title: '100% Scene-Agnostic Engine/Demo Decoupling + Pluggable WGSL Biome Hooks', impact: 'Zero world names or demo paths inside src/engine/; clean 3-world pluggable hooks' },
    { c: 'C36', sha: '8f37f3e', axes: ['cpu', 'wire'], title: 'Uniform 16 KB Pages + Byte-Balanced Multi-Socket Waves', impact: 'CPU p50 1.13→1.07 ms, p95 1.93→1.83 ms, CPU max 3.1→2.3 ms' },
    { c: 'C35', sha: 'bc81f65', axes: ['fps'], title: 'instVisMask Bitfield + 3-Load Vertex Fetch + Triplanar Branch Prune', impact: 'Steady 374→381.6 FPS, Flight 400→421.4 FPS (2.29/3.77 ms)' },
    { c: 'C34', sha: '3281e04', axes: ['fps', 'cpu'], title: 'Chebyshev Normal Cones on S² + Tighter Backface Cone Bounds', impact: 'CPU p50 1.30→1.10 ms, CPU max 4.0→2.9 ms, rAF max 34.4 ms' },
    { c: 'C30', sha: '813a33f', axes: ['fps'], title: 'Coalesced GPU IPCs + Active-Flight Shadow Cadence', impact: 'Flight GPU 321.5→385.0 FPS (+20%, 3.22→2.57 ms p50)' },
    { c: 'C28', sha: '2544d17', axes: ['fps'], title: '8×8 VisBuffer Tile Resolve + SFU-Free Fast PBR Math', impact: 'Steady 342.5→366.7 FPS (2.73 ms), Flight 305→321.5 FPS' },
    { c: 'C26', sha: '69abdef', axes: ['wire', 'conv'], title: 'VGM2 Global Cross-Asset SoA Streaming Chunks', impact: 'S1 conv 381→257 ms (-33%), Flight wire 117.7→111.9 MB, S5 conv 985→874 ms' },
    { c: 'C25', sha: '1f99d97', axes: ['fps'], title: 'Zero-rClusters Indirect Dispatch + 4-Mip LDS Hi-Z Pyramid', impact: 'Steady 283→336.9 FPS (+19%, broke sub-3ms!), Flight 254→298.5 FPS' },
    { c: 'C24', sha: '—', axes: ['qual'], title: 'Perceptual Crease & Cavity Weighted QEM Simplifier', impact: 'Studio Avg PSNR 39.07→40.44 dB (+1.37 dB), Masked PSNR 36.21→37.58 dB, 0 cracks' },
    { c: 'C22', sha: 'a05a6dc', axes: ['fps', 'conv'], title: 'GPU instMvpNorm Compute + 3-Bucket Indirect Draw Compaction', impact: 'Steady 229→284.0 FPS (+24%), Flight 205→253.2 FPS, Flight drops 39→0' },
    { c: 'C21', sha: 'e30a966', axes: ['cpu', 'arch'], title: 'Zero-Hitch O(1) Arena Eviction + 4 MB Coalesced Staging Buffer', impact: 'rAF hitches 19/2→0/0 (permanent!), CPU p95 11.1→2.83 ms, CPU max 46.6→4.5 ms' },
    { c: 'C20', sha: '63c603a', axes: ['fps', 'arch'], title: 'Hardware r32uint Visibility Buffer + 16×16 Deferred Tile Resolve', impact: 'Steady 124.5→232.5 FPS (+87%!), mainMs 4.75→1.48 ms, Flight 126→196 FPS' },
    { c: 'C18', sha: 'd646a55', axes: ['arch', 'conv'], title: '4 KB Exact-Span Shared Multi-Asset GPU Arena + 7-Pass Profiler', impact: 'S6 conv 4,776→1,213 ms (-75%), drops 28,200→52, Studio conv 745→250 ms' },
    { c: 'C14–15', sha: '—', axes: ['wire', 'conv'], title: '16 KB Spatial Pages + VMZ5 + zstd Streaming Server', impact: 'Studio wire 16.5→12.34 MB, S1 wire 25.8→20.7 MB, S3 EndFB 2,815→1,216' },
    { c: 'C10–11', sha: '—', axes: ['conv', 'wire'], title: 'Direct GPU Target-Cut Feedback + VGMZ Wire Codec', impact: 'S1 conv 1,084→539 ms (-50%), S1 wire 43.6→25.8 MB (-41%), drops 1,837→101' },
    { c: 'C6–7', sha: '—', axes: ['qual', 'wire'], title: '16-Bit Global Watertight Lattice + Compact 8B Vertices', impact: 'Interior cracks 17→0 (permanent!), Studio PSNR 29.61→39.58 dB (+9.97 dB), bus 74KB→592B/f' },
    { c: 'C0', sha: '—', axes: ['arch'], title: 'v0 Initial Baseline — Virtualized Mesh Prototype & Ground-Truth Harness', impact: '29.61 dB PSNR, 17 cracks, 51.97 MB wire, 74,103 B/f bus, 96 FPS steady (C18)' },
  ];

  const AXIS_META = {
    all: { label: 'All (42 Landmarks)', cls: '' },
    fps: { label: 'GPU / FPS', cls: 'fps' },
    wire: { label: 'Wire / Codec', cls: 'wire' },
    conv: { label: '4G Convergence', cls: 'conv' },
    qual: { label: 'Quality', cls: 'qual' },
    cpu: { label: 'CPU / Hitches', cls: 'cpu' },
    arch: { label: 'Architecture', cls: 'arch' },
  };

  let activeAxis = 'all';
  let searchQuery = '';
  const axisFilters = document.getElementById('axisFilters');
  const ledgerBody = document.querySelector('#ledgerTable tbody');

  function renderLedger() {
    const q = searchQuery.trim().toLowerCase();
    const rows = LEDGER.filter((item) => {
      if (activeAxis !== 'all' && !item.axes.includes(activeAxis)) return false;
      if (!q) return true;
      return (
        item.c.toLowerCase().includes(q) ||
        item.sha.toLowerCase().includes(q) ||
        item.title.toLowerCase().includes(q) ||
        item.impact.toLowerCase().includes(q)
      );
    });

    if (!rows.length) {
      ledgerBody.innerHTML = `<tr><td colspan="5" style="text-align:center;color:var(--text-muted);padding:24px;">No cycles matched "${q}".</td></tr>`;
      return;
    }

    ledgerBody.innerHTML = rows
      .map(
        (r) => `
      <tr>
        <td class="mono" style="font-weight:700;color:var(--gold);white-space:nowrap;">${r.c}</td>
        <td class="mono" style="color:var(--text-muted);white-space:nowrap;">${r.sha}</td>
        <td style="white-space:nowrap;">${r.axes
          .map((a) => `<span class="tag ${AXIS_META[a].cls}">${AXIS_META[a].label.split(' ')[0]}</span>`)
          .join('')}</td>
        <td><strong>${r.title}</strong></td>
        <td class="mono" style="font-size:12px;color:#c9d6ea;">${r.impact}</td>
      </tr>`
      )
      .join('');
  }

  Object.entries(AXIS_META).forEach(([key, meta]) => {
    const btn = document.createElement('button');
    btn.className = 'era-pill' + (key === 'all' ? ' active' : '');
    btn.dataset.axis = key;
    btn.textContent = meta.label;
    btn.addEventListener('click', () => {
      activeAxis = key;
      axisFilters.querySelectorAll('.era-pill').forEach((b) => b.classList.toggle('active', b === btn));
      renderLedger();
    });
    axisFilters.appendChild(btn);
  });

  document.getElementById('logSearch').addEventListener('input', (ev) => {
    searchQuery = ev.target.value;
    renderLedger();
  });
  renderLedger();

  // ── 9. STICKY NAV SCROLLSPY ───────────────────────────────────────────────
  const navLinks = Array.from(document.querySelectorAll('.nav-links a'));
  const sectionEls = navLinks
    .map((a) => document.querySelector(a.getAttribute('href')))
    .filter(Boolean);

  if ('IntersectionObserver' in window) {
    const obs = new IntersectionObserver(
      (entries) => {
        entries.forEach((entry) => {
          if (entry.isIntersecting) {
            const id = '#' + entry.target.id;
            navLinks.forEach((a) => a.classList.toggle('active', a.getAttribute('href') === id));
          }
        });
      },
      { rootMargin: '-25% 0px -65% 0px', threshold: 0 }
    );
    sectionEls.forEach((el) => obs.observe(el));
  }
})();
