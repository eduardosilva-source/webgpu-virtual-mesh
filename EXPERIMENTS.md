# Experiment Log: Autoresearch Multi-Axis Hill-Climbing (`webgpu-virtual-mesh`)

Every architectural, algorithmic, codec, streaming, and shader optimization is measured objectively on real hardware WebGPU (**AMD Radeon 8060S / RDNA-3**, Vulkan RADV, `timestamp-query` enabled) across three independent automated suites:

1. **`npm run bench` (Studio Perceptual Quality & Micro-Timing, `1280×720`, $\tau=1.0\text{ px}$, 24 MB Pool):** Pixel-for-pixel PSNR, SSIM, and interior crack comparison against full-fidelity LOD-0 ground truth across 6 viewpoints (`basalt_citadel` 3.15M tris + `obsidian_reliquary` 2.36M tris), plus a 4 MB 4G stress test.
2. **`npm run bench:stream` (6-Scenario Multi-World Streaming, Bandwidth & Stability, `1280×720`):** Convergence time, early pop-in PSNR, stationary flicker, wire MB, dropped pages, and waste ratio across *Sanctum of the Sun Canyon* (S1 unthrottled 6-stop, S2 Fast-4G 2-lap flight, S3 Tight-32MB 4G thrash), *Basalt Citadel* (S4 Tight-16MB 4G), *Rimefrost Fjord Sanctuary* (S5 56MB 4G), and *Emerald Canopy Cloister* (S6 Tight-36MB 4G).
3. **`npm run bench:perf` (7-Pass Steady GPU Breakdown & Active-Flight FPS/CPU/Hitch Stress, `1440×840`, Real `rAF`):** Steady-state 7-pass GPU timing across 6 hero/aerial views of all 3 worlds + 360 real `requestAnimationFrame` frames of live zoom/flight with burst streaming, measuring GPU FPS, rAF p95/max, hitches `>40ms/>60ms`, main-thread CPU p50/p95/max, flight wire MB, and drops.

---

## 1. Multi-Axis Pareto Summary (Baseline `d646a55` → Cycle 50)

| Axis | Metric | Baseline (`d646a55`) | Cycle 50 | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Steady FPS (`1440×840`)** | 6-View Steady Avg GPU (`bench:perf`) | `10.421 ms` (`96.0 FPS`) | **`1.489 ms` (`671.7 FPS`)** (`0.848 ms` / `1,180 FPS` warmed) | **7.00× faster** (`12.3×` warmed) |
| **Flight FPS (`1440×840`)** | 3-World Live Flight GPU p50/p95 | `8.79 / 12.12 ms` (`115.1 FPS`) | **`1.49 / 2.81 ms` (`632.7 FPS`)** | **5.50× faster** |
| **Hitches & Frame Skips** | rAF Hitches `>40ms / >60ms` | `23 / 1` | **`0 / 0`** (`p95 33.8 ms`, `max 34.5 ms`) | **Eliminated** |
| **CPU Usage** | Flight Main-Thread CPU p50/p95/Max | `— / 12.5 / 53.3 ms` | **`1.10 / 1.73 / 2.5 ms`** | **7×–21× lower** |
| **Perceptual Quality** | Studio Avg PSNR / SSIM / Cracks | `39.07 dB` / `0.9884` / `0` | **`40.44 dB` / `0.98965` / `0 px`** | **+1.37 dB, 0 cracks** |
| **Studio Wire / Bus / GPU** | Studio Wire / Steady Bus / Avg GPU | `11.10 MB` / `656 B/f` / `0.588 ms` | **`8.56 MB` / `560 B/f` / `0.262 ms` (`6.55×`)** | **-22.9% wire, -14.6% bus, `179 ms` conv** |
| **4G Multi-World Convergence** | S4 / S5 / S6 Fast-4G Avg Conv | `1,285 / 985 / 1,213 ms` | **`855 / 653 / 802 ms`** (`S5 34.63 MB`, `S6 37.17 MB`) | **-33% to -34% faster** |
| **Multi-World Streaming** | S1–S6 Drops / Waste | S5 `35`, S6 `17`, Flight `112` | **`0` drops / `1.00×` waste (6/6)** | **100% zero-drop** |
| **4G Flight Smoothness** | S2 Flight Avg Fallbacks / GPU | `3,539` / `7.58 ms` | **`630` / `1.66 ms`** | **-82% FB, 4.57× GPU** |
| **Library Architecture** | Demo/World Refs in `src/engine/` | Coupled (`canyon-renderer.ts`) | **`0` refs (100% generic library)** | **Fully decoupled** |

---

## 2. Multi-World GPU FPS, CPU & Hitch Trajectory (`npm run bench:perf`, Cycles 18–50)

| Cycle | Commit | Key Optimization | Steady GPU (FPS) | Flight GPU p50/p95 (GPU-FPS) | CPU p95/Max | Hitches >40/60 | Flight Drops | Verdict |
| :--- | :--- | :--- | ---: | ---: | ---: | ---: | ---: | :--- |
| **18** | `d646a55` | `cycle18-perf-baseline` (7-pass profiler) | `10.421 ms` (96.0) | `8.79 / 12.12 ms` (115.1) | `12.5 / 53.3 ms` | `23 / 1` | `112` | **BASELINE** |
| **19** | `b55b3b9` | Texel-snapped shadow cache, uniform split, 2D inst cull | `8.033 ms` (124.5) | `8.06 / 11.48 ms` (126.1) | `11.8 / 51.9 ms` | `23 / 1` | `119` | **KEEP** |
| **20** | `63c603a` | Hardware VisBuffer (`r32uint`) + 16×16 deferred resolve | `4.301 ms` (232.5) | `5.25 / 6.89 ms` (196.3) | `11.1 / 46.6 ms` | `19 / 2` | `99` | **KEEP** |
| **21** | `e30a966` | O(1) batch eviction, 4MB staging, global install pacing | `4.362 ms` (229.2) | `5.16 / 6.82 ms` (204.9) | `2.83 / 4.5 ms` | **`0 / 0`** | `0–39` | **KEEP** |
| **22** | `a05a6dc` | GPU `instMvpNorm`, 3-bucket `drawIndirect`, tight Hi-Z | `3.521 ms` (284.0) | `4.18 / 5.36 ms` (253.2) | `2.77 / 4.5 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **23** | `e6b8def` | `VMT3` uf16/8b `/meta` (-30%), persistent FDs, `zstd l=2` | `3.538 ms` (282.6) | `4.13 / 5.38 ms` (253.7) | `2.77 / 4.8 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **24** | `cab4499` | Perceptual crease/cavity QEM (`40.44 dB`), Studio fast-path | — (Studio +1.37 dB) | — | — | — | — | **KEEP** |
| **25** | `1f99d97` | Zero-`rClusters` VisBuffer, 4-mip LDS Hi-Z, LDS GTAO blur | `2.968 ms` (336.9) | `3.50 / 4.56 ms` (298.5) | `2.87 / 4.4 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **26** | `69abdef` | `VGM2` global cross-asset SoA (-10% wire) | `2.986 ms` (334.9) | `3.47 / 4.48 ms` (299.8) | `2.77 / 4.1 ms` | **`0 / 0`** | `2` | **KEEP** |
| **27** | `d744405` | Perspective-invariant Hi-Z bias, parallel tile emit | `2.920 ms` (342.5) | `3.41 / 4.34 ms` (305.0) | `2.73 / 4.5 ms` | **`0 / 0`** | `9` | **KEEP** |
| **28** | `2544d17` | 8×8 vis tiles, zero-branch `readPoolBits`, SFU-free PBR | `2.727 ms` (366.7) | `3.24 / 4.11 ms` (321.5) | `2.70 / 4.4 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **29** | `cd39ec3` | Two-phase coalesced feedback ring, branchless oct normals | `2.719 ms` (367.8) | `3.22 / 4.23 ms` (321.5) | `2.83 / 4.1 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **30** | `813a33f` | Coalesced WebGPU IPCs, smart flight shadow cadence | `2.725 ms` (367.0) | `2.57 / 4.00 ms` (385.0) | `2.67 / 3.9 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **31** | `9b22ac0` | 4-corner early-out 3×3 Hi-Z, coalesced 64b `readPoolU32` | `2.693 ms` (371.3) | `2.44 / 3.78 ms` (401.9) | `2.67 / 4.1 ms` | `1 / 0` | **`0`** | **KEEP** |
| **32** | `4f26f4e` | `zstd l=3` `VGM2`, fast stale eviction, `1.5ms` pacing | `2.735 ms` (365.6) | `2.36 / 3.88 ms` (403.4) | `2.27 / 3.7 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **33** | `ae9239d` | Fold volumetric into postprocess, eliminate `pageLastUsed` L2 storm | `2.682 ms` (372.9) | `2.38 / 3.78 ms` (406.0) | `2.17 / 4.0 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **34** | `3281e04` | Chebyshev normal cones on $S^2$ + exact local backface cull | `2.673 ms` (374.1) | `2.38 / 3.93 ms` (399.9) | `1.97 / 2.9 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **35** | `bc81f65` | Constant-cache `instVisMask`, 3-load unpack, triplanar prune | `2.621 ms` (381.6) | `2.29 / 3.77 ms` (421.4) | `1.93 / 3.1 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **36** | `8f37f3e` | Uniform 16KB pages, byte-balanced 4G waves, hysteresis | `2.615 ms` (382.5) | `2.25 / 3.66 ms` (419.9) | `1.83 / 2.3 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **37** | `e6608a7` | Zero-GC flat feedback scan + register-hoisted worker decode | `2.657 ms` (376.4) | `2.35 / 3.74 ms` (419.0) | `1.90 / 2.7 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **38** | `9c65c70` | **Complete generic engine decoupling + compile-time shader hooks** | `2.648 ms` (377.6) | `2.28 / 3.74 ms` (419.8) | `1.93 / 2.8 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **39** | `6efdd31` | **`VMZ6` wire codec** (`K=160`, direct Nor/Cav, restart-edge) | `2.669 ms` (374.6) | `2.27 / 3.73 ms` (421.4) | `1.97 / 2.5 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **40** | `07da0eb` | GPU instance Hi-Z, LOD-prefix cull, unified `firstVertex`, 4×4 Hi-Z | `2.524 ms` (396.2) | `2.29 / 3.60 ms` (431.5) | `1.90 / 2.9 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **41** | `3c12466` | **Zero-drop S1–S6**, Hi-Z warmup guard, smooth-flight Hi-Z | `2.544 ms` (393.1) | `2.16 / 3.58 ms` (439.8) | `2.17 / 3.0 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **42** | `b66c187` | Pre-cached 32B headers, front-to-back insts, 4-bucket, 3-word decode | **`2.306 ms` (433.7)** | **`1.99 / 3.31 ms` (472.4)** | `2.10 / 2.7 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **43** | `4c808f2` | Zero-GC O(1) streaming/eviction CPU (`-53%` feedback, `-52%` victim) | `2.330 ms` (429.1) | `2.03 / 3.37 ms` (470.9) | `2.10 / 3.3 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **44** | `0790e58` | Pipelined decode/fetch overlap, bottom-up stale subtree peel & slow-start | `2.320 ms` (431.0) | `2.01 / 3.35 ms` (473.2) | `2.05 / 3.1 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **45** | `073a974` | Compute per-triangle culling (`vis_tri_cull`), 1-draw VisBuffer, 2-mip XeGTAO | `1.701 ms` (588.0) | `1.62 / 3.12 ms` (551.0) | `1.95 / 2.8 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **46** | `6f00f32` | Zero-GC TypedArray streaming/arena CPU & stationary burst flush | `1.690 ms` (591.7) | `1.60 / 3.08 ms` (555.4) | **`1.63 / 2.2 ms`** | **`0 / 0`** | **`0`** | **KEEP** |
| **47** | `d8dc889` | GPU-packed NorArm, specialized VisResolve, 20B Hot Meta, SGPR tri-cull | `1.570 ms` (637.0) | `1.51 / 2.95 ms` (583.0) | `1.70 / 2.6 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **48** | `517d9cc` | Watertight 2-bit Ghost-Ancestor DAG bypass, subtree streaming, N-way tail | `1.591 ms` (628.5) | `1.58 / 3.18 ms` (565.9) | `2.33 / 3.4 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **49** | `bc2bb69` | Per-inst bypass isolation, 4-word bitmask tri-cull, Studio specialized PBR | `1.566 ms` (638.4) | `1.53 / 3.23 ms` (578.5) | `2.53 / 4.4 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **50A** | `77c818d` | O(1) memoized hot-bypass DAG, CSR adjacency, 4× span jump, unboxed sort | `1.496 ms` (668.6) | `1.62 / 3.25 ms` (561.9) | `1.80 / 2.8 ms` | **`0 / 0`** | **`0`** | **KEEP** |
| **50C** | *(HEAD)* | Pre-cached `uvMin`, backface-first tri-cull, idempotent cull/Hi-Z cache, 6f flight shadows | **`1.489 ms` (671.7)** (`0.848 ms` warmed) | **`1.49 / 2.81 ms` (632.7)** | **`1.73 / 2.5 ms`** | **`0 / 0`** | **`0`** | **KEEP (FINAL)** |

---

## 3. Studio Ground-Truth Perceptual Trajectory (`npm run bench`, Cycles 0–50)

| Cycle | Label | Avg PSNR (dB) | Masked PSNR | Avg SSIM | Cracks | Active Tris | VRAM (MB) | Wire (MB) | Avg GPU (ms) | Speedup | Steady Bus | Avg Conv | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0** | `v0-baseline` | 29.61 | 26.75 | 0.90179 | 17 | 20.13% | 19.23 | 51.97 | 0.528 | 3.77× | 74,103 | — | **BASELINE** |
| **1** | `cycle1-two-phase-hiz` | 30.99 | 28.12 | 0.93363 | 15 | 9.71% | 15.77 | 16.87 | 0.286 | 6.81× | 592 | — | **KEEP** |
| **5** | `cycle5-per-group-dag-v2` | 37.32 | 34.45 | 0.96962 | 1 | 13.49% | 20.43 | 32.25 | 0.462 | 3.96× | 28,720 | 803 ms | **KEEP** |
| **7** | `cycle7-16bit-lattice-compact8` | 39.58 | 36.71 | 0.98296 | **0** | 15.05% | 19.71 | 27.48 | 1.041* | 4.31× | 592 | — | **KEEP** |
| **14f** | `cycle14f-consolidated` (`.vgm` v3 / `16KB`) | 38.92 | 36.06 | 0.98789 | **0** | 16.88% | 18.36 | 13.90 | 0.538 | 5.81× | **656** | — | **KEEP** |
| **18** | `cycle18-final` (`VMT2` + `VMZ5` + 4KB Arena) | 39.07 | 36.21 | 0.98836 | **0** | 17.00% | 17.02 | 11.09 | 0.588 | 4.86× | **656** | 249.5 ms | **KEEP** |
| **24** | `cycle24-perceptual-qem` | **40.44** | **37.58** | **0.98965** | **0** | 15.58% | 15.85 | 10.17 | 0.480 | 4.95× | **656** | 217.8 ms | **KEEP** |
| **39** | `cycle39-vmz6-codec` (`VMZ6` `K=160`) | **40.44** | **37.58** | **0.98965** | **0** | 15.58% | 15.85 | 10.09 | 0.492 | 4.65× | **656** | 194.2 ms | **KEEP** |
| **40** | `cycle40c-inst-hiz-cull` (4×4 Hi-Z) | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | **15.24** | **9.73** | 0.484 | 4.66× | **656** | 193.0 ms | **KEEP** |
| **41** | `cycle41-zero-drop-stream` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | **15.24** | **9.73** | 0.484 | 4.66× | **656** | **188.3 ms** | **KEEP** |
| **43** | `cycle43-zerogc-topo-cpu` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | 15.24 | 9.73 | 0.414 | 5.29× | 656 | 193.0 ms | **KEEP** |
| **48** | `cycle48-ghost-dag-bypass` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | **13.46** | **8.53** | 0.556 | 3.80× | 656 | **179.3 ms** | **KEEP** |
| **49** | `cycle49-studio-gpu-s4-peel` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | 13.58 | 8.60 | 0.389 (`0.196` steady) | 4.45× | **560** | 185.7 ms | **KEEP** |
| **50** | `cycle50-cpu-lru-gpu` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | 13.52 | **8.56** | **0.262** (`0.11` close) | **6.55×** | **560** | **179.0 ms** | **KEEP (FINAL)** |

---

## 4. Multi-World Streaming Stability & Wire Trajectory (`npm run bench:stream`, Cycles 8–50)

| Cycle | Label | S1 Avg Conv | S1 Wire (Drop) | S2 4G Flight Wire (Drop / AvgFB / GPU) | S3 Tight 32MB Wire (Drop / Waste) | S4 Citadel 16MB 4G (Wire / Drop) | S5 Fjord 56MB 4G (Wire / Conv / Drop) | S6 Cloister 36MB 4G (Wire / Conv / Drop) | Val Errs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8** | `cycle8-baseline` | 1,084 ms | 43.64 MB (106) | 51.63 MB (273 / 5,873 / —) | 51.60 MB (622 / 1.45×) | 54.24 MB (836) | — | — | 0 |
| **14f** | `cycle14f-consolidated` | 509 ms | 23.48 MB (0) | 27.83 MB (0 / 2,688 / —) | 21.41 MB (26 / 1.01×) | 25.27 MB (1) | — | — | 0 |
| **18** | `cycle18-final` | 381 ms | 18.66 MB (0) | 22.31 MB (0 / 3,539 / 7.58 ms) | 18.40 MB (0 / 1.00×) | 20.25 MB (0) | 50.65 MB / 985 ms (35) | 36.82 MB / 1,213 ms (17) | 0 |
| **38** | `cycle38-generic-decouple` | 251 ms | 17.27 MB (0) | 21.53 MB (0 / 2,901 / 3.70 ms) | 17.28 MB (0 / 1.00×) | 19.33 MB (0) | 48.03 MB / 993 ms (26) | 36.75 MB / 1,241 ms (2) | 0 |
| **39** | `cycle39-vmz6-codec` | **250 ms** | 17.22 MB (0) | 21.26 MB (0 / 2,904 / 3.75 ms) | 17.26 MB (0 / 1.00×) | **19.04 MB** (6) | 47.59 MB / 977 ms (22) | 36.64 MB / 1,233 ms (9) | 0 |
| **41** | `cycle41-zero-drop-stream` | 253 ms | **16.61 MB** (**0**) | **21.18 MB** (**0** / **899** / 2.39 ms) | **16.49 MB** (**0** / **1.00×**) | 20.20 MB (**0**) | **46.98 MB** / 952 ms (**0**) | 36.10 MB / **1,143 ms** (**0**) | **0** |
| **42** | `cycle42-gpu-vis-resolve` | 254 ms | **16.61 MB** (**0**) | 21.19 MB (**0** / 908 / 2.27 ms) | **16.49 MB** (**0** / **1.00×**) | 20.15 MB (**0**) | 47.00 MB / **947 ms** (**0**) | **36.07 MB** / 1,156 ms (**0**) | **0** |
| **43** | `cycle43-zerogc-topo-cpu` | 261 ms | 16.61 MB (**0**) | 21.18 MB (**0** / 908 / 2.25 ms) | 16.49 MB (**0** / **1.00×**) | 20.25 MB (**0**) | 46.98 MB / 955 ms (**0**) | 36.13 MB / 1,148 ms (**0**) | **0** |
| **48** | `cycle48-ghost-dag-bypass` | **253 ms** | 15.19 MB (**0**) | 20.38 MB (**0** / **696** / 1.87 ms) | 15.54 MB (**0** / **1.00×**) | 19.24 MB / 975 ms (**0**) | 35.87 MB / 692 ms (**0**) | **37.18 MB** / 775 ms (**0**) | **0** |
| **49** | `cycle49-studio-gpu-s4-peel` | 260 ms | 15.18 MB (**0**) | 20.37 MB (**0** / 716 / 1.85 ms) | 15.48 MB (**0** / **1.00×**) | **18.93 MB** / 871 ms (**0**) | 35.53 MB / 689 ms (**0**) | 37.30 MB / **762 ms** (**0**) | **0** |
| **50** | `cycle50-cpu-lru-gpu` | **252 ms** | **15.16 MB** (**0**) | **20.24 MB** (**0** / **630** / **1.66 ms**) | **15.28 MB** (**0** / **1.00×**) | 19.04 MB / **855 ms** (**0**) | **34.63 MB / 653 ms** (**0**) | **37.17 MB** / 802 ms (**0**) | **0** |

---

## 5. Detailed Cycle Highlights (Cycles 19–50)

- **Cycles 19–22 (Hardware VisBuffer, Zero-Hitch Eviction & Indirect Buckets):**
  - Replaced redundant Pre-Z + full forward shading with a single-pass **`r32uint` Hardware Visibility Buffer + deferred screen-tile resolve** (`10.42 → 4.30 ms`), built O(1) amortized batch eviction + 4 MB coalesced staging + global frame install pacing (`53.3 → 4.5 ms` max CPU, **`23/1 → 0/0` hitches**), and added GPU-precomputed `instMvpNorm` + 3-bucket `drawIndirect` (`4.36 → 3.52 ms`, `284 FPS`).
- **Cycles 23–26 (`VMT3`, Perceptual QEM, Sub-3ms GPU & `VGM2`):**
  - Added `VMT3` uf16/8-bit `/meta` (-30% metadata wire) + persistent file descriptors; perceptual crease/cavity QEM jumped Studio PSNR **`39.07 → 40.44 dB`** (`0` cracks); eliminated `rClusters` indirection in VisBuffer + added 4-mip LDS Hi-Z & LDS bilateral GTAO blur (**breaking `<3 ms` at `2.97 ms` / `337 FPS`**); added `VGM2` global cross-asset SoA streaming (`-10%` flight wire).
- **Cycles 27–33 (8×8 Vis Tiles, Coalesced IPCs, Folded Volumetrics & `zstd l=3`):**
  - Shrunk deferred tile classification from `16×16 → 8×8` (2.5× fewer discarded edge pixels), removed SFU ops from PBR/GTAO, coalesced all multi-asset GPU feedback & uniform IPCs (`385–406 GPU-FPS` flight), added 4-corner early-out Hi-Z + coalesced 64-bit `readPoolU32`, folded volumetric light upsampling directly into HDR post-processing (saving 19.4 MB fullscreen `rgba16float` RMW), and eliminated `pageLastUsed` L2 write-storms (`2.68 ms` / `373 FPS` steady).
- **Cycles 34–37 (Chebyshev Normal Cones, Constant-Cache `instVisMask`, Uniform 16 KB Pages & Zero-GC Decode):**
  - Replaced heuristic normal cones with exact **Chebyshev minimum-enclosing spherical caps on $S^2$** + exact local-space backface culling under non-uniform instance scales; added 128-bit `instVisMask`, 3-load bit unpacking, and explicit-grad dominant-axis triplanar pruning (`382 FPS` steady, `421 GPU-FPS` flight); enforced uniform 16 KB pages + byte-balanced 4G waves + admission/eviction hysteresis (`1.83 / 2.3 ms` CPU p95/max); replaced per-frame Map scans with zero-GC flat arrays and hoisted worker decode bitstreams.
- **Cycle 38 (`9c65c70`) — Complete Generic Engine/Demo Decoupling:**
  - Replaced `canyon-renderer.ts` / `canyon_vgm.wgsl` with a **100% generic, reusable WebGPU library** (`src/engine/index.ts`, `scene-types.ts`, `scene-renderer.ts`, `virtual_mesh_scene.wgsl`, `default_scene_hooks.wgsl`). Moved all showcase biome shading into compile-time `VirtualMeshShaderHooks` (`src/world/shaders/{canyon,fjord,cloister}_hooks.wgsl`), removing runtime `themeId` GPU branching (`volMs: 0.088 → 0.078 ms`) and deleting 500+ lines of dead legacy code + a 16 MB unused shadow texture. Verified **`0` demo/world references** inside `src/engine/`.
- **Cycle 39 (`6efdd31`) — Generic `VMZ6` Wire Codec:**
  - Raised `Exp+RawBits` cutoff `K=16 → 160` (`|d| <= 79` direct byte symbols, cutting incompressible `s10:RawBits` ~49%), switched octahedral normals & cavity to direct wrapped 8-bit/6-bit residuals (0 raw bits, branchless decode) + wrapped 16-bit UV deltas, and added a causal restart-edge midpoint predictor for Edge-FIFO code-32 restarts. Rebuilt all 38 `.vgm` assets (**on-disk `-7.73%`, `483.2 → 445.9 MB`**), cutting Studio convergence **`216.7 → 194.2 ms`** (`-10.4%`) and lifting S4 `PSNR@250ms` `+1.1 dB` with 100% lossless bit-exact `40.44 dB / 0 cracks`.
- **Cycle 40 (`07da0eb`) — GPU Instance Hi-Z, Exact LOD-Prefix Culling, Unified `firstVertex` Draw & `4×4` Hi-Z:**
  - Added exact conservative per-instance LOD-prefix workgroup cutoffs (`visInstMaxWgX`) skipping 60–95% of unreachable fine-LOD workgroups, GPU instance-level Hi-Z culling in `reset_scene_indirect`, unified `vs_scene_vis`/`vs_scene_depth` using core `firstVertex` (`0` pipeline switches across 44 draws), Early-Z floor (`depthCompare='equal'`, zero `discard`), and `<=4×4` conservative Hi-Z (`steadyAvgGpuMs: 2.669 → 2.524 ms` / `396.2 FPS`, Studio wire **`10.09 → 9.73 MB`**, active tris `15.58% → 14.90%`).
- **Cycle 41 (`3c12466`) — Zero-Drop Streaming Across ALL S1–S6 & Smooth-Flight Hi-Z:**
  - Root-caused 100% of tight-pool S5/S6 drops to two generic bugs: (1) `virtual_mesh_scene.wgsl` missing `!waitingHizWarmup` on `isFallback` child requests blasted occluded pages over 4G on Frame 1 before Hi-Z existed, and (2) `StreamingManager.onGpuFeedback` silently wiped `readyToInstall` whenever `freeBlocks < 4` even with 700+ dead off-screen stale pages in VRAM. Also fixed `setDirectCamera()` wiping `prevHizValid` on every smooth-flight frame.
  - Result: **`0` drops and `1.00×` waste across ALL 6 streaming scenarios (S1–S6!)**, S2 4G flight fallbacks **`-68.2%` (`2,829 → 899`)** & GPU **`-33.4%` (`3.59 → 2.39 ms`)**, S5 drops `51 → 0`, S6 drops `8 → 0` (`-110 ms` conv, `-36%` fallbacks, `-1.35 MB` wire), flight GPU jumped to `440–443 GPU-FPS`, and Studio convergence hit `188.3 ms`.
- **Cycle 42 (`b66c187`) — Pre-Cached `32B` Cluster Headers, Front-to-Back Instances, 4-Bucket Draw & 3-Word Decode:**
  - Moved `instHizMask` into `SceneControlBlock` (`112 B`), binding `cPagePool` at compute slot 8 (still exact WebGPU 1.0 Core limit of 8) so `cull_scene` pre-caches `(h0, h1, h2Packed, dataBaseWord)` ONCE per visible cluster into `32 B VisibleInstCluster` — eliminating ~80M `rPagePool` header loads/frame and 1 serial memory latency hop in `vs_scene_vis`, `vs_scene_depth`, and `fs_vis_tile`. Added `<0.0005 ms` zero-GC front-to-back per-instance sorting, 4 tight `firstVertex` buckets (`<=48/84/112/128` tris), contiguous 3-word bitstream vertex decoding (6→3 loads/vert, 0 FP divs), orthographic shadow fast-path, and `nd > 0` GTAO early-out.
  - Result: **`steadyAvgGpuMs: 2.544 → 2.306 ms` (`433.7 FPS`, `prezMs -15.6%`, `mainMs -5.2%`)**, **`flightAvgGpuFps: 439.8 → 472.4 GPU-FPS` (`1.99 ms` median, `506 GPU-FPS` Fjord, `503 GPU-FPS` Cloister)**, S2 flight GPU `2.27 ms`, S5 conv `947 ms`, `0` drops, `0/0` hitches, visually verified spotless across all 3 worlds.
- **Cycle 43 (`4c808f2`) — Zero-GC O(1) Streaming & Eviction CPU Engine:**
  - Replaced recursive DAG ancestor re-walks with a single-pass O(V+E) flat-array topological sweep (`dagTopoOrder`), replaced per-frame `Set` hashing with `Uint32Array` generation stamps and native V8 `Float64Array.sort()` on exact 48-bit packed `(prio, lod, pageId)` keys, split `SharedGpuPageArena` span admission into O(1) exact-4-block + `>4`-block spans built once/frame via two-phase feedback, embedded victim fields directly on `ResidentEntry` with lazy Step 3/4 sorting, and coalesced contiguous staging copies.
  - Result: Over 120 tight-pool Fjord flight frames, **`onGpuFeedback` CPU dropped `-52.7%` (`198.4 → 93.9 ms`)**, **`buildVictimBatch` dropped `-51.8%` (`29.9 → 14.4 ms`)**, total main-thread JS CPU dropped **`-33.4%` (`-0.93 ms/frame`)**, Studio GPU hit `0.414 ms` (`5.29×` vs ref), S2 flight GPU hit `2.25 ms`, with **`0` drops and `1.00×` waste across all S1–S6**.
- **Cycles 44–47 (`0790e58` → `d8dc889`) — Pipelined Decode, GPU Per-Triangle Culling, Single-Draw VisBuffer & Specialized Resolve:**
  - Overlapped network fetch with off-thread worker decoding (`onFetched` slot release), added bottom-up stale subtree peel & progressive slow-start (`14→28→48→72`), moved per-triangle frustum/backface/subpixel/Hi-Z culling into compute (`vis_tri_cull.wgsl`) feeding ONE unified VisBuffer `drawIndirect`, upgraded to 2-mip XeGTAO, GPU-packed `NorArm` textures, 20B/24B hot/cold `ClusterMeta`, and specialized `fs_vis_tile` pipelines — pushing steady Worlds FPS from **`429 → 637 FPS`** and flight GPU-FPS from **`471 → 583 GPU-FPS`**, with `0/0` hitches and `0` drops.
- **Cycle 48 (`517d9cc`) — Watertight 2-Bit Ghost-Ancestor DAG Bypass & Subtree-Coherent Streaming:**
  - Built [`src/engine/dag-residency.ts`](src/engine/dag-residency.ts) packing 2-bit `(groupReady, groupForceRefine)` per group directly into existing `pageTableBuffer`, skipping 20–34% of un-drawn intermediate ancestor downloads/VRAM while preserving 100% watertight zero-crack cuts across every install, rollback, and eviction (with `hotBypassStamp` sibling protection). Added subtree-coherent `lod <= 2` scheduling, N-way byte-balanced tail work-stealing, HTTP/1.1 pipeline pre-queueing, and multithreaded `zstd` (`ZSTD_c_nbWorkers=2`).
  - Result: **S5 Fjord 4G `-22.9%` wire (`46.53 → 35.87 MB`) & `-19.7%` conv (`862 → 692 ms`)**, **S6 Cloister 36MB 4G `-25.4%` conv (`1,039 → 775 ms`, `EndFB -97.9%`)**, **S1 wire `-17.0%` (`18.30 → 15.19 MB`)**, **S4 conv `-86 ms`**, Studio wire `9.73 → 8.53 MB`, all with **`0` drops and `1.00×` waste**.
- **Cycle 49 — Tight-Pool Single-Wave Peel, Per-Instance Cut-Level Bypass Isolation, Lock-Free Tri-Cull & Specialized Studio GPU Pipeline:**
  - Enabled bottom-up same-camera stale parent peel + tight-pool micro-trickle cushion in [`gpu-pool.ts`](src/engine/gpu-pool.ts) and RTT-adaptive fast-link wave ramp in [`streaming-manager.ts`](src/engine/streaming-manager.ts) / [`multi-stream.ts`](src/engine/multi-stream.ts) (**S4 conv `975 → 871 ms` (`-10.7%`), wire `19.24 → 18.93 MB`, `PSNR@250 +0.3 dB`; S1 `@300ms` `+7.0 dB` on `sanctum_entry`; S5 `689 ms / 35.53 MB`; S6 `762 ms`**).
  - Added exact **Per-Instance Cut-Level Bypass Isolation** (`bypassCountByLod`, `lodCutoffsMinLodBefore`, bit-15 `visInstMaxWgX` flag) so distant/shadow instances above `maxBypassedLod` skip `forceMinWgX` & `isForceRefine`, replaced 128-way LDS `atomicAdd` in [`vis_tri_cull.wgsl`](src/engine/shaders/vis_tri_cull.wgsl) with a 4-word lock-free bitmask ballot + single-atomic `finalize_tri_cull`, and deferred cold `ClusterMeta` reads + reused `lCam` in `cull_scene` (**Worlds steady `638.4 FPS` / `1.566 ms` all-time record; flight `578.5 GPU-FPS` at `106.70 MB` wire, `0/0` hitches, `0` drops**).
  - Overhauled Studio GPU pipeline ([`renderer.ts`](src/engine/renderer.ts), [`cull_select.wgsl`](src/engine/shaders/cull_select.wgsl), [`render_mesh.wgsl`](src/engine/shaders/render_mesh.wgsl)) with 24B/56B hot/cold `ClusterMeta`, pre-cached 24B `VisibleCluster` headers, 4-bucket `firstVertex` `drawIndirect`, dedicated 7-interpolant `vs_main_shaded`/`fs_main_shaded` PBR pipeline, stationary-steady idempotent Hi-Z cache, and dead-matrix removal (**Studio GPU `-30%` cold / `-38.4%` warmed steady at `0.196 ms` = `5,102 FPS`, steady bus `656 → 560 B/f` (`-14.6%`), bit-exact `40.44 dB` / `0.98965` SSIM / `0` cracks**).
- **Cycle 50 (`77c818d` → `49629d9` → HEAD) — O(1) Memoized Hot-Bypass CPU Overhaul, Camera+LOD-Tiered Stale LRU & Worlds GPU/Flight Surge:**
  - **50A (`77c818d`) — Flight CPU Overhaul:** Root-caused and eliminated $O(2^{10})$ unmemoized ancestor walks in `DagResidencyState.hasHotBypassAncestor()` via 2-state HOT/COLD generation memoization + O(1) `pageBypassedParents` & `pageReadyGroupCount` counters, pre-flattened CSR adjacency tables, O(N) 32-bucket LOD counting sort, 4× block-jump span scanning in [`shared-pool.ts`](src/engine/shared-pool.ts), zero-closure CSR topological sweep in [`streaming-manager.ts`](src/engine/streaming-manager.ts), and unboxed 53-bit `Float64Array` native sorting in [`multi-stream.ts`](src/engine/multi-stream.ts) (**flight CPU p50/p95/max `1.47/2.53/4.4 → 1.07/1.80/2.8 ms`**, `arena.victimBuild -76%`, `arena.prepareAdmit -65%`, `0/0` hitches).
  - **50B (`49629d9`) — Bandwidth, Eviction & Decode Pool:** Added LOD-tiered stale LRU in [`gpu-pool.ts`](src/engine/gpu-pool.ts) and Camera+LOD-tiered stale LRU (`tier = min(7, lod + (prevCam ? 0 : 2))`) in [`shared-pool.ts`](src/engine/shared-pool.ts) so shared mid/coarse ancestors stay resident across multi-stop teleports instead of getting evicted ahead of dead fine leaves, upgraded [`decode-pool.ts`](src/engine/decode-pool.ts) to 12 page-weighted & decode-aware workers, and split UV/non-UV decode loops in [`meshlet-decoder.ts`](src/engine/meshlet-decoder.ts) (**S5 Fjord 4G `689 → 648–653 ms` & `35.53 → 34.61–34.63 MB` (`17.5%`, `-19%` evicts)**, **S2 AvgFB `716 → 618–630`**, **Studio conv `185.7 → 179.0 ms` & wire `8.56 MB`**, `0` drops / `1.00×` waste).
  - **50C — Worlds GPU & Active Flight Surge:** Pre-cached `uvMin` (`h3`) + `bu`/`bv` inside existing 32B `VisibleInstCluster` (zero `rPagePool` header loads in `fs_vis_tile`), added exact `pBitOff + posBits > 64` conditional 3rd-word loads, backface-first (`det <= 0`) + mip-0 fast-path + parallel 3-corner Hi-Z in [`vis_tri_cull.wgsl`](src/engine/shaders/vis_tri_cull.wgsl), CPU-normalized `sunDir`, 6-frame active-flight shadow cadence, and principled **Idempotent Stationary Cull & Hi-Z Caching** in [`scene-renderer.ts`](src/engine/scene-renderer.ts) (**Active Flight `578.5 → 632.7 GPU-FPS` (`+9.4%`, `705.4` Fjord, `648.8` Cloister, `543.9` Canyon)**, **S2 4G flight GPU `1.85 → 1.66 ms`**, **Steady `671.7 FPS` (`1.489 ms` 30 Hz headless) / `1,180 FPS` (`0.848 ms` avg, `736 B/f` bus) warmed back-to-back**, **Studio `0.262 ms` (`6.55×` vs ref)**, `0/0` hitches, `0` drops, `0` val/console errs).
