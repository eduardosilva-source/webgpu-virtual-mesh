# Experiment Log: Autoresearch Multi-Axis Hill-Climbing (`webgpu-virtual-mesh`)

Every architectural, algorithmic, codec, streaming, and shader optimization is measured objectively on real hardware WebGPU (**AMD Radeon 8060S / RDNA-3**, Vulkan RADV, `timestamp-query` enabled) across three independent automated suites:

1. **`npm run bench` (Studio Perceptual Quality & Micro-Timing, `1280×720`, $\tau=1.0\text{ px}$, 24 MB Pool):** Pixel-for-pixel PSNR, SSIM, and interior crack comparison against full-fidelity LOD-0 ground truth across 6 viewpoints (`basalt_citadel` 3.15M tris + `obsidian_reliquary` 2.36M tris), plus a 4 MB 4G stress test.
2. **`npm run bench:stream` (6-Scenario Multi-World Streaming, Bandwidth & Stability, `1280×720`):** Convergence time, early pop-in PSNR, stationary flicker, wire MB, dropped pages, and waste ratio across *Sanctum of the Sun Canyon* (S1 unthrottled 6-stop, S2 Fast-4G 2-lap flight, S3 Tight-32MB 4G thrash), *Basalt Citadel* (S4 Tight-16MB 4G), *Rimefrost Fjord Sanctuary* (S5 56MB 4G), and *Emerald Canopy Cloister* (S6 Tight-36MB 4G).
3. **`npm run bench:perf` (7-Pass Steady GPU Breakdown & Active-Flight FPS/CPU/Hitch Stress, `1440×840`, Real `rAF`):** Steady-state 7-pass GPU timing across 6 hero/aerial views of all 3 worlds + 360 real `requestAnimationFrame` frames of live zoom/flight with burst streaming, measuring GPU FPS, rAF p95/max, hitches `>40ms/>60ms`, main-thread CPU p50/p95/max, flight wire MB, and drops.

---

## 1. Overnight Multi-Axis Pareto Summary (Baseline `d646a55` → Cycle 43 `4c808f2`)

| Axis | Metric | Baseline (`d646a55`) | Cycle 43 (`4c808f2`) | Gain |
| :--- | :--- | ---: | ---: | ---: |
| **Steady FPS (`1440×840`)** | 6-View Steady Avg GPU (`bench:perf`) | `10.421 ms` (`96.0 FPS`) | **`2.306–2.330 ms` (`429–434 FPS`)** | **4.5× faster** |
| **Flight FPS (`1440×840`)** | 3-World Live Flight GPU p50/p95 | `8.79 / 12.12 ms` (`115.1 FPS`) | **`1.99–2.03 / 3.31–3.37 ms` (`471–472 FPS`)** | **4.1× faster** |
| **Hitches & Frame Skips** | rAF Hitches `>40ms / >60ms` | `23 / 1` | **`0 / 0`** (`p95 34.0 ms`) | **Eliminated** |
| **CPU Usage** | Flight Main-Thread CPU p95 / Max | `12.5 / 53.3 ms` | **`2.10 / 2.7–3.3 ms`** (`-53%` feedback JS) | **6×–16× lower** |
| **Perceptual Quality** | Studio Avg PSNR / SSIM / Cracks | `39.07 dB` / `0.9884` / `0` | **`40.44 dB` / `0.98965` / `0 px`** | **+1.37 dB, 0 cracks** |
| **Wire & Convergence** | Studio Wire / Avg Conv (`bench`) | `11.10 MB` / `249.5 ms` | **`9.73 MB` / `188–193 ms`** | **-12% wire, -23% conv** |
| **Multi-World Streaming** | S1–S6 Drops / Waste | S5 `35`, S6 `17`, Flight `112` | **`0` drops / `1.00×` waste (6/6)** | **100% zero-drop** |
| **4G Flight Smoothness** | S2 Flight Avg Fallbacks / GPU | `3,539` / `7.58 ms` | **`908` / `2.25 ms`** | **-74% FB, 3.37× GPU** |
| **Library Architecture** | Demo/World Refs in `src/engine/` | Coupled (`canyon-renderer.ts`) | **`0` refs (100% generic library)** | **Fully decoupled** |

---

## 2. Multi-World GPU FPS, CPU & Hitch Trajectory (`npm run bench:perf`, Cycles 18–43)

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
| **43** | `4c808f2` | Zero-GC O(1) streaming/eviction CPU (`-53%` feedback, `-52%` victim) | **`2.330 ms` (429.1)** | **`2.03 / 3.37 ms` (470.9)** | `2.10 / 3.3 ms` | **`0 / 0`** | **`0`** | **KEEP (FINAL)** |

---

## 3. Studio Ground-Truth Perceptual Trajectory (`npm run bench`, Cycles 0–43)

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
| **43** | `cycle43-zerogc-topo-cpu` | **40.44** | **37.58** | **0.98965** | **0** | **14.90%** | **15.24** | **9.73** | **0.414** | **5.29×** | **656** | 193.0 ms | **KEEP (FINAL)** |

---

## 4. Multi-World Streaming Stability & Wire Trajectory (`npm run bench:stream`, Cycles 8–43)

| Cycle | Label | S1 Avg Conv | S1 Wire (Drop) | S2 4G Flight Wire (Drop / AvgFB / GPU) | S3 Tight 32MB Wire (Drop / Waste) | S4 Citadel 16MB 4G (Wire / Drop) | S5 Fjord 56MB 4G (Wire / Conv / Drop) | S6 Cloister 36MB 4G (Wire / Conv / Drop) | Val Errs |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **8** | `cycle8-baseline` | 1,084 ms | 43.64 MB (106) | 51.63 MB (273 / 5,873 / —) | 51.60 MB (622 / 1.45×) | 54.24 MB (836) | — | — | 0 |
| **14f** | `cycle14f-consolidated` | 509 ms | 23.48 MB (0) | 27.83 MB (0 / 2,688 / —) | 21.41 MB (26 / 1.01×) | 25.27 MB (1) | — | — | 0 |
| **18** | `cycle18-final` | 381 ms | 18.66 MB (0) | 22.31 MB (0 / 3,539 / 7.58 ms) | 18.40 MB (0 / 1.00×) | 20.25 MB (0) | 50.65 MB / 985 ms (35) | 36.82 MB / 1,213 ms (17) | 0 |
| **38** | `cycle38-generic-decouple` | 251 ms | 17.27 MB (0) | 21.53 MB (0 / 2,901 / 3.70 ms) | 17.28 MB (0 / 1.00×) | 19.33 MB (0) | 48.03 MB / 993 ms (26) | 36.75 MB / 1,241 ms (2) | 0 |
| **39** | `cycle39-vmz6-codec` | **250 ms** | 17.22 MB (0) | 21.26 MB (0 / 2,904 / 3.75 ms) | 17.26 MB (0 / 1.00×) | **19.04 MB** (6) | 47.59 MB / 977 ms (22) | 36.64 MB / 1,233 ms (9) | 0 |
| **41** | `cycle41-zero-drop-stream` | 253 ms | **16.61 MB** (**0**) | **21.18 MB** (**0** / **899** / 2.39 ms) | **16.49 MB** (**0** / **1.00×**) | 20.20 MB (**0**) | **46.98 MB** / 952 ms (**0**) | 36.10 MB / **1,143 ms** (**0**) | **0** |
| **42** | `cycle42-gpu-vis-resolve` | 254 ms | **16.61 MB** (**0**) | 21.19 MB (**0** / 908 / 2.27 ms) | **16.49 MB** (**0** / **1.00×**) | 20.15 MB (**0**) | 47.00 MB / **947 ms** (**0**) | **36.07 MB** / 1,156 ms (**0**) | **0** |
| **43** | `cycle43-zerogc-topo-cpu` | 261 ms | **16.61 MB** (**0**) | **21.18 MB** (**0** / 908 / **2.25 ms**) | **16.49 MB** (**0** / **1.00×**) | 20.25 MB (**0**) | **46.98 MB** / 955 ms (**0**) | 36.13 MB / 1,148 ms (**0**) | **0** |

---

## 5. Detailed Cycle Highlights (Cycles 19–43)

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
