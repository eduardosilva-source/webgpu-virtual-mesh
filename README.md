# `webgpu-virtual-mesh`

**Generic, reusable virtualized micro-LOD geometry library & multi-world showcase for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler (`tools/vgm-builder`), streaming server (`server/index.mjs`), **100% scene-agnostic reusable WebGPU library (`src/engine/`)**, automated 3-suite hardware benchmark harness (`bench/`), and 3-world interactive showcase (`src/world/`, `src/demo/`). Instead of uploading entire multi-million-triangle worlds into GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — rendering up to **107.48 million effective virtualized triangles** across three visually distinct, 100% real CC0 photogrammetry & museum laser-scan worlds at **`687.4–689.6 FPS` steady (`1.455 ms` 30 Hz headless / `0.848 ms` = `1,180 FPS` warmed back-to-back)** and **`670–712 GPU-FPS` during active flight (`0/0` hitches, `0.83 / 1.60 ms` CPU p50/p95, `64.39 MB` total 3-world flight wire `-40.6%`!)** inside a unified **`36–56 MB` 4 KB-granular VRAM arena** (vs `~3.6 GB` uncompressed) with **`49.66 dB` Studio PSNR / `0.9921` SSIM**, **`4.32 MB` Studio wire (`-37.8%`) / `8.71 MB` VRAM / `189.9 ms` conv**, **`0` steady interior cracks**, **`0` dropped pages (`1.00×` waste)** across all 6 streaming scenarios, and **`0` WebGPU validation errors**.

---

## Using `src/engine/` as a Standalone WebGPU Library

`src/engine/` has **zero demo or world coupling** (`0` imports from `src/world/` or `src/demo/`). Any WebGPU game or engine can import directly from [`src/engine/index.ts`](src/engine/index.ts) and plug in its own scenes and custom WGSL shading hooks:

```ts
import {
  VirtualMeshRenderer,
  VirtualMeshSceneRenderer,
  type VirtualMeshSceneDefinition,
  type VirtualMeshShaderHooks,
} from './engine/index.ts';

// 1. Provide compile-time WGSL material, lighting, sky, floor & volumetric hooks (or omit for built-in defaults)
const shaderHooks: VirtualMeshShaderHooks = {
  sceneWgsl: myCustomSceneHooksWgsl,
  volumetricWgsl: myCustomVolumetricDensityWgsl,
  proceduralFloor: false,
};

// 2. Define any multi-asset instanced virtualized scene
const myScene: VirtualMeshSceneDefinition = {
  id: 'my_game_level',
  label: 'My Level',
  sunDir: [0.55, 0.72, 0.42],
  floorY: 0.0,
  assets: [ /* VirtualMeshAssetSpec[] pointing to compiled .vgm assets */ ],
  bookmarks: [ /* SceneCameraBookmark[] */ ],
  shaderHooks,
};

// 3. Register and run on any WebGPU canvas with automatic 4 KB SharedGpuPageArena,
//    Hardware VisBuffer + 8x8 tile resolve, GPU Hi-Z, GTAO, shadows, and 6-worker streaming
renderer.registerSceneFactory(myScene.id, (device, canvasFormat, onStatus) =>
  new VirtualMeshSceneRenderer(device, canvasFormat, myScene, onStatus)
);
await renderer.loadScene(myScene.id);
```

---

## Three High-Fidelity Virtualized Showcase Worlds

Switch seamlessly inside the **Inspector & Worlds** drawer between three completely distinct biomes built **100% from real CC0 Poly Haven photogrammetry** (UV-preserved 2K Diffuse + Cotangent Normal + ARM PBR maps) and **real public-domain multi-million-triangle ThreeDScans museum laser scans**:

### 1 · *Sanctum of the Sun Canyon* (**107.48M Effective Virtualized Triangles**)
Arid golden-hour red-rock desert gorge, 1.35M–2.07M-triangle museum laser scans (*Zenobia in Chains*, *Bayon Temple Lion*, *Theodoric the Great*), 2048×2048 texel-snapped virtualized PCF sun shadows, half-res 2-mip bilateral XeGTAO, warm canyon bounce GI, and shadow-mapped 3D volumetric sunbeams (**`1.37–1.61 ms` steady / `14.29 MB` flight wire**, **`0` drops**, **`9.64 MB`** sub-10 MB 6-stop wire, **`348` AvgFB** 4G flight & **`0` EndFB** tight-32MB).

| 1 · Sunlit Cavern Sanctum (**2.81M / 107.48M tris · 2.11 ms GPU**) | 2 · Museum Statue Micro-Detail (**2.30M / 107.48M tris · 2.02 ms GPU**) |
| :---: | :---: |
| ![Sanctum of the Sun Canyon Hero](docs/images/showcase_canyon_sanctum.jpg) | ![1.35M-Tri Laser-Scanned Statue Close-Up](docs/images/showcase_canyon_statue.jpg) |

| X-Ray: 128-Tri Streamed Micro-LOD Cluster Mosaic | ⚡ Freeze Camera & Inspect Cut (`F`) — Live GPU Frustum + Hi-Z Slice |
| :---: | :---: |
| ![Sanctum Micro-LOD Meshlet Mosaic](docs/images/showcase_canyon_meshlets.jpg) | ![Frozen Cyan Camera Frustum Slice](docs/images/showcase_canyon_frustum.jpg) |

### 2 · *Rimefrost Fjord Sanctuary* (**34.88M Effective Virtualized Triangles**)
Polar indigo twilight, live shimmering **Aurora Borealis** sky curtains, Arctic stars, mirror-reflective glacial fjord water, snow-capped dark coastal basalt sea-cliffs, and frosted glacier-stone laser scans (*Neptune* — 2.69M tris, *Oceanus* — 2.00M tris, *Storm-Eagle* — 541K tris) streaming in **`434 ms` avg convergence on Fast 4G** at **`20.16 MB` (`11.2%` of pack, `0` evicts, `0` EndFB)** (**`1.24–1.46 ms` steady / `725.0 GPU-FPS` & `28.47 MB` active flight**, **`0` drops / `1.00×` waste**).

| 1 · Aurora Borealis Glacial Fjord (**3.40M / 34.88M tris · 2.37 ms GPU**) | 2 · Neptune 2.69M-Tri Laser-Scan Macro (**2.28M / 34.88M tris · 1.90–2.08 ms GPU**) |
| :---: | :---: |
| ![Rimefrost Fjord Sanctuary Hero](docs/images/showcase_fjord_hero.jpg) | ![Neptune Museum Laser-Scan Macro](docs/images/showcase_fjord_neptune.jpg) |

### 3 · *Emerald Canopy Cloister* (**44.00M Effective Virtualized Triangles**)
Misty tropical rainforest canyon, dark flooded shallow jade temple mirror-pool over submerged mossy flagstones, emerald-gold canopy god-rays, gnarled strangler-fig stumps & giant fallen rainforest trunks, and real **Khmer Angkor** laser scans (*Ta Prohm False Pediment* — 2.10M tris, *Lolei Temple Gatekeeper* — 1.98M tris, *Prasat Krahom Vishnu Narasimha Relief* — 990K tris, *Prowling Panther* — 2.00M tris) converging in **`483 ms`** at **`19.17 MB` (`21.4%`, `-47.8%` wire vs C51!)** even under a **tight 36 MB Fast-4G budget** (**`1.36–1.70 ms` steady / `687.4 GPU-FPS` & `21.63 MB` active flight**, **`0` drops / `1.00×` waste**).

| 1 · Flooded Jade Angkor Cloister (**2.23M / 44.00M tris · 1.94 ms GPU**) | 2 · Strangler Gate Fallen-Trunk Archway (**1.52M / 44.00M tris · 1.68 ms GPU**) |
| :---: | :---: |
| ![Emerald Canopy Cloister Hero](docs/images/showcase_cloister_hero.jpg) | ![Strangler Gate Fallen-Trunk Archway](docs/images/showcase_cloister_archway.jpg) |

### Studio Ground-Truth Perceptual Benchmarks
Also includes `basalt_citadel` (**3.15M tris**) and `obsidian_reliquary` (**2.36M tris**) with live **Split-Screen Full-Fidelity LOD-0 Comparison** and **Freeze LOD / Inspect Frustum**:

| Basalt Citadel (3.15M tris, 17.2% active, 656 B/f bus) | Split-Screen: Virtualized (6.6% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

---

## Architecture Highlights

- **UV-Preserving Watertight Cluster DAG Compiler, `VMZ8` Seam-Zippered Edgebreaker Codec & 3D Spatial Page Packer (`tools/vgm-builder`, C++20 + OpenMP):**
  - Compiles multi-million-triangle photogrammetry meshes (`.vmesh2` with UVs & normals), raw laser scans (auto smooth normals + multi-ring cavity AO), and `.obj` / procedural meshes into `.vgm` v3.
  - Alternating-boundary 8-cluster grouping (`targetG = 8`), perceptual crease/cavity boundary-locked QEM simplification with analytical 1D optimal edge-segment fallback, **exact 3-point degree-2 Hammer-Stroud consistent FEM $L^2$ normal & cavity projection** with Dirichlet-locked seam boundaries, UV-seam preservation, exact **Chebyshev minimum-enclosing normal cones on $S^2$**, adaptive global fixed-point lattice quantization (`14-bit` UV / `15-bit` scans), **O(1) variable-bitwidth GPU bit-packing**, **3D Morton + nearest-centroid + parent-affinity 16 KB page packing** (`4.2×` tighter spatial page bounds) with **Morton-seeded greedy max-shared-vertex in-page cluster ordering**, and **`VMZ8` 19-stream predictive meshlet blobs** (Active-Frontier Edgebreaker ~2.0 bits/tri + **inter-cluster seam-edge zippering** copying ~19% of vertices & their exact normals/cavities/UVs across page seams in `<1 bit` + **page-wide 360° geometric normal accumulation** + multi-parallelogram with in-place Wiener-3/4 integer plane-lifting + interior/boundary normal residual split + multi-neighbor midpoint cavity OR exact integer 3D-guided affine UV prediction + `K=192` `Exp+RawBits`).
- **100% Generic GPU-Driven WebGPU Library (`src/engine/`):**
  - **GPU Instance Hi-Z + Exact LOD-Prefix & Watertight Shadow Bypass-Cap Culling (`virtual_mesh_scene.wgsl`, `scene-renderer.ts`):** Compact front-to-back per-instance frustum & LOD-prefix workgroup cutoffs, exact orthographic shadow error projection with watertight non-bypassed `shadowStopLod = maxBypassedLod + 1` cap (-88% to -93% shadow pass time), 128-bit GPU instance-level Hi-Z occlusion mask in `SceneControlBlock`, exact local-space spherical normal-cone backface culling, conservative `<= 4×4` Hi-Z occlusion culling with smooth-flight preservation, **Direct GPU Target-Cut Requesting** with Hi-Z warmup gating, and pre-cached 32-byte `VisibleInstCluster` headers across 4 tight `firstVertex`-encoded indirect buckets (`<=48 / 84 / 112 / 128` tris, `firstInstance = 0`, 100% WebGPU 1.0 Core).
  - **Single-Pass Hardware Visibility Buffer + 8×8 Tile Deferred Material Resolve:** Rasterizes `r32uint` visibility IDs + `depth32float` with 3-hop bit-packed vertex pulling (zero header loads in VS!), classifies active `8×8` screen tiles (`vis_classify.wgsl`), and shades each asset strictly on its visible tiles via contiguous 3-word bitstream decoding, analytical homogeneous barycentrics, cotangent TBN, explicit-grad dominant-axis triplanar pruning, and compile-time pluggable **`VirtualMeshShaderHooks`** (`default_scene_hooks.wgsl` or app-supplied hooks).
  - **4-Mip LDS Hi-Z + Half-Res Bilateral GTAO + Folded Volumetric HDR Post (`hiz_build.wgsl`, `gtao.wgsl`, `volumetric_light.wgsl`, `postprocess.wgsl`):** Single-pass 4-mip shared-memory Hi-Z reduction, half-res 3-slice opposite-pair GTAO with LDS bilateral denoising, shadow-mapped volumetric shafts folded directly into HDR bloom/ACES tonemapping.
- **Zero-GC Unified 4 KB GPU Arena, 6-Core Worker Pool & `VMT3` + `VZB8`/`VGM8` Per-Stream `rANS4` Streaming (`shared-pool.ts`, `streaming-manager.ts`, `rans-codec.ts`, `decode-worker.ts`, `multi-stream.ts`, `server/index.mjs`, `server/rans-worker.mjs`):**
  - **Unified `SharedGpuPageArena`:** Shares ONE bounded `GPUBuffer` dynamically across all assets in a world at 4 KB granularity with dual-ended allocation, O(1) exact-4-block contiguous span admission, zero-GC lazy-sorted size-class LRU eviction, opportunistic `priority=0` stale-only installs, and single-pass topological DAG demand propagation (-53% feedback CPU).
  - **Pre-Warmed 8-Thread Least-Busy `rANS4`/Order-1 Server + Water-Filled Split-Phase Web Worker Decoder:** Encodes global cross-asset `VGM8` and single-asset `VZB8` packets per-stream (20 chunks) with 4× unrolled histogram + `maxSym`-bounded 11-bit 4-way interleaved `rANS4` + 8-bit 6-context Order-1 Edgebreaker `rANS` across 8 least-busy pre-warmed `worker_threads` (`X-No-Compress: 1`, zero redundant zstd!) alongside Brotli `VMT3` `/meta` prefixes; 12 JIT-warmed browser Web Workers decode at `0.38 ms/page` (NoUV) / `0.50 ms/page` (UV) with zero-copy single-`ArrayBuffer` Transferable handoff, exact 6-socket water-filling wave scheduling, Frame-1 camera-cut Hi-Z requesting (`cull_warmup_requests`) + Hi-Z-culled LRU unlocking, and 4 MB coalesced staging uploads (`0/0` hitches).

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

### 6-Axis Pareto Progression (Baseline `d646a55` → Cycle 53)

| Optimization Axis | Metric | Baseline (`d646a55`) | Cycle 53 | Improvement |
| :--- | :--- | ---: | ---: | ---: |
| **1 · FPS (Steady 1440×840)** | 6-View Steady Avg GPU (`bench:perf`) | `10.421 ms` (`96.0 FPS`) | **`1.455 ms` (`687.4 FPS`)** (`0.848 ms` / **`1,180 FPS`** warmed) | **7.16× faster** (`12.3×` warmed) |
| **2 · FPS (Active Flight)** | 3-World Live-Stream Flight (`bench:perf`) | `8.79 / 12.12 ms` (`115.1 FPS`) | **`1.47 / 2.11 ms` (`670.1 FPS`)** (`725.0` Fjord, `687.4` Cloister, `597.8` Canyon) | **5.82× faster** (`p95 -82.6%`) |
| **3 · Hitching & Frame Skips** | rAF Hitches `>40ms / >60ms` (360 frames) | `23 / 1` (`max 62+ ms`) | **`0 / 0`** (`p95 33.93 ms`, `max 37.8 ms`) | **Zero hitches** |
| **4 · CPU Usage** | Flight Main-Thread CPU p50 / p95 / Max | `— / 12.5 / 53.3 ms` | **`0.83 / 1.60 / 3.1 ms`** | **8×–17× lower** |
| **5 · Perceptual Visual Error** | Studio Avg PSNR / SSIM / Interior Cracks | `39.07 dB` / `0.9884` / `0` | **`49.66 dB` / `0.99210` / `0 px`** (`99.00 dB` close-up) | **+10.59 dB, 0 cracks** |
| **6 · Active Flight & Studio Wire** | 3-World Flight Wire / Studio Wire & VRAM | `~140+ MB` / `11.10 MB` / `17.02 MB` | **`64.39 MB` flight (`-40.6%` vs C51!)** / **`4.32 MB`** Studio wire / **`8.71 MB`** VRAM / **`560 B/f`** | **-61.1% Studio wire, -48.8% VRAM** |
| **7 · 4G Multi-World Convergence** | S4 / S5 / S6 Fast-4G Avg Convergence | `1,285 / 985 / 1,213 ms` | **`543 / 434 / 483 ms`** (`S4 72.5 dB @250ms`, `S2 348 AvgFB`, `S3 0 EndFB`!) | **-56% to -60% faster** |
| **8 · Streaming Reliability** | Drops & Waste across ALL 6 Scenarios (S1–S6) | `112` flight drops; S5/S6 `35/17` | **`0` drops / `1.00×` waste (6/6)** | **100% zero-drop** |

### Multi-World Streaming Convergence, Stability & Wire Bandwidth (`npm run bench:stream`)

| Scenario | World / Pack Size | VRAM Budget | Network | Wire Streamed (% Pack) | Avg Convergence / Flight | Drops / Waste | Val Errs |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **S1 · Canyon 6-Stop Teleport** | Sun Canyon (107.5M tris · 70.2 MB) | 56 MB | Unthrottled | **9.64 MB** (13.7%) | **259 ms** (`106–117 ms` warm, `0.000` flicker) | **0** / **1.00×** | **0** |
| **S2 · Canyon Fast 2-Lap Flight** | Sun Canyon (107.5M tris · 70.2 MB) | 56 MB | Fast 4G (`35ms/25M`) | **12.83 MB** (18.3%) | **`1.54 ms` GPU** · **`348` AvgFB** (`-29%` vs C52B, `-90%` vs C18!) | **0** / **1.00×** | **0** |
| **S3 · Canyon Tight-Budget Revisit** | Sun Canyon (107.5M tris · 70.2 MB) | 32 MB | Fast 4G (`35ms/25M`) | **9.80 MB** (14.0%) | Tight 8-stop (**`0` EndFB**, `0` evict) | **0** / **1.00×** | **0** |
| **S4 · Basalt Citadel Multi-Jump** | Studio Sculpt (3.15M tris · 36.8 MB) | 16 MB | Fast 4G (`35ms/25M`) | **12.51 MB** (34.0%) | **543 ms** (**`72.5 dB` @250ms**, `+15.1 dB` vs C52B!) | **0** / **1.00×** | **0** |
| **S5 · Rimefrost Fjord 4-Stop** | Rimefrost Fjord (34.9M tris · 180.2 MB) | 56 MB | Fast 4G (`35ms/25M`) | **20.16 MB** (11.2%) | **434 ms** (**`0` EndFB**, **`0` evict**) | **0** / **1.00×** | **0** |
| **S6 · Emerald Cloister Tight 36 MB** | Emerald Cloister (44.0M tris · 89.7 MB) | 36 MB | Fast 4G (`35ms/25M`) | **19.17 MB** (21.4%) | **483 ms** (`710` evict, **`-47.8%` wire vs C51!**) | **0** / **1.00×** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (`npm run bench`, 1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) against full-fidelity LOD-0 ground truth:

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **49.66 dB** / **0.99210** (`99.00 dB / 1.0000` bit-exact on spire close-up, `52.83 dB` grazing) |
| **Interior Crack Pixels (all 6 steady viewpoints)** | **0 px** across all 6/6 views (`2 px` on 4 MB 4G stress) |
| **Active Triangles Rendered (% of source)** | **15.23%** (`6.6%` on close-up, `7.7%` grazing) |
| **Average Streamed Wire Bandwidth (`VMT3` + `VMZ8`/`VZB8` `rANS4` + Seam Zippering)** | **4.32 MB** (`-91.7%` vs Cycle 0, **`-37.8%` vs Cycle 51!**) |
| **Average Resident Geometry VRAM** | **8.71 MB** (`-54.7%` vs baseline, `-20.8%` vs Cycle 51!) |
| **Average Convergence Latency** | **189.9 ms** (`166–182 ms` warm views, **`-15.2 ms`** vs C52B!) |
| **GPU Frame Time vs Full-Fidelity Ref** | **`0.11 ms`** close-up (`15.0×`), **`0.15 ms`** archway (`12.0×`), **`0.355 ms`** avg (**`5.03×`**) |
| **Steady-State CPU→GPU Transfer** | **560 B/frame** (uniforms only across all 6/6 views) |
| **CPU Encode Time (p50)** | **0.10 ms** |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete 53-cycle autoresearch journal.

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — generic engine/demo decoupling (`src/engine/` vs `src/world/`), watertight Cluster DAG proof, `.vgm` v3 / `VMT3` / `VMZ8` / `VGM8` binary formats, Hardware Visibility Buffer + 8×8 tile resolve, unified 4 KB `SharedGpuPageArena`, 6-worker decode pool, and WGSL shaders.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical 53-cycle autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision across all 6 axes.

---

## Quick Start

### Prerequisites
- **Node.js** 20+ (tested on Node 24 with native `zlib.zstdCompress`)
- **g++** with C++20 & OpenMP (to compile `tools/vgm-builder`)
- **Python 3** + `Pillow` (to fetch & preprocess the CC0 photogrammetry & museum laser-scan packs)
- A **WebGPU-enabled browser** (Chrome/Edge/Chromium with WebGPU enabled)

### 1. Install Dependencies & Build Showcase Assets
```bash
npm install

# Studio Ground-Truth Sculpts (self-contained C++, ~10 seconds):
npm run build:assets

# Hero World 1 — Sanctum of the Sun Canyon (107.48M effective tris):
npm run build:canyon

# Hero Worlds 2 & 3 — Rimefrost Fjord Sanctuary & Emerald Canopy Cloister:
npm run build:worlds
```

You can also compile any external Wavefront `.obj` mesh directly:
```bash
./tools/vgm-builder/vgm-builder --input path/to/mesh.obj --out assets/my_mesh.vgm
```

### 2. Build & Launch the Showcase Demo
```bash
npm run build:web
npm run serve
```
Then open **`http://127.0.0.1:4173`** in a WebGPU-capable browser.

### 3. Run Benchmarks & Visual Captures
```bash
npm run bench            # Full perceptual PSNR/SSIM + GPU timing suite against LOD-0 ground truth
npm run bench:stream     # 6-scenario multi-world streaming convergence, stability & 4G bandwidth suite
npm run bench:perf       # 7-pass steady GPU breakdown + 3-world active-flight FPS, CPU & hitch suite
npm run capture:worlds   # Capture live WebGPU visual QA across all 3 showcase worlds
npm run check:trademarks # Verify zero trademarked brand references
```

---

## Controls & Keyboard Shortcuts

| Key / Input | Action |
| :--- | :--- |
| Left-Drag / Right-Drag / Scroll | Smooth 3D orbit, pan, and zoom |
| `W A S D` + `Q E` (`Shift` 3× turbo) | High-speed free-fly (`55 m/s` cruise / `165 m/s` Shift turbo) across every world |
| `F` | **Freeze Camera & Inspect Cut** — freezes GPU frustum & Hi-Z occlusion culling and pulls out to reveal the live cyan frustum slice! |
| `1` – `6` | Switch X-Ray modes (World PBR, Meshlet Mosaic, Detail Distance, Wireframe, Stream Radar, Normals) |
| Bottom-Right Cinema Bar | Jump to 6 curated camera bookmarks per world or toggle the **12-Stop Guided Tour** |

---

## Third-Party Open Data & Asset Credits

- **Arid Red-Rock, Nordic Basalt & Tropical Rainforest Photogrammetry + PBR Maps (CC0 1.0):** [Poly Haven](https://polyhaven.com/) (`namaqualand_*`, `rock_face_01`, `modular_fort_01`, `coastal_cliff_*`, `sea_rocks_*`, `moss_rock_*`, `tree_stump_*`, `fallen_tree_trunk_*`, `sandstone_*`, `snow_02`, `slate_*`, `moss_ground_*`).
- **Multi-Million-Triangle Museum Laser Scans (Public Domain / CC0):** [ThreeDScans.com](https://threedscans.com/) (*Zenobia in Chains*, *Theodoric the Great*, *Bayon Temple Lion*, *Neptune*, *Oceanus*, *Eagle*, *Ta Prohm False Pediment*, *Lolei Temple Guardian*, *Prasat Krahom Vishnu Narasimha Relief*, *Prowling Panther*).
