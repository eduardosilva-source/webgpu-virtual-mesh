# `webgpu-virtual-mesh`

**Generic, reusable virtualized micro-LOD geometry library & multi-world showcase for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler (`tools/vgm-builder`), streaming server (`server/index.mjs`), **100% scene-agnostic reusable WebGPU library (`src/engine/`)**, automated 3-suite hardware benchmark harness (`bench/`), and 3-world interactive showcase (`src/world/`, `src/demo/`). Instead of uploading entire multi-million-triangle worlds into GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — rendering up to **107.48 million effective virtualized triangles** across three visually distinct, 100% real CC0 photogrammetry & museum laser-scan worlds at **`688.5 FPS` steady (`1.452 ms` 30 Hz headless / `0.848 ms` = `1,180 FPS` warmed back-to-back)** and **`668–712 GPU-FPS` during active flight (`0/0` hitches, `0.93 / 1.53 ms` CPU, `77.37 MB` total 3-world flight wire `-28.6%`!)** inside a unified **`36–56 MB` 4 KB-granular VRAM arena** (vs `~3.6 GB` uncompressed) with **`49.66 dB` Studio PSNR / `0.9921` SSIM**, **`5.25 MB` Studio wire / `8.73 MB` VRAM**, **`0` steady interior cracks**, **`0` dropped pages (`1.00×` waste)** across all 6 streaming scenarios, and **`0` WebGPU validation errors**.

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
Arid golden-hour red-rock desert gorge, 1.35M–2.07M-triangle museum laser scans (*Zenobia in Chains*, *Bayon Temple Lion*, *Theodoric the Great*), 2048×2048 texel-snapped virtualized PCF sun shadows, half-res 2-mip bilateral XeGTAO, warm canyon bounce GI, and shadow-mapped 3D volumetric sunbeams (**`1.39–1.54 ms` steady / `16.98 MB` flight wire**, **`0` drops**, **`11.35 MB`** 6-stop wire in **`252 ms`**).

| 1 · Sunlit Cavern Sanctum (**2.81M / 107.48M tris · 2.11 ms GPU**) | 2 · Museum Statue Micro-Detail (**2.30M / 107.48M tris · 2.02 ms GPU**) |
| :---: | :---: |
| ![Sanctum of the Sun Canyon Hero](docs/images/showcase_canyon_sanctum.jpg) | ![1.35M-Tri Laser-Scanned Statue Close-Up](docs/images/showcase_canyon_statue.jpg) |

| X-Ray: 128-Tri Streamed Micro-LOD Cluster Mosaic | ⚡ Freeze Camera & Inspect Cut (`F`) — Live GPU Frustum + Hi-Z Slice |
| :---: | :---: |
| ![Sanctum Micro-LOD Meshlet Mosaic](docs/images/showcase_canyon_meshlets.jpg) | ![Frozen Cyan Camera Frustum Slice](docs/images/showcase_canyon_frustum.jpg) |

### 2 · *Rimefrost Fjord Sanctuary* (**34.88M Effective Virtualized Triangles**)
Polar indigo twilight, live shimmering **Aurora Borealis** sky curtains, Arctic stars, mirror-reflective glacial fjord water, snow-capped dark coastal basalt sea-cliffs, and frosted glacier-stone laser scans (*Neptune* — 2.69M tris, *Oceanus* — 2.00M tris, *Storm-Eagle* — 541K tris) streaming in **`505 ms` avg convergence on Fast 4G** at **`24.01 MB` (`12.6%` of pack, `0` evicts, `0` EndFB)** (**`1.37–1.44 ms` steady / `733.7 GPU-FPS` & `33.89 MB` active flight**, **`0` drops / `1.00×` waste**).

| 1 · Aurora Borealis Glacial Fjord (**3.40M / 34.88M tris · 2.37 ms GPU**) | 2 · Neptune 2.69M-Tri Laser-Scan Macro (**2.28M / 34.88M tris · 1.90–2.08 ms GPU**) |
| :---: | :---: |
| ![Rimefrost Fjord Sanctuary Hero](docs/images/showcase_fjord_hero.jpg) | ![Neptune Museum Laser-Scan Macro](docs/images/showcase_fjord_neptune.jpg) |

### 3 · *Emerald Canopy Cloister* (**44.00M Effective Virtualized Triangles**)
Misty tropical rainforest canyon, dark flooded shallow jade temple mirror-pool over submerged mossy flagstones, emerald-gold canopy god-rays, gnarled strangler-fig stumps & giant fallen rainforest trunks, and real **Khmer Angkor** laser scans (*Ta Prohm False Pediment* — 2.10M tris, *Lolei Temple Gatekeeper* — 1.98M tris, *Prasat Krahom Vishnu Narasimha Relief* — 990K tris, *Prowling Panther* — 2.00M tris) converging in **`545 ms`** at **`22.88 MB` (`24.1%`, `1` EndFB)** even under a **tight 36 MB Fast-4G budget** (**`1.38–1.60 ms` steady / `688.3 GPU-FPS` & `26.50 MB` active flight**, **`0` drops / `1.00×` waste**).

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

- **UV-Preserving Watertight Cluster DAG Compiler, `VMZ7` Edgebreaker Codec & 3D Spatial Page Packer (`tools/vgm-builder`, C++20 + OpenMP):**
  - Compiles multi-million-triangle photogrammetry meshes (`.vmesh2` with UVs & normals), raw laser scans (auto smooth normals + multi-ring cavity AO), and `.obj` / procedural meshes into `.vgm` v3.
  - Alternating-boundary 8-cluster grouping (`targetG = 8`), perceptual crease/cavity boundary-locked QEM simplification with analytical 1D optimal edge-segment fallback, **exact 3-point degree-2 Hammer-Stroud consistent FEM $L^2$ normal & cavity projection** with Dirichlet-locked seam boundaries, UV-seam preservation, exact **Chebyshev minimum-enclosing normal cones on $S^2$**, adaptive global fixed-point lattice quantization (`14-bit` UV / `15-bit` scans), **O(1) variable-bitwidth GPU bit-packing**, **3D Morton + nearest-centroid + parent-affinity 16 KB page packing** (`4.2×` tighter spatial page bounds), and **`VMZ7` 16-stream predictive meshlet blobs** (Active-Frontier Edgebreaker ~2.0 bits/tri + multi-parallelogram with in-place Wiener-3/4 integer plane-lifting + interior/boundary normal residual split + multi-neighbor midpoint cavity OR exact integer 3D-guided affine UV prediction + `K=192` `Exp+RawBits`).
- **100% Generic GPU-Driven WebGPU Library (`src/engine/`):**
  - **GPU Instance Hi-Z + Exact LOD-Prefix & Watertight Shadow Bypass-Cap Culling (`virtual_mesh_scene.wgsl`, `scene-renderer.ts`):** Compact front-to-back per-instance frustum & LOD-prefix workgroup cutoffs, exact orthographic shadow error projection with watertight non-bypassed `shadowStopLod = maxBypassedLod + 1` cap (-88% to -93% shadow pass time), 128-bit GPU instance-level Hi-Z occlusion mask in `SceneControlBlock`, exact local-space spherical normal-cone backface culling, conservative `<= 4×4` Hi-Z occlusion culling with smooth-flight preservation, **Direct GPU Target-Cut Requesting** with Hi-Z warmup gating, and pre-cached 32-byte `VisibleInstCluster` headers across 4 tight `firstVertex`-encoded indirect buckets (`<=48 / 84 / 112 / 128` tris, `firstInstance = 0`, 100% WebGPU 1.0 Core).
  - **Single-Pass Hardware Visibility Buffer + 8×8 Tile Deferred Material Resolve:** Rasterizes `r32uint` visibility IDs + `depth32float` with 3-hop bit-packed vertex pulling (zero header loads in VS!), classifies active `8×8` screen tiles (`vis_classify.wgsl`), and shades each asset strictly on its visible tiles via contiguous 3-word bitstream decoding, analytical homogeneous barycentrics, cotangent TBN, explicit-grad dominant-axis triplanar pruning, and compile-time pluggable **`VirtualMeshShaderHooks`** (`default_scene_hooks.wgsl` or app-supplied hooks).
  - **4-Mip LDS Hi-Z + Half-Res Bilateral GTAO + Folded Volumetric HDR Post (`hiz_build.wgsl`, `gtao.wgsl`, `volumetric_light.wgsl`, `postprocess.wgsl`):** Single-pass 4-mip shared-memory Hi-Z reduction, half-res 3-slice opposite-pair GTAO with LDS bilateral denoising, shadow-mapped volumetric shafts folded directly into HDR bloom/ACES tonemapping.
- **Zero-GC Unified 4 KB GPU Arena, 6-Core Worker Pool & `VMT3` + `VZB7`/`VGM7` Per-Stream `rANS4` Streaming (`shared-pool.ts`, `streaming-manager.ts`, `rans-codec.ts`, `decode-worker.ts`, `multi-stream.ts`, `server/index.mjs`, `server/rans-worker.mjs`):**
  - **Unified `SharedGpuPageArena`:** Shares ONE bounded `GPUBuffer` dynamically across all assets in a world at 4 KB granularity with dual-ended allocation, O(1) exact-4-block contiguous span admission, zero-GC lazy-sorted size-class LRU eviction, opportunistic `priority=0` stale-only installs, and single-pass topological DAG demand propagation (-53% feedback CPU).
  - **Pre-Warmed 6-Thread `rANS4`/Order-1 Server + Split-Phase Web Worker Decoder:** Encodes global cross-asset `VGM7` and single-asset `VZB7` packets per-stream with 11-bit 4-way interleaved `rANS4` + 8-bit 6-context Order-1 Edgebreaker `rANS` across 6 pre-warmed `worker_threads` (`X-No-Compress: 1`, zero redundant zstd!) alongside Brotli `VMT3` `/meta` prefixes; browser Web Workers decode at `>400 MB/s` (`8 KB` + `6 KB` L1 LUTs) with zero-copy single-`ArrayBuffer` Transferable handoff and 4 MB coalesced staging uploads (`0/0` hitches).

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

### 6-Axis Pareto Progression (Baseline `d646a55` → Cycle 52A)

| Optimization Axis | Metric | Baseline (`d646a55`) | Cycle 52A | Improvement |
| :--- | :--- | ---: | ---: | ---: |
| **1 · FPS (Steady 1440×840)** | 6-View Steady Avg GPU (`bench:perf`) | `10.421 ms` (`96.0 FPS`) | **`1.452 ms` (`688.5 FPS`)** (`0.848 ms` / **`1,180 FPS`** warmed) | **7.18× faster** (`12.3×` warmed) |
| **2 · FPS (Active Flight)** | 3-World Live-Stream Flight (`bench:perf`) | `8.79 / 12.12 ms` (`115.1 FPS`) | **`1.47 / 2.10 ms` (`668.4 FPS`)** (`733.7` Fjord, `688.3` Cloister, `583.2` Canyon) | **5.81× faster** (`p95 -82.7%`) |
| **3 · Hitching & Frame Skips** | rAF Hitches `>40ms / >60ms` (360 frames) | `23 / 1` (`max 62+ ms`) | **`0 / 0`** (`p95 33.9 ms`, `max 37.0 ms`) | **Zero hitches** |
| **4 · CPU Usage** | Flight Main-Thread CPU p50 / p95 / Max | `— / 12.5 / 53.3 ms` | **`0.93 / 1.53 / 4.5 ms`** | **8×–12× lower** |
| **5 · Perceptual Visual Error** | Studio Avg PSNR / SSIM / Interior Cracks | `39.07 dB` / `0.9884` / `0` | **`49.66 dB` / `0.99210` / `0 px`** (`99.00 dB` close-up) | **+10.59 dB, 0 cracks** |
| **6 · Active Flight & Studio Wire** | 3-World Flight Wire / Studio Wire & VRAM | `~140+ MB` / `11.10 MB` / `17.02 MB` | **`77.37 MB` flight (`-28.6%` vs C51!)** / **`5.25 MB`** Studio wire / **`8.73 MB`** VRAM / **`560 B/f`** | **-52.7% Studio wire, -48.7% VRAM** |
| **7 · 4G Multi-World Convergence** | S4 / S5 / S6 Fast-4G Avg Convergence | `1,285 / 985 / 1,213 ms` | **`605 / 505 / 545 ms`** (`S4 15.38 MB`, `S5 24.01 MB`, `S6 22.88 MB`) | **-49% to -55% faster** |
| **8 · Streaming Reliability** | Drops & Waste across ALL 6 Scenarios (S1–S6) | `112` flight drops; S5/S6 `35/17` | **`0` drops / `1.00×` waste (6/6)** | **100% zero-drop** |

### Multi-World Streaming Convergence, Stability & Wire Bandwidth (`npm run bench:stream`)

| Scenario | World / Pack Size | VRAM Budget | Network | Wire Streamed (% Pack) | Avg Convergence / Flight | Drops / Waste | Val Errs |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **S1 · Canyon 6-Stop Teleport** | Sun Canyon (107.5M tris · 74.2 MB) | 56 MB | Unthrottled | **11.35 MB** (15.3%) | **252 ms** (`0.000` flicker, `+0 MB` stay) | **0** / **1.00×** | **0** |
| **S2 · Canyon Fast 2-Lap Flight** | Sun Canyon (107.5M tris · 74.2 MB) | 56 MB | Fast 4G (`35ms/25M`) | **15.27 MB** (20.6%) | **`1.54 ms` GPU** · **`561` AvgFB** (`-84%` vs C18) | **0** / **1.00×** | **0** |
| **S3 · Canyon Tight-Budget Revisit** | Sun Canyon (107.5M tris · 74.2 MB) | 32 MB | Fast 4G (`35ms/25M`) | **11.45 MB** (15.4%) | Tight 8-stop (`0` evict) | **0** / **1.00×** | **0** |
| **S4 · Basalt Citadel Multi-Jump** | Studio Sculpt (3.15M tris · 39.0 MB) | 16 MB | Fast 4G (`35ms/25M`) | **15.38 MB** (39.5%) | **605 ms** (`42.9 dB` @250ms, `-24%` conv) | **0** / **1.00×** | **0** |
| **S5 · Rimefrost Fjord 4-Stop** | Rimefrost Fjord (34.9M tris · 191.3 MB) | 56 MB | Fast 4G (`35ms/25M`) | **24.01 MB** (12.6%) | **505 ms** (**`0` EndFB**, **`0` evict**) | **0** / **1.00×** | **0** |
| **S6 · Emerald Cloister Tight 36 MB** | Emerald Cloister (44.0M tris · 94.9 MB) | 36 MB | Fast 4G (`35ms/25M`) | **22.88 MB** (24.1%) | **545 ms** (**`1` EndFB**, `-37.6%` wire vs C51!) | **0** / **1.00×** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (`npm run bench`, 1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) against full-fidelity LOD-0 ground truth:

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **49.66 dB** / **0.99210** (`99.00 dB / 1.0000` bit-exact on spire close-up, `52.83 dB` grazing) |
| **Interior Crack Pixels (all 6 steady viewpoints)** | **0 px** across all 6/6 views |
| **Active Triangles Rendered (% of source)** | **15.23%** (`6.6%` on close-up, `7.7%` grazing) |
| **Average Streamed Wire Bandwidth (`VMT3` + `VMZ7`/`VZB7` `rANS4` + 3D Spatial Pack)** | **5.25 MB** (`-89.9%` vs Cycle 0, `-24.4%` vs Cycle 51!) |
| **Average Resident Geometry VRAM** | **8.73 MB** (`-54.6%` vs baseline, `-20.6%` vs Cycle 51!) |
| **Average Convergence Latency** | **184.7 ms** (`164–173 ms` warm views) |
| **GPU Frame Time vs Full-Fidelity Ref** | **`0.18 ms`** micro-relief (`9.3×`), **`0.23 ms`** overview (`7.2×`), **`0.380 ms`** avg (`4.31×`) |
| **Steady-State CPU→GPU Transfer** | **560 B/frame** (uniforms only across all 6/6 views) |
| **CPU Encode Time (p50)** | **0.083 ms** |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete 52-cycle autoresearch journal.

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — generic engine/demo decoupling (`src/engine/` vs `src/world/`), watertight Cluster DAG proof, `.vgm` v3 / `VMT3` / `VMZ6` / `VGM2` binary formats, Hardware Visibility Buffer + 8×8 tile resolve, unified 4 KB `SharedGpuPageArena`, 6-worker decode pool, and WGSL shaders.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical 51-cycle autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision across all 6 axes.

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
