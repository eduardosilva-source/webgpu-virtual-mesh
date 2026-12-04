# `webgpu-virtual-mesh`

> **Live Demo (Zero-Server Static WebGPU):** **[https://webgpu-virtual-mesh.neuralcolumn.com/](https://webgpu-virtual-mesh.neuralcolumn.com/)**  
> **54-Cycle Autoresearch & Static vs. Dynamic Report:** **[https://webgpu-virtual-mesh.neuralcolumn.com/report/](https://webgpu-virtual-mesh.neuralcolumn.com/report/)**  
> Runs directly in Chrome, Edge, or any WebGPU-capable desktop or mobile browser — 5 photogrammetry & museum laser-scan worlds streamed straight from plain static HTTP/2 Range hosting with **no backend server**.

**Generic, zero-server virtualized micro-LOD geometry engine & 5-world interactive showcase for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler (`tools/vgm-builder`), offline static byte-range packer (`tools/pack-static.mjs`), **100% scene-agnostic reusable WebGPU library (`src/engine/`)**, automated 3-suite hardware benchmark harness (`bench/`), and 5-world interactive showcase (`src/world/`, `src/demo/`). Instead of uploading entire multi-million-triangle worlds into GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — rendering up to **107.48 million effective virtualized triangles** in a single world (**253.2M tris across 5 worlds**) at **`787.2 FPS` steady (`1.27 ms` GPU)** and **`609.8 GPU-FPS` during active flight (`0/0` hitches, `0.97 / 1.70 ms` CPU p50/p95, `60.67 MB` total 3-world flight wire)** inside a unified **`36–56 MB` 4 KB-granular VRAM arena** (vs `~3.6 GB` uncompressed) with **`49.66 dB` Studio PSNR / `0.9921` SSIM**, **`4.15 MB` Studio wire / `8.33 MB` VRAM**, **`0` steady interior cracks**, **`0` dropped pages (`1.00×` waste)** across all 6 streaming scenarios, and **`0` WebGPU validation errors**.

---

## Using `src/engine/` as a Standalone WebGPU Library

`src/engine/` has **zero demo or world coupling** (`0` imports from `src/world/` or `src/demo/`). Any WebGPU game or engine can import directly from [`src/engine/index.ts`](src/engine/index.ts) and plug in its own scenes and custom WGSL shading hooks:

```ts
import {
  VirtualMeshRenderer,
  VirtualMeshSceneRenderer,
  setStaticBasePath,
  type VirtualMeshSceneDefinition,
  type VirtualMeshShaderHooks,
} from './engine/index.ts';

// Point to any static directory or CDN hosting packed VGS1 / WMT1 / WTX1 files
setStaticBasePath('/static-assets');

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
  assets: [ /* VirtualMeshAssetSpec[] pointing to packed static .vgs assets */ ],
  bookmarks: [ /* SceneCameraBookmark[] */ ],
  shaderHooks,
};

// 3. Register and run on any WebGPU canvas with automatic 4 KB SharedGpuPageArena,
//    Hardware VisBuffer + 8x8 tile resolve, GPU Hi-Z, GTAO, shadows, and 12-worker HTTP Range streaming
renderer.registerSceneFactory(myScene.id, (device, canvasFormat, onStatus) =>
  new VirtualMeshSceneRenderer(device, canvasFormat, myScene, onStatus)
);
await renderer.loadScene(myScene.id);
```

---

## Five High-Fidelity Virtualized Showcase Worlds

Switch seamlessly inside the **Inspector & Worlds** drawer between five completely distinct biomes built **100% from real CC0 Poly Haven photogrammetry** (UV-preserved 2K BT.709 AVIF 4:4:4 Diffuse + Cotangent Normal + ARM PBR maps) and **real public-domain multi-million-triangle ThreeDScans museum laser scans**:

### 1 · *Sanctum of the Sun Canyon* (**107.48M Effective Virtualized Triangles**)
Arid golden-hour red-rock desert gorge, 1.35M–2.07M-triangle museum laser scans (*Zenobia in Chains*, *Bayon Temple Lion*, *Theodoric the Great*), 2048×2048 texel-snapped virtualized PCF sun shadows, half-res 2-mip bilateral XeGTAO, warm canyon bounce GI, and shadow-mapped 3D volumetric sunbeams (**`0.98–1.47 ms` steady GPU**, **`9.90 MB`** 6-stop wire, **`12.92 MB`** 4G flight wire, **`0` drops / `1.00×` waste**).

| 1 · Sunlit Cavern Sanctum (**2.69M / 107.48M tris · 1.13 ms GPU**) | 2 · Museum Statue Micro-Detail (**2.16M / 107.48M tris · 0.98 ms GPU**) |
| :---: | :---: |
| ![Sanctum of the Sun Canyon Hero](docs/images/showcase_canyon_sanctum.jpg) | ![1.35M-Tri Laser-Scanned Statue Close-Up](docs/images/showcase_canyon_statue.jpg) |

| X-Ray: 128-Tri Streamed Micro-LOD Cluster Mosaic | ⚡ Freeze Camera & Inspect Cut (`F`) — Live GPU Frustum + Hi-Z Slice |
| :---: | :---: |
| ![Sanctum Micro-LOD Meshlet Mosaic](docs/images/showcase_canyon_meshlets.jpg) | ![Frozen Cyan Camera Frustum Slice](docs/images/showcase_canyon_frustum.jpg) |

### 2 · *Rimefrost Fjord Sanctuary* (**34.88M Effective Virtualized Triangles**)
Polar indigo twilight, live shimmering **Aurora Borealis** sky curtains, Arctic stars, mirror-reflective glacial fjord water with $C^2$ 2D simplex gradient waves, snow-capped dark coastal basalt sea-cliffs, and frosted glacier-stone laser scans (*Neptune* — 2.69M tris, *Oceanus* — 2.00M tris, *Storm-Eagle* — 541K tris) streaming in **`527 ms` avg convergence on Fast 4G** at **`20.87 MB` (`11.6%` of pack, `0` evicts, `0` EndFB)** (**`0.94–1.14 ms` steady / `668.3 GPU-FPS` active flight**, **`0` drops / `1.00×` waste**).

| 1 · Aurora Borealis Glacial Fjord (**3.12M / 34.88M tris · 1.09 ms GPU**) | 2 · Neptune 2.69M-Tri Laser-Scan Macro (**2.40M / 34.88M tris · 1.12 ms GPU**) |
| :---: | :---: |
| ![Rimefrost Fjord Sanctuary Hero](docs/images/showcase_fjord_hero.jpg) | ![Neptune Museum Laser-Scan Macro](docs/images/showcase_fjord_neptune.jpg) |

### 3 · *Emerald Canopy Cloister* (**44.00M Effective Virtualized Triangles**)
Misty tropical rainforest canyon, dark flooded shallow jade temple mirror-pool over submerged mossy flagstones, emerald-gold canopy god-rays, gnarled strangler-fig stumps & giant fallen rainforest trunks, and real **Khmer Angkor** laser scans (*Ta Prohm False Pediment* — 2.10M tris, *Lolei Temple Gatekeeper* — 1.98M tris, *Prasat Krahom Vishnu Narasimha Relief* — 990K tris, *Prowling Panther* — 2.00M tris) converging in **`558 ms`** at **`18.84 MB` (`21.0%`)** even under a **tight 36 MB Fast-4G budget** (**`0.92–1.59 ms` steady / `605.8 GPU-FPS` active flight**, **`0` drops / `1.00×` waste**).

| 1 · Flooded Jade Angkor Cloister (**2.13M / 44.00M tris · 1.08 ms GPU**) | 2 · Strangler Gate Fallen-Trunk Archway (**1.72M / 44.00M tris · 0.92 ms GPU**) |
| :---: | :---: |
| ![Emerald Canopy Cloister Hero](docs/images/showcase_cloister_hero.jpg) | ![Strangler Gate Fallen-Trunk Archway](docs/images/showcase_cloister_archway.jpg) |

### 4 · *Aurelian Spire Archipelago* (**25.50M Effective Virtualized Triangles**)
Warm coral-gold Aegean sunset archipelago over translucent aquamarine reef water, coastal limestone headlands, monolithic sea-arch, weathered timber harbor pier, cliffside coastal palms, and museum laser scans (*Athena* — 2.61M tris, *Triton* — 2.00M tris, *Mercury* — 1.47M tris, *Seated Griffin-Sphinx* — 500K tris) streaming at **`0.94–1.13 ms` GPU** and **`9.9 MB` hero wire** (`17.4 MB` VRAM, `0` fallbacks).

| 1 · Aurelian Bay Harbor Vista (**2.19M / 25.50M tris · 1.06 ms GPU**) | 2 · Athena Acropolis 2.61M-Tri Macro (**1.58M / 25.50M tris · 1.03 ms GPU**) |
| :---: | :---: |
| ![Aurelian Spire Archipelago Hero](docs/images/showcase_archipelago_hero.jpg) | ![Athena 2.61M-Tri Laser-Scan Macro](docs/images/showcase_archipelago_athena.jpg) |

### 5 · *Amberwood Alpine Cathedral* (**41.37M Effective Virtualized Triangles**)
Crisp autumn alpine conifer cathedral framed by lichen-granite cliffs, solid 3D-needle alpine firs, gnarled root buttresses, golden leaf-litter floor, timber & iron abbey portal, and museum laser scans (*St. Anna Gothic Retable* — 2.25M tris, *Townley Greyhounds* — 2.53M tris, *Pan & Bacchus* — 2.19M tris, *Centaur* — 522K tris) rendering up to **`6.16M` visible triangles/frame in `1.71 ms` GPU** (`10.8 MB` hero wire, `17.0 MB` VRAM, `0` fallbacks).

| 1 · Autumn Alpine Conifer Nave (**6.16M / 41.37M tris · 1.71 ms GPU**) | 2 · St. Anna Retable 2.25M-Tri Macro (**2.29M / 41.37M tris · 1.41 ms GPU**) |
| :---: | :---: |
| ![Amberwood Alpine Cathedral Hero](docs/images/showcase_amberwood_hero.jpg) | ![St. Anna Retable Laser-Scan Macro](docs/images/showcase_amberwood_retable.jpg) |

### Studio Ground-Truth Perceptual Benchmarks
Also includes `basalt_citadel` (**3.15M tris**) and `obsidian_reliquary` (**2.36M tris**) with live **Split-Screen Full-Fidelity LOD-0 Comparison** and **Freeze LOD / Inspect Frustum**:

| Basalt Citadel (3.15M tris, 17.5% active, 560 B/f bus) | Split-Screen: Virtualized (6.6% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

---

## Architecture Highlights

- **UV-Preserving Watertight Cluster DAG Compiler & `VMZ8` Seam-Zippered Edgebreaker Codec (`tools/vgm-builder`, C++20 + OpenMP):**
  - Compiles multi-million-triangle photogrammetry meshes (`.vmesh2` with UVs & normals), raw laser scans (auto smooth normals + multi-ring cavity AO), and `.obj` / procedural meshes into `.vgm` v3.
  - Alternating-boundary 8-cluster grouping (`targetG = 8`), perceptual crease/cavity boundary-locked QEM simplification, **exact 3-point degree-2 Hammer-Stroud consistent FEM $L^2$ normal & cavity projection**, exact **Chebyshev minimum-enclosing normal cones on $S^2$**, adaptive global fixed-point lattice quantization (`14-bit` UV / `15-bit` scans), **O(1) variable-bitwidth GPU bit-packing**, **3D Morton + nearest-centroid + parent-affinity 16 KB page packing**, and **`VMZ8` 19-stream predictive meshlet blobs** (Active-Frontier Edgebreaker ~2.0 bits/tri + **inter-cluster seam-edge zippering** + **page-wide 360° geometric normal accumulation** + Wiener-3/4 plane-lifting + `K=192` `Exp+RawBits`).
- **Zero-Server Static Streaming Formats (`tools/pack-static.mjs`, `tools/compress-textures.py`, `src/engine/vgs-codec.ts`, `src/engine/static-range-source.ts`):**
  - **`VGS1` / `VMS1` 3D-Hilbert Byte-Range Streams (`234.95 MB` across 64 active assets vs `579.50 MB` source `.vgm`):** Reorders every asset's non-root pages along a 3D-Hilbert spatial curve per LOD band and groups ~4 adjacent pages into independently decodable `VMS1` slices compressed with per-stream 11-bit 4-way **`rANS4`** + 8-bit 6-context **Order-1 Edgebreaker `rANS`**.
  - **Chromium HTTP Range Cache-Lock Bypass + RTT-Adaptive Gap Coalescing:** Deterministic `?r=start-end` range URL keys bypass Chromium's per-URL sparse cache lock for full **20–24× HTTP/2 concurrency** while remaining cacheable; client-side gap bridging (`4–24 KB` RTT-adaptive) coalesces neighboring Hilbert slices into fewer WAN round-trips and caches bridged neighbor pages in RAM (`VgsGapPageCache`).
  - **`WMT1` + `WTX1` 2-Request Cold World Load:** Bundles all world `VMT3` metadata + pinned roots (`world_<id>.wmeta.gz`, `1.38–2.45 MB`) and all **BT.709 AVIF 4:4:4** PBR textures (`world_<id>.wtex`, `3.37–5.05 MB`; `-51.2%` vs JPEG via $C_b$-nulling on 2-channel mesh `_nor`/`_arm` maps at `37.5–40.0 dB` PSNR / `1.91°` normal error) into two parallel static GETs with single-pass WebGPU compute mipmap generation.
- **100% Generic GPU-Driven WebGPU Library (`src/engine/`):**
  - **GPU Instance Hi-Z + Exact LOD-Prefix & Watertight Shadow Bypass-Cap Culling (`virtual_mesh_scene.wgsl`, `scene-renderer.ts`):** Compact front-to-back per-instance frustum & LOD-prefix workgroup cutoffs, exact orthographic shadow error projection with watertight `shadowStopLod = maxBypassedLod + 1` cap, 128-bit GPU instance-level Hi-Z occlusion mask, local-space spherical normal-cone backface culling, conservative `<= 4×4` Hi-Z occlusion culling, direct GPU target-cut requesting, and 4 `firstVertex`-encoded indirect buckets (`firstInstance = 0`, 100% WebGPU 1.0 Core).
  - **Single-Pass Hardware Visibility Buffer + 8×8 Tile Deferred Material Resolve:** Rasterizes `r32uint` visibility IDs + `depth32float` with 3-hop bit-packed vertex pulling, classifies active `8×8` screen tiles (`vis_classify.wgsl`), and shades each asset strictly on its visible tiles via analytical homogeneous barycentrics, cotangent TBN, explicit-grad triplanar pruning, $C^2$ 2D simplex gradient water & PCG sky noise, and compile-time pluggable **`VirtualMeshShaderHooks`**.
  - **Unified 4 KB `SharedGpuPageArena` + 12 Pre-Warmed Decode Web Workers:** Shares ONE bounded `GPUBuffer` dynamically across all assets in a world at 4 KB granularity with O(1) exact-4-block span admission, zero-GC lazy-sorted size-class LRU eviction, opportunistic `priority=0` stale-only installs (`0` drops / `1.00×` waste), zero-copy Transferable worker handoff, and 4 MB coalesced staging uploads (`0/0` hitches).

---

## Measured Pure-Static Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

All benchmarks below run directly against the **100% static `dist-static/` bundle** over standard HTTP `206 Partial Content` Range requests (`tools/static-server.mjs` — zero custom API endpoints, zero dynamic server compression):

### 6-Axis Summary (`npm run bench`, `npm run bench:stream`, `npm run bench:perf`)

| Axis | Metric | Baseline (`d646a55`) | Current Pure-Static (`VGS1`) | Improvement |
| :--- | :--- | ---: | ---: | ---: |
| **1 · FPS (Steady 1440×840)** | 6-View Steady Avg GPU (`bench:perf`) | `10.421 ms` (`96.0 FPS`) | **`1.27 ms` (`787.2 FPS`)** | **8.20× faster** |
| **2 · FPS (Active Flight)** | 3-World Live-Stream Flight (`bench:perf`) | `8.79 / 12.12 ms` (`115.1 FPS`) | **`1.64 / 2.22 ms` (`609.8 GPU-FPS`)** (`668.3` Fjord, `605.8` Cloister, `555.2` Canyon) | **5.30× faster** (`p95 -81.7%`) |
| **3 · Hitching & Frame Skips** | rAF Hitches `>40ms / >60ms` (360 frames) | `23 / 1` (`max 62+ ms`) | **`0 / 0`** (`p95 34.03 ms`, `max 37.4 ms`) | **Zero hitches** |
| **4 · CPU Usage** | Flight Main-Thread CPU p50 / p95 / Max | `— / 12.5 / 53.3 ms` | **`0.97 / 1.70 / 5.3 ms`** | **7×–10× lower** |
| **5 · Perceptual Visual Error** | Studio Avg PSNR / SSIM / Interior Cracks | `39.07 dB` / `0.9884` / `0` | **`49.66 dB` / `0.99210` / `0 px`** (`99.00 dB` close-up) | **+10.59 dB, 0 cracks** |
| **6 · Active Flight & Studio Wire** | 3-World Flight Wire / Studio Wire & VRAM | `~140+ MB` / `11.10 MB` / `17.02 MB` | **`60.67 MB`** 3-world flight / **`4.15 MB`** Studio wire / **`8.33 MB`** VRAM / **`560 B/f`** | **-62.6% Studio wire, -51.1% VRAM** |
| **7 · 4G Multi-World Convergence** | S4 / S5 / S6 Fast-4G Avg Convergence | `1,285 / 985 / 1,213 ms` | **`510 / 527 / 558 ms`** (`S4 71.2 dB @250ms`, `S3 & S5 0 EndFB`) | **-46% to -60% faster** |
| **8 · Streaming Reliability** | Drops & Waste across ALL 6 Scenarios (S1–S6) | `112` flight drops; S5/S6 `35/17` | **`0` drops / `1.00×` waste (6/6)** | **100% zero-drop** |

### Multi-World Static Range Streaming (`npm run bench:stream`)

| Scenario | World / Source Pack | VRAM Budget | Network | Wire Streamed (% Pack) | Avg Convergence / Flight | Drops / Waste | Val Errs |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **S1 · Canyon 6-Stop Teleport** | Sun Canyon (107.5M tris · 70.2 MB) | 56 MB | Unthrottled | **9.90 MB** (14.1%) | **261 ms** (`105–126 ms` warm, `99.0 dB` @300ms, `0.000` flicker) | **0** / **1.00×** | **0** |
| **S2 · Canyon Fast 2-Lap Flight** | Sun Canyon (107.5M tris · 70.2 MB) | 56 MB | Fast 4G (`35ms/25M`) | **12.92 MB** (18.4%) | **`1.60 ms` GPU** · **`378` AvgFB** | **0** / **1.00×** | **0** |
| **S3 · Canyon Tight-Budget Revisit** | Sun Canyon (107.5M tris · 70.2 MB) | 32 MB | Fast 4G (`35ms/25M`) | **10.09 MB** (14.4%) | Tight 8-stop (**`0` EndFB**, `0` evict) | **0** / **1.00×** | **0** |
| **S4 · Basalt Citadel Multi-Jump** | Studio Sculpt (3.15M tris · 36.8 MB) | 16 MB | Fast 4G (`35ms/25M`) | **13.09 MB** (35.5%) | **510 ms** (`71.2 dB` @250ms) | **0** / **1.00×** | **0** |
| **S5 · Rimefrost Fjord 4-Stop** | Rimefrost Fjord (34.9M tris · 180.2 MB) | 56 MB | Fast 4G (`35ms/25M`) | **20.87 MB** (11.6%) | **527 ms** (**`0` EndFB**, **`0` evict**) | **0** / **1.00×** | **0** |
| **S6 · Emerald Cloister Tight 36 MB** | Emerald Cloister (44.0M tris · 89.7 MB) | 36 MB | Fast 4G (`35ms/25M`) | **18.84 MB** (21.0%) | **558 ms** (`446` evict) | **0** / **1.00×** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (`npm run bench`, 1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **49.66 dB** / **0.99210** (`99.00 dB / 1.0000` bit-exact on spire close-up, `52.83 dB` grazing) |
| **Interior Crack Pixels (all 6 steady viewpoints)** | **0 px** across all 6/6 views (`2 px` on 4 MB 4G stress) |
| **Active Triangles Rendered (% of source)** | **15.23%** (`6.6%` on close-up, `7.7%` grazing) |
| **Average Streamed Wire Bandwidth (`VMT3` + `VGS1`/`VMZ8` `rANS4`)** | **4.15 MB** (`-92.0%` vs Cycle 0) |
| **Average Resident Geometry VRAM** | **8.33 MB** (`-56.7%` vs baseline) |
| **Average Convergence Latency** | **215.5 ms** (`185–203 ms` warm views) |
| **GPU Frame Time vs Full-Fidelity Ref** | **`0.17–0.54 ms`** (`0.332 ms` avg, **`3.96×`** vs ref) |
| **Steady-State CPU→GPU Transfer / CPU p50** | **560 B/frame** (uniforms only) / **0.10 ms** |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete 53-cycle autoresearch optimization journal.

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — zero-server `VGS1`/`VMS1`/`WMT1`/`WTX1` static pipeline, generic engine/demo decoupling (`src/engine/` vs `src/world/`), watertight Cluster DAG proof, `VMZ8` codec, Hardware Visibility Buffer + 8×8 tile resolve, unified 4 KB `SharedGpuPageArena`, and WGSL shaders.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical 53-cycle autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision across all 6 axes.

---

## Quick Start, Local Serving & Deployment

### Prerequisites
- **Node.js** 20+ (tested on Node 24)
- **g++** with C++20 & OpenMP (to compile `tools/vgm-builder`)
- **Python 3** + `Pillow` + `pillow-avif-plugin` (to fetch photogrammetry packs and encode BT.709 AVIF 4:4:4 PBR textures)
- A **WebGPU-enabled browser** (Chrome/Edge/Chromium desktop or mobile with WebGPU enabled)

### 1. Install Dependencies & Build Showcase Assets
```bash
npm install

# Studio Ground-Truth Sculpts (self-contained C++, ~10 seconds):
npm run build:assets

# Hero World 1 — Sanctum of the Sun Canyon (107.48M effective tris):
npm run build:canyon

# Hero Worlds 2 & 3 — Rimefrost Fjord Sanctuary & Emerald Canopy Cloister:
npm run build:worlds

# Hero Worlds 4 & 5 — Aurelian Spire Archipelago & Amberwood Alpine Cathedral:
npm run build:more-worlds
```

You can also compile any external Wavefront `.obj` mesh directly:
```bash
./tools/vgm-builder/vgm-builder --input path/to/mesh.obj --out assets/my_mesh.vgm
```

### 2. Pack & Serve the Zero-Server Static Bundle Locally
```bash
# Builds the Vite frontend + packs VGS1/VMS1, WMT1, and AVIF 4:4:4 WTX1 into dist-static/ (~18s cached)
npm run pack:static

# Starts a pure static HTTP server with RFC 7233 Byte-Range (206) support on http://127.0.0.1:4173
npm run serve
```
Then open **`http://127.0.0.1:4173`** in a WebGPU-capable browser. (During UI/shader development, run `npm run serve` in one terminal and `npm run dev` in another for Vite HMR with `/static-assets` proxied to `127.0.0.1:4173`.)

### 3. Deploy Updates to Static Hosting / NeuralColumn
`dist-static/` (`~269 MB`, max single file `15.54 MB`) can be hosted on **any static host or CDN that supports HTTP `Range` requests** (NeuralColumn, Cloudflare Pages/R2, S3 + CloudFront, Netlify, Vercel).

For incremental SHA-256 deployments to NeuralColumn (uploads **only changed files** — ~0.6 MB in ~3 seconds for routine JS/CSS/shader updates while skipping all unchanged `.vgs`/`.wtex` blobs):
```bash
# Fast client-only rebuild (typecheck + Vite build + trademark check + incremental upload, ~3s):
NEURALCOLUMN_TOKEN=nct_... npm run deploy -- --fast

# Full rebuild + repack dist-static/ + incremental upload:
NEURALCOLUMN_TOKEN=nct_... npm run deploy

# Upload an already-built dist-static/ directory as-is:
NEURALCOLUMN_TOKEN=nct_... npm run deploy -- --skip-build
```

### 4. Run Benchmarks & Visual Captures
```bash
npm run bench            # Full perceptual PSNR/SSIM + GPU timing suite against LOD-0 ground truth
npm run bench:stream     # 6-scenario multi-world static Range streaming convergence & 4G bandwidth suite
npm run bench:perf       # 7-pass steady GPU breakdown + 3-world active-flight FPS, CPU & hitch suite
npm run capture:worlds   # Capture live WebGPU visual QA across all 5 showcase worlds (23 bookmarks)
npm run check:trademarks # Verify zero trademarked brand references
```

---

## Desktop & Mobile Controls

| Input / Shortcut | Action |
| :--- | :--- |
| Left-Drag / Right-Drag / Scroll (Desktop) | Smooth 3D orbit, pan, and zoom |
| 1-Finger Drag / 2-Finger Pinch & Drag (Mobile) | Multi-touch 3D orbit, pinch-zoom, and pan |
| `W A S D` + `Q E` (`Shift` 3× turbo) | High-speed free-fly (`55 m/s` cruise / `165 m/s` Shift turbo) across every world |
| `F` | **Freeze Camera & Inspect Cut** — freezes GPU frustum & Hi-Z occlusion culling and pulls out to reveal the live cyan frustum slice |
| `1` – `6` | Switch X-Ray modes (World PBR, Meshlet Mosaic, Detail Distance, Wireframe, Stream Radar, Normals) |
| Bottom Dock / Cinema Bar | Jump between 6 curated camera bookmarks per world, toggle the **Guided Tour**, open mobile **Stats / Views / X-Ray / Worlds** sheets, or toggle **Clean View (`👁`)** |

---

## Third-Party Open Data & Asset Credits

- **Photogrammetry Meshes & PBR Maps (CC0 1.0):** [Poly Haven](https://polyhaven.com/) (`namaqualand_*`, `rock_face_01`, `modular_fort_01`, `coastal_cliff_*`, `sea_rocks_*`, `moss_rock_*`, `tree_stump_*`, `fallen_tree_trunk_*`, `coast_line_*`, `rock_boulder_*`, `wooden_pier_*`, `coastal_palm_*`, `fir_tree_*`, `mountainside_*`, `abbey_portal`, `sandstone_*`, `snow_02`, `slate_*`, `moss_ground_*`, `leaf_litter_*`).
- **Multi-Million-Triangle Museum Laser Scans (Public Domain / CC0):** [ThreeDScans.com](https://threedscans.com/) (*Zenobia in Chains*, *Theodoric the Great*, *Bayon Temple Lion*, *Neptune*, *Oceanus*, *Eagle*, *Ta Prohm False Pediment*, *Lolei Temple Guardian*, *Prasat Krahom Vishnu Narasimha Relief*, *Prowling Panther*, *Athena*, *Triton*, *Mercury*, *Seated Griffin-Sphinx*, *St. Anna Retable*, *Townley Greyhounds*, *Pan & Bacchus*, *Centaur*).
