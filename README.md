# `webgpu-virtual-mesh`

**Virtualized micro-LOD geometry for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler, streaming server, GPU-driven WebGPU renderer, automated multi-world streaming & perceptual benchmark harness, and interactive showcase. Instead of uploading entire multi-million-triangle worlds into GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — rendering up to **107.48 million effective virtualized triangles** across three visually distinct, 100% real CC0 photogrammetry & museum laser-scan worlds in **`2.6–6.0 ms` GPU** inside a unified **`36–56 MB` 4 KB-granular VRAM arena** (vs `~3.6 GB` uncompressed) with **0 interior cracks** and **0 WebGPU validation errors**.

---

## Three High-Fidelity Virtualized Showcase Worlds

Switch seamlessly inside the **Inspector & Worlds** drawer between three completely distinct biomes built **100% from real CC0 Poly Haven photogrammetry** (UV-preserved 2K Diffuse + Cotangent Normal + ARM PBR maps) and **real public-domain multi-million-triangle ThreeDScans museum laser scans**:

### 1 · *Sanctum of the Sun Canyon* (**107.48M Effective Virtualized Triangles**)
Arid golden-hour red-rock desert gorge, 1.35M–2.07M-triangle museum laser scans (*Zenobia in Chains*, *Bayon Temple Lion*, *Theodoric the Great*), 2048×2048 virtualized PCF sun shadows, half-res bilateral GTAO, warm canyon bounce GI, and shadow-mapped 3D volumetric sunbeams (`3.8–8.0 ms GPU`, `0` drops).

| 1 · Sunlit Cavern Sanctum (**3.60M / 107.48M tris · 96.7% culled**) | 2 · Museum Statue Micro-Detail (**2.97M / 107.48M tris · 97.3% culled**) |
| :---: | :---: |
| ![Sanctum of the Sun Canyon Hero](docs/images/showcase_canyon_sanctum.jpg) | ![1.35M-Tri Laser-Scanned Statue Close-Up](docs/images/showcase_canyon_statue.jpg) |

| X-Ray: 128-Tri Streamed Micro-LOD Cluster Mosaic | ⚡ Freeze Camera & Inspect Cut (`F`) — Live GPU Frustum + Hi-Z Slice |
| :---: | :---: |
| ![Sanctum Micro-LOD Meshlet Mosaic](docs/images/showcase_canyon_meshlets.jpg) | ![Frozen Cyan Camera Frustum Slice](docs/images/showcase_canyon_frustum.jpg) |

### 2 · *Rimefrost Fjord Sanctuary* (**34.88M Effective Virtualized Triangles · 163.6 MB Pack**)
Polar indigo twilight, live shimmering **Aurora Borealis** sky curtains, Arctic stars, mirror-reflective glacial fjord water, snow-capped dark coastal basalt sea-cliffs, and frosted glacier-stone laser scans (*Neptune* — 2.69M tris, *Oceanus* — 2.00M tris, *Storm-Eagle* — 541K tris) streaming in **`985 ms` avg convergence on Fast 4G** (`3.3–5.9 ms GPU`).

| 1 · Aurora Borealis Glacial Fjord (**4.61M / 34.88M tris · 5.88 ms GPU**) | 2 · Neptune 2.69M-Tri Laser-Scan Macro (**2.91M / 34.88M tris · 4.21 ms GPU**) |
| :---: | :---: |
| ![Rimefrost Fjord Sanctuary Hero](docs/images/showcase_fjord_hero.jpg) | ![Neptune Museum Laser-Scan Macro](docs/images/showcase_fjord_neptune.jpg) |

### 3 · *Emerald Canopy Cloister* (**44.00M Effective Virtualized Triangles · 106.4 MB Pack**)
Misty tropical rainforest canyon, dark flooded shallow jade temple mirror-pool over submerged mossy flagstones, emerald-gold canopy god-rays, gnarled strangler-fig stumps & giant fallen rainforest trunks, and real **Khmer Angkor** laser scans (*Ta Prohm False Pediment* — 2.10M tris, *Lolei Temple Gatekeeper* — 1.98M tris, *Prasat Krahom Vishnu Narasimha Relief* — 990K tris, *Prowling Panther* — 2.00M tris) running smoothly even under a **tight 36 MB Fast-4G budget** (`2.6–5.5 ms GPU`).

| 1 · Flooded Jade Angkor Cloister (**3.02M / 44.00M tris · 4.21 ms GPU**) | 2 · Strangler Gate Fallen-Trunk Archway (**2.17M / 44.00M tris · 3.13 ms GPU**) |
| :---: | :---: |
| ![Emerald Canopy Cloister Hero](docs/images/showcase_cloister_hero.jpg) | ![Strangler Gate Fallen-Trunk Archway](docs/images/showcase_cloister_archway.jpg) |

### Studio Ground-Truth Perceptual Benchmarks
Also includes `basalt_citadel` (**3.15M tris**) and `obsidian_reliquary` (**2.36M tris**) with live **Split-Screen Full-Fidelity LOD-0 Comparison** and **Freeze LOD / Inspect Frustum**:

| Basalt Citadel (3.15M tris, 17.0% active, 656 B/f bus) | Split-Screen: Virtualized (7.9% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

---

## Architecture Highlights

- **UV-Preserving Watertight Cluster DAG Compiler & Adaptive Codec (`tools/vgm-builder`, C++20 + OpenMP):**
  - Compiles multi-million-triangle photogrammetry meshes (`.vmesh2` with UVs & normals), raw laser scans (auto smooth normals + multi-ring cavity AO), and `.obj` / procedural meshes into `.vgm` v3 in ~1.5–6 seconds.
  - Alternating-boundary cluster grouping, boundary-locked QEM simplification with UV-seam preservation, adaptive global fixed-point lattice quantization (`14-bit` UV / `15-bit` scans), **O(1) variable-bitwidth GPU bit-packing**, **16 KB fine-grained streaming pages**, and **pre-baked `VMZ5` predictive meshlet wire blobs** (16-entry Edge-FIFO + parallelogram positions + world-space geometric normal prediction + linear `1/2048` UV deltas + `Exp+RawBits` entropy splitting).
- **100% GPU-Driven Multi-Asset WebGPU Pipeline (`src/engine/canyon-renderer.ts` & `src/engine/renderer.ts`):**
  - **Per-(Instance, Cluster) WGSL Compute Selection (`canyon_vgm.wgsl`):** Evaluates screen-space projected pixel error, **Direct GPU Target-Cut Requesting** (1-RTT convergence without 11-level serial cascades), frustum culling, normal-cone backface culling, and **GPU Hi-Z occlusion culling** across hundreds of full 3D `mat4x4` photogrammetry & sculpture instances — generating indirect draw arguments for both the **Main Camera** and the **2048×2048 Directional Sun Shadow Map** directly on the GPU.
  - **Pre-Z Depth + Half-Res Screen-Space GTAO (`gtao.wgsl`):** 6-direction × 4-step horizon-based ambient occlusion with separable depth-aware bilateral denoising (~0.21–0.27 ms GPU).
  - **Biome-Aware HDR PBR + 3D Volumetric Atmosphere (`volumetric_light.wgsl`):** Exact screen-space cotangent-frame normal mapping, tri-planar micro-detail + cavity patina on laser scans, planar glacial/jade mirror water with Fresnel reflections, live Aurora Borealis curtains, shadow-mapped 3D volumetric sunbeams/canopy shafts, and linear `rgba16float` HDR bloom + Filmic ACES post-processing (`postprocess.ts`).
- **Unified 4 KB GPU Page Arena, 6-Core Worker Pool & `VMT2` + `zstd` Streaming (`shared-pool.ts`, `decode-worker.ts`, `multi-stream.ts`, `server/index.mjs`):**
  - **Unified `SharedGpuPageArena`:** Shares ONE bounded `GPUBuffer` dynamically across all assets in a world at 4 KB block granularity (zero idle VRAM in off-screen assets, dual-ended 16 KB / >16 KB layout, exact contiguous `free + stale` span admission, size-class zero-crumb LRU eviction, strict per-group parent-before-child residency).
  - **6-Core Pre-Warmed Web Worker Pool:** Fetches and decodes coalesced `VZB5`/`VGMM` batches off-thread using zero-copy sub-buffer views and single-`ArrayBuffer` Transferable handoff.
  - **Web-Native Streaming Server (`server/index.mjs`):** Serves `VMT2` group-deduplicated `/meta` + pinned root (-50% to -57% bytes, cached Brotli `q=6`), zero-parse coalesced `VZB5`/`VGMM` batches with native Node.js HTTP **`zstd` level 3** compression, RFC 7233 HTTP `Range` support, and Fast 4G/3G throttling simulation.
- **Automated Hardware-WebGPU Benchmark & Multi-World Stability Harness (`bench/`):** Compares virtualized renders pixel-for-pixel against full-fidelity LOD-0 ground truth (`npm run bench`), measures 6-scenario convergence, pop-in PSNR, flicker, dropped pages, and 4G bandwidth across all 3 showcase worlds + studio sculpts (`npm run bench:stream`), and captures deterministic Playwright visual QA (`npm run capture:worlds`).

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

### Multi-World Streaming Convergence, Stability & Wire Bandwidth (`npm run bench:stream`)

| Scenario | World / Pack Size | VRAM Budget | Network | Wire Streamed (% Pack) | Avg Convergence | Drops / Waste | Val Errs |
| :--- | :--- | ---: | :--- | ---: | ---: | ---: | ---: |
| **S1 · Canyon 6-Stop Teleport** | Sun Canyon (107.5M tris · 82.7 MB) | 56 MB | Unthrottled | **18.66 MB** (22.6%) | **381 ms** (`88.9 dB` @300ms) | **0** / **1.00×** | **0** |
| **S2 · Canyon Fast 2-Lap Flight** | Sun Canyon (107.5M tris · 82.7 MB) | 56 MB | Fast 4G (`35ms/25M`) | **22.31 MB** (27.0%) | Continuous (`7.58 ms` GPU) | **0** / **1.00×** | **0** |
| **S3 · Canyon Tight-Budget Revisit** | Sun Canyon (107.5M tris · 82.7 MB) | 32 MB | Fast 4G (`35ms/25M`) | **18.40 MB** (22.3%) | Tight 6-stop (`0` evict) | **0** / **1.00×** | **0** |
| **S4 · Basalt Citadel Multi-Jump** | Studio Sculpt (3.15M tris · 44.2 MB) | 16 MB | Fast 4G (`35ms/25M`) | **20.25 MB** (45.8%) | **1,258 ms** | **0** / **1.00×** | **0** |
| **S5 · Rimefrost Fjord 4-Stop** | Rimefrost Fjord (34.9M tris · 163.6 MB) | 56 MB | Fast 4G (`35ms/25M`) | **50.65 MB** (31.0%) | **985 ms** (`35` EndFB) | 35 / **1.01×** | **0** |
| **S6 · Emerald Cloister Tight 36 MB** | Emerald Cloister (44.0M tris · 106.4 MB) | 36 MB | Fast 4G (`35ms/25M`) | **36.82 MB** (34.6%) | **1,213 ms** | 17 / **1.00×** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (`npm run bench`, 1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) against full-fidelity LOD-0 ground truth:

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **39.07 dB** / **0.9884** (`51.06 dB / 0.9996` on spire close-up) |
| **Interior Crack Pixels (all 6 viewpoints)** | **0 px** |
| **Active Triangles Rendered (% of source)** | **17.0%** (`7.9%` on close-up, `9.0%` grazing) |
| **Average Streamed Wire Bandwidth (`VMT2` + `VZB5` + `zstd`)** | **11.09 MB** (`-60.6%` vs Cycle 8!) |
| **Average Convergence Latency** | **249.5 ms** |
| **GPU Frame Time vs Full-Fidelity Ref** | **0.588 ms** vs **2.858 ms** (**4.86× GPU speedup**) |
| **Steady-State CPU→GPU Transfer** | **656 B/frame** (uniforms only across all 6/6 views) |
| **CPU Encode Time (p50)** | **0.10 ms** |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete 18-cycle autoresearch journal.

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — watertight Cluster DAG proof, `.vgm` v3 / `VMT2` / `VMZ5` binary formats, unified 4 KB `SharedGpuPageArena`, 6-worker decode pool, and WGSL shaders.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical 18-cycle autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision.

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
