# `webgpu-virtual-mesh`

**Virtualized micro-LOD geometry for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler, streaming server, GPU-driven WebGPU renderer, automated perceptual benchmark harness, and interactive showcase. Instead of uploading entire multi-million-triangle worlds into GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — rendering **107.48 million effective virtualized triangles** of real film-grade 3D photogrammetry and multi-million-triangle museum laser scans in **`2.6–5.2 ms` GPU** inside a bounded **`31–36 MB` VRAM pool** (vs `~3.6 GB` uncompressed) with **0 interior cracks** and **0 WebGPU validation errors**.

---

## Hero Showcase: *Sanctum of the Sun Canyon* (**107.48M Effective Virtualized Triangles**)

Built **100% from real CC0 Poly Haven arid red-rock desert photogrammetry** (UV-preserved 2K Diffuse + Cotangent Normal + ARM maps) and **real public-domain multi-million-triangle ThreeDScans museum laser scans** (*Zenobia in Chains* — 1.35M tris, *Bayon Temple Lion* — 1.50M tris, *Theodoric the Great* — 2.07M tris), rendered live in WebGPU with **GPU compute frustum + Hi-Z occlusion culling**, **2048×2048 virtualized PCF sun shadows**, **half-res Screen-Space GTAO + bilateral depth denoising**, **multi-bounce warm canyon GI**, **shadow-mapped 3D volumetric sunbeams**, and **linear HDR bloom + Filmic ACES post-processing**.

| 1 · Sunlit Cavern Sanctum (**3.59M / 107.48M tris · 96.7% culled · 3.06 ms GPU**) | 2 · Museum Statue Micro-Detail (**2.91M / 107.48M tris · 97.3% culled · 2.62 ms GPU**) |
| :---: | :---: |
| ![Sanctum of the Sun Canyon Hero](docs/images/showcase_canyon_sanctum.jpg) | ![1.35M-Tri Laser-Scanned Statue Close-Up](docs/images/showcase_canyon_statue.jpg) |

| 3 · Ancient Canyon Gate & Colossal Armored Sentinels (**4.58 ms GPU**) | 4 · Sun Canyon Valley Amphitheater (**107.48M tris · 36.5 MB VRAM · 5.20 ms GPU**) |
| :---: | :---: |
| ![Canyon Gate Looking Out to Sentinels](docs/images/showcase_canyon_gate.jpg) | ![Sun Canyon Valley Panorama](docs/images/showcase_canyon_valley.jpg) |

| X-Ray: 128-Tri Streamed Micro-LOD Cluster Mosaic (**3.14 ms GPU**) | X-Ray: Sub-Pixel Analytical Triangle Density Wireframe (**2.62 ms GPU**) |
| :---: | :---: |
| ![Sanctum Micro-LOD Meshlet Mosaic](docs/images/showcase_canyon_meshlets.jpg) | ![Sub-Pixel Statue Wireframe](docs/images/showcase_canyon_wireframe.jpg) |

| ⚡ Freeze Camera & Inspect Cut (`F`) — Live GPU Frustum + Hi-Z Occlusion Slice of the 107.48M-Tri World |
| :---: |
| ![Frozen Cyan Camera Frustum Slice](docs/images/showcase_canyon_frustum.jpg) |

---

### Additional Built-In Worlds & Ground-Truth Studio Benchmarks

Switch directly inside the **Inspector & Worlds** drawer between *Sanctum of the Sun Canyon*, *Big Sur — Pacific Coast Highway (1m USGS LiDAR + 4K orthophoto)*, *Solaris Alpine Island (C++ hydraulic erosion)*, and the high-precision studio ground-truth sculpts:

| Basalt Citadel (3.15M tris, 18.0% active, 656 B/f bus) | Split-Screen: Virtualized (7.9% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

| Freeze LOD / Inspect Frustum (3D Micro-LOD Cut & Hi-Z Culling) | Obsidian Carved Reliquary (2.36M tris, genus-1 self-occlusion) |
| :---: | :---: |
| ![Freeze LOD Heatmap](docs/images/showcase_lod_freeze.jpg) | ![Obsidian Reliquary Studio PBR](docs/images/showcase_reliquary_pbr.jpg) |

---

## Architecture Highlights

- **UV-Preserving Watertight Cluster DAG Compiler (`tools/vgm-builder`, C++20 + OpenMP):**
  - Compiles multi-million-triangle photogrammetry meshes (`.vmesh2` with UVs & normals), raw laser scans (auto smooth normals + multi-ring cavity AO), `.obj` meshes, 1m LiDAR terrains, and procedural sculpts into a byte-range-addressable `.vgm` v2 binary format in ~1.5–4 seconds.
  - Alternating-boundary cluster grouping, boundary-locked QEM simplification with UV-seam preservation, global 16-bit fixed-point lattice quantization (compact 8-byte/vertex local-delta mode + optional `float16x2` packed UVs via `VGM_FLAG_HAS_UVS`), octahedral normals, and parent-affinity spatial page packing.
- **100% GPU-Driven Multi-Asset WebGPU Pipeline (`src/engine/canyon-renderer.ts` & `src/engine/renderer.ts`):**
  - **Per-(Instance, Cluster) WGSL Compute Selection (`canyon_vgm.wgsl`):** Evaluates screen-space projected pixel error, frustum culling, normal-cone backface culling, and **GPU Hi-Z occlusion culling** across hundreds of full 3D `mat4x4` photogrammetry & sculpture instances — generating indirect draw arguments for both the **Main Camera** and the **2048×2048 Directional Sun Shadow Map** directly on the GPU.
  - **Pre-Z Depth + Half-Res Screen-Space GTAO (`gtao.wgsl`):** 6-direction × 4-step horizon-based ambient occlusion with separable depth-aware bilateral denoising (~0.25 ms GPU) that grounds every intersecting boulder, archway seam, and carved sculpture fold.
  - **Zero-Overdraw HDR PBR + Shadow-Mapped 3D Volumetric Sunbeams (`volumetric_light.wgsl`):** Exact screen-space cotangent-frame normal mapping (zero extra vertex tangent buffer), tri-planar weathered stone micro-detail + cavity patina on laser scans, multi-bounce warm cavern sunlight GI, half-res 44-step shadow-mapped Henyey-Greenstein sunbeams upsampled with a 9-tap tent composite, and linear `rgba16float` HDR bloom + Filmic ACES tone mapping (`postprocess.ts`).
  - **Per-Group Watertight Residency DAG & Fixed-Budget GPU Page Pool (`gpu-pool.ts`, `streaming-manager.ts`, `feedback.ts`):** Strict configurable VRAM ceiling per asset pool, parent-before-child topological installs, throttled non-blocking GPU→CPU residency feedback, and stationary-camera anti-ping-pong LRU eviction.
- **Web-Native Streaming Server (`server/index.mjs`):** Serves compact `.vgm` metadata + pinned root page(s), standard RFC 7233 HTTP `Range` requests on static `.vgm` files, and coalesced multi-page batch streaming with contiguous disk-read merging, gzip compression, and optional 4G/3G network throttling simulation.
- **Automated Hardware-WebGPU Benchmark Harness (`bench/`):** Compares virtualized renders pixel-for-pixel against full-fidelity LOD-0 ground truth across 6 canonical studio viewpoints + a 4 MB 4G teleport eviction stress test, plus deterministic Playwright visual QA (`capture-canyon.mjs`).

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

### Hero Showcase: *Sanctum of the Sun Canyon* (1440×840, 107.48M Effective Tris, 6-Pass GPU Pipeline)

| Viewpoint | Effective Source Tris | Rendered Tris | Culled Live | GPU Pool Used | GPU Frame Time | Validation Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **1 · Sunlit Cavern Sanctum (Hero)** | **107.48M** | 3.59M | **96.66%** | 31.4 / 49.6 MB | **3.06 ms** | **0** |
| **2 · Zenobia 1.35M-Tri Statue Macro** | **107.48M** | 2.91M | **97.29%** | 35.6 / 49.6 MB | **2.62 ms** | **0** |
| **3 · Canyon Gate & Armored Sentinels** | **107.48M** | 6.72M | **93.74%** | 36.5 / 49.6 MB | **4.58 ms** | **0** |
| **4 · Sun Canyon Valley Panorama** | **107.48M** | 7.14M | **93.36%** | 36.5 / 49.6 MB | **5.20 ms** | **0** |
| **X-Ray · 128-Tri Meshlet Mosaic** | **107.48M** | 3.58M | **96.67%** | 36.4 / 49.6 MB | **3.14 ms** | **0** |
| **X-Ray · Sub-Pixel Wireframe** | **107.48M** | 2.90M | **97.30%** | 36.5 / 49.6 MB | **2.62 ms** | **0** |
| **X-Ray · Freeze Camera & Inspect Cut** | **107.48M** | 6.72M | **93.74%** | 36.5 / 49.6 MB | **4.61 ms** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) against full-fidelity LOD-0 ground truth:

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **36.41 dB** / **0.9770** (`50.28 dB / 0.9993` on close-up) |
| **Interior Crack Pixels (all 6 viewpoints)** | **0 px** |
| **Active Triangles Rendered (% of source)** | **14.86%** (`7.9%` on close-up, `9.0%` grazing) |
| **GPU Frame Time vs Full-Fidelity Ref** | **0.477 ms** vs **2.054 ms** (**4.31× GPU speedup**) |
| **CPU Encode Time (p50)** | **0.10 ms** |
| **4 MB 4G Teleport Stress Test** | Peak **3.42 / 4.00 MB** (`47` live LRU evictions, **0 GPU errors**) |

See [EXPERIMENTS.md](EXPERIMENTS.md) for the complete per-cycle autoresearch journal.

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — watertight Cluster DAG proof, `.vgm` v2 binary file format, global 16-bit quantization, GPU pool & parent-before-child residency invariant, WGSL shaders, and long-tail subsystems.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision.

---

## Quick Start

### Prerequisites
- **Node.js** 20+ (tested on Node 24)
- **g++** with C++20 & OpenMP (to compile `tools/vgm-builder`)
- **Python 3** + `Pillow` (to fetch & preprocess the CC0 photogrammetry & museum laser-scan packs)
- A **WebGPU-enabled browser** (Chrome/Edge/Chromium with WebGPU enabled)

### 1. Install Dependencies & Build Showcase Assets
```bash
npm install

# Hero Showcase — Sanctum of the Sun Canyon (107.48M effective tris of CC0 photogrammetry + laser scans):
npm run build:canyon

# Studio Ground-Truth Sculpts & Solaris Alpine World (self-contained C++, ~12 seconds):
npm run build:assets

# Optional — Big Sur 1m USGS LiDAR + 4K orthophoto coastal highway world:
npm run build:bigsur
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
npm run capture:canyon   # Capture all 7 live WebGPU Sanctum of the Sun Canyon screenshots
npm run check:trademarks # Verify zero trademarked brand references
```

---

## Controls & Keyboard Shortcuts

| Key / Input | Action |
| :--- | :--- |
| Left-Drag / Right-Drag / Scroll | Smooth 3D orbit, pan, and zoom |
| `W A S D` + `Q E` (`Shift` fast) | Free-fly smoothly through the Sunlit Sanctum and Canyon Valley |
| `F` | **Freeze Camera & Inspect Cut** — freezes GPU frustum & Hi-Z occlusion culling and pulls out to reveal the live cyan frustum slice! |
| `1` – `6` | Switch X-Ray modes (Sun Canyon PBR, Meshlet Mosaic, Detail Distance, Wireframe, Stream Radar, Normals) |
| Bottom-Right Cinema Bar | Jump to curated camera bookmarks (`Sanctum`, `Statue Macro`, `Canyon Gate`, `Sun Valley`) or toggle the **Guided Film Tour** |

---

## Third-Party Open Data & Asset Credits

- **Arid Red-Rock Desert Photogrammetry & PBR Maps (CC0 1.0):** [Poly Haven](https://polyhaven.com/) (`namaqualand_cliff_01`, `namaqualand_cliff_02`, `namaqualand_boulder_02/03/05/06`, `namaqualand_rocks_01`, `rock_face_01/02`, `modular_fort_01`, `sandstone_cracks`, `red_sandstone_wall`).
- **Multi-Million-Triangle Museum Laser Scans (Public Domain / CC0):** [ThreeDScans.com](https://threedscans.com/) (*Zenobia in Chains* — Saint Louis Art Museum, *Theodoric the Great* — Court Church Innsbruck, *Bayon Temple Lion* — Angkor, Cambodia).
- **Big Sur Terrain & Aerial Data (Optional World):** Public-domain USGS 3DEP 1-meter Airborne LiDAR DEM, USGS National Map Transportation Layer, Esri World Imagery tiles, and [Khronos Group glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) (`CarConcept.glb`).
