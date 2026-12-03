# `webgpu-virtual-mesh`

**Virtualized micro-LOD geometry for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler, streaming server, GPU-driven WebGPU renderer, automated perceptual benchmark harness, and interactive **open-world racing showcase**. Instead of uploading entire multi-million-triangle worlds to GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — keeping active GPU memory strictly bounded (~30 MB VRAM for a **15.7M-triangle real-world California coast**), steady-state studio bus traffic at **592–656 bytes/frame**, and rendering **0 interior cracks** at real-time frame rates (~1.4–2.7 ms GPU).

---

## Hero Open-World Racing Showcase

Drive a 203K-triangle studio concept supercar across **Big Sur — Pacific Coast Highway & Bixby Creek Canyon** (**15.72M effective virtualized triangles** built from real 1-meter USGS 3DEP Airborne LiDAR, 4K aerial orthophotography, CC0 photogrammetry sea stacks, 4,200 instanced Monterey Cypress trees, live 2048×2048 PCF sunset shadows, and HDR bloom) — then press **`F` (Freeze & Fly Up)** to freeze GPU culling from the windshield and fly into the sky to literally *see* the glowing cyan camera frustum slicing out the ~2–3% of the world actually drawn!

| Big Sur — Pacific Coast Highway & Bixby Creek Canyon (15.72M tris, 3.0 ms GPU) | Bixby Creek Arch Bridge — Golden-Hour Sunset & Live 2K PCF Shadows |
| :---: | :---: |
| ![Big Sur Aerial Postcard](docs/images/showcase_bigsur_aerial.jpg) | ![Bixby Creek Concrete Arch Bridge](docs/images/showcase_bigsur_bixby_arch.jpg) |

| Drivable 203K-Tri Concept Supercar on Highway 1 (99.5% culled live, 2.2 ms GPU) | ⚡ Freeze & Fly Up — Live GPU Windshield Frustum & Micro-LOD Cut |
| :---: | :---: |
| ![Concept Supercar on Bixby Bridge](docs/images/showcase_bigsur_supercar.jpg) | ![Freeze and Fly Up Cyan Frustum](docs/images/showcase_bigsur_freeze_frustum.jpg) |

| Micro-LOD Cluster Mosaic (128-tri streamed meshlets on LiDAR & Photogrammetry) | Solaris Alpine Island (8.39M tris, C++ Hydraulic & Thermal Erosion, 1.35 ms GPU) |
| :---: | :---: |
| ![Big Sur Meshlet Mosaic](docs/images/showcase_bigsur_meshlets.jpg) | ![Solaris Eroded Alpine Island](docs/images/showcase_solaris_eroded.jpg) |

### Studio Gallery & Ground-Truth Reference Benchmarks

| Basalt Citadel (3.15M tris, 18.0% active, 656 B/f bus) | Split-Screen: Virtualized (7.9% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

| Freeze LOD / Inspect Frustum (3D Micro-LOD Cut & Hi-Z Culling) | Obsidian Carved Reliquary (2.36M tris, genus-1 self-occlusion) |
| :---: | :---: |
| ![Freeze LOD Heatmap](docs/images/showcase_lod_freeze.jpg) | ![Obsidian Reliquary Studio PBR](docs/images/showcase_reliquary_pbr.jpg) |

---

## Highlights

- **Three Complete World & Asset Pipelines:**
  1. **Real 1m Airborne LiDAR + 4K Orthophoto (`big_sur_pch`):** Real USGS 3DEP 1-meter LiDAR DEM (`8.39M` tris), 4K aerial orthophoto, real USGS Highway 1 GPS trace + slope-minimizing Old Coast Ridge loop (5.8 km circuit), sculpted 3D Art-Deco Bixby Creek Concrete Arch Bridge, precomputed 1m LiDAR golden-hour sunset shadow/AO map, and 4,200 instanced Monterey Cypress trees.
  2. **Multi-Instance Virtualized CC0 Photogrammetry (`src/engine/instanced-vgm.ts`):** GPU-instanced Poly Haven CC0 coastal sea stacks & boulders (`+7.33M` instanced tris = **15.72M effective virtualized triangles**) sharing bounded GPU page pools with per-(instance, cluster) WGSL compute culling and 1 `drawIndirect` per formation.
  3. **Self-Contained C++ Hydraulic & Thermal Erosion World (`solaris_circuit`):** 320,000-droplet C++20 particle hydraulic erosion + thermal talus passes (`8.39M` tris) plus 3M-tri sculpted studio benchmarks (`basalt_citadel`, `obsidian_reliquary`).
- **Watertight Cluster DAG Compiler (`tools/vgm-builder`, C++20 + OpenMP):** Compiles multi-million-triangle source meshes (open-border terrains, photogrammetry scans, procedural hero sculpts, or `.obj` files) into a byte-range-addressable binary `.vgm` v2 format in ~3–7 seconds using alternating-boundary cluster grouping, boundary-locked QEM simplification, global 16-bit fixed-point lattice quantization (92–96% compact 8-byte/vertex local-delta mode + 12-byte wide mode), octahedral normals, and parent-affinity spatial page packing.
- **100% GPU-Driven WebGPU Pipeline (`src/engine/`):**
  - **Two-Phase Conservative Power-of-Two Hi-Z Occlusion Culling** in WGSL compute shaders (`hiz_build.wgsl`, `cull_select.wgsl`) with `dispatchWorkgroupsIndirect` to cull occluded geometry without disocclusion holes or pop-in.
  - **Per-Group Watertight Residency DAG:** Packs a compact 1-bit per-group readiness bitmask into the GPU page table (staying at **7 storage buffers total**, 100% portable within WebGPU's universal limit of 8).
  - **Fixed-Budget Persistent GPU Pool (`gpu-pool.ts`):** Strict configurable VRAM ceiling with parent-before-child group dependency safety, post-cull LRU tracking, and stationary-camera anti-ping-pong eviction.
  - **Golden-Hour HDR PBR Renderer (`render_mesh.wgsl`, `world_scene.wgsl`, `postprocess.wgsl`):** Programmable vertex pulling from the GPU storage page pool, mipmapped 8× anisotropic Poly Haven PBR detail texture arrays, live 2048×2048 3×3 PCF directional shadows, physical dual-lobe automotive clearcoat PBR, animated breaking coastal surf, and linear `rgba16float` HDR bloom + Filmic ACES post-processing — with **0 WebGPU validation errors**.
- **Web-Native Streaming Server (`server/index.mjs`):** Serves compact `.vgm` metadata + pinned root page(s), supports standard RFC 7233 HTTP `Range` requests on static `.vgm` files, and provides a coalesced multi-page batch streaming endpoint with contiguous disk-read merging, gzip compression, and optional latency/bandwidth simulation.
- **Automated Hardware-WebGPU Benchmark & Autoresearch Harness (`bench/`):** Compares virtualized renders pixel-for-pixel against full-fidelity LOD-0 ground truth across 6 canonical viewpoints + a 4 MB 4G teleport eviction stress test.

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3)

### Hero Open Worlds (1440×840, Live HDR Bloom + 2K PCF Shadows + 4,200 Instanced Trees + 203K Supercar)

| Open World Viewpoint | Effective Source Tris | Rendered Tris | Culled Live | GPU Pool Used | GPU Frame Time | Validation Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: |
| **Big Sur — Bixby Bridge Supercar Close-Up** | **15.72M** | 81.8K | **99.5%** | 29.7 MB | **2.24 ms** | **0** |
| **Big Sur — Hurricane Point Chase (220 km/h)** | **15.72M** | 131.9K | **99.2%** | 29.6 MB | **2.04 ms** | **0** |
| **Big Sur — Bixby Bridge Chase Cam** | **15.72M** | 278.0K | **98.2%** | 27.7 MB | **2.29 ms** | **0** |
| **Big Sur — Bixby Arch Postcard Vista** | **15.72M** | 328.8K | **97.9%** | 29.2 MB | **2.74 ms** | **0** |
| **Big Sur — Full Coastline Aerial** | **15.72M** | 732.3K | **95.3%** | 29.9 MB | **3.05 ms** | **0** |
| **Solaris Alpine Island (C++ Erosion)** | **8.39M** | 500.0K | **94.0%** | 24.6 MB | **1.35 ms** | **0** |

### Studio Ground-Truth Perceptual Benchmarks (1280×720, $\tau = 1.0\text{ px}$, 24 MB Pool)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) against full-fidelity LOD-0 ground truth:

| Benchmark Metric (6-Viewpoint Aggregate) | Measured Value |
| :--- | ---: |
| **Average Full-Frame PSNR / SSIM** | **36.43 dB** / **0.9772** (`50.28 dB / 0.9993` on close-up) |
| **Interior Crack Pixels (all 6 viewpoints)** | **0 px** |
| **Active Triangles Rendered (% of source)** | **14.87%** (`7.9%` on close-up, `9.0%` grazing) |
| **GPU Frame Time vs Full-Fidelity Ref** | **0.353 ms** vs **2.081 ms** (**5.89× GPU speedup**) |
| **CPU Encode Time (p50)** | **0.10 ms** |
| **4 MB 4G Teleport Stress Test** | Peak **3.42 / 4.00 MB** (`53` live LRU evictions, **0 GPU errors**) |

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
- **Python 3** + `Pillow` (optional, to fetch & build the real-world Big Sur 1m LiDAR + photogrammetry pack)
- A **WebGPU-enabled browser** (Chrome/Edge/Chromium with WebGPU enabled)

### 1. Install Dependencies & Build Worlds + Studio Assets
```bash
npm install
# Self-contained C++ worlds & studio sculpts (no external downloads, ~12 seconds):
npm run build:assets

# Real-world Big Sur 1m USGS LiDAR + 4K orthophoto + CC0 photogrammetry + Khronos CarConcept:
npm run build:bigsur
```

You can also compile any external Wavefront `.obj` mesh:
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
npm run bench                # Full perceptual PSNR/SSIM + GPU timing suite against LOD-0 ground truth
node bench/capture-demo.mjs  # Capture live WebGPU open-world showcase renders
npm run check:trademarks     # Verify zero trademarked brand references
```

---

## Controls & Keyboard Shortcuts

| Key | Action |
| :--- | :--- |
| `W A S D` / Arrows | Take over manual driving of the 203K-tri Concept Supercar (re-click `AI On` for autopilot) |
| `Shift` / `Space` | Nitro Boost / Handbrake Drift (or toggle auto-orbit in Studio Gallery) |
| `F` | **Freeze & Fly Up** — freeze GPU culling from the car's windshield and fly up to inspect the cyan frustum! |
| `1` – `6` | Switch X-Ray modes (Racing World PBR, Meshlet Mosaic, Detail Distance, Wireframe, Stream Radar, Normals) |
| `R` | Reset camera / car to start of Bixby Creek Bridge approach |

---

## Third-Party Open Data & Asset Credits

- **Terrain Elevation & Highway Vectors:** Public-domain USGS 3DEP 1-meter Airborne LiDAR DEM & USGS National Map Transportation Layer 31 (`Big Sur / Bixby Creek Canyon, CA`).
- **Aerial Imagery:** Esri World Imagery aerial orthophoto tiles (`big_sur_ortho.jpg`).
- **Photogrammetry Formations & PBR Micro-Detail Textures:** [Poly Haven](https://polyhaven.com/) CC0 (`coastal_cliff_01`, `coast_rocks_01`, `boulder_01`, `asphalt_02`, `concrete_wall_004`, `rock_face_03`, `aerial_grass_rock`).
- **Concept Supercar 3D Model:** [Khronos Group glTF Sample Assets](https://github.com/KhronosGroup/glTF-Sample-Assets) (`CarConcept.glb`, CC-BY 4.0 / Khronos).
