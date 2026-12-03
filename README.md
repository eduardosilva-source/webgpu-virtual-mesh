# `webgpu-virtual-mesh`

**Virtualized micro-LOD geometry for the web, powered by WebGPU.**

`webgpu-virtual-mesh` is an end-to-end virtualized geometry compiler, streaming server, GPU-driven WebGPU renderer, automated perceptual benchmark harness, and interactive 3D showcase. Instead of uploading entire multi-million-triangle meshes to GPU memory or swapping coarse whole-mesh LODs, it streams and renders **only the localized ~128-triangle geometry clusters needed to resolve the current viewport pixels** — keeping active GPU memory bounded, steady-state CPU↔GPU bus traffic at **592 bytes/frame**, and rendering **0 interior cracks** at real-time frame rates.

---

## Showcase Gallery

| Basalt Citadel (3.15M tris, 18.3% active, 592 B/f bus) | Split-Screen: Virtualized (7.7% tris) vs Full-Fidelity Ref (3.15M tris) |
| :---: | :---: |
| ![Basalt Citadel Studio PBR](docs/images/showcase_citadel_pbr.jpg) | ![Split-Screen Full-Fidelity Comparison](docs/images/showcase_split_compare.jpg) |

| Freeze LOD / Inspect Frustum (3D Micro-LOD Cut & Hi-Z Culling) | Obsidian Carved Reliquary (2.36M tris, genus-1 self-occlusion) |
| :---: | :---: |
| ![Freeze LOD Heatmap](docs/images/showcase_lod_freeze.jpg) | ![Obsidian Reliquary Studio PBR](docs/images/showcase_reliquary_pbr.jpg) |

---

## Highlights

- **Watertight Cluster DAG Compiler (`tools/vgm-builder`, C++20 + OpenMP):** Compiles multi-million-triangle source meshes (built-in procedural hero sculpts or external `.obj` files) into a byte-range-addressable binary `.vgm` v2 format in ~4–5 seconds using alternating-boundary cluster grouping, attribute-aware boundary-locked QEM simplification, global fixed-point lattice quantization (bit-exact across LOD boundaries with compact 8-byte local-delta + wide 12-byte vertex modes), octahedral normals, and parent-affinity spatial page packing.
- **Web-Native Streaming Server (`server/index.mjs`):** Serves compact `.vgm` metadata + pinned root page(s), supports standard RFC 7233 HTTP `Range` requests on static `.vgm` files, and provides a coalesced multi-page batch streaming endpoint with contiguous disk-read merging, gzip compression, and optional latency/bandwidth simulation.
- **100% GPU-Driven WebGPU Pipeline (`src/engine/`):**
  - **Two-Phase Conservative Power-of-Two Hi-Z Occlusion Culling** in WGSL compute shaders (`hiz_build.wgsl`, `cull_select.wgsl`) with `dispatchWorkgroupsIndirect` to cull hidden rear geometry without disocclusion holes or pop-in.
  - **Per-Group Watertight Residency DAG:** Packs a compact 1-bit per-group readiness bitmask into the GPU page table (staying at **7 storage buffers total**, 100% portable within WebGPU's universal limit of 8) so dormant off-screen sibling groups inside loaded pages never trigger transitive parent flooding.
  - **Frustum + Normal-Cone Backface Culling** and monotonic screen-space projected error (SSE) DAG cut selection on the GPU.
  - **Seamless Resident-Ancestor Fallback:** Missing pages never produce holes or cracks; parent clusters render seamlessly while atomically emitting deduplicated group residency requests.
  - **Fixed-Budget Persistent GPU Pool (`gpu-pool.ts`):** Strict configurable VRAM ceiling with parent-before-child group dependency safety, post-cull LRU tracking, and stationary-camera anti-ping-pong eviction.
  - **Programmable Vertex Pulling & Geometric Specular AA (`render_mesh.wgsl`):** Renders the entire scene in 1–2 `drawIndirect` calls directly from the GPU storage page pool, with screen-space normal-variance roughness filtering to eliminate sub-pixel shimmering, near-zero steady-state CPU↔GPU bus traffic (`592 B/frame` uniforms), and zero WebGPU validation errors.
- **Automated Hardware-WebGPU Benchmark & Autoresearch Harness (`bench/`):** Compares virtualized renders pixel-for-pixel against full-fidelity LOD-0 ground truth across 6 canonical viewpoints + a 4 MB 4G teleport eviction stress test, measuring PSNR, masked PSNR, SSIM, interior crack pixels, WebGPU `timestamp-query` GPU pass timings, CPU time, steady-state bus bytes, active triangle %, VRAM, and wire bandwidth.
- **Interactive Showcase Demo (`src/demo/`):** Explore multi-million-triangle sculpted assets with live telemetry, Micro-LOD Cluster colorization, LOD Depth Heatmap, Analytical Wireframe, Streaming Residency Pulse, Freeze LOD / Inspect Frustum mode, network throttling, and live split-screen Full-Fidelity Ground Truth comparison.

---

## Measured Hardware WebGPU Benchmarks (AMD Radeon 8060S / RDNA-3, 1280×720)

Evaluated across `basalt_citadel.vgm` (**3,145,728 tris**) and `obsidian_reliquary.vgm` (**2,359,296 tris**) at $\tau = 1.0\text{ px}$ error threshold and a strict **24 MB** GPU resident pool budget (plus a **4 MB** 4G teleport eviction stress test):

| Optimization Milestone | Avg PSNR | Avg SSIM | Interior Cracks | Active Tris (% of source) | GPU Speedup vs Ref | Steady Bus (B/frame) | GPU Validation Errors |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| **Cycle 0 — `v0-baseline`** | 29.61 dB | 0.9018 | 17 px | 20.13% | 3.77× | 74,103 B/f | 0 |
| **Cycle 1 — Two-Phase Hi-Z** | 30.99 dB | 0.9336 | 15 px | **9.71%** | **6.81×** | **592 B/f** | 0 |
| **Cycle 5 — Per-Group DAG v2** | **37.32 dB** | 0.9696 | 1 px | 13.49% | 3.96× | 28,720 B/f | 0 |
| **Cycle 6 — 8B Compact + Anti-Ping-Pong** | 36.40 dB | 0.9736 | **0 px** | 13.76% | 4.40× | 1,718 B/f | **0** |
| **Cycle 7 — 16-Bit Lattice (93% 8B/vert)** | **39.58 dB** | **0.9830** | **0 px** | 15.05% | 4.31× | **592 B/f** | **0** |
| **Cycle 8 — Gallery PBR & Demo Polish** | 36.71 dB | 0.9793 | **0 px** | 15.05% | 4.25× | **592 B/f** | **0** |

*Highlights: on close-up and grazing viewpoints, `citadel_spire_closeup` reaches **50.0–53.8 dB PSNR / 0.9993–0.9996 SSIM / 0 cracks** while rendering only **7.9% of source triangles** (`248K / 3.15M` tris), and `citadel_terrace_grazing` reaches **43.0–44.5 dB PSNR / 0.9973 SSIM / 0 cracks** at **8.9% active triangles** — with **exact 592 B/frame steady-state CPU→GPU bus transfer across all 6 viewpoints**. Under the extreme **4 MB** 4G stress test, VRAM stayed strictly capped at `3.41 / 4.00 MB` across `45` live LRU evictions with `0` WebGPU validation errors. See [EXPERIMENTS.md](EXPERIMENTS.md) for the full per-cycle journal.*

---

## Architecture & Documentation

- **[NORTH_STAR.md](NORTH_STAR.md):** Exact problem statement, North Star vision, quantitative targets, and architectural principles.
- **[ARCHITECTURE.md](ARCHITECTURE.md):** Full technical specification — watertight Cluster DAG proof, `.vgm` v1 binary file format, global 21-bit quantization, GPU pool & parent-before-child residency invariant, WGSL shaders, and long-tail subsystems.
- **[EXPERIMENTS.md](EXPERIMENTS.md):** Empirical autoresearch hill-climbing journal tracking every optimization cycle, hypothesis, measured metric delta, and keep/revert decision.

---

## Quick Start

### Prerequisites
- **Node.js** 20+ (tested on Node 24)
- **g++** with C++20 & OpenMP (to compile `tools/vgm-builder`)
- A **WebGPU-enabled browser** (Chrome/Edge/Chromium with WebGPU enabled)

### 1. Install Dependencies & Compile Hero Assets (~5 seconds)
```bash
npm install
npm run build:assets
```
This compiles `tools/vgm-builder/vgm-builder` and generates two watertight multi-million-triangle `.vgm` assets in `assets/`:
- `basalt_citadel.vgm` — **3,145,728 triangles**, 14+ LOD levels, 32 KB streaming pages
- `obsidian_reliquary.vgm` — **2,359,296 triangles**, 14+ LOD levels, 32 KB streaming pages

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

For live frontend development with HMR:
```bash
# Terminal 1: streaming asset server
npm run serve
# Terminal 2: Vite dev server (proxies /api and /assets)
npm run dev
```

### 3. Run the Automated Hardware-WebGPU Benchmark Suite
```bash
npm run bench
```
Results are saved to `bench/results/latest.json`, appended to `bench/results/history.json`, and 3-panel visual diff triptychs (`Virtualized | Full-Fidelity Reference | 10x Error Heatmap`) are generated in `bench/results/diff_*.png`.

---

## Repository Layout

```
webgpu-virtual-mesh/
├── NORTH_STAR.md                 # Problem statement, North Star & quantitative targets
├── ARCHITECTURE.md               # End-to-end design, DAG proof & .vgm v1 spec
├── EXPERIMENTS.md                # Autoresearch hill-climbing journal
├── tools/vgm-builder/            # Native C++20 + OpenMP offline Cluster DAG compiler
│   ├── vgm_format.hpp            # Binary structs, 21-bit quantization, oct normals
│   ├── mesh_gen.hpp              # Procedural 3M-tri sculpts + OBJ loader
│   ├── meshlet_partition.hpp     # Compact Morton-seeded meshlet partitioner
│   ├── cluster_dag.hpp           # Boundary-locked QEM DAG builder & page packer
│   └── main.cpp                  # CLI entrypoint
├── server/index.mjs              # Node HTTP byte-range & coalesced page server
├── src/engine/                   # GPU-driven WebGPU virtualized geometry runtime
│   ├── vgm-format.ts             # .vgm metadata & page directory parser
│   ├── gpu-pool.ts               # Bounded GPU resident pool & dependency-safe LRU
│   ├── streaming-manager.ts      # Prioritized coalesced/range async fetcher
│   ├── feedback.ts               # Throttled double-buffered async GPU readback
│   ├── renderer.ts               # Two-phase Hi-Z WebGPU compute + indirect renderer
│   ├── math.ts                   # WebGPU projection, frustum extraction & orbit camera
│   └── shaders/
│       ├── cull_select.wgsl      # Two-phase DAG cut, frustum, cone & Hi-Z compute
│       ├── hiz_build.wgsl        # Exact PoT conservative max-depth Hi-Z builder
│       └── render_mesh.wgsl      # Vertex-pulling studio PBR & diagnostic modes
├── src/demo/                     # Interactive WebGPU showcase app & split compare UI
└── bench/                        # Playwright hardware-WebGPU perceptual & GPU harness
```

---

## Keyboard Shortcuts (Demo)

| Key | Action |
| :--- | :--- |
| `1` – `6` | Switch visualization modes (Studio PBR, Micro-LOD Clusters, LOD Depth, Wireframe, Stream Pulse, Normals) |
| `F` | Toggle **Freeze LOD / Inspect Frustum** (orbit around the frozen micro-LOD cut) |
| `Space` | Toggle cinematic auto-orbit flythrough |
| `R` | Reset camera to hero viewpoint |
