# North Star: `webgpu-virtual-mesh`

## Problem Statement

Modern 3D assets routinely contain millions to tens of millions of triangles, yet web-based 3D rendering remains constrained by two legacy paradigms:

1. **Monolithic Upload:** Download and upload the entire full-resolution mesh into GPU memory before rendering. On the web, this stalls initial load behind tens or hundreds of megabytes of geometry transfer, exhausts bounded browser VRAM, and wastes GPU vertex/rasterization throughput projecting thousands of sub-pixel triangles onto single display pixels.
2. **Coarse Whole-Mesh LOD Swapping:** Swap the entire object between 3–5 discrete decimated meshes based on object distance. Coarse LODs fail whenever an object is large, complex, or inspected up close: moving near one ridge or carving forces the entire multi-million-triangle asset to switch to LOD 0, even though 95% of the mesh is distant, off-screen, or occluded.

While **virtual texturing** solved viewport-driven resolution streaming for 2D surface textures decades ago, **virtualized geometry** — streaming and rendering only the localized geometric detail that actually contributes to visible screen pixels — has largely remained restricted to native desktop/console engines.

WebGPU changes the equation on the web. With first-class WGSL compute shaders, persistent GPU storage buffers, indirect drawing/dispatching, and the browser's native HTTP byte-range streaming model, the web is an ideal platform for true GPU-driven, view-dependent **localized micro-LOD geometry**.

---

## The North Star

> **Stream and render ultra-high-detail multi-million-triangle 3D meshes in the browser using view-dependent, localized micro-LOD clusters — pulling in only the geometry pages needed to resolve the current viewport pixels — such that the rendered image is visually imperceptible from rendering the full-fidelity source mesh, while sustaining real-time frame rates with a small fraction of the GPU memory, bandwidth, and triangle budget.**

---

## Quantitative Success Metrics

Every architectural decision and optimization cycle is evaluated objectively against a **full-fidelity ground-truth reference render** (100% of leaf LOD-0 triangles rendered with identical camera matrices, lighting, and shading) across a standardized suite of canonical viewpoints and camera trajectories:

| Metric Category | Metric | Baseline Target (v0) | Hill-Climbing Target |
| :--- | :--- | :--- | :--- |
| **Perceptual Fidelity** | PSNR vs. full-fidelity reference (at $\tau = 1.0\text{ px}$) | $\ge 38\text{ dB}$ | $\ge 46\text{ dB}$ |
| **Perceptual Fidelity** | SSIM vs. full-fidelity reference (at $\tau = 1.0\text{ px}$) | $\ge 0.980$ | $\ge 0.996$ |
| **Geometric Watertightness** | Crack / hole bleed-through pixels inside ground-truth silhouette | $0\text{ px}$ | $0\text{ px}$ (strict invariant) |
| **GPU Efficiency** | Active triangles rendered vs. source mesh | $< 15\%$ | $< 5\%$ (macro) / $< 8\%$ (close-up) |
| **Memory Footprint** | Resident GPU pool usage vs. full uncompressed mesh | $< 25\%$ | $< 12\%$ (strict hard budget enforced) |
| **Frame Rate / GPU Time** | GPU total pass time (cull + select + render, 1280×720) | $< 4.0\text{ ms}$ | $< 1.5\text{ ms}$ |
| **CPU Overhead** | JS CPU time per frame (steady state) | $< 1.0\text{ ms}$ | $< 0.3\text{ ms}$ |
| **CPU↔GPU Transfer** | Bytes uploaded/read back per frame (stationary camera) | $< 2\text{ KB/frame}$ | $\le 512\text{ B/frame}$ (uniforms + throttled feedback) |
| **Draw Submission** | WebGPU draw calls for entire virtualized scene | $1\text{ indirect draw}$ | $1\text{–}2\text{ indirect draws}$ (two-phase occlusion) |
| **Streaming Responsiveness** | Time to visual convergence after camera teleport | $< 500\text{ ms}$ | $< 150\text{ ms}$ (zero holes during flight) |
| **Correctness** | WebGPU validation errors across resize/teleport/eviction | $0$ | $0$ (strict invariant) |

---

## Hard Technical Principles

1. **GPU-Driven from Day One:** Frustum culling, backface normal-cone culling, occlusion culling, screen-space error LOD cut evaluation, residency fallback, streaming request generation, and indirect draw list compaction run in WGSL compute shaders. The CPU never walks per-cluster scene graphs or issues per-cluster draw calls.
2. **Minimal CPU↔GPU Memory Transfers:** Geometry resides in fixed-size persistent GPU storage pools. Only newly streamed geometry pages are uploaded via pipelined staging buffers. Steady-state stationary frames write only tiny camera uniform updates (< 256 bytes) and perform throttled, non-blocking asynchronous readbacks of compact page request bitfields/priorities.
3. **True Localized Micro-LODs (Not Coarse Whole-Mesh Swaps):** Detail adapts continuously across the surface of a single mesh at ~128-triangle cluster granularity based on exact projected screen-space error (in pixels).
4. **Watertight Under All Cuts and Partial Streaming States:** Cluster DAG boundary-locking, monotonic error-sphere enclosure, global fixed-point vertex quantization, and parent-before-child page residency guarantee zero cracks and zero holes both at steady state and mid-stream.
5. **Honest Streaming (No Faking):** Clients start with only the compact DAG metadata and always-resident coarse root page(s). High-detail cluster pages are fetched on demand from the server via HTTP byte-range / coalesced page endpoints into a bounded, evicting GPU pool.
6. **Empirical Hill-Climbing:** Every optimization is hypothesized, implemented, measured against the full-fidelity reference harness on real WebGPU hardware, and recorded in `EXPERIMENTS.md` with strict keep/revert discipline.

---

## Non-Goals

- **Not a general-purpose game engine:** No physics, audio, scripting VM, animation rigging, or ECS framework. All engineering effort focuses exclusively on virtualized geometry preprocessing, streaming, GPU-driven WebGPU rendering, benchmarking, and the interactive showcase demo.
- **No shortcuts that compromise long-term viability:** No CPU-side LOD loops, no preloading the full mesh in client RAM while hiding triangles, and no synchronous `mapAsync` stalls inside the render loop.
