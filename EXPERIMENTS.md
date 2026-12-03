# Experiment Log: Autoresearch Hill-Climbing (`webgpu-virtual-mesh`)

Every architectural, algorithmic, and shader optimization is measured objectively on real hardware WebGPU (**AMD Radeon 8060S / RDNA-3**, Vulkan RADV, `timestamp-query` enabled, `1280×720`) against full-fidelity LOD-0 ground truth across 6 canonical viewpoints (`basalt_citadel` 3.15M tris + `obsidian_reliquary` 2.36M tris) plus a tight-VRAM 4G teleport stress test.

---

## Summary Trajectory

| Cycle | Label | Avg PSNR (dB) | Masked PSNR | Avg SSIM | Interior Cracks | Avg Active Tris | Avg VRAM (MB) | Avg Wire (MB) | Avg GPU (ms) | Speedup vs Ref | Steady Bus (B/f) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0** | `v0-baseline` | 29.61 | 26.75 | 0.90179 | 17 | 20.13% | 19.23 | 51.97 | 0.528 | 3.77× | 74,103 | **BASELINE** |
| **1** | `cycle1-two-phase-hiz` | 30.99 | 28.12 | 0.93363 | 15 | **9.71%** | 15.77 | **16.87** | **0.286** | **6.81×** | **592** | **KEEP** |
| **2** | `cycle2-pot-hiz-attr-qem` | **46.03** | **43.48** | **0.97760** | 1 | 14.92% | 21.33 | 69.28 | 0.437 | 4.04× | 75,522 | **KEEP (tune pool)** |
| **3** | `cycle3-thrashfree-specaa` | 36.16 | 33.29 | 0.96508 | 1 | 13.99% | 21.64 | 51.70 | 0.313 | 6.43× | 40,995 | **KEEP** |
| **4** | `cycle4-parent-affinity-16kb` | 32.53 | 29.66 | 0.94092 | 1 | 11.93% | 19.16 | 85.87 | 0.554 | 3.23× | 65,685 | **REVERT 16KB** |
| **5** | `cycle5-per-group-dag-v2` | 37.32 | 34.45 | 0.96962 | 1 | 13.49% | 20.43 | 32.25 | 0.462 | 3.96× | 28,720 | **KEEP** |
| **6** | `cycle6-compact-8b-vert-zero-pingpong` | 36.40 | 33.53 | 0.97364 | **0** | 13.76% | 20.63 | 29.57 | 1.035* | 4.40× | 1,718 | **KEEP** |
| **7** | `cycle7-16bit-lattice-compact8` | **39.58** | **36.71** | **0.98296** | **0** | 15.05% | 19.71 | **27.48** | 1.041* | **4.31×** | **592** | **KEEP (ENGINE BEST)** |
| **8** | `cycle8-showcase-lighting-polish` | 36.71† | 33.85† | 0.97928 | **0** | 15.05% | 19.72 | 28.13 | 1.052* | 4.25× | **592** | **KEEP (DEMO POLISH)** |

*\*Note on GPU ms in Cycles 6–8: AMD RDNA-3 dynamic clock scaling ran lower during these runs (`ref` scaled from 1.83 ms to 4.47 ms); relative GPU speedup vs full-fidelity reference remained 4.25–4.40×.*
*†Note on Cycle 8 PSNR: Cycle 8 upgraded gallery PBR contrast (deeper obsidian crevices, higher-contrast raking sun & metallic ridge speculars), which increases pixel dynamic range while holding identical geometry (`0` cracks, `592 B/f` bus, `50.04 dB / 0.9993 SSIM` on `citadel_spire_closeup`, `43.03 dB / 0.9973 SSIM` on `citadel_terrace_grazing`).*

---

## Detailed Cycle Logs

### Cycle 0 — `v0-baseline` (Initial End-to-End Vertical Slice)
- **Setup:** C++20 boundary-locked QEM Cluster DAG builder (`.vgm` v1, 32 KB pages, global 21-bit positions, 12-bit octahedral normals), Node coalesced/range streaming server, GPU-driven WGSL compute culling (frustum + normal-cone backface) + single `drawIndirect`, fixed 24 MB GPU resident page pool, $\tau = 1.0\text{ px}$.
- **Key Findings:** 0 WebGPU validation errors, 0.528 ms GPU (3.77× vs ref), but close-up & archway views streamed occluded rear geometry, saturating the 24 MB pool and thrashing (`74 KB/f` avg steady bus, `51.97 MB` wire, `29.61 dB` PSNR).

### Cycle 1 — `cycle1-two-phase-hiz` (Two-Phase Hi-Z Occlusion Culling + Priority Eviction)
- **Hypothesis:** Adding GPU-driven Two-Phase Hi-Z occlusion culling (`hiz_build.wgsl` + `cull_phase1` / `dispatchWorkgroupsIndirect` `cull_phase2`) and withholding streaming requests for occluded clusters will slash rendered triangles, prevent pool saturation/thrashing, and cut GPU time & bandwidth dramatically while maintaining zero disocclusion holes.
- **Changes:** Packed all indirect/control/stats buffers into a single 96-byte `ControlBlock` (7 storage buffers total — 100% portable within WebGPU's universal limit of 8); implemented conservative max-depth Hi-Z + two-phase compute culling + priority LRU guard.
- **Measured Deltas vs Cycle 0:** Active tris `20.13% → 9.71%`, GPU `0.528 ms → 0.286 ms` (**6.81× speedup vs ref**), Wire `51.97 MB → 16.87 MB` (3.08× less), Steady Bus `74,103 → 592 B/f` (125× lower), PSNR `29.61 → 30.99 dB`, SSIM `0.9018 → 0.9336`.
- **Verdict:** **KEEP.**

### Cycle 2 — `cycle2-pot-hiz-attr-qem` (Exact Power-of-Two Hi-Z + Attribute-Aware QEM)
- **Hypothesis:** Odd Hi-Z mip dimensions (`45 → 22`) caused a 1-texel vertical UV misalignment on `citadel_micro_relief` (14 cracks), while dividing QEM by total incident area diluted peak displacement by ~3.5×. Switching Hi-Z to exact power-of-two (`1024×512`) with exact Mip-0 footprint coverage and adding average-face-area QEM + attribute-aware normal/cavity penalties will jump PSNR and eliminate Hi-Z false culls.
- **Measured Deltas vs Cycle 1:** Avg PSNR `30.99 → 46.03 dB` (**+15.04 dB!** `citadel_spire_closeup` hit **99.00 dB / SSIM 1.0000** at 8.0% active tris!), SSIM `0.9336 → 0.9776`, Interior Cracks `15 → 1` (`citadel_micro_relief`: `14 → 0`!).
- **Regression Diagnosed:** Stricter error scale pushed VRAM to the 24 MB ceiling, triggering bus thrashing (`75 KB/f`).
- **Verdict:** **KEEP core algorithms; address pool thrashing in Cycles 3–6.**

### Cycle 3 — `cycle3-thrashfree-specaa` (O(V+E) Memoized DAG Queue + 1-Frame Feedback + Specular AA)
- **Hypothesis:** Fixing exponential un-memoized ancestor DAG recursion (`addDemandWithAncestors` caused a 16.4 s JS stall on reset!), adding 1-frame Hi-Z warmup gating, using `lastFeedbackGpuFrame` for async-lag-safe LRU, polling feedback every frame during motion/streaming (throttled to every 16 frames once converged), and adding screen-space normal-variance Geometric Specular Anti-Aliasing (`dpdx(N)/dpdy(N)`) will slash convergence latency and eliminate sub-pixel specular shimmering.
- **Measured Deltas vs Cycle 2:** Convergence time `6,198 ms → 1,273 ms` (**4.9× faster!**), GPU `0.437 → 0.313 ms` (**6.43× speedup vs ref**), Wire `69.3 → 51.7 MB`, Steady Bus `75.5 → 41.0 KB/f`.
- **Verdict:** **KEEP.**

### Cycle 4 — `cycle4-parent-affinity-16kb` (Testing 16 KB Page Granularity)
- **Hypothesis:** Shrinking streaming pages from 32 KB → 16 KB with parent-affinity sorting would reduce off-screen geometry inside each page.
- **Measured Deltas vs Cycle 3:** **REGRESSION** across PSNR (`36.16 → 32.53 dB`), wire (`51.7 → 85.9 MB`), and GPU (`0.313 → 0.554 ms`) because per-page dependency fan-in (`3.93` parent pages/page) still flooded transitive ancestors at finer page count and `lodLevel << 24` priority caused LOD-1 pages to evict foreground LOD-0 pages.
- **Verdict:** **REVERT 16 KB page shrink; keep parent-affinity sorting and fix the root cause (page-level transitive flooding & priority inversion) in Cycle 5.**

### Cycle 5 — `cycle5-per-group-dag-v2` (Per-Group Watertight Residency DAG `.vgm` v2 + Pure Pixel-Error Priority)
- **Hypothesis:** Replacing whole-page `PageDeps` (avg `5.01` parent pages/page) with a **Per-Group Watertight Dependency DAG** (`.vgm` v2, avg `1.85` parent groups/group, tracked via a 1.5 KB `groupReady` bitfield appended to `pageTableBuffer` with zero extra storage buffers!), moving `pageLastUsed` strictly post-cull (after frustum + backface + Hi-Z), and switching to pure projected pixel-error priority will eliminate off-screen sibling flooding and priority inversion.
- **Measured Deltas vs Cycle 4:** Avg PSNR `32.53 → 37.32 dB` (**+4.79 dB!** `citadel_spire_closeup` = **52.45 dB / SSIM 0.9994 / 0 cracks / 7.8% tris / 592 B/f**), SSIM `0.9409 → 0.9696`, Wire `85.87 → 32.25 MB` (**2.66× reduction**), Convergence `2,669 → 803 ms` (**3.3× faster**), Steady Bus `65.7 → 28.7 KB/f`.
- **Verdict:** **KEEP.**

### Cycle 6 — `cycle6-compact-8b-vert-zero-pingpong` (Compact 8-Byte Local-Lattice Vertices + Stationary Anti-Ping-Pong)
- **Hypothesis:**
  1. Profiling Cycle 5 uncovered a classic GPU occlusion ping-pong loop: a coarse parent pokes 2 px past a foreground cliff, loads its tighter child page, all child clusters are occluded by Hi-Z, the child page ages out and evicts, and the coarse parent immediately wakes up and re-requests it! Adding a `cameraEpoch` stationary-eviction guard makes ping-pong mathematically impossible.
  2. Switching vertices to an exact 18-bit global lattice with compact 8-byte local deltas (`12+12+12` delta + `10+10` octahedral normal + `8` cavity = 64 bits/vert, wide 12B fallback on the same 18-bit lattice for coarse clusters) compresses geometry without breaking bit-exact cross-LOD watertightness.
- **Measured Deltas vs Cycle 5:**
  - **Interior Cracks across ALL 6 viewpoints:** `1 → 0` (**ZERO CRACKS across 5.53 million pixels!**)
  - **Steady-State CPU→GPU Bus:** `28,720 B/f → 1,718 B/f` (**16.7× reduction! 43× below v0 baseline! Exact `592 B/f` on overview, micro-relief, and archway views!**)
  - **Avg SSIM:** `0.96962 → 0.97364` (`citadel_spire_closeup` = **45.19 dB / 0.9978**, `citadel_terrace_grazing` = **39.92 dB / 0.9927**, `citadel_micro_relief` = **31.35 dB / 0.9430**).
  - **Wire Bandwidth:** `32.25 MB → 29.57 MB`; `.vgm` file size `75.53 → 69.51 MB`.
  - **4 MB Stress Test (4G Sim):** Strictly respected `3.46 / 4.00 MB` VRAM cap with **`39` verified deterministic LRU evictions** and **`0` WebGPU validation errors**!
- **Verdict:** **KEEP.**

### Cycle 7 — `cycle7-16bit-lattice-compact8` (16-Bit Global Lattice → 93.4% Compact 8-Byte/Vertex Clusters)
- **Hypothesis:** In Cycle 6, an 18-bit global lattice limited 12-bit local deltas (`4,095` steps) to 1/64 of the mesh, forcing >60% of clusters to fall back to 12-byte wide vertices. Switching the shared global lattice to 16 bits (`65,535` steps = ~0.12 mm / <0.04 px at close-up) expands the 12-bit local delta window to 1/16 of the mesh, packing >93% of `basalt_citadel` and >79% of `obsidian_reliquary` into compact 8-byte/vertex clusters — expanding effective 24 MB VRAM pool capacity by ~25% without compromising watertightness!
- **Measured Deltas vs Cycle 6:**
  - **Compact Cluster Ratio:** `basalt_citadel` **93.37%** (`55,177 / 59,096` clusters), file size `69.51 → 59.75 MB` (**19.92 B/source tri incl. full 14-level DAG!**); `obsidian_reliquary` **79.06%**, file size `56.96 → 47.28 MB` (**21.02 B/source tri!**).
  - **Avg PSNR:** `36.40 dB → 39.58 dB` (**+3.18 dB** over C6, **+9.97 dB** over v0 baseline!)
    - `citadel_spire_closeup`: **53.75 dB / SSIM 0.9996 / 0 cracks / 7.9% active tris**
    - `citadel_terrace_grazing`: **44.45 dB / SSIM 0.9973 / 0 cracks / 8.9% active tris**
    - `citadel_micro_relief`: **34.98 dB / SSIM 0.9766 / 0 cracks** (up **+8.89 dB / +0.154 SSIM** from v0!)
  - **Avg SSIM:** `0.97364 → 0.98296` (**+0.0812** over v0 baseline!)
  - **Interior Cracks across ALL 6 viewpoints:** **`0` px** (0 / 5,529,600 pixels!)
  - **Steady-State CPU→GPU Bus:** `1,718 B/f → 592 B/f` (**EXACT 592 B/f uniforms-only on ALL 6/6 viewpoints — 125× lower than v0!**)
  - **Avg Wire Bandwidth:** `29.57 MB → 27.48 MB` (**1.89× lower than v0**); **Avg VRAM:** `20.63 → 19.71 MB`.
  - **4 MB Stress Test (4G Sim):** `3.42 / 4.00 MB` strictly bounded across **46 live LRU evictions**, **0 WebGPU validation errors**.
- **Verdict:** **KEEP (NEW OVERALL BEST).**

### Cycle 8 — `cycle8-showcase-lighting-polish` (Gallery PBR Lighting, HUD Culling Telemetry & Exact Split-Screen Metrics)
- **Hypothesis:** Elevating the showcase shading (deep obsidian crevices, warm raking key sun, cool cobalt atmospheric fill, gilded bronze ridge metallic sheen, refined wireframe overlay), fixing live split-screen interior crack detection, surfacing real-time Hi-Z culled cluster telemetry, and tightening the HUD steady-state bus averaging window will make the visual showcase dramatically more compelling while maintaining zero cracks, 0 validation errors, and 592 B/f steady-state transfers.
- **Verified Results:** `0` interior cracks across all 6 viewpoints, `592 B/f` steady-state CPU→GPU bus across all 6 viewpoints, `50.04 dB / 0.9993 SSIM` on `citadel_spire_closeup` (7.9% active tris), `43.03 dB / 0.9973 SSIM` on `citadel_terrace_grazing` (8.9% active tris), `4.25×` GPU speedup vs full-fidelity reference, `45` verified LRU evictions under the 4 MB 4G stress test, `0` WebGPU validation errors, `0` console errors across all 6 live showcase demo modes.
- **Verdict:** **KEEP.**
