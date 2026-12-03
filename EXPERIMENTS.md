# Experiment Log: Autoresearch Hill-Climbing (`webgpu-virtual-mesh`)

Every architectural, algorithmic, and shader optimization is measured objectively on real hardware WebGPU (**AMD Radeon 8060S / RDNA-3**, Vulkan RADV, `timestamp-query` enabled, `1280×720`) against full-fidelity LOD-0 ground truth across 6 canonical viewpoints (`basalt_citadel` 3.15M tris + `obsidian_reliquary` 2.36M tris) plus an 8 MB tight-VRAM 4G teleport stress test.

---

## Summary Trajectory

| Cycle | Label | Avg PSNR (dB) | Masked PSNR | Avg SSIM | Interior Cracks | Avg Active Tris | Avg VRAM (MB) | Avg Wire (MB) | Avg GPU (ms) | Speedup vs Ref | Steady Bus (B/f) | Verdict |
| :--- | :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |
| **0** | `v0-baseline` | 29.61 | 26.75 | 0.90179 | 17 | 20.13% | 19.23 | 51.97 | 0.528 | 3.77× | 74,103 | **BASELINE** |
| **1** | `cycle1-two-phase-hiz` | 30.99 | 28.12 | 0.93363 | 15 | 9.71% | 15.77 | 16.87 | 0.286 | 6.81× | 592 | **KEEP** |
| **2** | `cycle2-pot-hiz-attr-qem` | **46.03** | **43.48** | **0.97760** | **1** | 14.92% | 21.33 | 69.28 | 0.437 | 4.04× | 75,522 | **KEEP (tune pool/error in C3)** |

---

## Detailed Cycle Logs

### Cycle 0 — `v0-baseline` (Initial End-to-End Vertical Slice)
- **Setup:** C++20 boundary-locked QEM Cluster DAG builder (`.vgm` v1, 32 KB pages, global 21-bit positions, 12-bit octahedral normals), Node coalesced/range streaming server, GPU-driven WGSL compute culling (frustum + normal-cone backface) + single `drawIndirect`, fixed 24 MB GPU resident page pool, $\tau = 1.0\text{ px}$.
- **Key Findings:** 0 WebGPU validation errors, 0.528 ms GPU (3.77× vs ref), but close-up & archway views streamed occluded rear geometry, saturating the 24 MB pool and thrashing (`74 KB/f` avg steady bus, `51.97 MB` wire, `29.61 dB` PSNR).

### Cycle 1 — `cycle1-two-phase-hiz` (Two-Phase Hi-Z Occlusion Culling + Priority Eviction)
- **Hypothesis:** Adding GPU-driven Two-Phase Hi-Z occlusion culling (`hiz_build.wgsl` + `cull_phase1` / `dispatchWorkgroupsIndirect` `cull_phase2`) and withholding streaming requests for occluded clusters will slash rendered triangles, prevent pool saturation/thrashing, and cut GPU time & bandwidth dramatically while maintaining zero disocclusion holes.
- **Changes:**
  - Packed all indirect/control/stats buffers into a single 96-byte `ControlBlock` so compute uses only 7 storage buffers (100% portable within universal WebGPU limit of 8).
  - Implemented `hiz_build.wgsl` and two-phase occlusion culling in `cull_select.wgsl` + `renderer.ts`.
  - Added thrash-guard priority eviction in `gpu-pool.ts` and `streaming-manager.ts`.
- **Measured Deltas vs Cycle 0:**
  - Active Triangles: `20.13% → 9.71%` (**2.07× reduction**, up to 3,689 occluded clusters culled on `reliquary_archway_occlusion`)
  - GPU Total Time: `0.528 ms → 0.286 ms` (**1.85× faster; 6.81× speedup vs full-fidelity reference**)
  - Wire Streamed: `51.97 MB → 16.87 MB` (**3.08× less bandwidth**)
  - Steady-State Bus: `74,103 B/f → 592 B/f` (**125× reduction — zero thrashing!**)
  - Convergence Time: `1,582 ms → 518 ms` (**3.05× faster**)
  - Avg PSNR / SSIM: `29.61 dB / 0.9018 → 30.99 dB / 0.9336`; Mid-stream 4G interior cracks: `7 → 0 px`.
- **Verdict:** **KEEP.**

### Cycle 2 — `cycle2-pot-hiz-attr-qem` (Exact Power-of-Two Hi-Z + Attribute-Aware QEM + Calibrated Error)
- **Hypothesis:**
  1. Non-power-of-two odd Hi-Z mips (`45 → 22`) caused a 1-texel vertical UV misalignment on `citadel_micro_relief` (`14` cracks). Switching Hi-Z to exact power-of-two dimensions (`1024×512`) with exact Mip-0 pixel-footprint coverage eliminates all Hi-Z UV drift.
  2. Dividing QEM error by total incident area diluted peak error by ~3.5×, leaving mid-ground regions at coarse LOD 3–5 with visible shading loss. Switching to non-diluted average-face-area QEM + attribute-aware normal/cavity edge costs + interior normal refinement will dramatically elevate perceptual fidelity.
- **Measured Deltas vs Cycle 1:**
  - Avg PSNR: `30.99 dB → 46.03 dB` (**+15.04 dB!** `citadel_spire_closeup` hit **99.00 dB / SSIM 1.0000** using only **8.0%** active tris & **0.26 ms** GPU!)
  - Avg SSIM: `0.9336 → 0.9776` (`citadel_terrace_grazing` jumped `0.9249 → 0.9947`!)
  - Total Interior Cracks across all 6 viewpoints: `15 → 1` (`citadel_micro_relief` dropped `14 → 0`!)
  - **Regression Identified for Cycle 3:** The stricter error calibration increased page demand slightly past the 24 MB budget on 5 views, exposing an async readback lag bug in `gpu-pool.ts` (`currentFrame` vs `lastFeedbackFrame`) and Frame-1 pre-Hi-Z over-requesting (`bus 75 KB/f`, `wire 69 MB`).
- **Verdict:** **KEEP core algorithms; immediately target pool/Hi-Z-warmup & error calibration in Cycle 3 to lock in 40+ dB / >0.99 SSIM WITH 592 B/f steady bus and <0.30 ms GPU!**
