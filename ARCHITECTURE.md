# System Architecture: `webgpu-virtual-mesh`

This document specifies the complete end-to-end architecture of `webgpu-virtual-mesh`, designed around a strict separation between the **100% generic reusable WebGPU virtualized geometry library (`src/engine/`)** and the **application/demo showcase worlds (`src/world/`, `src/demo/`)**.

---

## 0. Clean Library vs. Demo Separation

`src/engine/` contains **zero** demo or scene-specific code, zero imports from `src/world/` or `src/demo/`, and zero hardcoded biome/theme branching:

- **Public Library Entry Point (`src/engine/index.ts`):** Exports `VirtualMeshRenderer`, `VirtualMeshSceneRenderer`, `SharedGpuPageArena`, `GpuPagePool`, `StreamingManager`, `MultiAssetStreamCoordinator`, `CoalescedFeedbackRing`, `HdrPostProcessor`, `OrbitCamera`, `parseVgmMetaPrefix`, `decodeVgm2BatchPacked`, and all public scene/hook TypeScript interfaces (`VirtualMeshSceneDefinition`, `VirtualMeshShaderHooks`).
- **Compile-Time Pluggable Shader Hooks (`VirtualMeshShaderHooks`):** `virtual_mesh_scene.wgsl` and `volumetric_light.wgsl` delegate material tinting, direct/ambient lighting, procedural/textured floor shading, sky dome rendering, and atmospheric scattering density to compile-time WGSL hooks (`default_scene_hooks.wgsl` by default, or scene-provided hooks such as `src/world/shaders/{canyon,fjord,cloister}_hooks.wgsl`). Because hooks are stitched at shader module compile time, there is **zero runtime biome branching** on the GPU.
- **Pluggable Scene Registration (`renderer.registerSceneFactory()` / `loadScene()`):** Games and engines register their own `VirtualMeshSceneDefinition` factories without modifying any file inside `src/engine/`.

---

## 1. End-to-End Pipeline Overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. OFFLINE PREPROCESSING (tools/vgm-builder, C++20 + OpenMP)               │
│                                                                            │
│  Multi-Million-Tri Mesh (.vmesh2 / .obj / procedural high-detail sculpt)   │
│    → Spatial Meshlet Partitioning (~128 tris/cluster)                      │
│    → Iterative Cluster DAG Construction:                                   │
│        Group adjacent clusters (G=4) → Lock exterior group boundary        │
│        → Perceptual Crease/Cavity Boundary-Constrained QEM (~50% collapse) │
│        → Re-partition into ~2 parent clusters → Propagate monotonic error  │
│        → Exact Chebyshev Minimum-Enclosing Normal Cones on S^2             │
│    → Global 14/15-bit Fixed-Point Lattice + 8-bit Octahedral Normals       │
│    → Uniform 16 KB Spatial Page Packing + Per-Group Parent DAG             │
│    → Pre-Baked `VMZ6` Predictive Meshlet Blobs (K=160 Exp+RawBits,         │
│      direct wrapped Nor/Cav residuals, causal restart-edge predictor)      │
│    → Output: static byte-range-addressable `.vgm` v3 binary file           │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ static file on disk / CDN / origin
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. STREAMING SERVER (server/index.mjs, Node HTTP + Persistent FDs)         │
│                                                                            │
│  • Serves `VMT3` uf16/8b group-deduplicated `/meta` + pinned root          │
│    (cached `br q=6`, ~65–70% smaller than raw metadata)                    │
│  • Coalesced single- & multi-asset batch endpoints (`VZB5` / `VGM2` global │
│    cross-asset SoA) compressed with native HTTP `zstd` level 3             │
│  • Standard RFC 7233 HTTP Byte-Range (`Range: bytes=s-e`) on `.vgm`        │
│  • Optional latency/bandwidth simulation for Fast 4G/3G stress tests       │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ byte-balanced progressive waves (14→28→72)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. ZERO-GC CLIENT STREAMING, 6-WORKER DECODE POOL & 4 KB GPU ARENA         │
│                                                                            │
│  • 6-Core Pre-Warmed Web Worker Pool (`decode-worker.ts` / `decode-pool.ts`)│
│    fetches & decodes `VZB5`/`VGM2` off-thread (zero-copy Transferable!)    │
│  • Unified 4 KB-Granular Cross-Asset `SharedGpuPageArena` (`shared-pool.ts`)│
│    shares ONE bounded GPUBuffer dynamically across all assets in a scene   │
│  • Single-Pass Topological DAG Demand Propagation + O(1) Exact-4-Block     │
│    Span Admission + Zero-GC Lazy-Sorted Size-Class LRU Eviction            │
│  • Opportunistic `priority=0` stale-only installs (0 drops / 1.00× waste!) │
│  • Coalesced 4 MB Staging Upload + Global Frame CPU Pacing (`0/0` hitches) │
│  • Single-IPC 3-Slot Coalesced Async Feedback Ring (`feedback.ts`)         │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ resident pages + page table on GPU
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. GPU-DRIVEN WEBGPU RENDERER (100% WebGPU 1.0 Core, <=8 storage buffers)  │
│                                                                            │
│  Pass 1 (Compute): `reset_scene_indirect` + `cull_scene`                   │
│    • Compact front-to-back per-instance frustum list + exact conservative  │
│      per-instance LOD-prefix workgroup cutoffs                             │
│    • 128-bit GPU Instance Hi-Z visibility mask in `SceneControlBlock`      │
│    • Monotonic SSE cut + direct target-cut requesting (Hi-Z warmup gated)  │
│    • Exact local-space spherical normal-cone backface + <=4×4 Hi-Z cull    │
│    • Pre-caches cluster bitstream header (`h0,h1,h2Packed,dataBaseWord`)   │
│      into 32B `VisibleInstCluster` across 4 `firstVertex` indirect buckets │
│                                                                            │
│  Pass 2 (Render, Cached): Texel-Snapped 2048×2048 Virtualized Shadow Map   │
│    • Unified `vs_scene_depth` (0 switches), skipped on stationary frames   │
│                                                                            │
│  Pass 3 (Render): Single-Pass Hardware Visibility Buffer (`r32uint`+D32F)  │
│    • Unified `vs_scene_vis` (`firstVertex` 0/512/1024/1536, 0 switches)    │
│    • 3-hop position-only bit-packed vertex pulling (0 header loads in VS!) │
│    • Strict front-to-back asset + per-instance draw order for Early-Z      │
│                                                                            │
│  Pass 4 (Compute): Half-Res GTAO + 4-Mip LDS Hi-Z + 8×8 Tile Classifier    │
│    • 3-slice opposite-pair GTAO + LDS bilateral blur (`gtao.wgsl`)         │
│    • Exact PoT 4-mip LDS conservative max-depth Hi-Z (`hiz_build.wgsl`)    │
│    • Parallel 32-lane `8×8` screen-tile classifier (`vis_classify.wgsl`)   │
│                                                                            │
│  Pass 5 (Render): 8×8 Deferred Tile HDR PBR + Early-Z Floor + Sky          │
│    • Contiguous 3-word bitstream vertex decode (0 FP divs, 3 loads/vert!)  │
│    • Analytical homogeneous barycentrics + cotangent TBN / triplanar prune │
│    • Pluggable `VirtualMeshShaderHooks` + 5-tap ortho PCF shadows          │
│                                                                            │
│  Pass 6-7 (Render): Half-Res Volumetrics Folded into Bloom + Filmic ACES   │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Mathematical Guarantee: Watertight Cluster DAG & Partial-Streaming Safety

A naive cluster tree (simplifying each cluster independently with locked borders) fails because border edges accumulate and can never simplify at higher LOD levels. Conversely, unlocking border edges naively causes severe cracks whenever adjacent clusters are rendered at different LOD levels.

### 2.1 Alternating-Boundary Cluster DAG Construction

We construct a bottom-up **Directed Acyclic Graph (DAG)** of clusters:

1. **Level 0 (Finest Detail):** Partition the source mesh into spatially compact, connected clusters of at most `MAX_CLUSTER_TRIS = 128` triangles and `MAX_CLUSTER_VERTS = 256` vertices.
2. **Group Formation:** Build the cluster adjacency graph (edge weight = shared boundary vertices/edges). Partition clusters at level $L$ into **Cluster Groups** of target size $G = 4$ (range $2\text{–}6$) maximizing internal shared edges and minimizing cut boundary edges.
3. **Perceptual Boundary-Locked Simplification:** For each group $g$:
   - Merge all triangles of the child clusters $C(g)$ into a local sub-mesh.
   - Lock every vertex/edge on the *exterior* boundary of group $g$ (shared with outside clusters or open borders); unlock *interior* edges shared between clusters inside $g$.
   - Run perceptual crease/cavity-weighted Quadric Error Metric (QEM) edge-collapse simplification targeting 50% triangle reduction with UV-seam preservation and normal-inversion rejection.
   - Propagate strict monotonic geometric error and enclosing spheres upward:
     $$e(g) = \max\left(\max_{c \in C(g)} e_{\text{own}}(c) + e_{\text{local}}(g),\; \max_{c \in C(g)} e_{\text{own}}(c) \cdot (1 + \epsilon)\right)$$
     $$\forall c \in C(g):\quad \|\mathbf{c}_g - \mathbf{c}_c\| + r_c \le r_g$$
4. **Chebyshev Minimum-Enclosing Normal Cones on $S^2$:** Each cluster fits the exact minimal enclosing cone around its triangle face normals on the unit sphere $S^2$ for conservative local-space backface culling under arbitrary non-uniform instance scales: $(Mp - ME) \cdot ((M^{-1})^T n) = (p - M^{-1}E) \cdot n$.
5. **Monotonic Coarse-to-Fine Ordering:** Clusters in `.vgm` are ordered strictly coarse-to-fine (root first, LOD-0 leaves last), allowing the CPU to precompute exact conservative suffix `maxParentError` workgroup cutoffs (`lodCutoffsWgX`) so distant instances and shadow passes skip 60–95% of unreachable fine-LOD compute workgroups with zero false culls.

### 2.2 Monotonic Screen-Space Error Cut & Watertight Per-Group Residency DAG

Given camera position $\mathbf{p}_{\text{cam}}$ and projection scale $K = \frac{\text{viewportHeight}}{2 \tan(\text{fovY}/2)}$:

$$E(e, (\mathbf{c}, r)) = \begin{cases} 0 & \text{if } e < 0 \\ +\infty & \text{if } e = +\infty \\ \dfrac{e \cdot K}{\max(\|\mathbf{c} - \mathbf{p}_{\text{cam}}\| - r,\; d_{\min})} & \text{otherwise} \end{cases}$$

A cluster $c$ renders iff:
- `isGroupReady(c.groupId)` is true (its page is resident AND all 1–2 parent groups in `parentGroups(g)` are ready via the compact `groupReady` bitfield appended to `pageTableBuffer`), AND
- $E(c.\text{parentError}, c.\text{parentSphere}) > \tau$, AND
- $E(c.\text{ownError}, c.\text{ownSphere}) \le \tau \;\lor\; \neg\text{isGroupReady}(c.\text{childGroupId})$.

Non-resident clusters on the ideal target cut (`!isReady && !wantsFiner`) emit direct `groupRequests[ownGroupId]` (gated on `!waitingHizWarmup` so frame-1 un-occluded teleports never flood occluded pages over 4G), enabling 1-RTT convergence while resident ancestors render seamlessly as crack-free fallbacks.

---

## 3. Binary Streaming Formats (`.vgm` v3, `VMT3`, `VMZ6`, `VGM2`)

- **`.vgm` v3 On-Disk Static File:** 128-byte header, 80 B/cluster metadata, 32 B/page directory, 16 B/group dependency DAG, and uniform **16 KB** pre-baked **`VMZ6`** predictive meshlet pages (`VMZ6_MAGIC = 0x365A4D56`, backward-compatible with `VMZ5`).
- **`VMZ6` Predictive Wire Codec:**
  - Header-free `2 B/cluster` (`nv, nt`) — worker pool reconstructs GPU bit-pack headers deterministically.
  - 16-entry Edge-FIFO connectivity + **causal restart-edge / edge-midpoint vertex predictor** for code-32 strip restarts + parallelogram 14/15-bit global lattice positions.
  - **Shifted `Exp+RawBits` cutoff `K = 160`** (`|d| <= 79` coded directly as single byte symbols, slashing incompressible `s10:RawBits` by ~49%).
  - **Direct wrapped 8-bit octahedral normal residuals & 6-bit cavity residuals** (0 raw bits, branchless worker decode) + wrapped 16-bit linear `1/2048` UV deltas.
  - Packed across assets into **`VGM2` global cross-asset SoA batches** compressed on-the-fly with native Node.js **`zstd` level 3**.
- **`VMT3` Cold-Load Metadata (`/meta`):** Deduplicates group-shared spheres/errors, encodes cluster cull spheres in compact `uf16`/8-bit quantized deltas, and caches Brotli `q=6` per asset (~65–70% smaller than raw metadata with bit-exact GPU reconstruction).
- **O(1) Bit-Packed GPU Pool (`pagePoolBuffer`):** Stores each cluster's vertices and min-rotated CCW delta triangles at per-cluster minimal bit widths (`bx, by, bz, idxBits, triDeltaBits`, fixed `norBits=8`, `cavBits=select(6,0,hasUvs)`), with a `+16 B` buffer tail guard so unconditional 64/96-bit coalesced vector loads stay 100% in-bounds.

---

## 4. Universal WebGPU 1.0 Core Compatibility & Zero-GC Runtime

- **Strict Universal Limits:** Every compute and render bind group stays strictly within WebGPU 1.0 Core limits (`<= 8` storage buffers, `<= 4` storage textures, `firstInstance = 0` everywhere — encoding the 4 draw buckets cleanly in core `firstVertex = 0 / 512 / 1024 / 1536`).
- **4 KB Cross-Asset `SharedGpuPageArena` (`src/engine/shared-pool.ts`):**
  - Dual-ended block allocator (16 KB aligned low-end, >16 KB high-end downward) with adjacent-copy coalescing into a single 4 MB `stagingGpuBuf`.
  - O(1) exact-4-block contiguous span admission cache built **once per frame** across all slices (via two-phase feedback in `VirtualMeshSceneRenderer.beginFeedbackReadbacks`).
  - Zero-GC lazy-sorted size-class LRU eviction (scratch fields embedded directly on `ResidentEntry`; Step 3/4 sorting deferred until needed) + opportunistic `priority=0` stale-only installs (`pageLoadFrame=0, pageLastUsedFrame=0`) that never evict active pages and eliminate tight-pool drops (`0` drops / `1.00×` waste).
- **Single-Pass Topological DAG Demand (`src/engine/streaming-manager.ts`):**
  - Verifies topological parent ordering once at load and propagates GPU group requests in one non-recursive O(V+E) flat-array pass, stamping protected ancestors into a `Uint32Array` generation stamp and sorting missing candidates via native V8 `Float64Array.sort()` on exact 48-bit packed `(prio, lod, pageId)` keys.
- **Smooth-Flight Hi-Z Preservation:** `setDirectCamera()` invalidates previous-frame Hi-Z only on genuine camera cuts (`eyeDelta > 6 m` or `dirDot < 0.85`), preserving conservative `1.14×` motion-padded Hi-Z occlusion culling across continuous programmatic camera flight.
