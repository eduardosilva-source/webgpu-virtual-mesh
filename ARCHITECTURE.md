# System Architecture: `webgpu-virtual-mesh`

This document specifies the complete end-to-end architecture of `webgpu-virtual-mesh`, covering both the core rendering/streaming subsystems and the long tail of supporting components required to make localized virtualized geometry practical and watertight on WebGPU.

---

## 1. End-to-End Pipeline Overview

```
┌────────────────────────────────────────────────────────────────────────────┐
│ 1. OFFLINE PREPROCESSING (tools/vgm-builder, C++20 + OpenMP)               │
│                                                                            │
│  Multi-Million-Tri Mesh (.obj/.ply or procedural high-detail sculpt)       │
│    → Spatial Meshlet Partitioning (~128 tris/cluster)                      │
│    → Iterative Cluster DAG Construction:                                   │
│        Group adjacent clusters (G=4) → Lock exterior group boundary        │
│        → Boundary-Constrained QEM Simplification (~50% reduction)          │
│        → Re-partition into ~2 parent clusters → Propagate monotonic error  │
│    → Global 21-bit Fixed-Point Position Quantization + Octahedral Normals  │
│    → Spatial Page Packing (groups → ~48 KB pages) + Parent Dependency DAG  │
│    → Output: static byte-range-addressable `.vgm` binary file              │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ static file on disk / CDN / origin
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. STREAMING SERVER (server/index.mjs, Node HTTP)                          │
│                                                                            │
│  • Serves header/metadata + HTTP Byte-Range (`Range: bytes=s-e`) on `.vgm` │
│  • Coalesced multi-page batch endpoint (`/api/assets/:id/pages?ids=...`)   │
│  • Immutable ETag caching + optional deflate/gzip compression              │
│  • Optional latency/bandwidth simulation for streaming stress tests        │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ async prioritized page fetches
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. CLIENT STREAMING & GPU POOL MANAGER (src/engine/)                       │
│                                                                            │
│  • Bounded Fixed-Size GPU Resident Page Pool (e.g. 16–64 MB storage pool)  │
│  • Always-resident pinned root page(s) (instant render, zero blank holes)  │
│  • Dependency-Safe Allocator & LRU/Priority Eviction                       │
│    (strict Parent-Before-Child residency invariant)                        │
│  • Async Fetch Queue: deduplication, coalescing, stale-request abort       │
│  • Pipelined Staging Uploads (zero per-frame reallocation, batched copy)   │
│  • Throttled Double-Buffered Async Residency Feedback Readback             │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ resident pages + page table on GPU
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 4. GPU-DRIVEN WEBGPU RENDERER (WGSL Compute + Indirect Draw)               │
│                                                                            │
│  Pass 1 (Compute): `cull_select.wgsl`                                      │
│    • Hierarchical / cluster frustum + normal-cone backface + Hi-Z culling  │
│    • Monotonic screen-space projected error (SSE) DAG cut evaluation       │
│    • Resident-ancestor fallback when child page is not yet loaded          │
│    • Atomic deduplicated page residency request emission (priority max)    │
│    • Atomic append of visible resident clusters + indirect draw args       │
│                                                                            │
│  Pass 2 (Render): `render_mesh.wgsl`                                       │
│    • Single `drawIndirect(indirectArgs, 0)` for the entire scene           │
│    • Programmable vertex pulling directly from GPU Resident Page Pool      │
│    • Bit-exact global fixed-point position & octahedral normal decoding    │
│    • Physically-inspired studio shading + diagnostic visualization modes   │
│                                                                            │
│  Pass 3 (Compute, Hill-Climb): `hiz_build.wgsl` + Two-Phase Occlusion      │
│    • Downsamples depth buffer into Hi-Z min/max mip pyramid                │
│    • Re-tests occluded clusters against updated depth to prevent holes     │
└────────────────────────────────────────────────────────────────────────────┘
```

---

## 2. Mathematical Guarantee: Watertight Cluster DAG & Partial-Streaming Safety

A naive cluster tree (simplifying each cluster independently with locked borders) fails because border edges accumulate and can never simplify at higher LOD levels. Conversely, unlocking border edges naively causes severe cracks whenever adjacent clusters are rendered at different LOD levels.

### 2.1 Alternating-Boundary Cluster DAG Construction

We construct a bottom-up **Directed Acyclic Graph (DAG)** of clusters:

1. **Level 0 (Finest Detail):** Partition the source mesh into spatially compact, connected clusters of at most `MAX_CLUSTER_TRIS = 128` triangles and `MAX_CLUSTER_VERTS = 256` vertices.
2. **Group Formation:** Build the cluster adjacency graph (edge weight = number of shared boundary vertices/edges between clusters). Partition clusters at level $L$ into **Cluster Groups** of target size $G = 4$ (range $2\text{–}6$) maximizing internal shared edges and minimizing cut boundary edges.
3. **Boundary-Locked Simplification:** For each group $g$:
   - Merge all triangles of the child clusters $C(g)$ into a local sub-mesh.
   - Classify every vertex/edge on the *exterior* boundary of group $g$ (shared with a cluster outside $g$, or an open mesh border) as **LOCKED**.
   - Interior edges shared *between* clusters inside $g$ are **UNLOCKED**, allowing them to collapse freely!
   - Run Quadric Error Metric (QEM) edge-collapse simplification targeting 50% triangle reduction while never moving or collapsing locked boundary vertices/edges.
   - Measure the exact maximum geometric deviation $e_{\text{local}}(g)$ incurred by collapsing edges in $g$ (using quadric error and Hausdorff displacement bound).
   - Propagate monotonicity upward:
     $$e(g) = \max\left(\max_{c \in C(g)} e_{\text{own}}(c) + e_{\text{local}}(g),\; \max_{c \in C(g)} e_{\text{own}}(c) \cdot (1 + \epsilon)\right)$$
   - Compute a **monotonically enclosing bounding sphere** $S(g) = (\mathbf{c}_g, r_g)$ that encloses all child vertices AND every child cluster's own error sphere $S_{\text{own}}(c)$:
     $$\forall c \in C(g):\quad \|\mathbf{c}_g - \mathbf{c}_c\| + r_c \le r_g$$
4. **Parent Cluster Re-partitioning:** Partition the simplified triangles of group $g$ into $\approx 2$ parent clusters $P(g)$ at level $L+1$.
   - Every child $c \in C(g)$ records `(parentError = e(g), parentSphere = S(g), parentGroupId = g)`.
   - Every parent $p \in P(g)$ records `(ownError = e(g), ownSphere = S(g), childGroupId = g, childPageId = page(C(g)))`.
   - For level-0 leaf clusters: `ownError = -1.0` (never expands further) and `childPageId = INVALID_PAGE`.
   - Repeat until the top level fits in 1–4 root clusters (`parentError = +INFINITY`).

### 2.2 Monotonic Screen-Space Error Cut

Given camera position $\mathbf{p}_{\text{cam}}$ and vertical projection factor $K = \frac{\text{viewportHeight}}{2 \tan(\text{fovY}/2)}$, define projected pixel error:

$$E(e, (\mathbf{c}, r)) = \begin{cases} 0 & \text{if } e < 0 \\ +\infty & \text{if } e = +\infty \\ \dfrac{e \cdot K}{\max(\|\mathbf{c} - \mathbf{p}_{\text{cam}}\| - r,\; d_{\min})} & \text{otherwise} \end{cases}$$

Because $e_{\text{parent}} \ge e_{\text{child}}$ and $S_{\text{parent}} \supseteq S_{\text{child}}$, the triangle inequality guarantees:

$$E(e_{\text{parent}}, S_{\text{parent}}) \ge E(e_{\text{child}}, S_{\text{child}}) \quad \forall \mathbf{p}_{\text{cam}} \in \mathbb{R}^3.$$

A cluster $c$ lies on the **ideal LOD cut** for pixel error threshold $\tau$ iff:

$$E(c.\text{ownError}, c.\text{ownSphere}) \le \tau \quad \land \quad E(c.\text{parentError}, c.\text{parentSphere}) > \tau.$$

Because every parent $p \in P(g)$ and every child $c \in C(g)$ test the **exact same** $(e(g), S(g))$ pair, group $g$ transitions atomically between $P(g)$ and $C(g)$, which share bit-for-bit identical exterior boundary vertices.

### 2.3 Watertight Streaming Fallback (Parent-Before-Child Residency Invariant)

When geometry is streamed dynamically, some pages are not yet resident in GPU memory. We preserve **100% crack-free, hole-free rendering** via three strict invariants:

1. **Group-Atomic Page Packing:** All child clusters $C(g)$ of any group $g$ are stored within a **single** streaming page `page(g)`.
2. **Parent-Before-Child Page Dependency DAG:** Every page $P$ records the small list of parent page IDs containing any parent cluster $p \in P(g)$ for any group $g$ stored in $P$.
   - The client streaming manager **never** marks page $P$ resident in the GPU page table until all of $P$'s parent pages are resident.
   - The evictor **never** evicts a page while any resident child page depends on it (tracked via a simple `residentChildRefCount` per page).
   - Root page(s) containing the top of the DAG are pinned permanently at startup.
3. **Residency-Aware GPU Cut Predicate:** On the GPU, a cluster $c$ in a resident page renders iff:
   - `parentWantsSplit`: $E(c.\text{parentError}, c.\text{parentSphere}) > \tau$ (guaranteed satisfied by all ancestors if $c$'s page is resident and $c$ is active), AND
   - `selfDoesNotSplit`: $E(c.\text{ownError}, c.\text{ownSphere}) \le \tau \;\lor\; \neg\text{isPageResident}(c.\text{childPageId})$.
   - If $E(c.\text{ownError}, c.\text{ownSphere}) > \tau$ AND $\neg\text{isPageResident}(c.\text{childPageId})$, cluster $c$ **renders itself seamlessly as the coarse fallback** AND emits an atomic GPU streaming request for `c.childPageId` with priority $\propto E(c.\text{ownError}, c.\text{ownSphere})$.

This guarantees zero cracks and zero missing triangles at every frame, even during sudden camera teleports over slow networks.

### 2.4 Global Fixed-Point Vertex Quantization (Zero Quantization Seams)

Per-cluster local bounding-box quantization introduces floating-point rounding drift between neighboring clusters at different LODs, causing sub-pixel hairline cracks. Instead, `webgpu-virtual-mesh` quantizes all vertex positions onto a **single global 21-bit integer lattice** spanning the mesh AABB:

- `gx = round((x - aabbMin.x) / aabbExtent.x * 2097151)` (21 bits, 0..2,097,151)
- `gy = round((y - aabbMin.y) / aabbExtent.y * 2097151)` (21 bits)
- `gz = round((z - aabbMin.z) / aabbExtent.z * 2097151)` (21 bits)

On a 10-meter mesh, 21-bit global quantization delivers **4.7 micrometer** positional resolution while guaranteeing that any vertex shared across clusters or LODs decodes to **bit-for-bit identical `vec3<f32>` coordinates**.

---

## 3. Binary Streaming File Format Specification (`.vgm` v1)

The `.vgm` (Virtual Geometry Mesh) file is a static, little-endian, 4-byte-aligned binary format optimized for direct HTTP byte-range streaming and zero-copy GPU storage upload.

```
Offset   Section
────────────────────────────────────────────────────────────────────
0x0000   FileHeader (128 bytes)
         • magic[4] = "VGM1"
         • version = 1 (u32)
         • flags (u32)
         • totalClusters (u32)
         • totalPages (u32)
         • rootPageCount (u32)
         • maxLodLevel (u32)
         • sourceTriangleCount (u32)
         • sourceVertexCount (u32)
         • totalDagTriangles (u32)
         • maxPageBytes (u32)          // fixed slot stride in GPU pool
         • aabbMin[3] (f32×3), pad (f32)
         • aabbMax[3] (f32×3), pad (f32)
         • clusterMetaOffset (u64)
         • pageTableOffset (u64)
         • pageDepsOffset (u64)
         • pageDataOffset (u64)
         • totalPageDeps (u32)
         • reserved...

         ClusterMetaTable[totalClusters] (80 bytes per cluster, resident on GPU)
         • cullSphere[4]   : vec4<f32> (xyz center, w radius)       // tight cluster cull sphere
         • ownSphere[4]    : vec4<f32> (xyz center, w radius)       // monotonic own error sphere
         • parentSphere[4] : vec4<f32> (xyz center, w radius)       // monotonic parent error sphere
         • ownError        : f32  (-1.0 for leaf LOD 0)
         • parentError     : f32  (+1e30 for root)
         • normalConePacked: u32  (snorm8×3 axis + snorm8 cutoff)   // backface cluster culling
         • pageId          : u32  (which streaming page owns this cluster's geometry)
         • childPageId     : u32  (INVALID_PAGE = 0xFFFFFFFF for leaf clusters)
         • clusterDataOff  : u32  (u32-word offset within its page's binary payload)
         • vertCountTriCnt : u32  (low 16: vertCount <= 256, high 16: triCount <= 128)
         • lodAndGroup     : u32  (low 8: lodLevel, high 24: groupId)

         PageDirectory[totalPages] (32 bytes per page, CPU streaming index)
         • byteOffset      : u64  (absolute byte offset in `.vgm` for HTTP Range requests)
         • byteSize        : u32  (exact uncompressed payload bytes, <= maxPageBytes)
         • clusterStart    : u32  (first clusterId in this page — clusters are grouped by page!)
         • clusterCount    : u32  (number of clusters in this page)
         • depOffset       : u32  (index into PageDeps array)
         • depCount        : u32  (number of parent pages required before residency)
         • lodLevel        : u32  (page LOD level for prefetch prioritization)

         PageDeps[totalPageDeps] (u32 array of parent page IDs)

         PagePayloads (concatenated raw 4-byte-aligned GPU-ready page blobs)
         For each cluster inside a page at `clusterDataOff` (u32 words):
           • Vertices[vertCount]: 3 × u32 (12 bytes) per vertex:
               w0 = gx[0..20] | (gy[0..10] << 21)
               w1 = gy[11..20] | (gz[0..20] << 10) | (flags << 31)
               w2 = octX_s12[0..11] | (octY_s12[12..23]) | (cavityAO_u8[24..31])
           • Indices[ceil(triCount * 3 / 4)]: packed u8 vertex indices (3 bytes/triangle,
             padded to 4-byte boundary)
```

### Key Properties of `.vgm`
- **Zero CPU Decompression on Upload:** Each page payload is already in exact WGSL storage-buffer word layout. After fetching bytes over HTTP, the client copies the `Uint32Array` straight into a staging buffer → `copyBufferToBuffer` into the GPU resident page pool slot!
- **Compact Footprint:** At 12 bytes/vertex (~90 verts per 128 tris) + 3 bytes/triangle = **~11.5 bytes/triangle** on the GPU (nearly 3× smaller than standard uncompressed `vec3 pos + vec3 norm + u32×3 idx`), with zero vertex-attribute alignment waste.
- **Metadata Efficiency:** For a 3.2M-triangle mesh (~50,000 total DAG clusters across all levels), `ClusterMetaTable` is only `50,000 × 80 B = 4.0 MB` (or even smaller once compressed in Phase 4!), while full-resolution geometry pages (~55 MB) stay on the server and stream on demand into a e.g. 16–32 MB GPU pool.

---

## 4. GPU Memory Layout & Persistent Pool Design

All GPU buffers are allocated once at asset load (or resized only on viewport change / explicit budget change). Steady-state frames allocate **zero** GPU buffers.

| Buffer | Usage | Size (3M-tri asset, 32 MB pool) | Update Frequency |
| :--- | :--- | :--- | :--- |
| `uniformBuffer` | `UNIFORM \| COPY_DST` | 256 bytes | 1×/frame (`writeBuffer`, 256 B) |
| `clusterMetaBuffer` | `STORAGE \| COPY_DST` | ~4.0 MB | Once at asset load |
| `pageTableBuffer` | `STORAGE \| COPY_DST` | `totalPages × 4 B` (~4 KB) | Only when pages load/evict |
| `pagePoolBuffer` | `STORAGE \| COPY_DST` | Configurable budget (e.g. 32 MB) | Batched copies only on new page arrival |
| `visibleClustersBuffer` | `STORAGE` | `maxVisibleClusters × 8 B` (~512 KB) | GPU-written every frame |
| `indirectDrawBuffer` | `STORAGE \| INDIRECT \| COPY_DST` | 16 bytes (`DrawIndirectArgs`) | GPU-reset & incremented every frame |
| `pageRequestBuffer` | `STORAGE \| COPY_SRC \| COPY_DST` | `totalPages × 4 B` (~4 KB) | GPU atomicMax on miss; cleared after copy |
| `pageUseBuffer` | `STORAGE \| COPY_SRC \| COPY_DST` | `totalPages × 4 B` (~4 KB) | GPU stores frame stamp on hit (for LRU) |
| `feedbackReadbackRing[2]` | `MAP_READ \| COPY_DST` | `2 × (totalPages × 8 B)` (~16 KB) | Throttled async `mapAsync` every N frames |
| `statsBuffer` + `statsReadback[2]` | `STORAGE \| COPY_SRC` / `MAP_READ` | 64 bytes | Throttled async telemetry readback |

### Page Slot Indirection
`pageTableBuffer[pageId]` stores either:
- `0xFFFFFFFF` (`PAGE_NOT_RESIDENT`), or
- `slotIndex` (`0 .. maxSlots - 1`).

Inside the vertex shader, the base `u32` word address of a cluster's vertex array inside `pagePoolBuffer` is simply:

```wgsl
let baseWord = slotIndex * uniforms.pageStrideWords + cluster.clusterDataOff;
```

One 4-byte lookup, zero pointer chasing, fixed O(1) slot allocation, and deterministic hard VRAM capping.

---

## 5. WGSL Compute & Render Pipeline

### 5.1 Compute Pass: `cull_select.wgsl`
Dispatched with `ceil(totalClusters / 64)` workgroups (later upgraded to hierarchical BVH node traversal in Phase 4 if profiling shows metadata bandwidth bottleneck):
1. **Check own page residency:** Look up `slot = pageTable[cluster.pageId]`. If `slot == PAGE_NOT_RESIDENT`, exit immediately (an ancestor cluster handles rendering and requesting).
2. **Evaluate Parent Error Cut:** Compute `parentErrPx = projectError(cluster.parentError, cluster.parentSphere)`. If `parentErrPx <= uniforms.errorThreshold`, exit (parent cluster is sufficiently accurate).
3. **Evaluate Own Error Cut & Child Residency:**
   - Compute `ownErrPx = projectError(cluster.ownError, cluster.ownSphere)`.
   - `wantsFiner = (cluster.childPageId != INVALID_PAGE) && (ownErrPx > uniforms.errorThreshold)`.
   - If `wantsFiner`:
     - Check `childSlot = pageTable[cluster.childPageId]`.
     - If `childSlot != PAGE_NOT_RESIDENT`: exit! (Children are resident and will render).
     - Else (`childSlot == PAGE_NOT_RESIDENT`):
       - **Emit streaming request:** If frustum-visible (or within padded prefetch frustum), atomically record priority `atomicMax(&pageRequests[cluster.childPageId], packPriority(ownErrPx, lodLevel))`.
       - **Fall through to render self** as seamless coarse ancestor fallback!
4. **Mark Page Used for LRU:** `pageLastUsed[cluster.pageId] = uniforms.frameIndex`.
5. **Frustum Culling:** Test `cluster.cullSphere` against the 6 view-projection frustum planes. Exit if outside.
6. **Normal-Cone Backface Culling:** Test packed cluster normal cone against camera view vector (for closed surfaces / valid cones). Exit if completely back-facing.
7. **(Phase 4) Two-Phase Hi-Z Occlusion Culling:** Project cluster bounding sphere AABB into screen space, sample previous-frame Hi-Z depth pyramid; if occluded, append to `occludedClusters` list for phase-2 re-test after main depth pass.
8. **Append to Visible List:** Atomically increment `idx = atomicAdd(&indirectArgs.instanceCount, 1u)` and write `VisibleCluster { clusterId, pageSlot }` to `visibleClusters[idx]`.

### 5.2 Render Pass: `render_mesh.wgsl`
- Invoked with **one single `pass.drawIndirect(indirectDrawBuffer, 0)`**, where `vertexCount = 128 * 3 = 384` and `instanceCount = visibleClusterCount`.
- Vertex shader:
  - `let vis = visibleClusters[instanceIndex];`
  - `let triIdx = vertexIndex / 3u; let corner = vertexIndex % 3u;`
  - If `triIdx >= clusterTriCount`, return degenerate out-of-clip position `vec4(0.0, 0.0, 2.0, 1.0)` (zero rasterization work).
  - Read packed `u8` local vertex index from `pagePoolBuffer` at `indexWordBase + triIdx * 3 + corner`.
  - Read 3 `u32` words for that vertex, decode exact 21-bit global fixed-point position and 12-bit octahedral normal + 8-bit cavity/AO.
  - Transform to clip space and pass world position, normal, cavity, clusterId, lodLevel, pageId, and barycentric coordinates (for crisp analytical wireframe/density overlays!) to fragment shader.
- Fragment shader:
  - Supports multiple real-time modes without pipeline recreation (via uniform mode flag):
    - `0`: **Lit Studio PBR** (key sun, rim light, hemisphere sky/ground bounce, micro-facet GGX specular, baked cavity occlusion, distance aerial perspective)
    - `1`: **Micro-LOD Clusters** (per-cluster perceptual hash color + subtle directional shading)
    - `2`: **LOD Depth Heatmap** (vivid palette mapping LOD 0 → root to prove localized resolution)
    - `3`: **Triangle Density / Wireframe** (analytical `fwidth` barycentric wireframe + sub-pixel density tint)
    - `4`: **Streaming & Residency Heat** (highlights recently streamed pages with decaying pulse)
    - `5`: **World Normals** (diagnostic surface normal verification)

---

## 6. Long-Tail Supporting Subsystems

To avoid fragile demos and achieve production-grade stability, the codebase explicitly builds and tests every long-tail component:

1. **Boundary-Locked QEM Simplifier (`tools/vgm-builder`):**
   - Computes per-vertex error quadrics (including boundary-preservation penalty planes for open borders and hard vertex locks for group exteriors).
   - Rejects triangle-flipping collapses (normal inversion check) and non-manifold edge collapses.
   - Measures true geometric error (combining quadric error + collapsed edge displacement) so screen-space error bounds remain tight and conservative.
2. **Spatial Page Packing & Dependency Graph (`tools/vgm-builder`):**
   - Packs groups of the same LOD level into spatially coherent ~48 KB pages (using Morton Z-order / spatial sorting) so a single page fetch satisfies spatially neighboring clusters and minimizes parent-page fan-out.
   - Emits exact deduplicated `PageDeps[]` tables so the client enforces Parent-Before-Child residency in $O(\text{deps})$ time.
3. **Deterministic Budgeted Eviction (`src/engine/gpu-pool.ts`):**
   - Fixed slot count `maxSlots = floor(memoryBudgetBytes / maxPageBytes)`.
   - Tracks `residentChildCount[pageId]` and GPU-reported `lastUsedFrame[pageId]`.
   - When allocating a slot at capacity, selects the least-recently-used **leaf-resident** page (`residentChildCount == 0 && !pinned`), marks it `PAGE_NOT_RESIDENT` in the GPU page table, decrements its parents' `residentChildCount`, and reclaims its slot cleanly in a single batched table update — zero cache thrashing, zero orphaned children, zero VRAM growth.
4. **Non-Blocking Streaming Pipeline (`src/engine/streaming-manager.ts`):**
   - Prioritizes GPU-requested pages by projected screen error; automatically injects any missing parent dependencies ahead of children with boosted priority.
   - Coalesces concurrent pending requests into batched HTTP fetches (`/api/assets/:id/pages`) or HTTP byte-range requests.
   - Tracks in-flight fetches per batch and cancels stale requests via `AbortController` if the camera teleports away and requested pages drop off the active demand set.
   - Uploads completed page binaries into the GPU pool via a pre-allocated ring/batch buffer before updating `pageTableBuffer`, ensuring the GPU never observes partially uploaded page data!
5. **Throttled Non-Blocking Residency Feedback (`src/engine/feedback.ts`):**
   - Double-buffered `MAP_READ` staging buffers. Every $N$ frames (e.g., every 2 frames, or whenever a readback slot is idle), encodes `copyBufferToBuffer` from `pageRequestBuffer` and `pageUseBuffer`, clears `pageRequestBuffer` on the GPU, and triggers async `mapAsync` after `queue.submit`.
   - Never `await`s inside `requestAnimationFrame` — if a readback is still pending, the render loop simply skips copying that frame. Zero GPU stalls!
6. **Optional Feature Detection & Validation Hygiene:**
   - Gracefully queries `timestamp-query` (uses GPU pass timing when available, falls back cleanly when absent).
   - Queries `adapter.limits` (`maxStorageBufferBindingSize`, `maxBufferSize`, `maxComputeWorkgroupsPerDimension`) and clamps pool/dispatch parameters safely.
   - Handles canvas DPR / viewport resize cleanly by recreating only depth/Hi-Z textures, never leaking GPU objects.

---

## 7. Automated Evaluation & Hill-Climbing Harness (`bench/`)

To turn virtualized geometry optimization into an empirical science:

1. **Ground-Truth Reference Mode:** The engine includes a dedicated reference renderer that streams/loads all LOD-0 leaf clusters and renders them with the **exact same vertex decoder, camera projection, and fragment shader** as the virtualized pipeline. This isolates geometric/LOD error from shading differences.
2. **Headless Hardware WebGPU Runner:** Uses Playwright Chromium launched on the system Vulkan GPU (AMD Radeon 8060S RADV) to capture exact RGBA framebuffers and GPU timestamp metrics across 5 canonical camera poses + a dynamic camera teleport/flythrough trajectory.
3. **Metrics Computed per Experiment:**
   - Image quality: **PSNR (dB)**, **SSIM**, **MAE (0–255)**, **P99 pixel error**, **Crack/Hole pixel count** (pixels where ground truth rendered geometry but virtualized render showed background!).
   - Performance: **GPU Cull/Select ms**, **GPU Hi-Z ms**, **GPU Render ms**, **Total Frame Time (p50/p95/p99)**, **JS CPU ms/frame**, **Steady-state CPU→GPU bytes/frame**, **Draw calls**.
   - Efficiency: **Active triangles (% of source)**, **Active clusters**, **Resident GPU Pool MB (% of full)**, **Network bytes streamed**, **Convergence time (ms)**, **WebGPU validation errors (must be 0)**.
4. **Experiment Journal (`EXPERIMENTS.md`):** Every iteration logs its hypothesis, code change, measured deltas across all viewpoints, and explicit **KEEP** or **REVERT** verdict.
