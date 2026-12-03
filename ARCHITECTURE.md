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
│    → Global 14/15-bit Fixed-Point Lattice + Adaptive Octahedral Normals    │
│    → Spatial Page Packing (groups → 16 KB pages) + Per-Group Parent DAG    │
│    → Pre-Baked Adaptive `VMZ5` Predictive Meshlet Blobs                    │
│    → Output: static byte-range-addressable `.vgm` v3 binary file           │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ static file on disk / CDN / origin
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 2. STREAMING SERVER (server/index.mjs, Node HTTP)                          │
│                                                                            │
│  • Serves `VMT2` group-deduplicated `/meta` + pinned root (cached `br q=6`)│
│  • Coalesced single- & multi-asset batch endpoints (`VZB5` / `VGMM`)       │
│    compressed on-the-fly with native HTTP `zstd` level 3 (`br` fallback)   │
│  • Standard RFC 7233 HTTP Byte-Range (`Range: bytes=s-e`) on `.vgm`        │
│  • Optional latency/bandwidth simulation for Fast 4G/3G stress tests       │
└────────────────────────────────────┬───────────────────────────────────────┘
                                     │ async progressive-ramp waves (14→28→72)
                                     ▼
┌────────────────────────────────────────────────────────────────────────────┐
│ 3. CLIENT STREAMING, 6-WORKER DECODE POOL & UNIFIED 4 KB GPU ARENA         │
│                                                                            │
│  • 6-Core Pre-Warmed Web Worker Pool (`decode-worker.ts` / `decode-pool.ts`)│
│    fetches & decodes `VZB5`/`VGMM` off-thread (zero-copy Transferable!)    │
│  • Unified 4 KB-Granular Cross-Asset `SharedGpuPageArena` (`shared-pool.ts`)│
│    shares ONE bounded GPUBuffer dynamically across all assets in a world   │
│  • Exact Contiguous Span Admission + Size-Class Zero-Crumb LRU Eviction    │
│    (strict Per-Group Parent-Before-Child residency invariant)              │
│  • Global Cross-Asset Priority Coordinator (`multi-stream.ts`) + stale abort│
│  • 3-Slot Non-Blocking Async Residency Feedback Ring (`feedback.ts`)       │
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

### 2.3 Watertight Streaming Fallback (Per-Group Readiness DAG)

When geometry is streamed dynamically, some pages are not yet resident in GPU memory. Rather than enforcing coarse page-level parent dependencies (which can cause 5× transitive fan-in and flood off-screen pages into VRAM), `.vgm` v2 tracks residency at **Cluster Group granularity**:

1. **Group-Atomic Page Packing:** All child clusters $C(g)$ of any group $g$ are stored within a single streaming page `page(g)`. Pages are packed top-down by **parent-page affinity + 3D Morton order** to maximize spatial locality.
2. **Per-Group Parent Dependency DAG (`GroupDirectory`):** Every group $g$ records only its **1–2 parent group IDs** (`parentGroups(g)`, avg 1.86 across 11,900 groups). A compact 1-bit per-group `groupReady` bitfield (~1.5 KB) is appended directly to the GPU `pageTableBuffer` (requiring zero extra storage buffer bindings).
   - Group $g$ becomes `READY` (`groupReady[g] = 1`) iff `isPageResident(page(g))` AND all 1–2 parent groups in `parentGroups(g)` are `READY`.
   - Dormant off-screen sibling groups sharing a loaded page simply remain `groupReady == 0` without forcing their off-screen ancestors to load.
   - Evicting a page is permitted iff none of its groups has active `READY` child groups (`groupReadyChildren[g] == 0`), and a stationary-camera `cameraEpoch` guard prevents Hi-Z parent/child ping-pong refetching.
3. **Residency-Aware GPU Cut Predicate:** On the GPU, a cluster $c$ in a resident page renders iff:
   - `isGroupReady(c.groupId)` is true, AND
   - `parentWantsSplit`: $E(c.\text{parentError}, c.\text{parentSphere}) > \tau$, AND
   - `selfDoesNotSplit`: $E(c.\text{ownError}, c.\text{ownSphere}) \le \tau \;\lor\; \neg\text{isGroupReady}(c.\text{childGroupId})$.
   - If $E(c.\text{ownError}, c.\text{ownSphere}) > \tau$ AND $\neg\text{isGroupReady}(c.\text{childGroupId})$ (and the cluster passes frustum, normal-cone, and two-phase Hi-Z occlusion culling), cluster $c$ **renders itself seamlessly as the coarse fallback** and emits an atomic pure pixel-error priority request in `groupRequests[c.childGroupId]`.

This guarantees zero cracks and zero missing triangles at every frame, even during sudden camera teleports over slow networks.

### 2.4 Adaptive Global Fixed-Point Lattice & O(1) GPU Bit-Packed Cluster Storage (`.vgm` v3 / `VMZ5`)

Per-cluster local bounding-box quantization introduces floating-point rounding drift between neighboring clusters at different LODs, causing sub-pixel hairline cracks. Instead, `webgpu-virtual-mesh` snaps all vertices across all LOD levels onto a **single global integer lattice** (`14-bit` / 16,383 steps on UV photogrammetry; `15-bit` / 32,767 steps on high-detail laser scans — sub-millimeter precision with zero visible error) and stores every cluster in `pagePoolBuffer` using an **O(1) random-access variable-bitwidth layout** (`VGM_FLAG_BITPACKED`):

- **3-Word Cluster Bit-Pack Header (`h0, h1, h2`):** Packs exact lattice origin `(minX, minY, minZ)`, per-axis vertex delta bit widths `(bx, by, bz)`, index width `idxBits`, min-rotated CCW triangle delta width `triDeltaBits`, adaptive octahedral normal width (`norBits = 8` on UV photogrammetry / `9` on museum laser scans), `cavBits = 0|6`, linear `1/2048` integer UV packing (`hasUvs`), and `triBitOff`.
- **Variable-Bitwidth Vertices & Min-Rotated Delta Triangles:** Each vertex occupies `bx + by + bz + 2*norBits + cavBits + (hasUvs ? 32 : 0)` bits (fixed per-cluster stride -> O(1) random access via a 6-ALU `readPoolBits()` helper in WGSL), and each CCW triangle is rotated so `v0 = min(n0, n1, n2)` and packed as `(v0, v1 - v0, v2 - v0)` after DFS edge-strip reordering. Every decoded page appends one trailing zero guard `u32` word so 2-word unaligned bit lookahead is strictly in-bounds.

Because every cluster reconstructs exact global integer coordinates `(gx, gy, gz)` on the same lattice, any vertex shared across clusters or LOD levels decodes to **bit-for-bit identical `vec3<f32>` world coordinates** — cutting both GPU VRAM footprint and wire bandwidth dramatically while accelerating GPU vertex pulling via higher L1/L2 cache density.

---

## 3. Binary Streaming File Format Specification (`.vgm` v3 + `VMT2` + `VMZ5`/`VZB5`)

The `.vgm` v3 (Virtual Geometry Mesh) file is a static, little-endian binary format combining **16 KB fine-grained GPU pool pages** with **pre-baked adaptive-precision `VMZ5` predictive meshlet wire blobs** on disk (zero server-side JS mesh encoding even on cold start!), paired with the compact **`VMT2` group-deduplicated `/meta` wire prefix** (-50% to -57% cold-load metadata size):

```
Offset   Section
────────────────────────────────────────────────────────────────────
0x0000   FileHeader (128 bytes)
         • magic[4] = "VGM3", version = 3, flags (bit 3: HAS_UVS, bit 4: BITPACKED), totalClusters
         • totalPages, rootPageCount, maxLodLevel, sourceTriangleCount
         • sourceVertexCount, totalDagTriangles, maxPageBytes (16 KB), totalGroups
         • aabbMin[4], aabbMax[4]
         • clusterMetaOffset, pageTableOffset, groupDirOffset, groupDepsOffset
         • pageDataOffset, totalGroupDeps, rootGroupId

         ClusterMetaTable[totalClusters] (80 bytes/cluster on GPU; served over wire as `VMT2` SoA)
         • cullSphere[4], ownSphere[4], parentSphere[4] : vec4<f32>
         • ownError, parentError                        : f32
         • normalConePacked                             : u32 (snorm8×3 axis + cutoff)
         • pageAndChildPage                             : u32 (low16: pageId, hi16: childPageId)
         • childGroupId                                 : u32 (0xFFFFFFFF for LOD 0 leaves)
         • clusterDataOff                               : u32 (u32 word offset in page payload)
         • vertCountTriCnt                              : u32 (lo16: verts, bits16..30: tris, bit31: wideFlag)
         • lodAndGroup                                  : u32 (lo8: lodLevel, hi24: own groupId)

         PageDirectory[totalPages] (32 bytes per page)
         • byteOffset (u64), byteSize (u32 on-disk VMZ5), decodedByteSize (u32 GPU pool),
           clusterStart, clusterCount, groupCount, lodLevel

         GroupDirectory[totalGroups] (16 bytes/group) + GroupParentGroups[totalGroupDeps] (u32)

         Per-Page VMZ5 Predictive Meshlet Blobs (repacked zero-parse into SoA VZB5/VGMM + HTTP zstd l=3)
         • Header-free 2B/cluster (nv, nt) — 6-core Web Worker pool reconstructs dataOff/h0/h1/h2
         • 16-entry Edge-FIFO connectivity + parallelogram 14/15-bit positions + world-space geometric normals
         • Linear 1/2048 UV delta prediction + 6-bit cavity AO + Exp+RawBits (sub=2) residual split
```

### Key Properties of `.vgm` v3 + `VMT2` + `VMZ5`
- **Off-Thread Zero-Copy Worker Decode:** All `VZB5`/`VGMM` responses are fetched and decoded across 6 persistent Web Workers (`decode-worker.ts`) using zero-copy `(byteOffset, byteLength)` sub-buffer views and transferred back to the main thread in a single `ArrayBuffer` for direct `queue.writeBuffer` upload into the GPU page arena.
- **Unified 4 KB-Granular Cross-Asset GPU Arena (`SharedGpuPageArena`):** Multi-asset worlds share ONE bounded `GPUBuffer` (`pageStrideWords = 1024` u32 = 4 KB blocks, zero WGSL changes) with dual-ended allocation (16 KB low-end, 20–28 KB high-end), exact contiguous `free + stale` span admission, and size-class-aware zero-crumb eviction — eliminating idle VRAM in off-screen assets and driving waste to `1.00×`.
- **Half-Size Cold-Load Metadata (`VMT2`):** Deduplicating group spheres/errors and delta-encoding cluster cull spheres cuts `/meta` by 50–57% (cached Brotli `q=6`) with bit-exact GPU `ClusterMeta` reconstruction.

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
