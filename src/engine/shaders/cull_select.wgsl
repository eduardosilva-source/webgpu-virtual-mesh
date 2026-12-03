// GPU-Driven Two-Phase Cluster DAG Culling, Per-Group Watertight Residency Cut,
// Conservative PoT Hi-Z Occlusion Culling, Post-Cull LRU Tracking & Indirect Compaction
// Uses only 7 storage buffers total (100% portable within universal WebGPU limit of 8).

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;
const MAX_CLUSTER_VERTS_DRAW: u32 = 384u; // 128 triangles * 3 vertices

struct Uniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cullViewProj: mat4x4<f32>,
  cullView: mat4x4<f32>,
  cullProj: mat4x4<f32>,
  prevCullView: mat4x4<f32>,
  prevCullProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,         // xyz = render camPos, w = projScale
  cullCamPosAndThresh: vec4<f32>,        // xyz = cull/LOD camPos, w = errorThresholdPx
  aabbMinAndPageStride: vec4<f32>,       // xyz = aabbMin, w = bitcast<f32>(pageStrideWords)
  aabbExtentAndTotalClusters: vec4<f32>, // xyz = aabbExtent, w = bitcast<f32>(totalClusters)
  params0: vec4<u32>,                    // x = frameIndex, y = visMode, z = flags, w = maxVisibleClusters
  params1: vec4<f32>,                    // x = timeSec, y = nearPlane, z = viewportW, w = viewportH
  hizInfo: vec4<u32>,                    // x = hizW0, y = hizH0, z = maxMip, w = groupBitsWordOffset
};

// Flags in params0.z:
//   bit 0 (1):  enableFrustumCulling
//   bit 1 (2):  enableBackfaceCulling
//   bit 2 (4):  referenceMode (full-fidelity LOD 0)
//   bit 3 (8):  enablePrefetchFrustum
//   bit 4 (16): enableOcclusionCulling (Two-Phase Hi-Z)
//   bit 5 (32): prevHizValid (previous-frame Hi-Z ready)
//   bit 6 (64): hasBypassGroups (2-bit groupForceRefine active)

struct ClusterMeta {
  cullSphere: vec4<f32>,
  ownSphere: vec4<f32>,
  parentSphere: vec4<f32>,
  ownError: f32,
  parentError: f32,
  normalConePacked: u32,
  pageAndChildPage: u32, // low 16: pageId, high 16: childPageId
  childGroupId: u32,     // INVALID_GROUP for LOD 0 leaves
  clusterDataOff: u32,
  vertCountTriCnt: u32,
  lodAndGroup: u32,      // low 8: lodLevel, high 24: own groupId
};

struct VisibleCluster {
  clusterId: u32,
  pageSlot: u32,
};

struct OccludedCandidate {
  clusterId: u32,
  pageSlot: u32,
  isFallback: u32,
  ownErrBits: u32,
};

struct ControlBlock {
  p1VertexCount: u32,
  p1InstanceCount: atomic<u32>,
  p1FirstVertex: u32,
  p1FirstInstance: u32,

  p2VertexCount: u32,
  p2InstanceCount: atomic<u32>,
  p2FirstVertex: u32,
  p2FirstInstance: u32,

  p2WorkgroupX: u32,
  p2WorkgroupY: u32,
  p2WorkgroupZ: u32,
  occludedCount: atomic<u32>,

  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  backfaceCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedGroups: atomic<u32>,
  occludedCulled: atomic<u32>,
  phase2Rescued: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
// pageTable holds: [0..totalPages-1] = pageSlot (or PAGE_NOT_RESIDENT),
//                  [groupBitsWordOffset..] = packed 1-bit per group groupReady bitfield!
@group(0) @binding(2) var<storage, read> pageTable: array<u32>;
@group(0) @binding(3) var<storage, read_write> visibleClusters: array<VisibleCluster>;
@group(0) @binding(4) var<storage, read_write> ctrl: ControlBlock;
@group(0) @binding(5) var<storage, read_write> groupRequests: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> pageLastUsed: array<u32>;
@group(0) @binding(7) var<storage, read_write> occludedCandidates: array<OccludedCandidate>;

@group(1) @binding(0) var hizTex: texture_2d<f32>;

fn getGroupState(gid: u32) -> u32 {
  let base = uniforms.hizInfo.w;
  let w = pageTable[base + (gid >> 4u)];
  return (w >> ((gid & 15u) * 2u)) & 3u;
}

fn isGroupReady(gid: u32) -> bool {
  return (getGroupState(gid) & 1u) != 0u;
}

fn isForceRefine(gid: u32) -> bool {
  return (getGroupState(gid) & 2u) != 0u;
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  if (worldErr < 0.0) {
    return 0.0;
  }
  if (worldErr > 1e20) {
    return 1e20;
  }
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.02);
  return (worldErr * projScale) / dist;
}

fn sphereInFrustum(sphere: vec4<f32>, radiusScale: f32) -> bool {
  let r = sphere.w * radiusScale;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let p = uniforms.frustumPlanes[i];
    if (dot(p.xyz, sphere.xyz) + p.w < -r) {
      return false;
    }
  }
  return true;
}

fn unpackSnorm8(b: u32) -> f32 {
  let s = bitcast<i32>(b << 24u) >> 24u;
  return f32(s) / 127.0;
}

fn isBackfaceCulled(cullSphere: vec4<f32>, conePacked: u32, camPos: vec3<f32>) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.99) {
    return false;
  }
  let rawAxis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let toCenter = cullSphere.xyz - camPos;
  let cRaw = dot(toCenter, rawAxis);
  if (cRaw <= 0.0) {
    return false;
  }
  // Exact spherical cone-vs-sphere backface test: min_{n in cone, p in B(C,R)} (p - E).n > 0
  // <=> D*cos(phi + theta) > R <=> c*cos(theta) - s*sin(theta) > R
  let c = cRaw * inverseSqrt(dot(rawAxis, rawAxis));
  let s = sqrt(max(0.0, dot(toCenter, toCenter) - c * c));
  let cosT = sqrt(max(0.0, 1.0 - cutoff * cutoff));
  return (c * cosT - s * cutoff) > cullSphere.w;
}

fn isOccludedByHiZ(sphere: vec4<f32>, viewMat: mat4x4<f32>, projMat: mat4x4<f32>) -> bool {
  let hizW0 = uniforms.hizInfo.x;
  let hizH0 = uniforms.hizInfo.y;
  let maxMip = uniforms.hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u) {
    return false;
  }

  let viewC = (viewMat * vec4<f32>(sphere.xyz, 1.0)).xyz;
  let r = sphere.w;
  let z = -viewC.z;
  let nearP = uniforms.params1.y;
  if (z - r <= nearP + 0.01) {
    return false;
  }

  let p00 = projMat[0][0];
  let p11 = projMat[1][1];

  let cx = viewC.x;
  let lx2 = cx * cx + z * z;
  var minNdcX = -1.0;
  var maxNdcX = 1.0;
  if (lx2 > r * r) {
    let invL = inverseSqrt(lx2);
    let ux = cx * invL;
    let uz = z * invL;
    let sinA = r * invL;
    let cosA = sqrt(max(0.0, 1.0 - sinA * sinA));
    let leftX = ux * cosA - uz * sinA;
    let leftZ = uz * cosA + ux * sinA;
    let rightX = ux * cosA + uz * sinA;
    let rightZ = uz * cosA - ux * sinA;
    if (leftZ > 1e-4) {
      minNdcX = p00 * (leftX / leftZ);
    }
    if (rightZ > 1e-4) {
      maxNdcX = p00 * (rightX / rightZ);
    }
  }

  let cy = viewC.y;
  let ly2 = cy * cy + z * z;
  var minNdcY = -1.0;
  var maxNdcY = 1.0;
  if (ly2 > r * r) {
    let invL = inverseSqrt(ly2);
    let uy = cy * invL;
    let uz = z * invL;
    let sinA = r * invL;
    let cosA = sqrt(max(0.0, 1.0 - sinA * sinA));
    let botY = uy * cosA - uz * sinA;
    let botZ = uz * cosA + uy * sinA;
    let topY = uy * cosA + uz * sinA;
    let topZ = uz * cosA - uy * sinA;
    if (botZ > 1e-4) {
      minNdcY = p11 * (botY / botZ);
    }
    if (topZ > 1e-4) {
      maxNdcY = p11 * (topY / topZ);
    }
  }

  let uvMinX = clamp(minNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMaxX = clamp(maxNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMinY = clamp(0.5 - maxNdcY * 0.5, 0.0, 1.0);
  let uvMaxY = clamp(0.5 - minNdcY * 0.5, 0.0, 1.0);
  if (uvMaxX <= uvMinX || uvMaxY <= uvMinY) {
    return false;
  }

  let zNearSphere = z - r;
  let clipZ = projMat[2][2] * (-zNearSphere) + projMat[3][2];
  let ndcZMin = clipZ / zNearSphere;

  let rectW = (uvMaxX - uvMinX) * f32(hizW0);
  let rectH = (uvMaxY - uvMinY) * f32(hizH0);
  // ceil(log2(R/3)) guarantees (x1-x0) <= 3 and (y1-y0) <= 3: 1 full mip sharper than 2x2/3x3 on 50% of sizes!
  let mip = u32(clamp(ceil(log2(max(max(rectW, rectH) * (1.0 / 3.0), 1.0))), 0.0, f32(maxMip)));

  let mipW = max(1u, hizW0 >> mip);
  let mipH = max(1u, hizH0 >> mip);
  let x0 = min(u32(floor(uvMinX * f32(mipW))), mipW - 1u);
  let x1 = min(u32(floor(uvMaxX * f32(mipW))), mipW - 1u);
  let y0 = min(u32(floor(uvMinY * f32(mipH))), mipH - 1u);
  let y1 = min(u32(floor(uvMaxY * f32(mipH))), mipH - 1u);

  // 4-corner monotone early-out + full bounded <=4x4 interior verification!
  let d00 = textureLoad(hizTex, vec2<i32>(i32(x0), i32(y0)), i32(mip)).r;
  let d10 = textureLoad(hizTex, vec2<i32>(i32(x1), i32(y0)), i32(mip)).r;
  let d01 = textureLoad(hizTex, vec2<i32>(i32(x0), i32(y1)), i32(mip)).r;
  let d11 = textureLoad(hizTex, vec2<i32>(i32(x1), i32(y1)), i32(mip)).r;
  let maxCornerDepth = max(max(d00, d10), max(d01, d11));
  if (ndcZMin <= (maxCornerDepth + 0.00003)) {
    return false;
  }
  if ((x1 - x0) > 1u || (y1 - y0) > 1u) {
    for (var y = y0; y <= y1; y = y + 1u) {
      for (var x = x0; x <= x1; x = x + 1u) {
        if ((x == x0 || x == x1) && (y == y0 || y == y1)) { continue; }
        let d = textureLoad(hizTex, vec2<i32>(i32(x), i32(y)), i32(mip)).r;
        if (ndcZMin <= (d + 0.00003)) {
          return false;
        }
      }
    }
  }
  return true;
}

// Pure screen-space pixel error priority (no LOD inversion so foreground LOD 0 always beats distant LOD 1!)
fn packStreamPriority(errPx: f32) -> u32 {
  return u32(clamp(errPx * 1024.0, 1.0, 268435455.0));
}

@compute @workgroup_size(1)
fn reset_indirect() {
  ctrl.p1VertexCount = MAX_CLUSTER_VERTS_DRAW;
  atomicStore(&ctrl.p1InstanceCount, 0u);
  ctrl.p1FirstVertex = 0u;
  ctrl.p1FirstInstance = 0u;

  ctrl.p2VertexCount = MAX_CLUSTER_VERTS_DRAW;
  atomicStore(&ctrl.p2InstanceCount, 0u);
  ctrl.p2FirstVertex = 0u;
  ctrl.p2FirstInstance = 0u;

  ctrl.p2WorkgroupX = 0u;
  ctrl.p2WorkgroupY = 0u;
  ctrl.p2WorkgroupZ = 0u;
  atomicStore(&ctrl.occludedCount, 0u);

  atomicStore(&ctrl.visibleClusters, 0u);
  atomicStore(&ctrl.visibleTriangles, 0u);
  atomicStore(&ctrl.frustumCulled, 0u);
  atomicStore(&ctrl.backfaceCulled, 0u);
  atomicStore(&ctrl.fallbackClusters, 0u);
  atomicStore(&ctrl.requestedGroups, 0u);
  atomicStore(&ctrl.occludedCulled, 0u);
  atomicStore(&ctrl.phase2Rescued, 0u);
}

@compute @workgroup_size(64)
fn cull_phase1(@builtin(global_invocation_id) gid: vec3<u32>) {
  let totalClusters = bitcast<u32>(uniforms.aabbExtentAndTotalClusters.w);
  let cid = gid.x;
  if (cid >= totalClusters) {
    return;
  }

  let flags = uniforms.params0.z;
  let frameIndex = uniforms.params0.x;
  let referenceMode = (flags & 4u) != 0u;
  let enableHiZ = (flags & 16u) != 0u;
  let prevHizReady = (flags & 32u) != 0u;
  let waitingHizWarmup = enableHiZ && !prevHizReady;

  var isFallback = false;
  var ownErrPx = 0.0;
  var cl: ClusterMeta;
  var pageId: u32;
  var slot: u32;

  if (referenceMode) {
    cl = clusters[cid];
    if ((cl.lodAndGroup & 0xFFu) != 0u) {
      return;
    }
    pageId = cl.pageAndChildPage & 0xFFFFu;
    slot = pageTable[pageId];
    if (slot == PAGE_NOT_RESIDENT) {
      return;
    }
  } else {
    let cullCamPos = uniforms.cullCamPosAndThresh.xyz;
    let errorThreshold = uniforms.cullCamPosAndThresh.w;
    let projScale = uniforms.camPosAndProjScale.w;
    let hasBypass = (flags & 64u) != 0u;

    // 1. Parent cut check FIRST (~85% of clusters exit BEFORE touching pageTable or full 80B ClusterMeta!)
    let parentErrPx = projectError(clusters[cid].parentError, clusters[cid].parentSphere, cullCamPos, projScale);
    if (parentErrPx <= errorThreshold) {
      if (!hasBypass) {
        return;
      }
      let ownGCheck = (clusters[cid].lodAndGroup >> 8u) & 0xFFFFFFu;
      if (!isForceRefine(ownGCheck)) {
        return;
      }
    }

    cl = clusters[cid];
    pageId = cl.pageAndChildPage & 0xFFFFu;
    slot = pageTable[pageId];
    let ownGroupId = (cl.lodAndGroup >> 8u) & 0xFFFFFFu;
    let ownLod = cl.lodAndGroup & 0xFFu;
    let ownGrpReady = isGroupReady(ownGroupId);
    if (slot == PAGE_NOT_RESIDENT && ownGrpReady) {
      // Ghost-bypassed ancestor group: all children are ready & forceRefine=1 -> delegates with 0 bytes in VRAM!
      return;
    }
    let isReady = (slot != PAGE_NOT_RESIDENT) && ownGrpReady;
    if (!isReady && waitingHizWarmup) {
      return;
    }

    // 2. Own cut check & per-group child readiness
    ownErrPx = projectError(cl.ownError, cl.ownSphere, cullCamPos, projScale);
    let wantsFiner = (cl.childGroupId != INVALID_GROUP) && ((ownErrPx > errorThreshold) || (hasBypass && isForceRefine(cl.childGroupId)));

    // Direct target-cut requesting for non-resident ideal-cut clusters (1-RTT convergence!)
    // Bit 31 (0x80000000) marks direct target-cut draw demand so ghost-bypass never skips a drawn group!
    if (!isReady) {
      if (wantsFiner) {
        return;
      }
      if ((flags & 1u) != 0u && !sphereInFrustum(cl.cullSphere, 1.0)) {
        return;
      }
      if ((flags & 2u) != 0u && isBackfaceCulled(cl.cullSphere, cl.normalConePacked, cullCamPos)) {
        return;
      }
      if (enableHiZ && prevHizReady && isOccludedByHiZ(cl.cullSphere, uniforms.prevCullView, uniforms.prevCullProj)) {
        return;
      }
      let prio = packStreamPriority(parentErrPx) | 0x80000000u;
      let prev = atomicMax(&groupRequests[ownGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&ctrl.requestedGroups, 1u);
      }
      return;
    }

    if (wantsFiner) {
      if (isGroupReady(cl.childGroupId)) {
        // Child group is ready and active -> children handle rendering!
        return;
      }
      isFallback = true;
    }

    // 3. Frustum culling (BEFORE LRU touch & streaming request!)
    if ((flags & 1u) != 0u && !sphereInFrustum(cl.cullSphere, 1.0)) {
      atomicAdd(&ctrl.frustumCulled, 1u);
      return;
    }

    // 4. Normal-cone backface culling
    if ((flags & 2u) != 0u && isBackfaceCulled(cl.cullSphere, cl.normalConePacked, cullCamPos)) {
      atomicAdd(&ctrl.backfaceCulled, 1u);
      return;
    }

    // 5. Phase 1 Hi-Z occlusion culling against previous frame's depth pyramid
    if (enableHiZ && prevHizReady && isOccludedByHiZ(cl.cullSphere, uniforms.prevCullView, uniforms.prevCullProj)) {
      let occIdx = atomicAdd(&ctrl.occludedCount, 1u);
      if (occIdx < uniforms.params0.w) {
        occludedCandidates[occIdx] = OccludedCandidate(
          cid,
          slot,
          select(0u, 1u, isFallback),
          bitcast<u32>(ownErrPx)
        );
      }
      return;
    }

    // Confirmed visible! Keep owning page hot in LRU & request missing child group if needed
    if (pageLastUsed[pageId] != frameIndex) {
      pageLastUsed[pageId] = frameIndex;
    }
    if (isFallback && cl.childGroupId != INVALID_GROUP && !waitingHizWarmup) {
      let prio = packStreamPriority(ownErrPx);
      let prev = atomicMax(&groupRequests[cl.childGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&ctrl.requestedGroups, 1u);
      }
    }
  }

  let visIdx = atomicAdd(&ctrl.p1InstanceCount, 1u);
  if (visIdx < uniforms.params0.w) {
    visibleClusters[visIdx] = VisibleCluster(cid, slot);
    let triCnt = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
    atomicAdd(&ctrl.visibleClusters, 1u);
    atomicAdd(&ctrl.visibleTriangles, triCnt);
    if (isFallback) {
      atomicAdd(&ctrl.fallbackClusters, 1u);
    }
  }
}

@compute @workgroup_size(1)
fn prepare_phase2_dispatch() {
  let count = min(atomicLoad(&ctrl.occludedCount), uniforms.params0.w);
  ctrl.p2WorkgroupX = (count + 63u) / 64u;
  ctrl.p2WorkgroupY = select(0u, 1u, count > 0u);
  ctrl.p2WorkgroupZ = select(0u, 1u, count > 0u);
}

@compute @workgroup_size(64)
fn cull_phase2(@builtin(global_invocation_id) gid: vec3<u32>) {
  let count = min(atomicLoad(&ctrl.occludedCount), uniforms.params0.w);
  if (gid.x >= count) {
    return;
  }

  let cand = occludedCandidates[gid.x];
  let cl = clusters[cand.clusterId];

  if (isOccludedByHiZ(cl.cullSphere, uniforms.cullView, uniforms.cullProj)) {
    atomicAdd(&ctrl.occludedCulled, 1u);
    return;
  }

  let pageId = cl.pageAndChildPage & 0xFFFFu;
  let frameIndex = uniforms.params0.x;
  if (pageLastUsed[pageId] != frameIndex) {
    pageLastUsed[pageId] = frameIndex;
  }

  if (cand.isFallback != 0u && cl.childGroupId != INVALID_GROUP) {
    let prio = packStreamPriority(bitcast<f32>(cand.ownErrBits));
    let prev = atomicMax(&groupRequests[cl.childGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&ctrl.requestedGroups, 1u);
    }
  }

  let visIdx = atomicAdd(&ctrl.p2InstanceCount, 1u);
  if (visIdx < uniforms.params0.w) {
    visibleClusters[visIdx] = VisibleCluster(cand.clusterId, cand.pageSlot);
    let triCnt = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
    atomicAdd(&ctrl.visibleClusters, 1u);
    atomicAdd(&ctrl.visibleTriangles, triCnt);
    atomicAdd(&ctrl.phase2Rescued, 1u);
    if (cand.isFallback != 0u) {
      atomicAdd(&ctrl.fallbackClusters, 1u);
    }
  }
}
