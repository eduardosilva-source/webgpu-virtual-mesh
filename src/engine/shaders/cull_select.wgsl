// GPU-Driven Two-Phase Cluster DAG Culling, Micro-LOD Cut Selection,
// Conservative Hi-Z Occlusion Culling, Residency Fallback & Indirect Draw/Dispatch Compaction
// Uses only 7 storage buffers total (100% portable within universal WebGPU limit of 8).

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_PAGE: u32 = 0xFFFFFFFFu;
const MAX_CLUSTER_VERTS_DRAW: u32 = 384u; // 128 triangles * 3 vertices

struct Uniforms {
  viewProj: mat4x4<f32>,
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
  hizInfo: vec4<u32>,                    // x = hizW0, y = hizH0, z = maxMip, w = prevHizValid
};

struct ClusterMeta {
  cullSphere: vec4<f32>,
  ownSphere: vec4<f32>,
  parentSphere: vec4<f32>,
  ownError: f32,
  parentError: f32,
  normalConePacked: u32,
  pageId: u32,
  childPageId: u32,
  clusterDataOff: u32,
  vertCountTriCnt: u32,
  lodAndGroup: u32,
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

// Packed 96-byte ControlBuffer (offsets: p1Draw=0, p2Draw=16, p2Dispatch=32, stats=48)
struct ControlBlock {
  // Byte 0..15: Phase 1 DrawIndirectArgs
  p1VertexCount: u32,
  p1InstanceCount: atomic<u32>,
  p1FirstVertex: u32,
  p1FirstInstance: u32,

  // Byte 16..31: Phase 2 DrawIndirectArgs
  p2VertexCount: u32,
  p2InstanceCount: atomic<u32>,
  p2FirstVertex: u32,
  p2FirstInstance: u32,

  // Byte 32..47: Phase 2 DispatchIndirectArgs + occluded candidate count
  p2WorkgroupX: u32,
  p2WorkgroupY: u32,
  p2WorkgroupZ: u32,
  occludedCount: atomic<u32>,

  // Byte 48..79: FrameStats (32 bytes, copied directly to feedback ring)
  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  backfaceCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedPages: atomic<u32>,
  occludedCulled: atomic<u32>,
  phase2Rescued: atomic<u32>,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> pageTable: array<u32>;
@group(0) @binding(3) var<storage, read_write> visibleClusters: array<VisibleCluster>;
@group(0) @binding(4) var<storage, read_write> ctrl: ControlBlock;
@group(0) @binding(5) var<storage, read_write> pageRequests: array<atomic<u32>>;
@group(0) @binding(6) var<storage, read_write> pageLastUsed: array<u32>;
@group(0) @binding(7) var<storage, read_write> occludedCandidates: array<OccludedCandidate>;

@group(1) @binding(0) var hizTex: texture_2d<f32>;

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
  if (cutoff >= 0.97) {
    return false;
  }
  let axis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let toCenter = cullSphere.xyz - camPos;
  let dist = length(toCenter);
  return dot(toCenter, axis) >= (cutoff * dist + cullSphere.w);
}

// Conservative exact sphere-vs-Hi-Z occlusion test in view space (WebGPU NDC depth [0, 1])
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
  var mip = u32(clamp(ceil(log2(max(max(rectW, rectH), 1.0))), 0.0, f32(maxMip)));

  var mipW = max(1u, hizW0 >> mip);
  var mipH = max(1u, hizH0 >> mip);
  var x0 = min(u32(floor(uvMinX * f32(mipW))), mipW - 1u);
  var x1 = min(u32(floor(uvMaxX * f32(mipW))), mipW - 1u);
  var y0 = min(u32(floor(uvMinY * f32(mipH))), mipH - 1u);
  var y1 = min(u32(floor(uvMaxY * f32(mipH))), mipH - 1u);

  if (((x1 - x0) > 1u || (y1 - y0) > 1u) && mip < maxMip) {
    mip = mip + 1u;
    mipW = max(1u, hizW0 >> mip);
    mipH = max(1u, hizH0 >> mip);
    x0 = min(u32(floor(uvMinX * f32(mipW))), mipW - 1u);
    x1 = min(u32(floor(uvMaxX * f32(mipW))), mipW - 1u);
    y0 = min(u32(floor(uvMinY * f32(mipH))), mipH - 1u);
    y1 = min(u32(floor(uvMaxY * f32(mipH))), mipH - 1u);
  }

  let d00 = textureLoad(hizTex, vec2<i32>(i32(x0), i32(y0)), i32(mip)).r;
  let d10 = textureLoad(hizTex, vec2<i32>(i32(x1), i32(y0)), i32(mip)).r;
  let d01 = textureLoad(hizTex, vec2<i32>(i32(x0), i32(y1)), i32(mip)).r;
  let d11 = textureLoad(hizTex, vec2<i32>(i32(x1), i32(y1)), i32(mip)).r;
  let maxOcclDepth = max(max(d00, d10), max(d01, d11));

  return ndcZMin > (maxOcclDepth + 0.00003);
}

fn packStreamPriority(errPx: f32, lodLevel: u32) -> u32 {
  let errClamped = u32(clamp(errPx * 256.0, 1.0, 16777215.0));
  return ((lodLevel & 0xFFu) << 24u) | errClamped;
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
  atomicStore(&ctrl.requestedPages, 0u);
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

  let cl = clusters[cid];
  let slot = pageTable[cl.pageId];
  if (slot == PAGE_NOT_RESIDENT) {
    return;
  }

  let flags = uniforms.params0.z;
  let frameIndex = uniforms.params0.x;
  let lodLevel = cl.lodAndGroup & 0xFFu;
  let referenceMode = (flags & 4u) != 0u;

  var isFallback = false;
  var ownErrPx = 0.0;

  if (referenceMode) {
    if (lodLevel != 0u) {
      return;
    }
  } else {
    let cullCamPos = uniforms.cullCamPosAndThresh.xyz;
    let errorThreshold = uniforms.cullCamPosAndThresh.w;
    let projScale = uniforms.camPosAndProjScale.w;

    let parentErrPx = projectError(cl.parentError, cl.parentSphere, cullCamPos, projScale);
    if (parentErrPx <= errorThreshold) {
      return;
    }

    ownErrPx = projectError(cl.ownError, cl.ownSphere, cullCamPos, projScale);
    let wantsFiner = (cl.childPageId != INVALID_PAGE) && (ownErrPx > errorThreshold);

    if (wantsFiner) {
      let childSlot = pageTable[cl.childPageId];
      if (childSlot != PAGE_NOT_RESIDENT) {
        pageLastUsed[cl.pageId] = frameIndex;
        return;
      }
      isFallback = true;
    }

    if ((flags & 1u) != 0u && !sphereInFrustum(cl.cullSphere, 1.0)) {
      atomicAdd(&ctrl.frustumCulled, 1u);
      return;
    }

    if ((flags & 2u) != 0u && isBackfaceCulled(cl.cullSphere, cl.normalConePacked, cullCamPos)) {
      atomicAdd(&ctrl.backfaceCulled, 1u);
      return;
    }

    let enableHiZ = ((flags & 16u) != 0u) && (uniforms.hizInfo.w != 0u);
    if (enableHiZ && isOccludedByHiZ(cl.cullSphere, uniforms.prevCullView, uniforms.prevCullProj)) {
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

    pageLastUsed[cl.pageId] = frameIndex;
    if (isFallback && cl.childPageId != INVALID_PAGE) {
      let prio = packStreamPriority(ownErrPx, lodLevel);
      let prev = atomicMax(&pageRequests[cl.childPageId], prio);
      if (prev == 0u) {
        atomicAdd(&ctrl.requestedPages, 1u);
      }
    }
  }

  let visIdx = atomicAdd(&ctrl.p1InstanceCount, 1u);
  if (visIdx < uniforms.params0.w) {
    visibleClusters[visIdx] = VisibleCluster(cid, slot);
    let triCnt = (cl.vertCountTriCnt >> 16u) & 0xFFFFu;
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

// Phase 2 runs AFTER Phase 1 render has finished reading visibleClusters, so it reuses visibleClusters[0..] safely!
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

  let frameIndex = uniforms.params0.x;
  pageLastUsed[cl.pageId] = frameIndex;

  if (cand.isFallback != 0u && cl.childPageId != INVALID_PAGE) {
    let lodLevel = cl.lodAndGroup & 0xFFu;
    let prio = packStreamPriority(bitcast<f32>(cand.ownErrBits), lodLevel);
    let prev = atomicMax(&pageRequests[cl.childPageId], prio);
    if (prev == 0u) {
      atomicAdd(&ctrl.requestedPages, 1u);
    }
  }

  let visIdx = atomicAdd(&ctrl.p2InstanceCount, 1u);
  if (visIdx < uniforms.params0.w) {
    visibleClusters[visIdx] = VisibleCluster(cand.clusterId, cand.pageSlot);
    let triCnt = (cl.vertCountTriCnt >> 16u) & 0xFFFFu;
    atomicAdd(&ctrl.visibleClusters, 1u);
    atomicAdd(&ctrl.visibleTriangles, triCnt);
    atomicAdd(&ctrl.phase2Rescued, 1u);
    if (cand.isFallback != 0u) {
      atomicAdd(&ctrl.fallbackClusters, 1u);
    }
  }
}
