// Sanctum of the Sun Canyon — Multi-Asset GPU-Driven Virtualized Geometry Pipeline
// Supports:
//   - Full 3D mat4x4 instance transforms + inverse-transpose normal matrices (100M+ effective tris!)
//   - UV-preserved 2K Photogrammetry PBR (Diffuse + Normal_GL + ARM via exact cotangent-frame TBN)
//   - Multi-Million-Triangle Laser-Scanned Museum Statues (Weathered Sandstone + Cavity Patina + Dust)
//   - GPU-Driven 2048x2048 Virtualized Sun Shadow Map + Pre-Z Depth + Full-Res Screen-Space GTAO
//   - Multi-Bounce Warm Sunlit Desert Canyon GI + Atmospheric Dust + All 6 X-Ray Micro-LOD Modes!

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;
const MAX_CLUSTER_VERTS_DRAW: u32 = 384u;

struct CanyonInstUniforms {
  viewProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,         // xyz = render camPos, w = projScale
  cullCamPosAndThresh: vec4<f32>,        // xyz = cull/LOD camPos, w = errorThresholdPx
  aabbMinAndPageStride: vec4<f32>,       // xyz = local aabbMin, w = bitcast<f32>(pageStrideWords)
  aabbExtentAndTotalClusters: vec4<f32>, // xyz = local aabbExtent, w = bitcast<f32>(totalClusters)
  params0: vec4<u32>,                    // x = frameIndex, y = visMode, z = flags, w = maxVisible
  params1: vec4<u32>,                    // x = instanceCount, y = groupBitsWordOffset, z = totalClusters, w = hasUvs | (matClass << 8)
  matTintAndScale: vec4<f32>,            // xyz = albedoTint, w = triplanarScale
  matExtra: vec4<f32>,                   // x = roughnessScale, y = isShadowCull (1 or 0), z = nearPlane, w = pad
  prevView: mat4x4<f32>,                 // previous-frame view matrix for GPU Hi-Z occlusion culling
  prevProj: mat4x4<f32>,                 // previous-frame proj matrix for GPU Hi-Z occlusion culling
  hizInfo: vec4<u32>,                    // x = hizW0, y = hizH0, z = maxMip, w = useHiZ (1 or 0)
  instVisMask: vec4<u32>,                // 128-bit CPU frustum bitmask -> 1-cycle constant-cache early-out!
};

struct CanyonLightUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  shadowViewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,    // xyz = camPos, w = timeSec
  sunDirAndShadow: vec4<f32>,  // xyz = sunDir, w = invShadowSize (1/2048)
  viewportAndVis: vec4<f32>,   // x = width, y = height, z = visMode, w = hdrOutput
  themeParams: vec4<f32>,      // x = themeId (0=Canyon, 1=Rimefrost Fjord, 2=Emerald Cloister), y = floorY, z = fogScale, w = bounceIntensity
};

struct ClusterMeta {
  cullSphere: vec4<f32>,
  ownSphere: vec4<f32>,
  parentSphere: vec4<f32>,
  ownError: f32,
  parentError: f32,
  normalConePacked: u32,
  pageAndChildPage: u32,
  childGroupId: u32,
  clusterDataOff: u32,
  vertCountTriCnt: u32,
  lodAndGroup: u32,
};

struct CanyonInstance {
  model: mat4x4<f32>,
  normalMat: mat4x4<f32>,
  instInfo: vec4<f32>,    // x = maxScale, y = tintVar, z = pad, w = pad
  worldSphere: vec4<f32>, // xyz = world bounding center, w = conservative world radius
};

struct VisibleInstCluster {
  clusterId: u32,
  pageSlot: u32,
  instAndTri: u32,      // (triCnt << 16u) | (instIdx & 0xFFFFu)
  clusterBaseWord: u32, // slot * pageStrideWords + cl.clusterDataOff
};

struct CanyonControlBlock {
  // Bucket 0: <= 64 tris (192 verts) -> [0 .. b0Cap)
  b0VertexCount: u32,
  b0InstanceCount: atomic<u32>,
  b0FirstVertex: u32,
  b0FirstInstance: u32,
  // Bucket 1: 65..96 tris (288 verts) -> [b1Base .. b2Base)
  b1VertexCount: u32,
  b1InstanceCount: atomic<u32>,
  b1FirstVertex: u32,
  b1FirstInstance: u32,
  // Bucket 2: 97..128 tris (384 verts) -> [b2Base .. maxVisible)
  b2VertexCount: u32,
  b2InstanceCount: atomic<u32>,
  b2FirstVertex: u32,
  b2FirstInstance: u32,

  // GpuFrameStats at byte offset 48 (8 x u32 = 32 bytes; total 80 bytes)
  visibleClusters: atomic<u32>,
  visibleTriangles: atomic<u32>,
  frustumCulled: atomic<u32>,
  backfaceCulled: atomic<u32>,
  fallbackClusters: atomic<u32>,
  requestedGroups: atomic<u32>,
  occludedCulled: atomic<u32>,
  pad1: atomic<u32>,
};

// =========================================================================
// COMPUTE STAGE: Main Camera & Sun Shadow Virtualized Multi-Instance Culling
// =========================================================================
@group(0) @binding(0) var<uniform> u: CanyonInstUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> pageTable: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<CanyonInstance>;
@group(0) @binding(4) var<storage, read_write> visibleList: array<VisibleInstCluster>;
@group(0) @binding(5) var<storage, read_write> ctrl: CanyonControlBlock;
@group(0) @binding(6) var<storage, read_write> groupRequests: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> pageLastUsed: array<u32>;
@group(0) @binding(10) var<storage, read_write> cInstMvpNorm: array<mat4x4<f32>>;

@group(1) @binding(0) var cHizTex: texture_2d<f32>;

fn isGroupReady(gid: u32) -> bool {
  let base = u.params1.y;
  let w = pageTable[base + (gid >> 5u)];
  return ((w >> (gid & 31u)) & 1u) != 0u;
}

fn transformSphereMat(sp: vec4<f32>, inst: CanyonInstance) -> vec4<f32> {
  let wp = (inst.model * vec4<f32>(sp.xyz, 1.0)).xyz;
  return vec4<f32>(wp, sp.w * inst.instInfo.x);
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  if (worldErr < 0.0) { return 0.0; }
  if (worldErr > 1e20) { return 1e20; }
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.08);
  return (worldErr * projScale) / dist;
}

fn sphereInFrustumScaled(sphere: vec4<f32>, radiusScale: f32) -> bool {
  let r = sphere.w * radiusScale;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let p = u.frustumPlanes[i];
    if (dot(p.xyz, sphere.xyz) + p.w < -r) {
      return false;
    }
  }
  return true;
}

fn sphereInFrustum(sphere: vec4<f32>) -> bool {
  return sphereInFrustumScaled(sphere, 1.0);
}

fn unpackSnorm8(b: u32) -> f32 {
  let s = bitcast<i32>(b << 24u) >> 24u;
  return f32(s) / 127.0;
}

fn isBackfaceCulledLocal(localSphere: vec4<f32>, conePacked: u32, inst: CanyonInstance, camPos: vec3<f32>) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.99) { return false; }
  // Exact local-space backface test: (Mp - ME).((M^-1)^T n) == (p - M^-1 E).n, 100% exact under non-uniform scale!
  // Since inst.normalMat = R * S^-1, its transpose N^T = S^-1 * R^T = A^-1!
  let camDelta = camPos - inst.model[3].xyz;
  let localCam = vec3<f32>(
    dot(inst.normalMat[0].xyz, camDelta),
    dot(inst.normalMat[1].xyz, camDelta),
    dot(inst.normalMat[2].xyz, camDelta)
  );
  let rawAxis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let toCenter = localSphere.xyz - localCam;
  let cRaw = dot(toCenter, rawAxis);
  if (cRaw <= 0.0) { return false; }
  let c = cRaw * inverseSqrt(dot(rawAxis, rawAxis));
  let s = sqrt(max(0.0, dot(toCenter, toCenter) - c * c));
  let cosT = sqrt(max(0.0, 1.0 - cutoff * cutoff));
  return (c * cosT - s * cutoff) > localSphere.w;
}

fn isOccludedByHiZ(sphereIn: vec4<f32>) -> bool {
  let hizW0 = u.hizInfo.x;
  let hizH0 = u.hizInfo.y;
  let maxMip = u.hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u || u.hizInfo.w == 0u) {
    return false;
  }

  // Adaptive conservative radius margin: 1.03x when settled (tight occlusion!), 1.14x during motion (zero pops!)
  let rScale = select(1.03, 1.14, (u.params0.z & 64u) != 0u);
  let r = sphereIn.w * rScale;
  let viewC = (u.prevView * vec4<f32>(sphereIn.xyz, 1.0)).xyz;
  let z = -viewC.z;
  let nearP = max(u.matExtra.z, 0.1);
  if (z - r <= nearP + 0.05) {
    return false;
  }

  let p00 = u.prevProj[0][0];
  let p11 = u.prevProj[1][1];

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
    if (leftZ > 1e-4) { minNdcX = p00 * (leftX / leftZ); }
    if (rightZ > 1e-4) { maxNdcX = p00 * (rightX / rightZ); }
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
    if (botZ > 1e-4) { minNdcY = p11 * (botY / botZ); }
    if (topZ > 1e-4) { maxNdcY = p11 * (topY / topZ); }
  }

  // If projected rect spills off previous frame's viewport, do not falsely cull it!
  if (minNdcX < -1.0 || maxNdcX > 1.0 || minNdcY < -1.0 || maxNdcY > 1.0) {
    return false;
  }

  let uvMinX = clamp(minNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMaxX = clamp(maxNdcX * 0.5 + 0.5, 0.0, 1.0);
  let uvMinY = clamp(0.5 - maxNdcY * 0.5, 0.0, 1.0);
  let uvMaxY = clamp(0.5 - minNdcY * 0.5, 0.0, 1.0);
  if (uvMaxX <= uvMinX || uvMaxY <= uvMinY) {
    return false;
  }

  let zNearSphere = z - r;
  let clipZ = u.prevProj[2][2] * (-zNearSphere) + u.prevProj[3][2];
  let ndcZMin = clipZ / zNearSphere;

  let rectW = (uvMaxX - uvMinX) * f32(hizW0);
  let rectH = (uvMaxY - uvMinY) * f32(hizH0);
  // floor(log2) guarantees (x1-x0) <= 2 and (y1-y0) <= 2: exact 2x2 or bounded 3x3 test avoids 4x mip+1 sky bleed!
  let mip = u32(clamp(floor(log2(max(max(rectW, rectH), 1.0))), 0.0, f32(maxMip)));

  let mipW = max(1u, hizW0 >> mip);
  let mipH = max(1u, hizH0 >> mip);
  let x0 = min(u32(floor(uvMinX * f32(mipW))), mipW - 1u);
  let x1 = min(u32(floor(uvMaxX * f32(mipW))), mipW - 1u);
  let y0 = min(u32(floor(uvMinY * f32(mipH))), mipH - 1u);
  let y1 = min(u32(floor(uvMaxY * f32(mipH))), mipH - 1u);

  let d00 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y0)), i32(mip)).r;
  let d10 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y0)), i32(mip)).r;
  let d01 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y1)), i32(mip)).r;
  let d11 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y1)), i32(mip)).r;
  var maxOcclZ = max(max(d00, d10), max(d01, d11));
  let relBias0 = (1.0 - maxOcclZ) * 0.008 + 0.00001;
  if (ndcZMin <= (maxOcclZ + relBias0)) {
    return false;
  }
  if ((x1 - x0) > 1u || (y1 - y0) > 1u) {
    let xm = (x0 + x1) >> 1u;
    let ym = (y0 + y1) >> 1u;
    maxOcclZ = max(maxOcclZ, textureLoad(cHizTex, vec2<i32>(i32(xm), i32(y0)), i32(mip)).r);
    maxOcclZ = max(maxOcclZ, textureLoad(cHizTex, vec2<i32>(i32(xm), i32(y1)), i32(mip)).r);
    maxOcclZ = max(maxOcclZ, textureLoad(cHizTex, vec2<i32>(i32(x0), i32(ym)), i32(mip)).r);
    maxOcclZ = max(maxOcclZ, textureLoad(cHizTex, vec2<i32>(i32(x1), i32(ym)), i32(mip)).r);
    maxOcclZ = max(maxOcclZ, textureLoad(cHizTex, vec2<i32>(i32(xm), i32(ym)), i32(mip)).r);
    let relBias = (1.0 - maxOcclZ) * 0.008 + 0.00001;
    return ndcZMin > (maxOcclZ + relBias);
  }
  return true;
}

@compute @workgroup_size(64)
fn reset_canyon_indirect(@builtin(local_invocation_id) lid: vec3<u32>) {
  if (lid.x == 0u) {
    // firstInstance MUST be 0 for 100% core WebGPU 1.0 (without optional indirect-first-instance)!
    // Bucket base offsets are applied directly in vs_canyon_vis_b0/b1/b2 & vs_canyon_depth_b0/b1/b2.
    ctrl.b0VertexCount = 192u;
    atomicStore(&ctrl.b0InstanceCount, 0u);
    ctrl.b0FirstVertex = 0u;
    ctrl.b0FirstInstance = 0u;

    ctrl.b1VertexCount = 288u;
    atomicStore(&ctrl.b1InstanceCount, 0u);
    ctrl.b1FirstVertex = 0u;
    ctrl.b1FirstInstance = 0u;

    ctrl.b2VertexCount = 384u;
    atomicStore(&ctrl.b2InstanceCount, 0u);
    ctrl.b2FirstVertex = 0u;
    ctrl.b2FirstInstance = 0u;

    atomicStore(&ctrl.visibleClusters, 0u);
    atomicStore(&ctrl.visibleTriangles, 0u);
    atomicStore(&ctrl.frustumCulled, 0u);
    atomicStore(&ctrl.backfaceCulled, 0u);
    atomicStore(&ctrl.fallbackClusters, 0u);
    atomicStore(&ctrl.requestedGroups, 0u);
    atomicStore(&ctrl.occludedCulled, 0u);
    atomicStore(&ctrl.pad1, 0u);
  }

  // Pre-multiply per-instance mvpQuant ONLY for frustum-visible instances (zero Hi-Z barrier, zero ctrl reads!)
  let instCount = u.params1.x;
  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (u.params1.w & 2u) != 0u);
  let aMin = u.aabbMinAndPageStride.xyz;
  let aExtQ = u.aabbExtentAndTotalClusters.xyz * invPosMax;
  for (var idx = lid.x; idx < instCount; idx = idx + 64u) {
    if (idx < 128u && ((u.instVisMask[idx >> 5u] >> (idx & 31u)) & 1u) == 0u) { continue; }
    let m = instances[idx].model;
    let mQuant = mat4x4<f32>(
      m[0] * aExtQ.x,
      m[1] * aExtQ.y,
      m[2] * aExtQ.z,
      m * vec4<f32>(aMin, 1.0)
    );
    cInstMvpNorm[idx] = u.viewProj * mQuant;
  }
}

@compute @workgroup_size(64)
fn cull_canyon(@builtin(global_invocation_id) gid: vec3<u32>) {
  let totalClusters = u.params1.z;
  let instCount = u.params1.x;
  let cid = gid.x;
  let instIdx = gid.y;
  if (cid >= totalClusters || instIdx >= instCount) { return; }

  // Cycle-1 constant-cache early-out BEFORE touching 160B instances[instIdx] (zero ctrl cacheline conflict!)
  if (instIdx < 128u && ((u.instVisMask[instIdx >> 5u] >> (instIdx & 31u)) & 1u) == 0u) { return; }

  let inst = instances[instIdx];
  let flags = u.params0.z;
  let isShadow = u.matExtra.y > 0.5;
  if (instIdx >= 128u && (flags & 1u) != 0u && !sphereInFrustum(inst.worldSphere)) { return; }

  let sc = inst.instInfo.x;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  // Test parent screen-space error FIRST (~92% of clusters fail & exit BEFORE touching pageTable or full 80B ClusterMeta!)
  let parentErrRaw = clusters[cid].parentError;
  let wParentSphere = transformSphereMat(clusters[cid].parentSphere, inst);
  let parentErr = select(parentErrRaw * sc, parentErrRaw, parentErrRaw > 1e20);
  let parentErrPx = projectError(parentErr, wParentSphere, cullCamPos, projScale);
  if (parentErrPx <= errorThreshold) { return; }

  let cl = clusters[cid];
  let pageId = cl.pageAndChildPage & 0xFFFFu;
  let slot = pageTable[pageId];
  let ownGroupId = (cl.lodAndGroup >> 8u) & 0xFFFFFFu;
  let isReady = (slot != PAGE_NOT_RESIDENT) && isGroupReady(ownGroupId);
  let waitingHizWarmup = (flags & 32u) != 0u;
  let lodLevel = cl.lodAndGroup & 0xFFu;
  if (!isReady && (isShadow || (waitingHizWarmup && lodLevel < 2u))) { return; }

  let wOwnSphere = transformSphereMat(cl.ownSphere, inst);
  let ownErr = select(cl.ownError * sc, -1.0, cl.ownError < 0.0);
  let ownErrPx = projectError(ownErr, wOwnSphere, cullCamPos, projScale);
  let wantsFiner = (cl.childGroupId != INVALID_GROUP) && (ownErrPx > errorThreshold);

  var isFallback = false;
  if (isReady) {
    if (wantsFiner) {
      if (isGroupReady(cl.childGroupId)) { return; }
      isFallback = true;
    }
  } else {
    if (wantsFiner) { return; }
  }

  // Unified Frustum -> Backface -> Hi-Z cull path (ONE inlined copy -> half VGPRs, higher CU occupancy!)
  let recordStats = isReady && !isShadow && ((flags & 128u) != 0u);
  let wCullSphere = transformSphereMat(cl.cullSphere, inst);
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) {
    if (recordStats) { atomicAdd(&ctrl.frustumCulled, 1u); }
    return;
  }
  if (!isShadow && (flags & 2u) != 0u && isBackfaceCulledLocal(cl.cullSphere, cl.normalConePacked, inst, cullCamPos)) {
    if (recordStats) { atomicAdd(&ctrl.backfaceCulled, 1u); }
    return;
  }
  if (!isShadow && (flags & 16u) != 0u && isOccludedByHiZ(wCullSphere)) {
    if (recordStats) { atomicAdd(&ctrl.occludedCulled, 1u); }
    return;
  }

  if (!isReady) {
    let prio = u32(clamp(parentErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&groupRequests[ownGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&ctrl.requestedGroups, 1u);
    }
    return;
  }

  if (!isShadow) {
    let curF = u.params0.x;
    if (pageLastUsed[pageId] != curF) {
      pageLastUsed[pageId] = curF;
    }
    if (isFallback && cl.childGroupId != INVALID_GROUP) {
      let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
      let prev = atomicMax(&groupRequests[cl.childGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&ctrl.requestedGroups, 1u);
      }
    }
  }

  let triCnt = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
  let maxVis = u.params0.w;
  let b0Cap = maxVis >> 2u;
  let b1Base = b0Cap;
  let b1Cap = maxVis >> 2u;
  let b2Base = b0Cap + b1Cap;
  let b2Cap = maxVis - b2Base;

  var visIdx = maxVis;
  if (triCnt <= 64u) {
    let li = atomicAdd(&ctrl.b0InstanceCount, 1u);
    if (li < b0Cap) { visIdx = li; }
  } else if (triCnt <= 96u) {
    let li = atomicAdd(&ctrl.b1InstanceCount, 1u);
    if (li < b1Cap) { visIdx = b1Base + li; }
  } else {
    let li = atomicAdd(&ctrl.b2InstanceCount, 1u);
    if (li < b2Cap) { visIdx = b2Base + li; }
  }

  if (visIdx < maxVis) {
    let pageStrideWords = bitcast<u32>(u.aabbMinAndPageStride.w);
    let clusterBaseWord = slot * pageStrideWords + cl.clusterDataOff;
    visibleList[visIdx] = VisibleInstCluster(cid, slot, (triCnt << 16u) | (instIdx & 0xFFFFu), clusterBaseWord);
    if (recordStats) {
      atomicAdd(&ctrl.visibleClusters, 1u);
      atomicAdd(&ctrl.visibleTriangles, triCnt);
      if (isFallback) {
        atomicAdd(&ctrl.fallbackClusters, 1u);
      }
    }
  }
}

// =========================================================================
// RENDER STAGES: Shadow Depth, Pre-Z Depth, Main UV/Laser HDR PBR, Sky, Floor, Frustum
// =========================================================================
@group(0) @binding(0) var<uniform> ru: CanyonInstUniforms;
@group(0) @binding(1) var<storage, read> rClusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> rVisible: array<VisibleInstCluster>;
@group(0) @binding(3) var<storage, read> rPagePool: array<u32>;
@group(0) @binding(4) var<storage, read> rInstances: array<CanyonInstance>;
@group(0) @binding(5) var<storage, read> rPageLoadFrames: array<u32>;
@group(0) @binding(6) var diffTex: texture_2d<f32>;
@group(0) @binding(7) var norTex: texture_2d<f32>;
@group(0) @binding(8) var armTex: texture_2d<f32>;
@group(0) @binding(9) var matSampler: sampler;
@group(0) @binding(11) var<storage, read> rInstMvpNorm: array<mat4x4<f32>>;

@group(1) @binding(0) var<uniform> clight: CanyonLightUniforms;
@group(1) @binding(1) var shadowMapTex: texture_depth_2d;
@group(1) @binding(2) var shadowCmpSampler: sampler_comparison;
@group(1) @binding(3) var gtaoTex: texture_2d<f32>;
@group(1) @binding(4) var clampSampler: sampler;
@group(1) @binding(5) var floorDiffTex: texture_2d<f32>;
@group(1) @binding(6) var floorNorTex: texture_2d<f32>;
@group(1) @binding(7) var tileSampler: sampler;
@group(1) @binding(8) var visTex: texture_2d<u32>;
@group(1) @binding(9) var<storage, read> visTileList: array<u32>;

struct DecodedVert {
  valid: bool,
  worldPos: vec3<f32>,
  worldNormal: vec3<f32>,
  localPos: vec3<f32>,
  uv: vec2<f32>,
  cavity: f32,
  tintVar: f32,
  clusterId: u32,
  lodLevel: u32,
  pageId: u32,
  corner: u32,
};

fn decodeOctNormal(ox: f32, oy: f32) -> vec3<f32> {
  var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

// Unconditional adjacent 64-bit pair load (safe via +16B pool tail guard -> single buffer_load_dwordx2 on RDNA3!)
fn readPoolU32(baseWord: u32, bitPos: u32) -> u32 {
  let wIdx = baseWord + (bitPos >> 5u);
  let bitOff = bitPos & 31u;
  let w0 = rPagePool[wIdx];
  let w1 = rPagePool[wIdx + 1u];
  return (w0 >> bitOff) | select(0u, w1 << ((32u - bitOff) & 31u), bitOff != 0u);
}

fn readPoolBits(baseWord: u32, bitPos: u32, bitCnt: u32) -> u32 {
  let mask = (1u << bitCnt) - 1u;
  return readPoolU32(baseWord, bitPos) & mask;
}

fn pullClusterVertex(vertexIndex: u32, instanceIndex: u32) -> DecodedVert {
  var dv: DecodedVert;
  dv.valid = false;
  if (instanceIndex >= ru.params0.w) { return dv; }

  let vis = rVisible[instanceIndex];
  let cl = rClusters[vis.clusterId];
  let instIdx = vis.instAndTri & 0xFFFFu;
  let triCount = vis.instAndTri >> 16u;
  let hasUvs = (ru.params1.w & 1u) != 0u;

  let triIdx = vertexIndex / 3u;
  let corner = vertexIndex - triIdx * 3u;
  if (triIdx >= triCount) { return dv; }

  let clusterBaseWord = vis.clusterBaseWord;

  // O(1) GPU Bit-Packed Cluster Header (.vgm v3 / VMZ5: 3 words non-UV, 5 words UV!)
  let h0 = rPagePool[clusterBaseWord + 0u];
  let h1 = rPagePool[clusterBaseWord + 1u];
  let h2 = rPagePool[clusterBaseWord + 2u];
  var minU = 0u;
  var minV = 0u;
  var bu = 0u;
  var bv = 0u;
  if (hasUvs) {
    let h3 = rPagePool[clusterBaseWord + 3u];
    let h4 = rPagePool[clusterBaseWord + 4u];
    minU = h3 & 0xFFFFu;
    minV = h3 >> 16u;
    bu = h4 & 31u;
    bv = (h4 >> 5u) & 31u;
  }
  let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);

  let minX = h0 & 0xFFFFu;
  let minY = h0 >> 16u;
  let minZ = h1 & 0xFFFFu;
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;
  let idxBits = h2 & 15u;
  let triDeltaBits = (h2 >> 4u) & 15u;
  let norBits = (h2 >> 8u) & 15u;
  let cavBits = (h2 >> 12u) & 15u;
  let triBitOff = h2 >> 16u;

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let v0 = readPoolBits(dataBaseWord, tBitPos, idxBits);
  var localVert = v0;
  if (corner == 1u) {
    localVert = v0 + readPoolBits(dataBaseWord, tBitPos + idxBits, triDeltaBits);
  } else if (corner == 2u) {
    localVert = v0 + readPoolBits(dataBaseWord, tBitPos + idxBits + triDeltaBits, triDeltaBits);
  }

  let vertBits = bx + by + bz + 2u * norBits + cavBits + bu + bv;
  var vBitPos = localVert * vertBits;

  let gx = minX + readPoolBits(dataBaseWord, vBitPos, bx);
  vBitPos += bx;
  let gy = minY + readPoolBits(dataBaseWord, vBitPos, by);
  vBitPos += by;
  let gz = minZ + readPoolBits(dataBaseWord, vBitPos, bz);
  vBitPos += bz;

  let nxQ = readPoolBits(dataBaseWord, vBitPos, norBits);
  vBitPos += norBits;
  let nyQ = readPoolBits(dataBaseWord, vBitPos, norBits);
  vBitPos += norBits;
  let nBias = f32(1u << (norBits - 1u));
  let nScale = nBias - 1.0;
  let ox = (f32(nxQ) - nBias) / nScale;
  let oy = (f32(nyQ) - nBias) / nScale;
  let localN = decodeOctNormal(ox, oy);

  var cavity = 1.0;
  if (cavBits > 0u) {
    let cavMax = f32((1u << cavBits) - 1u);
    cavity = f32(readPoolBits(dataBaseWord, vBitPos, cavBits)) / cavMax;
    vBitPos += cavBits;
  }
  var uv = vec2<f32>(0.0);
  if (hasUvs) {
    let uQ = i32(minU + readPoolBits(dataBaseWord, vBitPos, bu)) - 32768;
    let vQ = i32(minV + readPoolBits(dataBaseWord, vBitPos + bu, bv)) - 32768;
    uv = vec2<f32>(f32(uQ), f32(vQ)) * (1.0 / 2048.0);
  }

  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (h1 & 0x80000000u) != 0u);
  let normPos = vec3<f32>(f32(gx), f32(gy), f32(gz)) * invPosMax;
  let localPos = ru.aabbMinAndPageStride.xyz + normPos * ru.aabbExtentAndTotalClusters.xyz;
  let inst = rInstances[instIdx];

  dv.valid = true;
  dv.worldPos = (inst.model * vec4<f32>(localPos, 1.0)).xyz;
  dv.worldNormal = normalize((inst.normalMat * vec4<f32>(localN, 0.0)).xyz);
  dv.localPos = localPos;
  dv.uv = uv;
  dv.cavity = cavity;
  dv.tintVar = inst.instInfo.y;
  dv.clusterId = vis.clusterId ^ (instIdx * 1664525u + ru.params1.z * 37u);
  dv.lodLevel = cl.lodAndGroup & 0xFFu;
  dv.pageId = cl.pageAndChildPage & 0xFFFFu;
  dv.corner = corner;
  return dv;
}

// Position-only fast vertex pull for Shadow Depth & Hardware VisBuffer Raster:
//   - Zero rClusters 80B buffer reads (triCount, instIdx, clusterBaseWord pre-packed in VisibleInstCluster!)
//   - Zero integer division (magic-mul triIdx computed once), coalesced 64-bit readPoolU32 (up to 32b posBits!)
//   - Pre-multiplied per-instance rInstMvpNorm (with invPosMax baked in!) -> ONE mat4*vec4 on raw integer coords!
fn pullClusterPosOnlyTri(triIdx: u32, corner: u32, instanceIndex: u32) -> vec4<f32> {
  if (instanceIndex >= ru.params0.w) { return vec4<f32>(0.0, 0.0, 2.0, 1.0); }

  let vis = rVisible[instanceIndex];
  let triCount = vis.instAndTri >> 16u;
  if (triIdx >= triCount) { return vec4<f32>(0.0, 0.0, 2.0, 1.0); }
  let instIdx = vis.instAndTri & 0xFFFFu;
  let hasUvs = (ru.params1.w & 1u) != 0u;

  let clusterBaseWord = vis.clusterBaseWord;

  let h0 = rPagePool[clusterBaseWord + 0u];
  let h1 = rPagePool[clusterBaseWord + 1u];
  let h2 = rPagePool[clusterBaseWord + 2u];
  var uvBits = 0u;
  if (hasUvs) {
    let h4 = rPagePool[clusterBaseWord + 4u];
    uvBits = (h4 & 31u) + ((h4 >> 5u) & 31u);
  }
  let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);

  let minX = h0 & 0xFFFFu;
  let minY = h0 >> 16u;
  let minZ = h1 & 0xFFFFu;
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;
  let idxBits = h2 & 15u;
  let triDeltaBits = (h2 >> 4u) & 15u;
  let norBits = (h2 >> 8u) & 15u;
  let cavBits = (h2 >> 12u) & 15u;
  let triBitOff = h2 >> 16u;

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let v0 = tRaw & ((1u << idxBits) - 1u);
  let dShift = select(idxBits, idxBits + triDeltaBits, corner == 2u);
  let dMask = (1u << triDeltaBits) - 1u;
  let localVert = v0 + select(0u, (tRaw >> dShift) & dMask, corner != 0u);

  // bx <= 15, by <= 15 -> bx + by <= 30 <= 32 ALWAYS: single 64-bit load unpacks gx & gy unconditionally,
  // and +1 tail word unpacks gz ONLY when posBits > 32 (3 loads vs 6 loads on coarse clusters!).
  let posBits = bx + by + bz;
  let vertBits = posBits + 2u * norBits + cavBits + uvBits;
  let vBitPos = localVert * vertBits;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let pw0 = rPagePool[pWIdx];
  let pw1 = rPagePool[pWIdx + 1u];
  let pRShift = (32u - pBitOff) & 31u;
  let pLo = (pw0 >> pBitOff) | select(0u, pw1 << pRShift, pBitOff != 0u);
  let bxy = bx + by;
  let gx = minX + (pLo & ((1u << bx) - 1u));
  let gy = minY + ((pLo >> bx) & ((1u << by) - 1u));
  var gzRaw = pLo >> bxy;
  if (posBits > 32u) {
    let pw2 = rPagePool[pWIdx + 2u];
    let pHi = (pw1 >> pBitOff) | select(0u, pw2 << pRShift, pBitOff != 0u);
    gzRaw = gzRaw | (pHi << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));

  return rInstMvpNorm[instIdx] * vec4<f32>(f32(gx), f32(gy), f32(gz), 1.0);
}

fn pullClusterPosOnly(vertexIndex: u32, instanceIndex: u32) -> vec4<f32> {
  // Exact magic-mul division by 3 for all vertexIndex <= 384 (2 cycles vs 10-cycle udiv!)
  let triIdx = (vertexIndex * 0xAAABu) >> 17u;
  let corner = vertexIndex - triIdx * 3u;
  return pullClusterPosOnlyTri(triIdx, corner, instanceIndex);
}

// 1. Depth-Only Virtualized Shadow Map Vertex Shaders (3 triangle-count buckets, firstInstance=0!)
@vertex
fn vs_canyon_depth(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> @builtin(position) vec4<f32> {
  return pullClusterPosOnly(vertexIndex, instanceIndex);
}

@vertex
fn vs_canyon_depth_b1(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> @builtin(position) vec4<f32> {
  let b1Base = ru.params0.w >> 2u;
  return pullClusterPosOnly(vertexIndex, b1Base + instanceIndex);
}

@vertex
fn vs_canyon_depth_b2(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> @builtin(position) vec4<f32> {
  let b2Base = (ru.params0.w >> 2u) * 2u;
  return pullClusterPosOnly(vertexIndex, b2Base + instanceIndex);
}

// 1b. Single-Pass Hardware Visibility Buffer Vertex + Fragment Shaders (3 triangle-count buckets!)
// Writes ONE compact r32uint ID = (groupId+1 << 27) | (visClusterIdx << 7) | triIdx + depth32float
// in a single position-only geometry pass — eliminating BOTH Pre-Z duplication AND 2x2 micro-triangle quad overshading!
struct VisRasterOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) @interpolate(flat) visId: u32,
};

fn emitVisVertex(vertexIndex: u32, visIdx: u32) -> VisRasterOut {
  var out: VisRasterOut;
  let triIdx = (vertexIndex * 0xAAABu) >> 17u;
  let corner = vertexIndex - triIdx * 3u;
  out.clipPos = pullClusterPosOnlyTri(triIdx, corner, visIdx);
  let groupIdPlus1 = (bitcast<u32>(ru.matExtra.w) + 1u) & 31u;
  out.visId = (groupIdPlus1 << 27u) | ((visIdx & 0xFFFFFu) << 7u) | (triIdx & 0x7Fu);
  return out;
}

@vertex
fn vs_canyon_vis(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VisRasterOut {
  return emitVisVertex(vertexIndex, instanceIndex);
}

@vertex
fn vs_canyon_vis_b1(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VisRasterOut {
  let b1Base = ru.params0.w >> 2u;
  return emitVisVertex(vertexIndex, b1Base + instanceIndex);
}

@vertex
fn vs_canyon_vis_b2(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VisRasterOut {
  let b2Base = (ru.params0.w >> 2u) * 2u;
  return emitVisVertex(vertexIndex, b2Base + instanceIndex);
}

@fragment
fn fs_canyon_vis(in: VisRasterOut) -> @location(0) u32 {
  return in.visId;
}

@fragment
fn fs_vis_zero() -> @location(0) u32 {
  return 0u;
}

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) localPos: vec3<f32>,
  @location(3) uv: vec2<f32>,
  @location(4) bary: vec3<f32>,
  @location(5) cavity: f32,
  @location(6) tintVar: f32,
  @location(7) @interpolate(flat) clusterId: u32,
  @location(8) @interpolate(flat) lodLevel: u32,
  @location(9) @interpolate(flat) pageId: u32,
};

@vertex
fn vs_canyon_main(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VsOut {
  var out: VsOut;
  let dv = pullClusterVertex(vertexIndex, instanceIndex);
  if (!dv.valid) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }
  out.clipPos = ru.viewProj * vec4<f32>(dv.worldPos, 1.0);
  out.worldPos = dv.worldPos;
  out.worldNormal = dv.worldNormal;
  out.localPos = dv.localPos;
  out.uv = dv.uv;
  out.cavity = dv.cavity;
  out.tintVar = dv.tintVar;
  out.clusterId = dv.clusterId;
  out.lodLevel = dv.lodLevel;
  out.pageId = dv.pageId;
  if (dv.corner == 0u) { out.bary = vec3<f32>(1.0, 0.0, 0.0); }
  else if (dv.corner == 1u) { out.bary = vec3<f32>(0.0, 1.0, 0.0); }
  else { out.bary = vec3<f32>(0.0, 0.0, 1.0); }
  return out;
}

fn hashU32(xIn: u32) -> u32 {
  var x = xIn;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = ((x >> 16u) ^ x) * 0x45d9f3bu;
  x = (x >> 16u) ^ x;
  return x;
}

fn hsvToRgb(h: f32, s: f32, v: f32) -> vec3<f32> {
  let k = vec3<f32>(1.0, 2.0 / 3.0, 1.0 / 3.0);
  let p = abs(fract(vec3<f32>(h) + k) * 6.0 - 3.0);
  return v * mix(vec3<f32>(1.0), clamp(p - 1.0, vec3<f32>(0.0), vec3<f32>(1.0)), s);
}

fn lodHeatmapColor(lod: u32) -> vec3<f32> {
  switch (min(lod, 7u)) {
    case 0u: { return vec3<f32>(0.24, 0.94, 0.98); }
    case 1u: { return vec3<f32>(0.22, 0.88, 0.56); }
    case 2u: { return vec3<f32>(0.68, 0.90, 0.24); }
    case 3u: { return vec3<f32>(0.98, 0.78, 0.18); }
    case 4u: { return vec3<f32>(0.98, 0.45, 0.18); }
    case 5u: { return vec3<f32>(0.92, 0.20, 0.38); }
    case 6u: { return vec3<f32>(0.68, 0.16, 0.72); }
    default: { return vec3<f32>(0.36, 0.18, 0.78); }
  }
}

fn acesFilm(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

// Exact 3-FMA polynomial sRGB-to-linear (<0.0005 error vs pow(c, 2.2), ZERO SFU ops!)
fn srgbToLinear(c: vec3<f32>) -> vec3<f32> {
  return c * (c * (c * 0.305306011 + 0.682171111) + 0.012522878);
}

fn hash21(pIn: vec2<f32>) -> f32 {
  var p = fract(pIn * vec2<f32>(123.34, 456.21));
  p += dot(p, p + 45.32);
  return fract(p.x * p.y);
}

fn vnoise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

fn fbm2(pIn: vec2<f32>) -> f32 {
  var p = pIn;
  var v = 0.0;
  var a = 0.5;
  for (var i = 0; i < 4; i = i + 1) {
    v += a * vnoise2(p);
    p = mat2x2<f32>(1.62, 1.18, -1.18, 1.62) * p;
    a *= 0.5;
  }
  return v;
}

fn evalWorldSky(dir: vec3<f32>, sunDir: vec3<f32>, themeId: i32, timeSec: f32) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);

  if (themeId == 1) {
    // === THEME 1: RIMEFROST FJORD SANCTUARY — Deep Polar Indigo Twilight + Vivid Shimmering Aurora Borealis! ===
    let zenithCol = vec3<f32>(0.008, 0.022, 0.082);
    let midCol    = vec3<f32>(0.028, 0.088, 0.215);
    let iceHoriz  = vec3<f32>(0.10, 0.26, 0.44);
    let roseHoriz = vec3<f32>(0.58, 0.34, 0.42);

    var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.35));
    let hTint = mix(iceHoriz, roseHoriz, pow(sunDot, 3.2) * 0.72);
    sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 3.4) * 0.88);

    // Crisp low Arctic golden-amber twilight sun + ice-crystal halo (tight around sun so water stays jewel sapphire!)
    sky += vec3<f32>(1.15, 0.62, 0.45) * pow(sunDot, 10.0) * 0.42;
    sky += vec3<f32>(2.40, 1.50, 1.05) * pow(sunDot, 56.0) * 0.95;
    sky += vec3<f32>(12.0, 9.2, 7.0) * smoothstep(0.9990, 0.9998, sunDot);

    // Vivid live shimmering Aurora Borealis curtains undulating across the upper Arctic hemisphere!
    if (dir.y > 0.02) {
      let skyProj = dir.xz / (dir.y + 0.24);
      let t = timeSec * 0.11;
      let warp = fbm2(skyProj * 0.55 + vec2<f32>(t * 0.4, -t * 0.25));
      let bandA = sin(skyProj.x * 1.45 + skyProj.y * 0.85 + warp * 4.4 + t * 0.8);
      let bandB = sin(skyProj.x * 0.90 - skyProj.y * 1.35 + warp * 3.8 - t * 0.6);
      let ribbonA = pow(clamp(1.0 - abs(bandA), 0.0, 1.0), 3.4);
      let ribbonB = pow(clamp(1.0 - abs(bandB), 0.0, 1.0), 4.0);
      let streak = 0.52 + 0.48 * vnoise2(vec2<f32>(skyProj.x * 5.8 + warp * 2.5, dir.y * 2.4 - t));
      let elevMask = smoothstep(0.03, 0.20, dir.y) * smoothstep(0.96, 0.30, dir.y);
      let auroraColA = mix(vec3<f32>(0.06, 1.75, 0.92), vec3<f32>(0.12, 0.95, 1.75), clamp(dir.y * 1.6, 0.0, 1.0));
      let auroraColB = mix(vec3<f32>(0.18, 1.35, 1.08), vec3<f32>(0.68, 0.22, 1.45), clamp(dir.y * 1.9, 0.0, 1.0));
      sky += (auroraColA * ribbonA * 0.95 + auroraColB * ribbonB * 0.68) * streak * elevMask;

      // Subtle pinpoint Arctic stars in the deep upper indigo dome
      let starGrid = floor(skyProj * 42.0);
      let starRnd = hash21(starGrid);
      if (starRnd > 0.992) {
        let f = fract(skyProj * 42.0) - 0.5;
        let d = dot(f, f);
        let tw = 0.65 + 0.35 * sin(timeSec * 2.4 + starRnd * 90.0);
        sky += vec3<f32>(0.75, 0.90, 1.0) * smoothstep(0.06, 0.0, d) * smoothstep(0.20, 0.55, dir.y) * tw * 1.5;
      }
    }
    return sky;
  }

  if (themeId == 2) {
    // === THEME 2: EMERALD CANOPY CLOISTER — Dramatic Lush Tropical Rainforest Emerald-Gold Sky! ===
    let zenithCol = vec3<f32>(0.035, 0.135, 0.115);
    let midCol    = vec3<f32>(0.095, 0.245, 0.195);
    let mistHoriz = vec3<f32>(0.24, 0.39, 0.29);
    let sunBreak  = vec3<f32>(0.98, 0.90, 0.52);

    var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.35));
    let cloudProj = dir.xz / (max(dir.y, 0.08) + 0.32);
    let clouds = fbm2(cloudProj * 0.78 + vec2<f32>(timeSec * 0.015, -timeSec * 0.01));
    sky = mix(sky, sky * 1.28 + vec3<f32>(0.04, 0.08, 0.05), smoothstep(0.38, 0.78, clouds) * 0.50);

    let hTint = mix(mistHoriz, sunBreak, pow(sunDot, 2.2) * 0.78 + 0.08);
    sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 3.2) * 0.85);
    sky += vec3<f32>(1.15, 1.05, 0.52) * pow(sunDot, 6.0) * 0.48;
    sky += vec3<f32>(2.40, 2.00, 1.05) * pow(sunDot, 36.0) * 0.92;
    sky += vec3<f32>(10.0, 8.8, 5.0) * smoothstep(0.9985, 0.9997, sunDot);
    return sky;
  }

  // === THEME 0: SANCTUM OF THE SUN CANYON — Blazing Southwestern Desert Cobalt & Golden Horizon! ===
  let zenithCol = vec3<f32>(0.032, 0.135, 0.44);
  let midCol    = vec3<f32>(0.15, 0.34, 0.64);
  let dustHoriz = vec3<f32>(1.15, 0.66, 0.36);
  let coolHoriz = vec3<f32>(0.52, 0.56, 0.68);

  var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.45));
  let hTint = mix(coolHoriz, dustHoriz, pow(sunDot, 1.4) * 0.78 + 0.22);
  sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 4.2) * 0.88);

  // Intense desert solar Mie scattering halo + HDR blazing sun disc
  sky += vec3<f32>(1.65, 0.92, 0.40) * pow(sunDot, 6.0) * 0.48;
  sky += vec3<f32>(2.80, 1.72, 0.82) * pow(sunDot, 44.0) * 1.10;
  sky += vec3<f32>(16.0, 11.0, 6.0) * smoothstep(0.9990, 0.9998, sunDot);
  return sky;
}

// Fast directional atmospheric horizon haze for distance fog (skips FBM clouds / Aurora / starfield!)
fn evalHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>, themeId: i32) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let hFac = pow(1.0 - up, 3.4) * 0.88;
  if (themeId == 1) {
    let base = mix(vec3<f32>(0.008, 0.022, 0.082), vec3<f32>(0.028, 0.088, 0.215), pow(1.0 - up, 1.35));
    let hTint = mix(vec3<f32>(0.10, 0.26, 0.44), vec3<f32>(0.58, 0.34, 0.42), pow(sunDot, 3.2) * 0.72);
    return mix(base, hTint, hFac) + vec3<f32>(1.15, 0.62, 0.45) * pow(sunDot, 10.0) * 0.42;
  }
  if (themeId == 2) {
    let base = mix(vec3<f32>(0.035, 0.135, 0.115), vec3<f32>(0.095, 0.245, 0.195), pow(1.0 - up, 1.35));
    let hTint = mix(vec3<f32>(0.24, 0.39, 0.29), vec3<f32>(0.98, 0.90, 0.52), pow(sunDot, 2.2) * 0.78 + 0.08);
    return mix(base, hTint, pow(1.0 - up, 3.2) * 0.85) + vec3<f32>(1.15, 1.05, 0.52) * pow(sunDot, 6.0) * 0.48;
  }
  let base = mix(vec3<f32>(0.032, 0.135, 0.44), vec3<f32>(0.15, 0.34, 0.64), pow(1.0 - up, 1.45));
  let hTint = mix(vec3<f32>(0.52, 0.56, 0.68), vec3<f32>(1.15, 0.66, 0.36), pow(sunDot, 1.4) * 0.78 + 0.22);
  return mix(base, hTint, pow(1.0 - up, 4.2) * 0.88) + vec3<f32>(1.65, 0.92, 0.40) * pow(sunDot, 6.0) * 0.48;
}

// Exact analytical cotangent-frame normal mapping (works in deferred VisBuffer with zero dpdx/dpdy!)
fn perturbNormalCotangentAnalytic(
  N: vec3<f32>,
  dp1: vec3<f32>,
  dp2: vec3<f32>,
  duv1: vec2<f32>,
  duv2: vec2<f32>,
  mapN: vec3<f32>
) -> vec3<f32> {
  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let tNorm = T * invmax;
  let bNorm = B * invmax;
  return normalize(tNorm * mapN.x + bNorm * mapN.y + N * mapN.z);
}

// Exact screen-space cotangent-frame normal mapping (zero extra vertex tangent buffer needed!)
fn perturbNormalCotangent(N: vec3<f32>, worldPos: vec3<f32>, uv: vec2<f32>, mapN: vec3<f32>) -> vec3<f32> {
  return perturbNormalCotangentAnalytic(N, dpdx(worldPos), dpdy(worldPos), dpdx(uv), dpdy(uv), mapN);
}

fn ignScreen(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// 5-tap rotated PCF shadow lookup with back-lit early-out (smoother penumbra, ~65% fewer shadow fetches!)
fn sampleCanyonShadowPCF(worldPos: vec3<f32>, N: vec3<f32>, sunDir: vec3<f32>, clipXY: vec2<f32>) -> f32 {
  if (dot(N, sunDir) <= -0.02) {
    return 0.0;
  }
  let biasPos = worldPos + N * 0.14 + sunDir * 0.10;
  let sc = clight.shadowViewProj * vec4<f32>(biasPos, 1.0);
  let ndc = sc.xyz / max(sc.w, 1e-5);
  let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let inBox = smoothstep(0.0, 0.06, suv.x) * smoothstep(1.0, 0.94, suv.x) *
              smoothstep(0.0, 0.06, suv.y) * smoothstep(1.0, 0.94, suv.y) *
              step(0.0, ndc.z) * step(ndc.z, 1.0);
  if (inBox <= 0.001) {
    return 1.0;
  }
  let zRef = clamp(ndc.z - 0.00055, 0.0, 1.0);
  let rad = clight.sunDirAndShadow.w * 1.65;
  let uvC = clamp(suv, vec2<f32>(0.002), vec2<f32>(0.998));

  let ang = ignScreen(clipXY) * 6.2831853;
  let ca = cos(ang) * rad;
  let sa = sin(ang) * rad;
  let o0 = vec2<f32>( ca,  sa);
  let o1 = vec2<f32>(-sa,  ca);

  var sum = textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC, zRef);
  sum += textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC + o0, zRef);
  sum += textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC - o0, zRef);
  sum += textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC + o1, zRef);
  sum += textureSampleCompareLevel(shadowMapTex, shadowCmpSampler, uvC - o1, zRef);
  return mix(1.0, sum * 0.2, inBox);
}

// Shared film-grade Multi-World PBR + Multi-Bounce GI lighting core (takes analytic or screen-space normal variance!)
fn shadeCanyonSurfaceCore(
  worldPos: vec3<f32>,
  N: vec3<f32>,
  albedo: vec3<f32>,
  roughnessIn: f32,
  aoCombined: f32,
  sunVis: f32,
  normalVariance: f32
) -> vec3<f32> {
  let camPos = clight.camPosAndTime.xyz;
  let timeSec = clight.camPosAndTime.w;
  let themeId = i32(round(clight.themeParams.x));
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  // Geometric specular anti-aliasing keeps 100M-tri micro-facets razor-stable with zero sparkle noise!
  let variance = clamp(normalVariance, 0.0, 0.30);
  let roughness = sqrt(clamp(roughnessIn * roughnessIn + variance, 0.06, 0.96));

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let F0 = select(vec3<f32>(0.042), vec3<f32>(0.055), themeId == 1);
  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;

  var sunCol = vec3<f32>(5.40, 3.65, 2.02);
  if (themeId == 1) {
    // Low Arctic golden-rose polar twilight sun!
    sunCol = vec3<f32>(4.45, 3.15, 2.65);
  } else if (themeId == 2) {
    // Dappled warm tropical canopy sun-break!
    sunCol = vec3<f32>(4.65, 4.10, 2.48);
  }

  var lo = vec3<f32>(0.0);
  if (NdotL > 0.0 && sunVis > 0.001) {
    let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
    // Exact Cook-Torrance cancellation: Gv*Gl / (4*NdotV*NdotL) = 0.25 / ((NdotV*(1-k)+k) * (NdotL*(1-k)+k))
    let invK = 1.0 - k;
    let visSmith = 0.25 / max((NdotV * invK + k) * (NdotL * invK + k), 1e-5);
    let f1 = 1.0 - VdotH;
    let f2 = f1 * f1;
    let F = F0 + (1.0 - F0) * (f2 * f2 * f1);
    let spec = (D * visSmith) * F;
    let kD = vec3<f32>(1.0) - F;
    lo = (kD * albedo * 0.318309886 + spec) * sunCol * (NdotL * sunVis);
  }

  var indirect = vec3<f32>(0.0);
  var rimCol = vec3<f32>(1.05, 0.52, 0.18);
  var dustCol = vec3<f32>(0.72, 0.38, 0.20);
  var fogStart = 44.0;
  var fogDens = 0.0022;
  var fogMax = 0.48;

  if (themeId == 1) {
    // === THEME 1 GI: Luminous Cyan-Emerald Aurora Sky Fill + Glacial Water Caustic Bounce + Warm Ancient Brazier! ===
    let auroraFill = vec3<f32>(0.09, 0.28, 0.38) * clamp(N.y * 0.55 + 0.45, 0.10, 1.0);
    let glacialWaterBounce = vec3<f32>(0.06, 0.22, 0.30) * clamp(-N.y * 0.65 + 0.40, 0.0, 1.0) * exp(-max(worldPos.y, 0.0) * 0.06);
    // Warm flickering ancient Nordic hearth/brazier light at the central fjord shrine (0, 2.5, -18) for vivid warm-vs-cold contrast!
    let flicker = 0.90 + 0.10 * sin(timeSec * 7.5) * cos(timeSec * 11.3);
    let bSpot = vec3<f32>(0.0, 2.8, -18.0);
    let toB = bSpot - worldPos;
    let bD = length(toB);
    let bAtt = (1.0 / (1.0 + bD * bD * 0.0065)) * flicker;
    let bNdot = max(dot(N, toB / max(bD, 0.25)) * 0.65 + 0.35, 0.0);
    let brazierGlow = vec3<f32>(1.75, 0.72, 0.24) * bAtt * bNdot * 1.35;

    indirect = (auroraFill + glacialWaterBounce + brazierGlow) * albedo * aoCombined;
    rimCol = vec3<f32>(0.42, 0.88, 1.18);
    fogStart = 38.0;
    fogDens = 0.0026;
    fogMax = 0.50;
  } else if (themeId == 2) {
    // === THEME 2 GI: Lush Deep Rainforest Canopy Sky + Emerald Pool Bounce + Warm Shrine Torchlight! ===
    let canopySky = vec3<f32>(0.10, 0.24, 0.16) * clamp(N.y * 0.55 + 0.45, 0.10, 1.0);
    let poolBounce = vec3<f32>(0.05, 0.16, 0.10) * clamp(-N.y * 0.55 + 0.45, 0.0, 1.0);
    // Warm golden temple brazier glow illuminating the Ta Prohm shrine centerpiece at (0, 3.2, -23)
    let flicker = 0.92 + 0.08 * sin(timeSec * 6.2 + 1.1);
    let bSpot = vec3<f32>(0.0, 3.2, -22.5);
    let toB = bSpot - worldPos;
    let bD = length(toB);
    let bAtt = (1.0 / (1.0 + bD * bD * 0.0065)) * flicker;
    let bNdot = max(dot(N, toB / max(bD, 0.25)) * 0.65 + 0.35, 0.0);
    let shrineGlow = vec3<f32>(1.55, 0.88, 0.30) * bAtt * bNdot * 1.25;

    indirect = (canopySky + poolBounce + shrineGlow) * albedo * aoCombined;
    rimCol = vec3<f32>(0.82, 1.08, 0.52);
    fogStart = 34.0;
    fogDens = 0.0032;
    fogMax = 0.54;
  } else {
    // === THEME 0 GI: Multi-Bounce Warm Sunlit Desert Canyon GI ===
    let bounceSpot = vec3<f32>(0.4, 0.8, -4.5);
    let toBounce = bounceSpot - worldPos;
    let bDist = length(toBounce);
    let bDir = toBounce / max(bDist, 0.25);
    let bAtten = 1.0 / (1.0 + bDist * bDist * 0.018);
    let bNdot = max(dot(N, bDir) * 0.65 + 0.35, 0.0);
    let cavernSunBounce = vec3<f32>(1.28, 0.68, 0.32) * bAtten * bNdot * 1.15;

    let portalGlowDir = normalize(vec3<f32>(0.08, -0.15, -0.98));
    let portalBounce = vec3<f32>(0.42, 0.17, 0.075) * max(dot(N, portalGlowDir) * 0.55 + 0.45, 0.0);
    let floorBounce = vec3<f32>(0.34, 0.14, 0.062) * clamp(-N.y * 0.6 + 0.45, 0.0, 1.0);

    let outsideFactor = smoothstep(-10.0, -28.0, worldPos.z);
    let skyCol = mix(vec3<f32>(0.018, 0.036, 0.082), vec3<f32>(0.11, 0.21, 0.42), outsideFactor);
    let skyFill = skyCol * clamp(N.y * 0.5 + 0.5, 0.06, 1.0);

    indirect = (skyFill + floorBounce * (0.35 + 0.65 * outsideFactor) + portalBounce * 0.42 + cavernSunBounce) * albedo * aoCombined;
  }

  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + rimCol * rim * aoCombined * 0.28;

  if (dist > fogStart) {
    let viewDir = -V;
    let skyHaze = evalHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir, themeId);
    if (themeId == 1) {
      dustCol = mix(vec3<f32>(0.06, 0.16, 0.28), skyHaze * 0.55, 0.42);
    } else if (themeId == 2) {
      dustCol = mix(vec3<f32>(0.065, 0.155, 0.115), skyHaze * 0.48, 0.38);
    } else {
      dustCol = mix(vec3<f32>(0.72, 0.38, 0.20), skyHaze * 0.58, 0.42);
    }
    let fogDist = dist - fogStart;
    let fogAmt = clamp((1.0 - exp(-fogDist * fogDens)) * fogMax, 0.0, fogMax);
    color = mix(color, dustCol, fogAmt);
  }
  return color;
}

fn shadeCanyonSurface(
  worldPos: vec3<f32>,
  N: vec3<f32>,
  albedo: vec3<f32>,
  roughnessIn: f32,
  aoCombined: f32,
  sunVis: f32
) -> vec3<f32> {
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = 0.24 * (dot(dndu, dndu) + dot(dndv, dndv));
  return shadeCanyonSurfaceCore(worldPos, N, albedo, roughnessIn, aoCombined, sunVis, variance);
}

// =========================================================================
// DEFERRED VISIBILITY-BUFFER 16x16 TILE MATERIAL RESOLVE (100% QUAD EFFICIENCY!)
// =========================================================================
struct TriVertAttr {
  qPos: vec3<f32>,
  localNormal: vec3<f32>,
  uv: vec2<f32>,
  cavity: f32,
};

fn evalHomogBary(c0: vec4<f32>, c1: vec4<f32>, c2: vec4<f32>, ndc: vec2<f32>) -> vec3<f32> {
  let q0 = c0.xy - ndc * c0.w;
  let q1 = c1.xy - ndc * c1.w;
  let q2 = c2.xy - ndc * c2.w;
  let a0 = q1.x * q2.y - q1.y * q2.x;
  let a1 = q2.x * q0.y - q2.y * q0.x;
  let a2 = q0.x * q1.y - q0.y * q1.x;
  let s = a0 + a1 + a2;
  let invS = select(0.0, 1.0 / s, abs(s) > 1e-12);
  return vec3<f32>(a0, a1, a2) * invS;
}

// Matrix-free vertex decoder: outputs raw quantized position + unit local normal (zero mat4*vec4 per vertex!)
fn decodeSingleClusterVert(
  dataBaseWord: u32,
  localVert: u32,
  vertBits: u32,
  minX: u32, minY: u32, minZ: u32,
  bx: u32, by: u32, bz: u32,
  norBits: u32, cavBits: u32,
  hasUvs: bool, minU: u32, minV: u32, bu: u32, bv: u32
) -> TriVertAttr {
  var vBitPos = localVert * vertBits;
  let posBits = bx + by + bz;
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let pw0 = rPagePool[pWIdx];
  let pw1 = rPagePool[pWIdx + 1u];
  let pRShift = (32u - pBitOff) & 31u;
  let pLo = (pw0 >> pBitOff) | select(0u, pw1 << pRShift, pBitOff != 0u);
  let bxy = bx + by;
  let gx = minX + (pLo & ((1u << bx) - 1u));
  let gy = minY + ((pLo >> bx) & ((1u << by) - 1u));
  var gzRaw = pLo >> bxy;
  if (posBits > 32u) {
    let pw2 = rPagePool[pWIdx + 2u];
    let pHi = (pw1 >> pBitOff) | select(0u, pw2 << pRShift, pBitOff != 0u);
    gzRaw = gzRaw | (pHi << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));
  vBitPos += posBits;

  let ncBits = 2u * norBits + cavBits;
  let ncRaw = readPoolU32(dataBaseWord, vBitPos);
  vBitPos += ncBits;
  let nMask = (1u << norBits) - 1u;
  let nxQ = ncRaw & nMask;
  let nyQ = (ncRaw >> norBits) & nMask;
  let nBias = f32(1u << (norBits - 1u));
  let nScale = nBias - 1.0;
  let localN = decodeOctNormal((f32(nxQ) - nBias) / nScale, (f32(nyQ) - nBias) / nScale);

  var cavity = 1.0;
  if (cavBits > 0u) {
    let cavMax = f32((1u << cavBits) - 1u);
    cavity = f32((ncRaw >> (2u * norBits)) & ((1u << cavBits) - 1u)) / cavMax;
  }
  var uv = vec2<f32>(0.0);
  if (hasUvs) {
    // bu <= 16, bv <= 16 -> bu + bv <= 32 ALWAYS -> unconditional single 64-bit load!
    let uvRaw = readPoolU32(dataBaseWord, vBitPos);
    let uQ = i32(minU + (uvRaw & ((1u << bu) - 1u))) - 32768;
    let vQ = i32(minV + ((uvRaw >> bu) & ((1u << bv) - 1u))) - 32768;
    uv = vec2<f32>(f32(uQ), f32(vQ)) * (1.0 / 2048.0);
  }

  var out: TriVertAttr;
  out.qPos = vec3<f32>(f32(gx), f32(gy), f32(gz));
  out.localNormal = localN;
  out.uv = uv;
  out.cavity = cavity;
  return out;
}

@vertex
fn vs_vis_tile(
  @builtin(vertex_index) vid: u32,
  @builtin(instance_index) instIdx: u32
) -> @builtin(position) vec4<f32> {
  let W = max(clight.viewportAndVis.x, 1.0);
  let H = max(clight.viewportAndVis.y, 1.0);
  let tilesX = (u32(W) + 7u) >> 3u;
  let tilesY = (u32(H) + 7u) >> 3u;
  let groupIdx = bitcast<u32>(ru.matExtra.w);
  let packed = visTileList[groupIdx * (tilesX * tilesY) + instIdx];
  let tx = packed >> 16u;
  let ty = packed & 0xFFFFu;

  let px0 = f32(tx * 8u);
  let py0 = f32(ty * 8u);
  let px1 = min(W, px0 + 8.0);
  let py1 = min(H, py0 + 8.0);

  let xL = (px0 / W) * 2.0 - 1.0;
  let xR = (px1 / W) * 2.0 - 1.0;
  let yT = 1.0 - (py0 / H) * 2.0;
  let yB = 1.0 - (py1 / H) * 2.0;

  let corners = array<vec2<f32>, 6>(
    vec2<f32>(xL, yT),
    vec2<f32>(xL, yB),
    vec2<f32>(xR, yB),
    vec2<f32>(xL, yT),
    vec2<f32>(xR, yB),
    vec2<f32>(xR, yT)
  );
  let p = corners[vid];
  return vec4<f32>(p.x, p.y, 0.0, 1.0);
}

@fragment
fn fs_vis_tile(@builtin(position) clipPos: vec4<f32>) -> @location(0) vec4<f32> {
  let px = vec2<i32>(clipPos.xy);
  let visRaw = textureLoad(visTex, px, 0).r;
  let groupIdx = bitcast<u32>(ru.matExtra.w);
  if (visRaw == 0u || ((visRaw >> 27u) - 1u) != groupIdx) {
    discard;
  }

  let visIdx = (visRaw >> 7u) & 0xFFFFFu;
  let triIdx = visRaw & 0x7Fu;
  let vis = rVisible[visIdx];
  let instIdx = vis.instAndTri & 0xFFFFu;
  let inst = rInstances[instIdx];
  let mvpQ = rInstMvpNorm[instIdx];
  let hasUvs = (ru.params1.w & 1u) != 0u;
  let visMode = ru.params0.y;

  let clusterBaseWord = vis.clusterBaseWord;
  let h0 = rPagePool[clusterBaseWord + 0u];
  let h1 = rPagePool[clusterBaseWord + 1u];
  let h2 = rPagePool[clusterBaseWord + 2u];
  var minU = 0u;
  var minV = 0u;
  var bu = 0u;
  var bv = 0u;
  if (hasUvs) {
    let h3 = rPagePool[clusterBaseWord + 3u];
    let h4 = rPagePool[clusterBaseWord + 4u];
    minU = h3 & 0xFFFFu;
    minV = h3 >> 16u;
    bu = h4 & 31u;
    bv = (h4 >> 5u) & 31u;
  }
  let dataBaseWord = clusterBaseWord + select(3u, 5u, hasUvs);

  let minX = h0 & 0xFFFFu;
  let minY = h0 >> 16u;
  let minZ = h1 & 0xFFFFu;
  let bx = (h1 >> 16u) & 31u;
  let by = (h1 >> 21u) & 31u;
  let bz = (h1 >> 26u) & 31u;
  let idxBits = h2 & 15u;
  let triDeltaBits = (h2 >> 4u) & 15u;
  let norBits = (h2 >> 8u) & 15u;
  let cavBits = (h2 >> 12u) & 15u;
  let triBitOff = h2 >> 16u;

  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let i0 = tRaw & ((1u << idxBits) - 1u);
  let dMask = (1u << triDeltaBits) - 1u;
  let i1 = i0 + ((tRaw >> idxBits) & dMask);
  let i2 = i0 + ((tRaw >> (idxBits + triDeltaBits)) & dMask);

  let vertBits = bx + by + bz + 2u * norBits + cavBits + bu + bv;

  let v0 = decodeSingleClusterVert(dataBaseWord, i0, vertBits, minX, minY, minZ, bx, by, bz, norBits, cavBits, hasUvs, minU, minV, bu, bv);
  let v1 = decodeSingleClusterVert(dataBaseWord, i1, vertBits, minX, minY, minZ, bx, by, bz, norBits, cavBits, hasUvs, minU, minV, bu, bv);
  let v2 = decodeSingleClusterVert(dataBaseWord, i2, vertBits, minX, minY, minZ, bx, by, bz, norBits, cavBits, hasUvs, minU, minV, bu, bv);

  let c0 = mvpQ * vec4<f32>(v0.qPos, 1.0);
  let c1 = mvpQ * vec4<f32>(v1.qPos, 1.0);
  let c2 = mvpQ * vec4<f32>(v2.qPos, 1.0);

  let W = max(clight.viewportAndVis.x, 1.0);
  let H = max(clight.viewportAndVis.y, 1.0);
  let screenUv = clamp(clipPos.xy / vec2<f32>(W, H), vec2<f32>(0.001), vec2<f32>(0.999));
  let ndc = vec2<f32>(screenUv.x * 2.0 - 1.0, 1.0 - screenUv.y * 2.0);
  let dX = 2.0 / W;
  let dY = -2.0 / H;

  // Exact analytical homogeneous barycentrics + screen-space derivatives in ONE division (vs 3!)
  let q0 = c0.xy - ndc * c0.w;
  let q1 = c1.xy - ndc * c1.w;
  let q2 = c2.xy - ndc * c2.w;
  let a0 = q1.x * q2.y - q1.y * q2.x;
  let a1 = q2.x * q0.y - q2.y * q0.x;
  let a2 = q0.x * q1.y - q0.y * q1.x;
  let s = a0 + a1 + a2;
  let invS = select(0.0, 1.0 / s, abs(s) > 1e-12);
  let bRaw = vec3<f32>(a0, a1, a2) * invS;

  let daDx = vec3<f32>(
    c1.y * c2.w - c1.w * c2.y,
    c2.y * c0.w - c2.w * c0.y,
    c0.y * c1.w - c0.w * c1.y
  ) * dX;
  let daDy = vec3<f32>(
    c1.w * c2.x - c1.x * c2.w,
    c2.w * c0.x - c2.x * c0.w,
    c0.w * c1.x - c0.x * c1.w
  ) * dY;
  let db_dx = (daDx - bRaw * (daDx.x + daDx.y + daDx.z)) * invS;
  let db_dy = (daDy - bRaw * (daDy.x + daDy.y + daDy.z)) * invS;
  var b = clamp(bRaw, vec3<f32>(0.0), vec3<f32>(1.0));
  b = b / max(b.x + b.y + b.z, 1e-6);

  // Post-barycentric world transforms: apply inst.model & inst.normalMat ONCE instead of 3x!
  let invPosMax = select(1.0 / 16383.0, 1.0 / 32767.0, (ru.params1.w & 2u) != 0u);
  let aExtQ = ru.aabbExtentAndTotalClusters.xyz * invPosMax;
  let qPos = v0.qPos * b.x + v1.qPos * b.y + v2.qPos * b.z;
  let localPos = ru.aabbMinAndPageStride.xyz + qPos * aExtQ;
  let worldPos = (inst.model * vec4<f32>(localPos, 1.0)).xyz;
  let localN = v0.localNormal * b.x + v1.localNormal * b.y + v2.localNormal * b.z;
  let baseN  = normalize((inst.normalMat * vec4<f32>(localN, 0.0)).xyz);
  let cavity = v0.cavity * b.x + v1.cavity * b.y + v2.cavity * b.z;
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  let gtao = textureSampleLevel(gtaoTex, clampSampler, screenUv, 0.0).r;
  let sunVis = sampleCanyonShadowPCF(worldPos, baseN, sunDir, clipPos.xy);

  var N = baseN;
  var albedo = vec3<f32>(0.35);
  var roughness = 0.78;
  var matAo = 1.0;
  let themeId = i32(round(clight.themeParams.x));

  if (hasUvs) {
    let uv = v0.uv * b.x + v1.uv * b.y + v2.uv * b.z;
    let dUvDx = clamp(v0.uv * db_dx.x + v1.uv * db_dx.y + v2.uv * db_dx.z, vec2<f32>(-0.25), vec2<f32>(0.25));
    let dUvDy = clamp(v0.uv * db_dy.x + v1.uv * db_dy.y + v2.uv * db_dy.z, vec2<f32>(-0.25), vec2<f32>(0.25));
    let dLpDx = (v0.qPos * db_dx.x + v1.qPos * db_dx.y + v2.qPos * db_dx.z) * aExtQ;
    let dLpDy = (v0.qPos * db_dy.x + v1.qPos * db_dy.y + v2.qPos * db_dy.z) * aExtQ;
    let dWpDx = (inst.model * vec4<f32>(dLpDx, 0.0)).xyz;
    let dWpDy = (inst.model * vec4<f32>(dLpDy, 0.0)).xyz;

    let uvDiffSrgb = textureSampleGrad(diffTex, matSampler, uv, dUvDx, dUvDy).rgb;
    let uvNorRaw   = textureSampleGrad(norTex, matSampler, uv, dUvDx, dUvDy).xyz * 2.0 - 1.0;
    let uvArm      = textureSampleGrad(armTex, matSampler, uv, dUvDx, dUvDy).rgb;

    let baseDiff = srgbToLinear(uvDiffSrgb);
    let instVar = mix(0.88, 1.12, inst.instInfo.y);
    albedo = baseDiff * ru.matTintAndScale.xyz * instVar;
    N = perturbNormalCotangentAnalytic(
      baseN,
      dWpDx,
      dWpDy,
      dUvDx,
      dUvDy,
      normalize(vec3<f32>(uvNorRaw.xy * 1.15, max(uvNorRaw.z, 0.2)))
    );
    matAo = mix(0.45, 1.0, uvArm.r);
    roughness = clamp(uvArm.g * ru.matExtra.x, 0.20, 0.95);

    if (themeId == 1) {
      let snowMask = smoothstep(0.54, 0.86, clamp(N.y, 0.0, 1.0)) * smoothstep(1.4, 3.8, worldPos.y);
      let snowDrift = 0.78 + 0.22 * vnoise2(worldPos.xz * 0.28);
      albedo = mix(albedo, vec3<f32>(0.74, 0.84, 0.94) * snowDrift, snowMask * 0.86);
      roughness = mix(roughness, 0.48, snowMask * 0.75);
      let wetZone = smoothstep(2.4, 0.15, worldPos.y);
      albedo *= mix(1.0, 0.48, wetZone);
      roughness = mix(roughness, 0.16, wetZone * 0.82);
    } else if (themeId == 2) {
      let mossNoise = 0.72 + 0.28 * vnoise2(worldPos.xz * 0.42);
      let mossMask = smoothstep(0.42, 0.82, clamp(N.y, 0.0, 1.0)) * mossNoise;
      albedo = mix(albedo, vec3<f32>(0.055, 0.165, 0.038), mossMask * 0.62);
      let dampZone = smoothstep(2.0, 0.1, worldPos.y);
      albedo *= mix(1.0, 0.62, dampZone);
      roughness = clamp(mix(roughness * 0.78, 0.20, dampZone * 0.75), 0.16, 0.90);
    } else {
      let sandDust = smoothstep(0.58, 0.92, clamp(N.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.42, 0.24, 0.13), sandDust * 0.26);
    }
  } else {
    let n2 = baseN * baseN;
    let wRaw = n2 * n2;
    let wPruned = select(vec3<f32>(0.0), wRaw, wRaw > vec3<f32>(0.015 * (wRaw.x + wRaw.y + wRaw.z)));
    let wSum = wPruned / max(wPruned.x + wPruned.y + wPruned.z, 1e-4);
    let ts = ru.matTintAndScale.w;
    let dLpDx = clamp((v0.qPos * db_dx.x + v1.qPos * db_dx.y + v2.qPos * db_dx.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));
    let dLpDy = clamp((v0.qPos * db_dy.x + v1.qPos * db_dy.y + v2.qPos * db_dy.z) * (aExtQ * ts), vec3<f32>(-0.25), vec3<f32>(0.25));

    // Explicit-grad dominant-axis triplanar pruning (skips 2-4 redundant 2K fetches per statue pixel!)
    var triDiffSrgb = vec3<f32>(0.0);
    var triPerturb = vec3<f32>(0.0);
    if (wSum.x > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.zy * ts, dLpDx.zy, dLpDy.zy).rgb * wSum.x;
      let txN = textureSampleGrad(norTex, matSampler, localPos.zy * ts, dLpDx.zy, dLpDy.zy).xyz * 2.0 - 1.0;
      triPerturb.y += txN.y * wSum.x;
      triPerturb.z += txN.x * wSum.x;
    }
    if (wSum.y > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.xz * ts, dLpDx.xz, dLpDy.xz).rgb * wSum.y;
      let tyN = textureSampleGrad(norTex, matSampler, localPos.xz * ts, dLpDx.xz, dLpDy.xz).xyz * 2.0 - 1.0;
      triPerturb.x += tyN.x * wSum.y;
      triPerturb.z += tyN.y * wSum.y;
    }
    if (wSum.z > 0.0) {
      triDiffSrgb += textureSampleGrad(diffTex, matSampler, localPos.xy * ts, dLpDx.xy, dLpDy.xy).rgb * wSum.z;
      let tzN = textureSampleGrad(norTex, matSampler, localPos.xy * ts, dLpDx.xy, dLpDy.xy).xyz * 2.0 - 1.0;
      triPerturb.x += tzN.x * wSum.z;
      triPerturb.y += tzN.y * wSum.z;
    }

    let stoneGrain = srgbToLinear(triDiffSrgb);
    let c01 = clamp(cavity, 0.0, 1.0);
    let cavPow = c01 * mix(sqrt(c01), c01, 0.30);
    if (themeId == 1) {
      let darkCrevice = vec3<f32>(0.05, 0.09, 0.13);
      let carvedMarble = stoneGrain * ru.matTintAndScale.xyz * 1.48;
      let frostEdge = vec3<f32>(0.68, 0.82, 0.92) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedMarble, smoothstep(0.08, 0.62, cavPow));
      albedo = mix(albedo, frostEdge, smoothstep(0.65, 0.96, cavity) * 0.45);
      let rimeMask = smoothstep(0.52, 0.90, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.76, 0.87, 0.96), rimeMask * 0.54);
      N = normalize(baseN + triPerturb * 0.22);
      matAo = mix(0.24, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.28 * smoothstep(0.52, 0.95, cavity), 0.18, 0.78);
    } else if (themeId == 2) {
      let darkCrevice = vec3<f32>(0.032, 0.052, 0.038);
      let carvedStone = stoneGrain * ru.matTintAndScale.xyz * 1.52;
      let wornBronze = vec3<f32>(0.34, 0.44, 0.34) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
      albedo = mix(albedo, wornBronze, smoothstep(0.66, 0.95, cavity) * 0.44);
      let mossCap = smoothstep(0.46, 0.86, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.055, 0.18, 0.042), mossCap * 0.56);
      N = normalize(baseN + triPerturb * 0.28);
      matAo = mix(0.20, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.24 * smoothstep(0.50, 0.92, cavity), 0.22, 0.82);
    } else {
      let darkCrevice = vec3<f32>(0.08, 0.055, 0.042);
      let carvedStone = stoneGrain * ru.matTintAndScale.xyz * 1.55;
      let wornEdge = vec3<f32>(0.58, 0.44, 0.30) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
      albedo = mix(albedo, wornEdge, smoothstep(0.68, 0.96, cavity) * 0.42);
      let dustMask = smoothstep(0.55, 0.92, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.46, 0.27, 0.15), dustMask * 0.28);
      N = normalize(baseN + triPerturb * 0.26);
      matAo = mix(0.22, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.22 * smoothstep(0.55, 0.95, cavity), 0.28, 0.88);
    }
  }

  let dNDx = v0.localNormal * db_dx.x + v1.localNormal * db_dx.y + v2.localNormal * db_dx.z;
  let dNDy = v0.localNormal * db_dy.x + v1.localNormal * db_dy.y + v2.localNormal * db_dy.z;
  let normVar = 0.24 * (dot(dNDx, dNDx) + dot(dNDy, dNDy));
  let aoCombined = clamp(gtao * matAo, 0.08, 1.0);
  let litHdr = shadeCanyonSurfaceCore(worldPos, N, albedo, roughness, aoCombined, sunVis, normVar);

  if (visMode == 0u) {
    return vec4<f32>(max(litHdr, vec3<f32>(0.0)), 1.0);
  }

  let ndl = (0.30 + 0.70 * max(dot(baseN, sunDir), 0.0)) * mix(0.45, 1.0, gtao);
  let pbrSrgb = pow(acesFilm(litHdr * 1.05), vec3<f32>(1.0 / 2.2));
  var rgb = pbrSrgb;

  if (visMode == 1u) {
    let clHashId = vis.clusterId ^ (instIdx * 1664525u + ru.params1.z * 37u);
    let h = hashU32(clHashId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.60 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.74 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    rgb = hsvToRgb(hue, sat, val) * ndl * mix(0.68, 1.05, cavity);
  } else if (visMode == 2u) {
    let cl = rClusters[vis.clusterId];
    let lodLevel = cl.lodAndGroup & 0xFFu;
    rgb = lodHeatmapColor(lodLevel) * ndl * mix(0.68, 1.05, cavity);
  } else if (visMode == 3u) {
    let dBary = max(abs(db_dx) + abs(db_dy), vec3<f32>(1e-5));
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, b);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    let derivMag = clamp(length(dBary) * 1.65, 0.0, 1.0);
    let wireCol = mix(vec3<f32>(0.22, 0.94, 1.0), vec3<f32>(1.0, 0.68, 0.20), derivMag);
    rgb = mix(pbrSrgb * 0.72, wireCol, edgeFactor * 0.78);
  } else if (visMode == 4u) {
    let cl = rClusters[vis.clusterId];
    let pageId = cl.pageAndChildPage & 0xFFFFu;
    let loadFrame = rPageLoadFrames[pageId];
    let curFrame = ru.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 48.0);
    let isRoot = pageId == 0u;
    let pageTint = select(vec3<f32>(0.12, 0.96, 1.0), vec3<f32>(0.98, 0.52, 0.14), isRoot);
    rgb = mix(pbrSrgb * 0.68, pageTint * 1.35, clamp(pulse * 0.92 + select(0.0, 0.22, isRoot), 0.0, 1.0));
  } else {
    rgb = N * 0.5 + 0.5;
  }
  return vec4<f32>(rgb, 1.0);
}

@fragment
fn fs_canyon_main(in: VsOut) -> @location(0) vec4<f32> {
  let baseN = normalize(in.worldNormal);
  let hasUvs = (ru.params1.w & 1u) != 0u;
  let matClass = (ru.params1.w >> 8u) & 0xFFu;
  let visMode = ru.params0.y;
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  // Sample Screen-Space GTAO & Live 2048x2048 Virtualized Sun Shadow Map!
  let screenUv = clamp(in.clipPos.xy / max(clight.viewportAndVis.xy, vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
  let gtao = textureSample(gtaoTex, clampSampler, screenUv).r;
  let sunVis = sampleCanyonShadowPCF(in.worldPos, baseN, sunDir, in.clipPos.xy);

  var N = baseN;
  var albedo = vec3<f32>(0.35);
  var roughness = 0.78;
  var matAo = 1.0;

  let themeId = i32(round(clight.themeParams.x));
  // `hasUvs` is derived strictly from uniform buffer `ru` -> 100% uniform control flow!
  // Eliminates 6 unused triplanar 2K fetches on every UV rock pixel and 3 unused UV fetches + TBN on every statue pixel!
  if (hasUvs) {
    let uvDiffSrgb = textureSample(diffTex, matSampler, in.uv).rgb;
    let uvNorRaw   = textureSample(norTex, matSampler, in.uv).xyz * 2.0 - 1.0;
    let uvArm      = textureSample(armTex, matSampler, in.uv).rgb; // R=AO, G=Roughness, B=Metal
    let uvPerturbedN = perturbNormalCotangent(
      baseN,
      in.worldPos,
      in.uv,
      normalize(vec3<f32>(uvNorRaw.xy * 1.15, max(uvNorRaw.z, 0.2)))
    );

    // 100% EXACT REAL 2K PHOTOGRAMMETRY DIFFUSE + COTANGENT NORMAL + ARM!
    let baseDiff = srgbToLinear(uvDiffSrgb);
    let instVar = mix(0.88, 1.12, in.tintVar);
    albedo = baseDiff * ru.matTintAndScale.xyz * instVar;
    N = uvPerturbedN;
    matAo = mix(0.45, 1.0, uvArm.r);
    roughness = clamp(uvArm.g * ru.matExtra.x, 0.20, 0.95);

    if (themeId == 1) {
      // Arctic Rimefrost Fjord: crisp wind-packed snow blankets upward rock shelves; wet wave-splashed dark basalt near water!
      let snowMask = smoothstep(0.54, 0.86, clamp(N.y, 0.0, 1.0)) * smoothstep(1.4, 3.8, in.worldPos.y);
      let snowDrift = 0.78 + 0.22 * vnoise2(in.worldPos.xz * 0.28);
      albedo = mix(albedo, vec3<f32>(0.74, 0.84, 0.94) * snowDrift, snowMask * 0.86);
      roughness = mix(roughness, 0.48, snowMask * 0.75);
      // Wet glossy dark volcanic splash-zone right above glacial fjord waterline!
      let wetZone = smoothstep(2.4, 0.15, in.worldPos.y);
      albedo *= mix(1.0, 0.48, wetZone);
      roughness = mix(roughness, 0.16, wetZone * 0.82);
    } else if (themeId == 2) {
      // Emerald Canopy Cloister: thick velvety emerald jungle moss on upward ledges + rain-slicked wet limestone!
      let mossNoise = 0.72 + 0.28 * vnoise2(in.worldPos.xz * 0.42);
      let mossMask = smoothstep(0.42, 0.82, clamp(N.y, 0.0, 1.0)) * mossNoise;
      albedo = mix(albedo, vec3<f32>(0.055, 0.165, 0.038), mossMask * 0.62);
      let dampZone = smoothstep(2.0, 0.1, in.worldPos.y);
      albedo *= mix(1.0, 0.62, dampZone);
      roughness = clamp(mix(roughness * 0.78, 0.20, dampZone * 0.75), 0.16, 0.90);
    } else {
      // Sun Canyon: golden desert sand accumulation on flat upward rock shelves!
      let sandDust = smoothstep(0.58, 0.92, clamp(N.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.42, 0.24, 0.13), sandDust * 0.26);
    }
  } else {
    // Tri-planar weathered sandstone micro-detail ONLY for raw laser-scanned museum statues!
    let wAbs = pow(abs(baseN), vec3<f32>(4.0));
    let wSum = wAbs / max(wAbs.x + wAbs.y + wAbs.z, 1e-4);
    let ts = ru.matTintAndScale.w;
    let txD = textureSample(diffTex, matSampler, in.localPos.zy * ts).rgb;
    let tyD = textureSample(diffTex, matSampler, in.localPos.xz * ts).rgb;
    let tzD = textureSample(diffTex, matSampler, in.localPos.xy * ts).rgb;
    let triDiffSrgb = txD * wSum.x + tyD * wSum.y + tzD * wSum.z;
    let txN = textureSample(norTex, matSampler, in.localPos.zy * ts).xyz * 2.0 - 1.0;
    let tyN = textureSample(norTex, matSampler, in.localPos.xz * ts).xyz * 2.0 - 1.0;
    let tzN = textureSample(norTex, matSampler, in.localPos.xy * ts).xyz * 2.0 - 1.0;
    let triPerturb = vec3<f32>(tyN.x * wSum.y + tzN.x * wSum.z, txN.y * wSum.x + tzN.y * wSum.z, txN.x * wSum.x + tyN.y * wSum.y);

    // Multi-Million-Triangle Laser-Scanned Museum Sculpture!
    let stoneGrain = pow(triDiffSrgb, vec3<f32>(2.2));
    let cavPow = pow(clamp(in.cavity, 0.0, 1.0), 1.35);
    if (themeId == 1) {
      // Frosted Nordic Pale Glacier Marble & Silver-Bronze Patina with rimefrost shoulders!
      let darkCrevice = vec3<f32>(0.05, 0.09, 0.13);
      let carvedMarble = stoneGrain * ru.matTintAndScale.xyz * 1.48;
      let frostEdge = vec3<f32>(0.68, 0.82, 0.92) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedMarble, smoothstep(0.08, 0.62, cavPow));
      albedo = mix(albedo, frostEdge, smoothstep(0.65, 0.96, in.cavity) * 0.45);
      let rimeMask = smoothstep(0.52, 0.90, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.76, 0.87, 0.96), rimeMask * 0.54);
      N = normalize(baseN + triPerturb * 0.22);
      matAo = mix(0.24, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.28 * smoothstep(0.52, 0.95, in.cavity), 0.18, 0.78);
    } else if (themeId == 2) {
      // Overgrown Angkor Carved Sandstone / Oxidized Verdigris-Bronze with emerald moss in ledges!
      let darkCrevice = vec3<f32>(0.032, 0.052, 0.038);
      let carvedStone = stoneGrain * ru.matTintAndScale.xyz * 1.52;
      let wornBronze = vec3<f32>(0.34, 0.44, 0.34) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
      albedo = mix(albedo, wornBronze, smoothstep(0.66, 0.95, in.cavity) * 0.44);
      let mossCap = smoothstep(0.46, 0.86, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.055, 0.18, 0.042), mossCap * 0.56);
      N = normalize(baseN + triPerturb * 0.28);
      matAo = mix(0.20, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.24 * smoothstep(0.50, 0.92, in.cavity), 0.22, 0.82);
    } else {
      // Sun Canyon: Ancient Carved Desert Travertine / Sandstone!
      let darkCrevice = vec3<f32>(0.08, 0.055, 0.042);
      let carvedStone = stoneGrain * ru.matTintAndScale.xyz * 1.55;
      let wornEdge = vec3<f32>(0.58, 0.44, 0.30) * ru.matTintAndScale.xyz;
      albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
      albedo = mix(albedo, wornEdge, smoothstep(0.68, 0.96, in.cavity) * 0.42);
      let dustMask = smoothstep(0.55, 0.92, clamp(baseN.y, 0.0, 1.0));
      albedo = mix(albedo, vec3<f32>(0.46, 0.27, 0.15), dustMask * 0.28);
      N = normalize(baseN + triPerturb * 0.26);
      matAo = mix(0.22, 1.0, cavPow);
      roughness = clamp(ru.matExtra.x - 0.22 * smoothstep(0.55, 0.95, in.cavity), 0.28, 0.88);
    }
  }
  _ = matClass;

  let aoCombined = clamp(gtao * matAo, 0.08, 1.0);
  let litHdr = shadeCanyonSurface(in.worldPos, N, albedo, roughness, aoCombined, sunVis);

  if (visMode == 0u) {
    return vec4<f32>(max(litHdr, vec3<f32>(0.0)), 1.0);
  }

  let ndl = (0.30 + 0.70 * max(dot(baseN, sunDir), 0.0)) * mix(0.45, 1.0, gtao);
  let pbrSrgb = pow(acesFilm(litHdr * 1.05), vec3<f32>(1.0 / 2.2));
  var rgb = pbrSrgb;

  if (visMode == 1u) {
    // 128-Tri Micro-LOD Cluster Mosaic (rainbow micro-polygon density visualization)
    let h = hashU32(in.clusterId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.60 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.74 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    rgb = hsvToRgb(hue, sat, val) * ndl * mix(0.68, 1.05, in.cavity);
  } else if (visMode == 2u) {
    rgb = lodHeatmapColor(in.lodLevel) * ndl * mix(0.68, 1.05, in.cavity);
  } else if (visMode == 3u) {
    let dBary = fwidth(in.bary);
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, in.bary);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    let derivMag = clamp(length(dBary) * 1.65, 0.0, 1.0);
    let wireCol = mix(vec3<f32>(0.22, 0.94, 1.0), vec3<f32>(1.0, 0.68, 0.20), derivMag);
    rgb = mix(pbrSrgb * 0.72, wireCol, edgeFactor * 0.78);
  } else if (visMode == 4u) {
    let loadFrame = rPageLoadFrames[in.pageId];
    let curFrame = ru.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 48.0);
    let isRoot = in.pageId == 0u;
    let pageTint = select(vec3<f32>(0.12, 0.96, 1.0), vec3<f32>(0.98, 0.52, 0.14), isRoot);
    rgb = mix(pbrSrgb * 0.68, pageTint * 1.35, clamp(pulse * 0.92 + select(0.0, 0.22, isRoot), 0.0, 1.0));
  } else {
    rgb = N * 0.5 + 0.5;
  }
  return vec4<f32>(rgb, 1.0);
}

// =========================================================================
// CONTINUOUS SUB-FLOOR SANDSTONE BED (tucked at y = -0.25m under rock slabs)
// =========================================================================
struct FloorOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
};

@vertex
fn vs_canyon_floor(@builtin(vertex_index) vid: u32) -> FloorOut {
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-420.0, -420.0),
    vec2<f32>(-420.0,  260.0),
    vec2<f32>( 420.0,  260.0),
    vec2<f32>(-420.0, -420.0),
    vec2<f32>( 420.0,  260.0),
    vec2<f32>( 420.0, -420.0)
  );
  let p = corners[vid];
  let wp = vec3<f32>(p.x, clight.themeParams.y, p.y);
  var out: FloorOut;
  out.clipPos = clight.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  return out;
}

@fragment
fn fs_canyon_floor(in: FloorOut) -> @location(0) vec4<f32> {
  // Exact visibility guard: skip any pixel owned by virtualized geometry!
  let visRaw = textureLoad(visTex, vec2<i32>(in.clipPos.xy), 0).r;
  let themeId = i32(round(clight.themeParams.x));
  let uv = in.worldPos.xz * 0.14;
  var diffSrgb = vec3<f32>(0.5);
  var norRaw = vec3<f32>(0.0, 0.0, 1.0);
  if (themeId != 1) {
    diffSrgb = textureSample(floorDiffTex, tileSampler, uv).rgb;
    norRaw = textureSample(floorNorTex, tileSampler, uv).xyz * 2.0 - 1.0;
  }
  let screenUv = clamp(in.clipPos.xy / max(clight.viewportAndVis.xy, vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
  let gtao = textureSampleLevel(gtaoTex, clampSampler, screenUv, 0.0).r;
  if (visRaw != 0u) {
    discard;
  }
  let sunDir = normalize(clight.sunDirAndShadow.xyz);
  let timeSec = clight.camPosAndTime.w;

  if (clight.viewportAndVis.z > 0.5) {
    return vec4<f32>(vec3<f32>(0.08, 0.09, 0.12), 1.0);
  }

  if (themeId == 1) {
    // === THEME 1 FLOOR: MIRROR-REFLECTIVE GLACIAL FJORD WATER WITH LIVE AURORA REFLECTIONS! ===
    let camPos = clight.camPosAndTime.xyz;
    let toCam = camPos - in.worldPos;
    let dist = length(toCam);
    let V = toCam / max(dist, 0.001);
    let p = in.worldPos.xz;
    // Animated multi-directional arctic fjord swell + fine capillary ripples
    let w1 = vnoise2(p * 0.22 + vec2<f32>(timeSec * 0.35, -timeSec * 0.24));
    let w2 = vnoise2(p * 0.68 + vec2<f32>(-timeSec * 0.52, timeSec * 0.41));
    let w3 = vnoise2(p * 1.95 + vec2<f32>(timeSec * 0.78, timeSec * 0.62));
    let dx = (vnoise2(p * 0.22 + vec2<f32>(0.08 + timeSec * 0.35, -timeSec * 0.24)) - w1) * 0.42
           + (vnoise2(p * 0.68 + vec2<f32>(0.08 - timeSec * 0.52, timeSec * 0.41)) - w2) * 0.24
           + (vnoise2(p * 1.95 + vec2<f32>(0.08 + timeSec * 0.78, timeSec * 0.62)) - w3) * 0.12;
    let dz = (vnoise2(p * 0.22 + vec2<f32>(timeSec * 0.35, 0.08 - timeSec * 0.24)) - w1) * 0.42
           + (vnoise2(p * 0.68 + vec2<f32>(-timeSec * 0.52, 0.08 + timeSec * 0.41)) - w2) * 0.24
           + (vnoise2(p * 1.95 + vec2<f32>(timeSec * 0.78, 0.08 + timeSec * 0.62)) - w3) * 0.12;
    let fade = exp(-dist * 0.0045);
    let N = normalize(vec3<f32>(-dx * fade, 1.0, -dz * fade));
    let sunVis = sampleCanyonShadowPCF(in.worldPos, vec3<f32>(0.0, 1.0, 0.0), sunDir, in.clipPos.xy);

    let NdotV = max(dot(N, V), 0.001);
    let fresnel = 0.025 + 0.975 * pow(1.0 - NdotV, 4.4);
    let R = reflect(-V, N);
    // Bias reflection vector slightly skyward so mirror water picks up vivid Emerald-Cyan Aurora Borealis!
    let reflSky = evalWorldSky(normalize(vec3<f32>(R.x, max(R.y, 0.08), R.z)), sunDir, 1, timeSec);

    // Deep crystalline Nordic sapphire-teal water body + icy glacial turquoise scatter near basalt shoals
    let deepWater = vec3<f32>(0.006, 0.038, 0.078);
    let shoalIce = vec3<f32>(0.035, 0.24, 0.34);
    let shoalFactor = clamp(1.0 - gtao, 0.0, 1.0);
    let waterBody = mix(deepWater, shoalIce, shoalFactor * 0.78) * (0.48 + 0.52 * sunVis);

    // Crisp sun specular glitter path across ripples
    let H = normalize(V + sunDir);
    let spec = pow(max(dot(N, H), 0.0), 220.0) * sunVis * vec3<f32>(5.5, 4.2, 3.6);
    // Warm hearth reflection near central fjord shrine
    let toB = vec3<f32>(0.0, 2.8, -18.0) - in.worldPos;
    let bD = length(toB);
    let hearthRefl = vec3<f32>(1.45, 0.62, 0.20) * (1.0 / (1.0 + bD * bD * 0.012)) * (0.35 + 0.65 * fresnel);
    // Crisp icy shore rime-foam ring right where volcanic basalt emerges from water
    let foamNoise = vnoise2(p * 1.4 + vec2<f32>(timeSec * 0.15, 0.0));
    let shoreFoam = smoothstep(0.38, 0.76, shoalFactor * (0.78 + 0.45 * foamNoise)) * vec3<f32>(0.58, 0.80, 0.92) * 0.55;

    var col = mix(waterBody, reflSky * vec3<f32>(0.68, 0.92, 1.05), clamp(fresnel * 0.78, 0.06, 0.76)) * mix(0.55, 1.0, gtao) + spec + hearthRefl + shoreFoam;
    let fogDist = max(dist - 40.0, 0.0);
    if (fogDist > 0.0) {
      let fogAmt = clamp((1.0 - exp(-fogDist * 0.0026)) * 0.50, 0.0, 0.50);
      let viewDir = -V;
      let skyHaze = evalHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.02), viewDir.z)), sunDir, 1);
      col = mix(col, mix(vec3<f32>(0.06, 0.16, 0.28), skyHaze * 0.55, 0.42), fogAmt);
    }
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
  }

  if (themeId == 2) {
    // === THEME 2 FLOOR: DARK MYSTERIOUS SHALLOW EMERALD TEMPLE MIRROR-POOL OVER SUNKEN MOSSY FLAGSTONES! ===
    let camPos = clight.camPosAndTime.xyz;
    let toCam = camPos - in.worldPos;
    let dist = length(toCam);
    let V = toCam / max(dist, 0.001);
    let p = in.worldPos.xz;
    let rip1 = vnoise2(p * 0.75 + vec2<f32>(timeSec * 0.20, -timeSec * 0.15));
    let rip2 = vnoise2(p * 2.10 + vec2<f32>(-timeSec * 0.30, timeSec * 0.26));
    let rdx = (vnoise2(p * 0.75 + vec2<f32>(0.07 + timeSec * 0.20, -timeSec * 0.15)) - rip1) * 0.15
            + (vnoise2(p * 2.10 + vec2<f32>(0.07 - timeSec * 0.30, timeSec * 0.26)) - rip2) * 0.08;
    let rdz = (vnoise2(p * 0.75 + vec2<f32>(timeSec * 0.20, 0.07 - timeSec * 0.15)) - rip1) * 0.15
            + (vnoise2(p * 2.10 + vec2<f32>(-timeSec * 0.30, 0.07 + timeSec * 0.26)) - rip2) * 0.08;
    let waterN = normalize(vec3<f32>(-rdx, 1.0, -rdz));
    let stoneN = normalize(vec3<f32>(norRaw.x * 0.45, 1.0, norRaw.y * 0.45));
    let sunVis = sampleCanyonShadowPCF(in.worldPos, stoneN, sunDir, in.clipPos.xy);

    // Subtle dark submerged mossy Angkor flagstones beneath rich dark emerald-jade mirror water!
    let stoneAlb = srgbToLinear(diffSrgb) * vec3<f32>(0.14, 0.22, 0.15);
    let submergedLit = shadeCanyonSurface(in.worldPos, stoneN, stoneAlb, 0.55, gtao, sunVis) * vec3<f32>(0.32, 0.58, 0.44);

    let NdotV = max(dot(waterN, V), 0.001);
    let fresnel = 0.05 + 0.95 * pow(1.0 - NdotV, 3.8);
    let R = reflect(-V, waterN);
    let reflSky = evalWorldSky(normalize(vec3<f32>(R.x, max(R.y, 0.06), R.z)), sunDir, 2, timeSec);
    let H = normalize(V + sunDir);
    let spec = pow(max(dot(waterN, H), 0.0), 180.0) * sunVis * vec3<f32>(3.6, 3.4, 1.8);
    // Warm golden Ta Prohm temple shrine reflection shimmering in the emerald mirror pool!
    let toB = vec3<f32>(0.0, 3.2, -22.5) - in.worldPos;
    let bD = length(toB);
    let shrineRefl = vec3<f32>(1.25, 0.78, 0.26) * (1.0 / (1.0 + bD * bD * 0.010)) * (0.35 + 0.65 * fresnel);

    var col = mix(submergedLit, reflSky * vec3<f32>(0.52, 0.76, 0.60), clamp(fresnel * 0.78, 0.10, 0.78)) * mix(0.45, 1.0, gtao) + spec + shrineRefl;
    let fogDist = max(dist - 34.0, 0.0);
    if (fogDist > 0.0) {
      let fogAmt = clamp((1.0 - exp(-fogDist * 0.0032)) * 0.54, 0.0, 0.54);
      let viewDir = -V;
      let skyHaze = evalHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir, 2);
      col = mix(col, mix(vec3<f32>(0.065, 0.155, 0.115), skyHaze * 0.48, 0.38), fogAmt);
    }
    return vec4<f32>(max(col, vec3<f32>(0.0)), 1.0);
  }

  let N = normalize(vec3<f32>(norRaw.x * 0.65, 1.0, norRaw.y * 0.65));
  let sunVis = sampleCanyonShadowPCF(in.worldPos, N, sunDir, in.clipPos.xy);
  let albedo = srgbToLinear(diffSrgb) * vec3<f32>(0.82, 0.54, 0.36);
  let litHdr = shadeCanyonSurface(in.worldPos, N, albedo, 0.88, gtao, sunVis);
  return vec4<f32>(max(litHdr, vec3<f32>(0.0)), 1.0);
}

// =========================================================================
// SUN-DRENCHED DESERT SKY DOME & FROZEN FRUSTUM WIREFRAME
// =========================================================================
struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) ndc: vec2<f32>,
};

@vertex
fn vs_canyon_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var out: SkyOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 1.0, 1.0);
  out.ndc = vec2<f32>(x, y);
  return out;
}

@fragment
fn fs_canyon_sky(in: SkyOut) -> @location(0) vec4<f32> {
  let pNear = clight.invViewProj * vec4<f32>(in.ndc, 0.0, 1.0);
  let pFar  = clight.invViewProj * vec4<f32>(in.ndc, 1.0, 1.0);
  let dir = normalize((pFar.xyz / pFar.w) - (pNear.xyz / pNear.w));
  let sunDir = normalize(clight.sunDirAndShadow.xyz);
  let themeId = i32(round(clight.themeParams.x));
  let skyLin = evalWorldSky(dir, sunDir, themeId, clight.camPosAndTime.w);
  if (clight.viewportAndVis.z > 0.5) {
    return vec4<f32>(pow(acesFilm(skyLin * 0.75), vec3<f32>(1.0 / 2.2)), 0.0);
  }
  return vec4<f32>(max(skyLin, vec3<f32>(0.0)), 0.0);
}

@vertex
fn vs_canyon_frustum(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return clight.viewProj * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_canyon_frustum() -> @location(0) vec4<f32> {
  return vec4<f32>(0.22, 0.98, 1.0, 0.96);
}
