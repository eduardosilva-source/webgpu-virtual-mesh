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
};

struct CanyonLightUniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  shadowViewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,    // xyz = camPos, w = timeSec
  sunDirAndShadow: vec4<f32>,  // xyz = sunDir, w = invShadowSize (1/2048)
  viewportAndVis: vec4<f32>,   // x = width, y = height, z = visMode, w = hdrOutput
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
  instInfo: vec4<f32>, // x = maxScale, y = tintVar, z = pad, w = pad
};

struct VisibleInstCluster {
  clusterId: u32,
  pageSlot: u32,
  instIdx: u32,
  pad: u32,
};

struct CanyonControlBlock {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,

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

fn sphereInFrustum(sphere: vec4<f32>) -> bool {
  let r = sphere.w;
  for (var i = 0u; i < 6u; i = i + 1u) {
    let p = u.frustumPlanes[i];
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

fn isBackfaceCulledMat(worldSphere: vec4<f32>, conePacked: u32, inst: CanyonInstance, camPos: vec3<f32>) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.96) { return false; }
  let localAxis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let axis = normalize((inst.normalMat * vec4<f32>(localAxis, 0.0)).xyz);
  let toCenter = worldSphere.xyz - camPos;
  let dist = length(toCenter);
  return dot(toCenter, axis) >= (cutoff * dist + worldSphere.w);
}

fn isOccludedByHiZ(sphereIn: vec4<f32>) -> bool {
  let hizW0 = u.hizInfo.x;
  let hizH0 = u.hizInfo.y;
  let maxMip = u.hizInfo.z;
  if (hizW0 == 0u || hizH0 == 0u || u.hizInfo.w == 0u) {
    return false;
  }

  // Conservative 1.15x radius margin prevents any false disocclusion pops during motion!
  let r = sphereIn.w * 1.15;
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
  if (minNdcX < -0.98 || maxNdcX > 0.98 || minNdcY < -0.98 || maxNdcY > 0.98) {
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

  let d00 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y0)), i32(mip)).r;
  let d10 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y0)), i32(mip)).r;
  let d01 = textureLoad(cHizTex, vec2<i32>(i32(x0), i32(y1)), i32(mip)).r;
  let d11 = textureLoad(cHizTex, vec2<i32>(i32(x1), i32(y1)), i32(mip)).r;
  let maxOcclZ = max(max(d00, d10), max(d01, d11));
  return ndcZMin > (maxOcclZ + 0.00025);
}

@compute @workgroup_size(1)
fn reset_canyon_indirect() {
  ctrl.vertexCount = MAX_CLUSTER_VERTS_DRAW;
  atomicStore(&ctrl.instanceCount, 0u);
  ctrl.firstVertex = 0u;
  ctrl.firstInstance = 0u;

  atomicStore(&ctrl.visibleClusters, 0u);
  atomicStore(&ctrl.visibleTriangles, 0u);
  atomicStore(&ctrl.frustumCulled, 0u);
  atomicStore(&ctrl.backfaceCulled, 0u);
  atomicStore(&ctrl.fallbackClusters, 0u);
  atomicStore(&ctrl.requestedGroups, 0u);
  atomicStore(&ctrl.occludedCulled, 0u);
  atomicStore(&ctrl.pad1, 0u);
}

@compute @workgroup_size(64)
fn cull_canyon(@builtin(global_invocation_id) gid: vec3<u32>) {
  let totalClusters = u.params1.z;
  let instCount = u.params1.x;
  let totalWork = totalClusters * instCount;
  let tid = gid.x;
  if (tid >= totalWork) { return; }

  let instIdx = tid / totalClusters;
  let cid = tid - instIdx * totalClusters;

  let cl = clusters[cid];
  let pageId = cl.pageAndChildPage & 0xFFFFu;
  let slot = pageTable[pageId];
  if (slot == PAGE_NOT_RESIDENT) { return; }

  let ownGroupId = (cl.lodAndGroup >> 8u) & 0xFFFFFFu;
  if (!isGroupReady(ownGroupId)) { return; }

  let inst = instances[instIdx];
  let sc = inst.instInfo.x;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;
  let isShadow = u.matExtra.y > 0.5;

  let wParentSphere = transformSphereMat(cl.parentSphere, inst);
  let parentErr = select(cl.parentError * sc, cl.parentError, cl.parentError > 1e20);
  if (projectError(parentErr, wParentSphere, cullCamPos, projScale) <= errorThreshold) {
    return;
  }

  let wOwnSphere = transformSphereMat(cl.ownSphere, inst);
  let ownErr = select(cl.ownError * sc, -1.0, cl.ownError < 0.0);
  let ownErrPx = projectError(ownErr, wOwnSphere, cullCamPos, projScale);
  let wantsFiner = (cl.childGroupId != INVALID_GROUP) && (ownErrPx > errorThreshold);

  var isFallback = false;
  if (wantsFiner) {
    if (isGroupReady(cl.childGroupId)) {
      return;
    }
    isFallback = true;
  }

  let wCullSphere = transformSphereMat(cl.cullSphere, inst);
  let flags = u.params0.z;
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) {
    atomicAdd(&ctrl.frustumCulled, 1u);
    return;
  }
  if (!isShadow && (flags & 2u) != 0u && isBackfaceCulledMat(wCullSphere, cl.normalConePacked, inst, cullCamPos)) {
    atomicAdd(&ctrl.backfaceCulled, 1u);
    return;
  }
  if (!isShadow && (flags & 16u) != 0u && isOccludedByHiZ(wCullSphere)) {
    atomicAdd(&ctrl.occludedCulled, 1u);
    return;
  }

  // Only Main Camera pass updates LRU page usage & emits streaming requests
  if (!isShadow) {
    pageLastUsed[pageId] = u.params0.x;
    if (isFallback && cl.childGroupId != INVALID_GROUP) {
      let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
      let prev = atomicMax(&groupRequests[cl.childGroupId], prio);
      if (prev == 0u) {
        atomicAdd(&ctrl.requestedGroups, 1u);
      }
    }
  }

  let visIdx = atomicAdd(&ctrl.instanceCount, 1u);
  if (visIdx < u.params0.w) {
    visibleList[visIdx] = VisibleInstCluster(cid, slot, instIdx, 0u);
    let triCnt = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
    atomicAdd(&ctrl.visibleClusters, 1u);
    atomicAdd(&ctrl.visibleTriangles, triCnt);
    if (isFallback) {
      atomicAdd(&ctrl.fallbackClusters, 1u);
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

@group(1) @binding(0) var<uniform> clight: CanyonLightUniforms;
@group(1) @binding(1) var shadowMapTex: texture_depth_2d;
@group(1) @binding(2) var shadowCmpSampler: sampler_comparison;
@group(1) @binding(3) var gtaoTex: texture_2d<f32>;
@group(1) @binding(4) var clampSampler: sampler;
@group(1) @binding(5) var floorDiffTex: texture_2d<f32>;
@group(1) @binding(6) var floorNorTex: texture_2d<f32>;
@group(1) @binding(7) var tileSampler: sampler;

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
  if (n.z < 0.0) {
    let oldX = n.x;
    n.x = (1.0 - abs(n.y)) * select(-1.0, 1.0, oldX >= 0.0);
    n.y = (1.0 - abs(oldX)) * select(-1.0, 1.0, n.y >= 0.0);
  }
  return normalize(n);
}

fn pullClusterVertex(vertexIndex: u32, instanceIndex: u32) -> DecodedVert {
  var dv: DecodedVert;
  dv.valid = false;
  if (instanceIndex >= ru.params0.w) { return dv; }

  let vis = rVisible[instanceIndex];
  let cl = rClusters[vis.clusterId];
  let vertCount = cl.vertCountTriCnt & 0xFFFFu;
  let triCount = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
  let isWide = (cl.vertCountTriCnt & 0x80000000u) != 0u;
  let hasUvs = (ru.params1.w & 1u) != 0u;
  let uvStride = select(0u, 1u, hasUvs);

  let triIdx = vertexIndex / 3u;
  let corner = vertexIndex - triIdx * 3u;
  if (triIdx >= triCount) { return dv; }

  let pageStrideWords = bitcast<u32>(ru.aabbMinAndPageStride.w);
  let clusterBaseWord = vis.pageSlot * pageStrideWords + cl.clusterDataOff;

  let vertSectionWords = select(2u + vertCount * (2u + uvStride), vertCount * (3u + uvStride), isWide);
  let idxByte = triIdx * 3u + corner;
  let idxWord = rPagePool[clusterBaseWord + vertSectionWords + (idxByte >> 2u)];
  let localVert = (idxWord >> ((idxByte & 3u) * 8u)) & 0xFFu;

  var gx: u32;
  var gy: u32;
  var gz: u32;
  var localN: vec3<f32>;
  var cavity: f32;
  var uv = vec2<f32>(0.0);

  if (isWide) {
    let vBase = clusterBaseWord + localVert * (3u + uvStride);
    let w0 = rPagePool[vBase + 0u];
    let w1 = rPagePool[vBase + 1u];
    let w2 = rPagePool[vBase + 2u];
    gx = w0 & 0x3FFFFu;
    gy = (w0 >> 18u) | ((w1 & 0xFu) << 14u);
    gz = (w1 >> 4u) & 0x3FFFFu;
    let ox = (f32(w2 & 0xFFFu) - 2048.0) / 2047.0;
    let oy = (f32((w2 >> 12u) & 0xFFFu) - 2048.0) / 2047.0;
    localN = decodeOctNormal(ox, oy);
    cavity = f32((w2 >> 24u) & 0xFFu) / 255.0;
    if (hasUvs) {
      uv = unpack2x16float(rPagePool[vBase + 3u]);
    }
  } else {
    let h0 = rPagePool[clusterBaseWord + 0u];
    let h1 = rPagePool[clusterBaseWord + 1u];
    let ox0 = h0 & 0x3FFFFu;
    let oy0 = (h0 >> 18u) | ((h1 & 0xFu) << 14u);
    let oz0 = (h1 >> 4u) & 0x3FFFFu;
    let vBase = clusterBaseWord + 2u + localVert * (2u + uvStride);
    let w0 = rPagePool[vBase + 0u];
    let w1 = rPagePool[vBase + 1u];
    gx = ox0 + (w0 & 0xFFFu);
    gy = oy0 + ((w0 >> 12u) & 0xFFFu);
    gz = oz0 + ((w0 >> 24u) | ((w1 & 0xFu) << 8u));
    let ox = (f32((w1 >> 4u) & 0x3FFu) - 512.0) / 511.0;
    let oy = (f32((w1 >> 14u) & 0x3FFu) - 512.0) / 511.0;
    localN = decodeOctNormal(ox, oy);
    cavity = f32((w1 >> 24u) & 0xFFu) / 255.0;
    if (hasUvs) {
      uv = unpack2x16float(rPagePool[vBase + 2u]);
    }
  }

  let normPos = vec3<f32>(f32(gx), f32(gy), f32(gz)) * (1.0 / 65535.0);
  let localPos = ru.aabbMinAndPageStride.xyz + normPos * ru.aabbExtentAndTotalClusters.xyz;
  let inst = rInstances[vis.instIdx];

  dv.valid = true;
  dv.worldPos = (inst.model * vec4<f32>(localPos, 1.0)).xyz;
  dv.worldNormal = normalize((inst.normalMat * vec4<f32>(localN, 0.0)).xyz);
  dv.localPos = localPos;
  dv.uv = uv;
  dv.cavity = cavity;
  dv.tintVar = inst.instInfo.y;
  dv.clusterId = vis.clusterId ^ (vis.instIdx * 1664525u + ru.params1.z * 37u);
  dv.lodLevel = cl.lodAndGroup & 0xFFu;
  dv.pageId = cl.pageAndChildPage & 0xFFFFu;
  dv.corner = corner;
  return dv;
}

// 1. Depth-Only Virtualized Shadow Map & Pre-Z Vertex Shader!
@vertex
fn vs_canyon_depth(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> @builtin(position) vec4<f32> {
  let dv = pullClusterVertex(vertexIndex, instanceIndex);
  if (!dv.valid) { return vec4<f32>(0.0, 0.0, 2.0, 1.0); }
  return ru.viewProj * vec4<f32>(dv.worldPos, 1.0);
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

fn evalDesertSky(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);

  // Dramatic Southwestern desert canyon sky (deep vivid cobalt-azure zenith -> warm golden-apricot horizon!)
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

// Exact screen-space cotangent-frame normal mapping (zero extra vertex tangent buffer needed!)
fn perturbNormalCotangent(N: vec3<f32>, worldPos: vec3<f32>, uv: vec2<f32>, mapN: vec3<f32>) -> vec3<f32> {
  let dp1 = dpdx(worldPos);
  let dp2 = dpdy(worldPos);
  let duv1 = dpdx(uv);
  let duv2 = dpdy(uv);

  let dp2perp = cross(dp2, N);
  let dp1perp = cross(N, dp1);
  let T = dp2perp * duv1.x + dp1perp * duv2.x;
  let B = dp2perp * duv1.y + dp1perp * duv2.y;
  let invmax = inverseSqrt(max(dot(T, T), dot(B, B)) + 1e-8);
  let tNorm = T * invmax;
  let bNorm = B * invmax;
  return normalize(tNorm * mapN.x + bNorm * mapN.y + N * mapN.z);
}

// 3x3 PCF live 2048x2048 virtualized canyon shadow map lookup (always in uniform control flow!)
fn sampleCanyonShadowPCF(worldPos: vec3<f32>, N: vec3<f32>, sunDir: vec3<f32>) -> f32 {
  let biasPos = worldPos + N * 0.14 + sunDir * 0.10;
  let sc = clight.shadowViewProj * vec4<f32>(biasPos, 1.0);
  let ndc = sc.xyz / max(sc.w, 1e-5);
  let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let zRef = clamp(ndc.z - 0.00055, 0.0, 1.0);
  let texel = clight.sunDirAndShadow.w;
  let uvC = clamp(suv, vec2<f32>(0.002), vec2<f32>(0.998));

  var sum = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.4;
      sum += textureSampleCompare(shadowMapTex, shadowCmpSampler, uvC + off, zRef);
    }
  }
  let pcf = sum * (1.0 / 9.0);
  let inBox = smoothstep(0.0, 0.06, suv.x) * smoothstep(1.0, 0.94, suv.x) *
              smoothstep(0.0, 0.06, suv.y) * smoothstep(1.0, 0.94, suv.y) *
              step(0.0, ndc.z) * step(ndc.z, 1.0);
  return mix(1.0, pcf, inBox);
}

// Shared film-grade Desert Canyon PBR + Multi-Bounce GI lighting core!
fn shadeCanyonSurface(
  worldPos: vec3<f32>,
  N: vec3<f32>,
  albedo: vec3<f32>,
  roughnessIn: f32,
  aoCombined: f32,
  sunVis: f32
) -> vec3<f32> {
  let camPos = clight.camPosAndTime.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  // Geometric specular anti-aliasing keeps 100M-tri micro-facets razor-stable with zero sparkle noise!
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = clamp(0.24 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.30);
  let roughness = sqrt(clamp(roughnessIn * roughnessIn + variance, 0.06, 0.96));

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let F0 = vec3<f32>(0.042);
  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;

  // Blazing warm desert afternoon key sun (balanced so sunlit stone glows richly without blowing out!)
  let sunCol = vec3<f32>(5.40, 3.65, 2.02);
  var lo = vec3<f32>(0.0);
  if (NdotL > 0.0) {
    let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
    let Gv = NdotV / (NdotV * (1.0 - k) + k);
    let Gl = NdotL / (NdotL * (1.0 - k) + k);
    let F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    let spec = (D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 0.001);
    let kD = vec3<f32>(1.0) - F;
    lo = (kD * albedo / 3.14159265 + spec) * sunCol * NdotL * sunVis;
  }

  // === MULTI-BOUNCE DESERT CANYON GI APPROXIMATION ===
  // 1. Inside the sunlit cavern (z in [-22, +22]), warm fiery ochre-amber light bounces straight up
  //    from the sun-blasted sandstone floor at (0, 0.8, -4.5) onto the shadowed cavern walls, ceiling & Zenobia's drapery!
  let bounceSpot = vec3<f32>(0.4, 0.8, -4.5);
  let toBounce = bounceSpot - worldPos;
  let bDist = length(toBounce);
  let bDir = toBounce / max(bDist, 0.25);
  let bAtten = 1.0 / (1.0 + bDist * bDist * 0.018);
  let bNdot = max(dot(N, bDir) * 0.65 + 0.35, 0.0);
  let cavernSunBounce = vec3<f32>(1.28, 0.68, 0.32) * bAtten * bNdot * 1.15;

  // 2. Canyon-wide sunlit red-rock bounce (warm terracotta radiance reflecting from sun-facing cliffs & desert floor!)
  let portalGlowDir = normalize(vec3<f32>(0.08, -0.15, -0.98));
  let portalBounce = vec3<f32>(0.42, 0.17, 0.075) * max(dot(N, portalGlowDir) * 0.55 + 0.45, 0.0);
  let floorBounce = vec3<f32>(0.34, 0.14, 0.062) * clamp(-N.y * 0.6 + 0.45, 0.0, 1.0);

  // 3. Cool desert-zenith cobalt sky fill (deep moody dark indigo inside shadowed cavern, richer cobalt outside!)
  let outsideFactor = smoothstep(-10.0, -28.0, worldPos.z);
  let skyCol = mix(vec3<f32>(0.018, 0.036, 0.082), vec3<f32>(0.11, 0.21, 0.42), outsideFactor);
  let skyFill = skyCol * clamp(N.y * 0.5 + 0.5, 0.06, 1.0);

  let indirect = (skyFill + floorBounce * (0.35 + 0.65 * outsideFactor) + portalBounce * 0.42 + cavernSunBounce) * albedo * aoCombined;

  // Crisp golden rim-light separating hero stone silhouettes cleanly from deep cavern shadow!
  let rim = pow(1.0 - NdotV, 3.8) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + vec3<f32>(1.05, 0.52, 0.18) * rim * aoCombined * 0.28;

  // Subtle sun-warmed desert dust aerial perspective (ZERO milky wash inside cavern or foreground!)
  let viewDir = -V;
  let skyHaze = evalDesertSky(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.04), viewDir.z)), sunDir);
  let dustCol = mix(vec3<f32>(0.72, 0.38, 0.20), skyHaze * 0.58, 0.42);
  let fogDist = max(dist - 44.0, 0.0);
  let fogAmt = clamp((1.0 - exp(-fogDist * 0.0022)) * 0.48, 0.0, 0.48);
  color = mix(color, dustCol, fogAmt);
  return color;
}

@fragment
fn fs_canyon_main(in: VsOut) -> @location(0) vec4<f32> {
  let baseN = normalize(in.worldNormal);
  let hasUvs = (ru.params1.w & 1u) != 0u;
  let matClass = (ru.params1.w >> 8u) & 0xFFu;
  let visMode = ru.params0.y;
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  // Sample ALL textures UNCONDITIONALLY in uniform control flow!
  let uvDiffSrgb = textureSample(diffTex, matSampler, in.uv).rgb;
  let uvNorRaw   = textureSample(norTex, matSampler, in.uv).xyz * 2.0 - 1.0;
  let uvArm      = textureSample(armTex, matSampler, in.uv).rgb; // R=AO, G=Roughness, B=Metal

  // Tri-planar weathered sandstone micro-detail for raw laser-scanned museum statues!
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

  // Sample Full-Res Screen-Space GTAO & Live 2048x2048 Virtualized Sun Shadow Map!
  let screenUv = clamp(in.clipPos.xy / max(clight.viewportAndVis.xy, vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
  let gtao = textureSample(gtaoTex, clampSampler, screenUv).r;
  let sunVis = sampleCanyonShadowPCF(in.worldPos, baseN, sunDir);

  // Compute cotangent-frame normal perturbation unconditionally in uniform control flow!
  let uvPerturbedN = perturbNormalCotangent(
    baseN,
    in.worldPos,
    in.uv,
    normalize(vec3<f32>(uvNorRaw.xy * 1.15, max(uvNorRaw.z, 0.2)))
  );

  var N = baseN;
  var albedo = vec3<f32>(0.35);
  var roughness = 0.78;
  var matAo = 1.0;

  if (hasUvs) {
    // 100% EXACT REAL 2K PHOTOGRAMMETRY DIFFUSE + COTANGENT NORMAL + ARM!
    let baseDiff = pow(uvDiffSrgb, vec3<f32>(2.2));
    let instVar = mix(0.88, 1.12, in.tintVar);
    albedo = baseDiff * ru.matTintAndScale.xyz * instVar;
    N = uvPerturbedN;
    matAo = mix(0.45, 1.0, uvArm.r);
    roughness = clamp(uvArm.g * ru.matExtra.x, 0.35, 0.95);
    // Subtle sun-baked golden desert sand accumulation on flat upward rock shelves!
    let sandDust = smoothstep(0.58, 0.92, clamp(N.y, 0.0, 1.0));
    albedo = mix(albedo, vec3<f32>(0.42, 0.24, 0.13), sandDust * 0.26);
  } else {
    // Multi-Million-Triangle Laser-Scanned Museum Sculpture: Ancient Carved Desert Travertine / Sandstone!
    let stoneGrain = pow(triDiffSrgb, vec3<f32>(2.2));
    let cavPow = pow(clamp(in.cavity, 0.0, 1.0), 1.35);
    let darkCrevice = vec3<f32>(0.08, 0.055, 0.042);
    let carvedStone = stoneGrain * ru.matTintAndScale.xyz * 1.55;
    let wornEdge = vec3<f32>(0.58, 0.44, 0.30) * ru.matTintAndScale.xyz;
    albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
    albedo = mix(albedo, wornEdge, smoothstep(0.68, 0.96, in.cavity) * 0.42);
    // Subtle windblown desert ochre dust settled on upward-facing shoulders & crowns!
    let dustMask = smoothstep(0.55, 0.92, clamp(baseN.y, 0.0, 1.0));
    albedo = mix(albedo, vec3<f32>(0.46, 0.27, 0.15), dustMask * 0.28);
    N = normalize(baseN + triPerturb * 0.26);
    matAo = mix(0.22, 1.0, cavPow);
    roughness = clamp(ru.matExtra.x - 0.22 * smoothstep(0.55, 0.95, in.cavity), 0.28, 0.88);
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
    vec2<f32>(-220.0, -320.0),
    vec2<f32>(-220.0,   60.0),
    vec2<f32>( 220.0,   60.0),
    vec2<f32>(-220.0, -320.0),
    vec2<f32>( 220.0,   60.0),
    vec2<f32>( 220.0, -320.0)
  );
  let p = corners[vid];
  let wp = vec3<f32>(p.x, -0.28, p.y);
  var out: FloorOut;
  out.clipPos = clight.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  return out;
}

@fragment
fn fs_canyon_floor(in: FloorOut) -> @location(0) vec4<f32> {
  let uv = in.worldPos.xz * 0.14;
  let diffSrgb = textureSample(floorDiffTex, tileSampler, uv).rgb;
  let norRaw = textureSample(floorNorTex, tileSampler, uv).xyz * 2.0 - 1.0;
  let screenUv = clamp(in.clipPos.xy / max(clight.viewportAndVis.xy, vec2<f32>(1.0)), vec2<f32>(0.001), vec2<f32>(0.999));
  let gtao = textureSample(gtaoTex, clampSampler, screenUv).r;
  let sunDir = normalize(clight.sunDirAndShadow.xyz);
  let N = normalize(vec3<f32>(norRaw.x * 0.65, 1.0, norRaw.y * 0.65));
  let sunVis = sampleCanyonShadowPCF(in.worldPos, N, sunDir);
  let albedo = pow(diffSrgb, vec3<f32>(2.2)) * vec3<f32>(0.82, 0.54, 0.36);
  let litHdr = shadeCanyonSurface(in.worldPos, N, albedo, 0.88, gtao, sunVis);
  if (clight.viewportAndVis.z > 0.5) {
    return vec4<f32>(vec3<f32>(0.08, 0.09, 0.12), 1.0);
  }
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
  let skyLin = evalDesertSky(dir, sunDir);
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
