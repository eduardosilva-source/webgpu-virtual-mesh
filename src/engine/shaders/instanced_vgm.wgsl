// Multi-Instance GPU-Driven Virtualized Photogrammetry Micro-LOD Culling, Selection & Tri-Planar PBR Renderer
// Shares ONE bounded .vgm page pool across N world-space instances (e.g., 18 real Poly Haven CC0 coastal cliffs & sea rocks!).
// Uses 7 storage buffers in compute (100% portable within universal WebGPU limit of 8).

const PAGE_NOT_RESIDENT: u32 = 0xFFFFFFFFu;
const INVALID_GROUP: u32 = 0xFFFFFFFFu;
const MAX_CLUSTER_VERTS_DRAW: u32 = 384u;

struct InstUniforms {
  viewProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,          // xyz = render camPos, w = projScale
  cullCamPosAndThresh: vec4<f32>,         // xyz = cull/LOD camPos, w = errorThresholdPx
  aabbMinAndPageStride: vec4<f32>,        // xyz = local aabbMin, w = bitcast<f32>(pageStrideWords)
  aabbExtentAndTotalClusters: vec4<f32>,  // xyz = local aabbExtent, w = bitcast<f32>(totalClusters)
  params0: vec4<u32>,                     // x = frameIndex, y = visMode, z = flags, w = maxVisible
  params1: vec4<u32>,                     // x = instanceCount, y = groupBitsWordOffset, z = totalClusters, w = pad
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

struct InstanceXform {
  posAndScale: vec4<f32>, // xyz = world pos, w = uniform scale
  rotAndTex: vec4<f32>,   // x = cos(rotY), y = sin(rotY), z = triplanar uv scale, w = pad
};

struct VisibleInstCluster {
  clusterId: u32,
  pageSlot: u32,
  instIdx: u32,
  pad: u32,
};

struct InstControlBlock {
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
  pad0: atomic<u32>,
  pad1: atomic<u32>,
};

@group(0) @binding(0) var<uniform> u: InstUniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> pageTable: array<u32>;
@group(0) @binding(3) var<storage, read> instances: array<InstanceXform>;
@group(0) @binding(4) var<storage, read_write> visibleList: array<VisibleInstCluster>;
@group(0) @binding(5) var<storage, read_write> ctrl: InstControlBlock;
@group(0) @binding(6) var<storage, read_write> groupRequests: array<atomic<u32>>;
@group(0) @binding(7) var<storage, read_write> pageLastUsed: array<u32>;

fn isGroupReady(gid: u32) -> bool {
  let base = u.params1.y;
  let w = pageTable[base + (gid >> 5u)];
  return ((w >> (gid & 31u)) & 1u) != 0u;
}

fn transformPt(p: vec3<f32>, inst: InstanceXform) -> vec3<f32> {
  let c = inst.rotAndTex.x;
  let s = inst.rotAndTex.y;
  let sc = inst.posAndScale.w;
  let scY = sc * max(inst.rotAndTex.w, 0.5);
  let rx = (p.x * c + p.z * s) * sc;
  let ry = p.y * scY;
  let rz = (-p.x * s + p.z * c) * sc;
  return inst.posAndScale.xyz + vec3<f32>(rx, ry, rz);
}

fn transformDir(d: vec3<f32>, inst: InstanceXform) -> vec3<f32> {
  let c = inst.rotAndTex.x;
  let s = inst.rotAndTex.y;
  return normalize(vec3<f32>(d.x * c + d.z * s, d.y, -d.x * s + d.z * c));
}

fn transformSphere(sp: vec4<f32>, inst: InstanceXform) -> vec4<f32> {
  let maxSc = inst.posAndScale.w * max(inst.rotAndTex.w, 1.0);
  return vec4<f32>(transformPt(sp.xyz, inst), sp.w * maxSc);
}

fn projectError(worldErr: f32, sphere: vec4<f32>, camPos: vec3<f32>, projScale: f32) -> f32 {
  if (worldErr < 0.0) { return 0.0; }
  if (worldErr > 1e20) { return 1e20; }
  let dist = max(length(sphere.xyz - camPos) - sphere.w, 0.05);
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

fn isBackfaceCulled(worldSphere: vec4<f32>, conePacked: u32, inst: InstanceXform, camPos: vec3<f32>) -> bool {
  let cutoff = unpackSnorm8((conePacked >> 24u) & 0xFFu);
  if (cutoff >= 0.97) { return false; }
  let localAxis = vec3<f32>(
    unpackSnorm8(conePacked & 0xFFu),
    unpackSnorm8((conePacked >> 8u) & 0xFFu),
    unpackSnorm8((conePacked >> 16u) & 0xFFu)
  );
  let axis = transformDir(localAxis, inst);
  let toCenter = worldSphere.xyz - camPos;
  let dist = length(toCenter);
  return dot(toCenter, axis) >= (cutoff * dist + worldSphere.w);
}

@compute @workgroup_size(1)
fn reset_inst_indirect() {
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
  atomicStore(&ctrl.pad0, 0u);
  atomicStore(&ctrl.pad1, 0u);
}

@compute @workgroup_size(64)
fn cull_instanced(@builtin(global_invocation_id) gid: vec3<u32>) {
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
  let sc = inst.posAndScale.w;
  let cullCamPos = u.cullCamPosAndThresh.xyz;
  let errorThreshold = u.cullCamPosAndThresh.w;
  let projScale = u.camPosAndProjScale.w;

  let wParentSphere = transformSphere(cl.parentSphere, inst);
  let parentErr = select(cl.parentError * sc, cl.parentError, cl.parentError > 1e20);
  if (projectError(parentErr, wParentSphere, cullCamPos, projScale) <= errorThreshold) {
    return;
  }

  let wOwnSphere = transformSphere(cl.ownSphere, inst);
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

  let wCullSphere = transformSphere(cl.cullSphere, inst);
  let flags = u.params0.z;
  if ((flags & 1u) != 0u && !sphereInFrustum(wCullSphere)) {
    atomicAdd(&ctrl.frustumCulled, 1u);
    return;
  }
  if ((flags & 2u) != 0u && isBackfaceCulled(wCullSphere, cl.normalConePacked, inst, cullCamPos)) {
    atomicAdd(&ctrl.backfaceCulled, 1u);
    return;
  }

  pageLastUsed[pageId] = u.params0.x;
  if (isFallback && cl.childGroupId != INVALID_GROUP) {
    let prio = u32(clamp(ownErrPx * 1024.0, 1.0, 268435455.0));
    let prev = atomicMax(&groupRequests[cl.childGroupId], prio);
    if (prev == 0u) {
      atomicAdd(&ctrl.requestedGroups, 1u);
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
// RENDER PASS: Programmable Vertex Pulling + Real CC0 Poly Haven Tri-Planar Golden-Hour PBR
// =========================================================================
struct WorldLightUniforms {
  shadowViewProj: mat4x4<f32>,
  sunDirAndMode: vec4<f32>,
  shadowParams: vec4<f32>,
  fogAndTime: vec4<f32>,
};

@group(0) @binding(0) var<uniform> ru: InstUniforms;
@group(0) @binding(1) var<storage, read> rClusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> rVisible: array<VisibleInstCluster>;
@group(0) @binding(3) var<storage, read> rPagePool: array<u32>;
@group(0) @binding(4) var<storage, read> rInstances: array<InstanceXform>;
@group(0) @binding(5) var<storage, read> rPageLoadFrames: array<u32>;
@group(0) @binding(6) var diffTex: texture_2d<f32>;
@group(0) @binding(7) var diffSampler: sampler;

@group(1) @binding(0) var<uniform> wl: WorldLightUniforms;
@group(1) @binding(1) var shadowMapTex: texture_depth_2d;
@group(1) @binding(2) var shadowCmpSampler: sampler_comparison;
@group(1) @binding(3) var shadowAoTex: texture_2d<f32>;
@group(1) @binding(4) var clampSampler: sampler;
@group(1) @binding(5) var detailDiffArray: texture_2d_array<f32>;
@group(1) @binding(6) var detailNorArray: texture_2d_array<f32>;
@group(1) @binding(7) var detailSampler: sampler;

struct VsOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) localPos: vec3<f32>,
  @location(3) bary: vec3<f32>,
  @location(4) cavity: f32,
  @location(5) texScale: f32,
  @location(6) @interpolate(flat) clusterId: u32,
  @location(7) @interpolate(flat) lodLevel: u32,
  @location(8) @interpolate(flat) pageId: u32,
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

@vertex
fn vs_inst_main(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VsOut {
  var out: VsOut;
  if (instanceIndex >= ru.params0.w) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let vis = rVisible[instanceIndex];
  let cl = rClusters[vis.clusterId];
  let vertCount = cl.vertCountTriCnt & 0xFFFFu;
  let triCount = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
  let isWide = (cl.vertCountTriCnt & 0x80000000u) != 0u;

  let triIdx = vertexIndex / 3u;
  let corner = vertexIndex - triIdx * 3u;
  if (triIdx >= triCount) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let pageStrideWords = bitcast<u32>(ru.aabbMinAndPageStride.w);
  let clusterBaseWord = vis.pageSlot * pageStrideWords + cl.clusterDataOff;

  let vertSectionWords = select(2u + vertCount * 2u, vertCount * 3u, isWide);
  let idxByte = triIdx * 3u + corner;
  let idxWord = rPagePool[clusterBaseWord + vertSectionWords + (idxByte >> 2u)];
  let localVert = (idxWord >> ((idxByte & 3u) * 8u)) & 0xFFu;

  var gx: u32;
  var gy: u32;
  var gz: u32;
  var localN: vec3<f32>;
  var cavity: f32;

  if (isWide) {
    let vBase = clusterBaseWord + localVert * 3u;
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
  } else {
    let h0 = rPagePool[clusterBaseWord + 0u];
    let h1 = rPagePool[clusterBaseWord + 1u];
    let ox0 = h0 & 0x3FFFFu;
    let oy0 = (h0 >> 18u) | ((h1 & 0xFu) << 14u);
    let oz0 = (h1 >> 4u) & 0x3FFFFu;
    let vBase = clusterBaseWord + 2u + localVert * 2u;
    let w0 = rPagePool[vBase + 0u];
    let w1 = rPagePool[vBase + 1u];
    gx = ox0 + (w0 & 0xFFFu);
    gy = oy0 + ((w0 >> 12u) & 0xFFFu);
    gz = oz0 + ((w0 >> 24u) | ((w1 & 0xFu) << 8u));
    let ox = (f32((w1 >> 4u) & 0x3FFu) - 512.0) / 511.0;
    let oy = (f32((w1 >> 14u) & 0x3FFu) - 512.0) / 511.0;
    localN = decodeOctNormal(ox, oy);
    cavity = f32((w1 >> 24u) & 0xFFu) / 255.0;
  }

  let normPos = vec3<f32>(f32(gx), f32(gy), f32(gz)) * (1.0 / 65535.0);
  let localPos = ru.aabbMinAndPageStride.xyz + normPos * ru.aabbExtentAndTotalClusters.xyz;
  let inst = rInstances[vis.instIdx];
  let worldPos = transformPt(localPos, inst);
  let worldNormal = transformDir(localN, inst);

  out.clipPos = ru.viewProj * vec4<f32>(worldPos, 1.0);
  out.worldPos = worldPos;
  out.worldNormal = worldNormal;
  out.localPos = localPos;
  out.cavity = cavity;
  out.texScale = inst.rotAndTex.z;
  out.clusterId = vis.clusterId ^ (vis.instIdx * 1664525u);
  out.lodLevel = cl.lodAndGroup & 0xFFu;
  out.pageId = cl.pageAndChildPage & 0xFFFFu;

  if (corner == 0u) { out.bary = vec3<f32>(1.0, 0.0, 0.0); }
  else if (corner == 1u) { out.bary = vec3<f32>(0.0, 1.0, 0.0); }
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

fn evalSkyFog(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let zenithCol = vec3<f32>(0.048, 0.125, 0.34);
  let midCol    = vec3<f32>(0.22, 0.30, 0.52);
  let coolHoriz = vec3<f32>(0.54, 0.50, 0.58);
  let warmHoriz = vec3<f32>(1.18, 0.56, 0.24);
  var sky = mix(zenithCol, midCol, pow(1.0 - up, 1.45));
  sky = mix(sky, mix(coolHoriz, warmHoriz, pow(sunDot, 1.8) * 0.85 + 0.15), pow(1.0 - up, 4.2) * 0.90);
  sky += vec3<f32>(1.45, 0.68, 0.24) * pow(sunDot, 6.0) * 0.42;
  sky += vec3<f32>(2.20, 1.25, 0.52) * pow(sunDot, 42.0) * 0.85;
  return sky;
}

@fragment
fn fs_inst_main(in: VsOut) -> @location(0) vec4<f32> {
  let baseN = normalize(in.worldNormal);
  let sunDir = normalize(wl.sunDirAndMode.xyz);
  let visMode = ru.params0.y;
  let ndl = 0.34 + 0.66 * max(dot(baseN, sunDir), 0.0);

  let camPos = ru.camPosAndProjScale.xyz;
  let toCam = camPos - in.worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);

  // Tri-planar sampling of real CC0 Poly Haven coastal rock diffuse + cliff micro-normal detail!
  let wAbs = pow(abs(baseN), vec3<f32>(4.0));
  let wSum = wAbs / max(wAbs.x + wAbs.y + wAbs.z, 1e-4);
  let ts = in.texScale;
  let cx = textureSample(diffTex, diffSampler, fract(in.localPos.zy * ts)).rgb;
  let cy = textureSample(diffTex, diffSampler, fract(in.localPos.xz * ts)).rgb;
  let cz = textureSample(diffTex, diffSampler, fract(in.localPos.xy * ts)).rgb;
  let diffSrgb = cx * wSum.x + cy * wSum.y + cz * wSum.z;
  // Blend real Poly Haven scan albedo harmoniously with Big Sur's warm weathered coastal granite/sandstone!
  let scanLin = pow(diffSrgb, vec3<f32>(2.2));
  let bigSurGranite = vec3<f32>(0.28, 0.23, 0.18);
  var albedo = mix(scanLin, bigSurGranite * (0.65 + 0.85 * dot(scanLin, vec3<f32>(0.3, 0.59, 0.11))), 0.42);

  let detailFade = 1.0 - smoothstep(120.0, 480.0, dist);
  let cNx = textureSample(detailNorArray, detailSampler, in.worldPos.zy * 0.12, 1).xyz * 2.0 - 1.0;
  let cNz = textureSample(detailNorArray, detailSampler, in.worldPos.xy * 0.12, 1).xyz * 2.0 - 1.0;
  let N = normalize(baseN + vec3<f32>(cNz.x, cNx.y * 0.4, cNx.x) * (0.38 * detailFade));

  // Sample 1m LiDAR sunset shadow & live PCF shadow cleanly (uniform control flow)
  let wUv = clamp((in.worldPos.xz + vec2<f32>(1200.0)) / 2400.0, vec2<f32>(0.0), vec2<f32>(1.0));
  let shadowAo = textureSample(shadowAoTex, clampSampler, wUv);
  let sc = wl.shadowViewProj * vec4<f32>(in.worldPos + N * 0.30, 1.0);
  let ndc = sc.xyz / max(sc.w, 1e-5);
  let suv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let sCmp = textureSampleCompare(shadowMapTex, shadowCmpSampler, clamp(suv, vec2<f32>(0.002), vec2<f32>(0.998)), clamp(ndc.z - 0.0006, 0.0, 1.0));
  let inSh = smoothstep(0.0, 0.08, suv.x) * smoothstep(1.0, 0.92, suv.x) * smoothstep(0.0, 0.08, suv.y) * smoothstep(1.0, 0.92, suv.y) * step(0.0, ndc.z) * step(ndc.z, 1.0);
  let liveSh = mix(1.0, sCmp, inSh * wl.shadowParams.w);
  let sunVis = mix(0.45, 1.0, shadowAo.r) * liveSh;

  // Wet dark basalt tidal zone right along Pacific surf (y < 3.0m) + lacy white sea foam rim!
  let wetRim = 1.0 - smoothstep(0.0, 3.0, in.worldPos.y);
  albedo = mix(albedo, albedo * 0.34, wetRim * 0.78);

  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let spec = pow(max(dot(N, H), 0.0), mix(24.0, 128.0, wetRim)) * mix(0.12, 0.65, wetRim);

  let ao = mix(0.24, 1.0, clamp(in.cavity, 0.0, 1.0) * mix(0.55, 1.0, shadowAo.g));
  let skyFill = mix(vec3<f32>(0.08, 0.075, 0.095), vec3<f32>(0.18, 0.29, 0.52), 0.5 + 0.5 * N.y);
  var lit = (albedo / 3.14159265 + vec3<f32>(spec)) * vec3<f32>(4.80, 2.85, 1.46) * NdotL * sunVis * mix(0.50, 1.0, ao)
          + albedo * skyFill * ao;

  let viewDir = -V;
  let skyHaze = evalSkyFog(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.025), viewDir.z)), sunDir);
  let fogAmt = clamp((1.0 - exp(-dist * 0.00021)) * 0.60, 0.0, 0.60);
  lit = mix(lit, skyHaze * 0.88, fogAmt);

  if (visMode == 0u) {
    if (wl.shadowParams.z > 0.5) {
      return vec4<f32>(max(lit, vec3<f32>(0.0)), 1.0);
    }
    return vec4<f32>(pow(acesFilm(lit * 1.04), vec3<f32>(1.0 / 2.2)), 1.0);
  }

  let pbr = pow(acesFilm(lit * 1.04), vec3<f32>(1.0 / 2.2));
  var rgb = pbr;
  if (visMode == 1u) {
    let h = hashU32(in.clusterId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.62 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.76 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    rgb = hsvToRgb(hue, sat, val) * ndl * mix(0.65, 1.05, in.cavity);
  } else if (visMode == 2u) {
    rgb = lodHeatmapColor(in.lodLevel) * ndl * mix(0.68, 1.05, in.cavity);
  } else if (visMode == 3u) {
    let dBary = fwidth(in.bary);
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, in.bary);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    rgb = mix(pbr * 0.80, vec3<f32>(0.22, 0.94, 1.0), edgeFactor * 0.72);
  } else if (visMode == 4u) {
    let loadFrame = rPageLoadFrames[in.pageId];
    let curFrame = ru.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 48.0);
    rgb = mix(pbr * 0.68, vec3<f32>(0.12, 0.96, 1.0) * 1.35, clamp(pulse * 0.92, 0.0, 1.0));
  } else if (visMode == 5u) {
    rgb = N * 0.5 + 0.5;
  }

  return vec4<f32>(rgb, 1.0);
}
