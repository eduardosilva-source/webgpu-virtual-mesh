// GPU-Driven Programmable Vertex Pulling Renderer
// Supports:
//   - Studio Gallery Sculpt PBR (flags bit 6 = 0)
//   - Big Sur 1m USGS LiDAR + 4K Aerial Orthophoto + Poly Haven PBR Micro-Detail + Ray-Marched Sunset Shadows + 2K Live PCF Shadows (flags bit 7 = 1)
//   - Solaris Alpine Hydraulically Eroded World + Banked Circuit PBR (flags bit 6 = 1, bit 7 = 0)
//   - 5 live X-Ray / Micro-LOD diagnostic visualizations!

struct Uniforms {
  viewProj: mat4x4<f32>,
  invViewProj: mat4x4<f32>,
  cullViewProj: mat4x4<f32>,
  cullView: mat4x4<f32>,
  cullProj: mat4x4<f32>,
  prevCullView: mat4x4<f32>,
  prevCullProj: mat4x4<f32>,
  frustumPlanes: array<vec4<f32>, 6>,
  camPosAndProjScale: vec4<f32>,
  cullCamPosAndThresh: vec4<f32>,
  aabbMinAndPageStride: vec4<f32>,
  aabbExtentAndTotalClusters: vec4<f32>,
  params0: vec4<u32>, // x = frameIndex, y = visMode, z = flags (bit 6 = openWorld, bit 7 = bigSur), w = maxVisibleClusters
  params1: vec4<f32>, // x = timeSec, y = nearPlane, z = viewportW, w = viewportH
  hizInfo: vec4<u32>, // x = hizW0, y = hizH0, z = maxMip, w = groupBitsWordOffset
};

struct WorldLightUniforms {
  shadowViewProj: mat4x4<f32>,
  sunDirAndMode: vec4<f32>, // xyz = sunDir, w = isBigSur
  shadowParams: vec4<f32>,  // x = invShadowSize, y = halfExtent, z = hdrOutput (1.0 or 0.0), w = hasLiveShadow
  fogAndTime: vec4<f32>,    // x = timeSec, y = exposure, z = pad, w = pad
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

struct VisibleCluster {
  clusterId: u32,
  pageSlot: u32,
};

@group(0) @binding(0) var<uniform> uniforms: Uniforms;
@group(0) @binding(1) var<storage, read> clusters: array<ClusterMeta>;
@group(0) @binding(2) var<storage, read> visibleClusters: array<VisibleCluster>;
@group(0) @binding(3) var<storage, read> pagePool: array<u32>;
@group(0) @binding(4) var<storage, read> pageLoadFrames: array<u32>;
@group(0) @binding(5) var roadSdfTex: texture_2d<f32>;
@group(0) @binding(6) var roadSdfSampler: sampler;
@group(0) @binding(7) var orthoTex: texture_2d<f32>;
@group(0) @binding(8) var orthoSampler: sampler;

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
  @location(2) bary: vec3<f32>,
  @location(3) cavity: f32,
  @location(4) @interpolate(flat) clusterId: u32,
  @location(5) @interpolate(flat) lodLevel: u32,
  @location(6) @interpolate(flat) pageId: u32,
};

fn decodeOctNormal(ox: f32, oy: f32) -> vec3<f32> {
  var n = vec3<f32>(ox, oy, 1.0 - abs(ox) - abs(oy));
  let t = max(-n.z, 0.0);
  n.x += select(t, -t, n.x >= 0.0);
  n.y += select(t, -t, n.y >= 0.0);
  return normalize(n);
}

fn readPoolU32(baseWord: u32, bitPos: u32) -> u32 {
  let wIdx = baseWord + (bitPos >> 5u);
  let bitOff = bitPos & 31u;
  let w0 = pagePool[wIdx];
  let w1 = pagePool[wIdx + 1u];
  return (w0 >> bitOff) | select(0u, w1 << ((32u - bitOff) & 31u), bitOff != 0u);
}

fn readPoolBits(baseWord: u32, bitPos: u32, bitCnt: u32) -> u32 {
  let mask = (1u << bitCnt) - 1u;
  return readPoolU32(baseWord, bitPos) & mask;
}

@vertex
fn vs_main(
  @builtin(vertex_index) vertexIndex: u32,
  @builtin(instance_index) instanceIndex: u32
) -> VsOut {
  var out: VsOut;
  if (instanceIndex >= uniforms.params0.w) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let vis = visibleClusters[instanceIndex];
  let cl = clusters[vis.clusterId];
  let triCount = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;

  let triIdx = (vertexIndex * 0xAAABu) >> 17u;
  let corner = vertexIndex - triIdx * 3u;

  if (triIdx >= triCount) {
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let pageStrideWords = bitcast<u32>(uniforms.aabbMinAndPageStride.w);
  let clusterBaseWord = vis.pageSlot * pageStrideWords + cl.clusterDataOff;

  // O(1) GPU Bit-Packed Cluster Header (.vgm v3)
  let h0 = pagePool[clusterBaseWord + 0u];
  let h1 = pagePool[clusterBaseWord + 1u];
  let h2 = pagePool[clusterBaseWord + 2u];
  let dataBaseWord = clusterBaseWord + 3u;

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

  // O(1) single-read bit-packed min-rotated CCW delta triangle index decode (0 branches!)
  let triBits = idxBits + 2u * triDeltaBits;
  let tBitPos = triBitOff + triIdx * triBits;
  let tRaw = readPoolU32(dataBaseWord, tBitPos);
  let v0 = tRaw & ((1u << idxBits) - 1u);
  let dShift = select(idxBits, idxBits + triDeltaBits, corner == 2u);
  let dMask = (1u << triDeltaBits) - 1u;
  let localVert = v0 + select(0u, (tRaw >> dShift) & dMask, corner != 0u);

  // O(1) per-cluster variable-bitwidth vertex decode on exact global lattice (combined single reads!)
  let posBits = bx + by + bz;
  let ncBits = 2u * norBits + cavBits;
  let vertBits = posBits + ncBits;
  var vBitPos = localVert * vertBits;

  // bx <= 15, by <= 15 -> bx + by <= 30 <= 32 ALWAYS: single 64-bit load unpacks gx & gy unconditionally,
  // and +1 tail word unpacks gz ONLY when posBits > 32 (3 loads vs 6 loads on coarse clusters!).
  let pWIdx = dataBaseWord + (vBitPos >> 5u);
  let pBitOff = vBitPos & 31u;
  let pw0 = pagePool[pWIdx];
  let pw1 = pagePool[pWIdx + 1u];
  let pRShift = (32u - pBitOff) & 31u;
  let pLo = (pw0 >> pBitOff) | select(0u, pw1 << pRShift, pBitOff != 0u);
  let bxy = bx + by;
  let gx = minX + (pLo & ((1u << bx) - 1u));
  let gy = minY + ((pLo >> bx) & ((1u << by) - 1u));
  var gzRaw = pLo >> bxy;
  if (posBits > 32u) {
    let pw2 = pagePool[pWIdx + 2u];
    let pHi = (pw1 >> pBitOff) | select(0u, pw2 << pRShift, pBitOff != 0u);
    gzRaw = gzRaw | (pHi << (32u - bxy));
  }
  let gz = minZ + (gzRaw & ((1u << bz) - 1u));
  vBitPos += posBits;

  let ncRaw = readPoolU32(dataBaseWord, vBitPos);
  let nMask = (1u << norBits) - 1u;
  let nxQ = ncRaw & nMask;
  let nyQ = (ncRaw >> norBits) & nMask;
  let nBias = f32(1u << (norBits - 1u));
  let nScale = nBias - 1.0;
  let ox = (f32(nxQ) - nBias) / nScale;
  let oy = (f32(nyQ) - nBias) / nScale;
  let worldNormal = decodeOctNormal(ox, oy);

  var cavity = 1.0;
  if (cavBits > 0u) {
    let cavMax = f32((1u << cavBits) - 1u);
    cavity = f32((ncRaw >> (2u * norBits)) & ((1u << cavBits) - 1u)) / cavMax;
  }

  let invMax = select(1.0 / 16383.0, 1.0 / 32767.0, (h1 & 0x80000000u) != 0u);
  let normPos = vec3<f32>(f32(gx), f32(gy), f32(gz)) * invMax;
  let worldPos = uniforms.aabbMinAndPageStride.xyz + normPos * uniforms.aabbExtentAndTotalClusters.xyz;

  out.clipPos = uniforms.viewProj * vec4<f32>(worldPos, 1.0);
  out.worldPos = worldPos;
  out.worldNormal = worldNormal;
  out.cavity = cavity;
  out.clusterId = vis.clusterId;
  out.lodLevel = cl.lodAndGroup & 0xFFu;
  out.pageId = cl.pageAndChildPage & 0xFFFFu;

  if (corner == 0u) {
    out.bary = vec3<f32>(1.0, 0.0, 0.0);
  } else if (corner == 1u) {
    out.bary = vec3<f32>(0.0, 1.0, 0.0);
  } else {
    out.bary = vec3<f32>(0.0, 0.0, 1.0);
  }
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

fn hash21(pIn: vec2<f32>) -> f32 {
  let p = fract(pIn * vec2<f32>(123.34, 456.21));
  let d = dot(p, p + 45.32);
  return fract((p.x + d) * (p.y + d));
}

fn valueNoise2(p: vec2<f32>) -> f32 {
  let i = floor(p);
  let f = fract(p);
  let u = f * f * (3.0 - 2.0 * f);
  let a = hash21(i);
  let b = hash21(i + vec2<f32>(1.0, 0.0));
  let c = hash21(i + vec2<f32>(0.0, 1.0));
  let d = hash21(i + vec2<f32>(1.0, 1.0));
  return mix(mix(a, b, u.x), mix(c, d, u.x), u.y);
}

// 3x3 PCF live directional shadow sampling (always executed in uniform control flow!)
fn sampleLiveShadowPCF(worldPos: vec3<f32>, N: vec3<f32>, sunDir: vec3<f32>) -> f32 {
  let biasPos = worldPos + N * 0.32 + sunDir * 0.20;
  let sc = wl.shadowViewProj * vec4<f32>(biasPos, 1.0);
  let ndc = sc.xyz / max(sc.w, 1e-5);
  let uv = vec2<f32>(ndc.x * 0.5 + 0.5, 0.5 - ndc.y * 0.5);
  let zRef = clamp(ndc.z - 0.00055, 0.0, 1.0);
  let texel = wl.shadowParams.x;

  let uvClamped = clamp(uv, vec2<f32>(0.002), vec2<f32>(0.998));
  var sum = 0.0;
  for (var dy: i32 = -1; dy <= 1; dy = dy + 1) {
    for (var dx: i32 = -1; dx <= 1; dx = dx + 1) {
      let off = vec2<f32>(f32(dx), f32(dy)) * texel * 1.35;
      sum += textureSampleCompare(shadowMapTex, shadowCmpSampler, uvClamped + off, zRef);
    }
  }
  let pcf = sum * (1.0 / 9.0);
  let edgeFade = smoothstep(0.0, 0.08, uv.x) * smoothstep(1.0, 0.92, uv.x) *
                 smoothstep(0.0, 0.08, uv.y) * smoothstep(1.0, 0.92, uv.y) *
                 step(0.0, ndc.z) * step(ndc.z, 1.0);
  return mix(1.0, pcf, edgeFade * wl.shadowParams.w);
}

// Golden-Hour California Pacific Sunset Sky Dome (Big Sur) / Late-Afternoon Mediterranean Sky (Solaris)
fn evalOpenWorldSky(dir: vec3<f32>, sunDir: vec3<f32>, isBigSur: bool) -> vec3<f32> {
  let up = clamp(dir.y, -0.15, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);

  if (isBigSur) {
    let zenithCol = vec3<f32>(0.048, 0.125, 0.34);
    let midCol    = vec3<f32>(0.22, 0.30, 0.52);
    let coolHoriz = vec3<f32>(0.54, 0.50, 0.58);
    let warmHoriz = vec3<f32>(1.18, 0.56, 0.24);

    let midT = pow(1.0 - clamp(up, 0.0, 1.0), 1.45);
    let horizT = pow(1.0 - clamp(up, 0.0, 1.0), 4.2);
    var sky = mix(zenithCol, midCol, midT);
    let horizTint = mix(coolHoriz, warmHoriz, pow(sunDot, 1.8) * 0.85 + 0.15);
    sky = mix(sky, horizTint, horizT * 0.90);

    // Warm golden Pacific sunset Mie halo + blazing HDR solar disc!
    sky += vec3<f32>(1.45, 0.68, 0.24) * pow(sunDot, 6.0) * 0.44;
    sky += vec3<f32>(2.40, 1.32, 0.52) * pow(sunDot, 42.0) * 0.92;
    let sunDisc = smoothstep(0.99925, 0.99985, sunDot);
    sky += vec3<f32>(14.0, 8.2, 3.6) * sunDisc;

    // Dramatic Pacific sunset layered coastal clouds (golden sunlit undersides + rose-slate tops!)
    if (dir.y > 0.02) {
      let cloudUv = dir.xz / (dir.y + 0.13) * 1.35 + vec2<f32>(uniforms.params1.x * 0.003, -uniforms.params1.x * 0.001);
      let c1 = valueNoise2(cloudUv * 1.25);
      let c2 = valueNoise2(cloudUv * 2.85 + vec2<f32>(4.2, -1.7));
      let c3 = valueNoise2(cloudUv * 6.20 - vec2<f32>(2.1, 3.8));
      let dens = c1 * 0.55 + c2 * 0.30 + c3 * 0.15;
      let cloud = smoothstep(0.50, 0.82, dens) * smoothstep(0.02, 0.14, dir.y) * (1.0 - smoothstep(0.45, 0.88, dir.y));
      let cloudDark = vec3<f32>(0.24, 0.22, 0.34);
      let cloudGold = vec3<f32>(2.15, 0.98, 0.42);
      let cloudCol = mix(cloudDark, cloudGold, clamp(pow(sunDot, 1.6) * 0.85 + (1.0 - c2) * 0.35, 0.0, 1.0));
      sky = mix(sky, cloudCol, cloud * 0.52);
    }

    let belowMask = smoothstep(0.01, -0.07, dir.y);
    let seaMist = mix(vec3<f32>(0.18, 0.24, 0.36), vec3<f32>(0.68, 0.40, 0.22), pow(sunDot, 2.0));
    sky = mix(sky, seaMist, belowMask);
    return sky;
  }

  let horizon = pow(1.0 - clamp(up, 0.0, 1.0), 3.6);
  let midSky = pow(1.0 - clamp(up, 0.0, 1.0), 1.4);
  var sky = mix(vec3<f32>(0.075, 0.25, 0.68), vec3<f32>(0.26, 0.52, 0.88), midSky);
  sky = mix(sky, vec3<f32>(0.82, 0.86, 0.92), horizon * 0.78);
  sky += vec3<f32>(1.25, 0.82, 0.44) * (pow(sunDot, 5.0) * 0.36 + pow(sunDot, 38.0) * 0.72);
  let sunDisc = smoothstep(0.99935, 0.99985, sunDot);
  sky += vec3<f32>(9.5, 7.2, 4.4) * sunDisc;

  if (dir.y > 0.025) {
    let cloudUv = dir.xz / (dir.y + 0.14) * 1.45 + vec2<f32>(uniforms.params1.x * 0.004, 0.0);
    let c1 = valueNoise2(cloudUv * 1.4);
    let c2 = valueNoise2(cloudUv * 3.1 + vec2<f32>(4.2, -1.7));
    let cloud = smoothstep(0.56, 0.88, c1 * 0.65 + c2 * 0.35) * smoothstep(0.025, 0.18, dir.y) * (1.0 - smoothstep(0.55, 0.95, dir.y));
    let cloudLit = mix(vec3<f32>(0.82, 0.86, 0.94), vec3<f32>(1.35, 1.04, 0.72), pow(sunDot, 2.0));
    sky = mix(sky, cloudLit, cloud * 0.45);
  }
  let belowMask = smoothstep(0.01, -0.08, dir.y);
  sky = mix(sky, vec3<f32>(0.24, 0.40, 0.56), belowMask);
  return sky;
}

// Real-World Big Sur (1m USGS LiDAR + 4K Aerial Orthophoto + Poly Haven Detail Normals + Sunset Shadows!)
// Returns LINEAR HDR radiance (tonemapped by HdrPostProcessor when wl.shadowParams.z > 0.5!)
fn shadeBigSurLidarLinear(
  worldPos: vec3<f32>,
  baseN: vec3<f32>,
  cavity: f32,
  sdf: vec4<f32>,
  orthoSrgb: vec3<f32>,
  shadowAo: vec4<f32>,
  liveShadow: f32,
  aspDiff: vec3<f32>,
  aspNor: vec3<f32>,
  cliffDiff: vec3<f32>,
  cliffNor: vec3<f32>,
  chapDiff: vec3<f32>,
  chapNor: vec3<f32>
) -> vec3<f32> {
  let camPos = uniforms.camPosAndProjScale.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);

  let sunDir = normalize(wl.sunDirAndMode.xyz);
  let sunCol = vec3<f32>(4.80, 2.85, 1.46); // Blazing Golden-Hour California Pacific Sunset!

  let signedOff = sdf.x;
  let absOff = abs(signedOff);
  let fwOff = max(fwidth(signedOff), 0.025);
  let detailFade = 1.0 - smoothstep(75.0, 380.0, dist);
  let nMeso = valueNoise2(worldPos.xz * 0.16 + vec2<f32>(5.2, -3.1));

  // Linearize real 4K aerial orthophoto & inject crisp close-up Poly Haven micro-albedo + normal detail!
  let orthoLin = pow(clamp(orthoSrgb, vec3<f32>(0.0), vec3<f32>(1.0)), vec3<f32>(2.2));
  let chapLum = dot(chapDiff, vec3<f32>(0.299, 0.587, 0.114));
  let closeFade = 1.0 - smoothstep(45.0, 240.0, dist);
  let microMod = mix(1.0, clamp(0.54 + chapLum * 2.15, 0.48, 1.55), 0.78 * closeFade + 0.20);

  // Steep coastal cliffs blend real Poly Haven stratified rock (solves aerial ortho vertical foreshortening!)
  let steepCliff = 1.0 - smoothstep(0.42, 0.78, clamp(baseN.y, 0.0, 1.0));
  let rockRich = cliffDiff * mix(vec3<f32>(0.88, 0.76, 0.62), vec3<f32>(1.22, 1.06, 0.88), nMeso);
  var albedo = mix(orthoLin * microMod, rockRich, steepCliff * 0.78);

  // Perturb terrain normal with real Poly Haven tangent-space detail normals (crisp tactile close-up relief!)
  let chapPerturb = vec3<f32>(chapNor.x, 0.0, chapNor.y) * (0.72 * closeFade + 0.18 * detailFade);
  let cliffPerturb = vec3<f32>(cliffNor.x, cliffNor.y * 0.40, cliffNor.x * 0.55) * (0.85 * closeFade + 0.28 * detailFade);
  var N = normalize(baseN + mix(chapPerturb, cliffPerturb, steepCliff));

  // Wet coastal tidal zone & animated white surf foam hugging Big Sur rocks & beaches!
  let y = worldPos.y;
  let wetRim = 1.0 - smoothstep(0.2, 3.0, y);
  albedo = mix(albedo, albedo * 0.34, wetRim * 0.75);
  let foamWave = 0.5 + 0.5 * sin(uniforms.params1.x * 2.2 + worldPos.z * 0.16 + nMeso * 5.0);
  let surfFoam = smoothstep(-0.25, 0.18, y) * (1.0 - smoothstep(0.25, 1.45, y)) * smoothstep(0.25, 0.82, foamWave);
  albedo = mix(albedo, vec3<f32>(0.90, 0.92, 0.94), surfFoam * 0.80);

  var baseRoughness = mix(0.86, 0.18, wetRim);

  // Crisp California Highway 1 Asphalt with Poly Haven aggregate micro-detail + clean distance-faded road markings!
  let asphaltMask = 1.0 - smoothstep(6.65 - fwOff, 6.90 + fwOff, absOff);
  if (asphaltMask > 0.001) {
    let aspDetail = mix(vec3<f32>(0.92), aspDiff * 2.8, 0.68 * closeFade + 0.20);
    let tireGroove = exp(-pow((absOff - 3.0) / 1.1, 2.0));
    var roadCol = vec3<f32>(0.068, 0.072, 0.080) * aspDetail * (1.0 - 0.22 * tireGroove);

    // Tight distance fade eliminates distant yellow/white line aliasing on far mountain ridge switchbacks!
    let lineFade = 1.0 - smoothstep(45.0, 115.0, dist);

    // Authentic California Highway 1 Double-Yellow Centerline
    let dblYellow = 1.0 - smoothstep(0.08 - fwOff * 0.5, 0.12 + fwOff * 0.5, abs(absOff - 0.17));
    roadCol = mix(roadCol, vec3<f32>(0.98, 0.70, 0.09), dblYellow * 0.94 * lineFade);

    // Crisp White Coastal Fog Lines
    let edgeLine = 1.0 - smoothstep(0.11 - fwOff * 0.5, 0.15 + fwOff * 0.5, abs(absOff - 6.05));
    roadCol = mix(roadCol, vec3<f32>(0.92, 0.93, 0.94), edgeLine * 0.90 * lineFade);

    // Blend distant Old Coast Ridge road subtly into dark weathered mountain tarmac so it looks natural from afar
    let distRoadFade = mix(1.0, 0.65, smoothstep(260.0, 620.0, dist));
    albedo = mix(albedo, roadCol, asphaltMask * distRoadFade);
    baseRoughness = mix(baseRoughness, 0.46 - 0.14 * tireGroove, asphaltMask);
    let roadN = normalize(baseN + vec3<f32>(aspNor.x, 0.0, aspNor.y) * (0.48 * closeFade + 0.12 * detailFade));
    N = normalize(mix(N, roadN, asphaltMask));
  }

  // Sun-weathered dusty coastal gravel turnout berm alongside Highway 1 (fades smoothly at distance!)
  let bermFade = 1.0 - smoothstep(95.0, 240.0, dist);
  let bermMask = smoothstep(6.65 - fwOff, 6.95 + fwOff, absOff) * (1.0 - smoothstep(7.8, 8.6, absOff)) * bermFade;
  if (bermMask > 0.001) {
    let bermCol = vec3<f32>(0.24, 0.21, 0.16) * microMod;
    albedo = mix(albedo, bermCol, bermMask * 0.80);
    baseRoughness = mix(baseRoughness, 0.90, bermMask);
  }

  // Geometric Specular Anti-Aliasing
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = clamp(0.24 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.30);
  let roughness = sqrt(clamp(baseRoughness * baseRoughness + variance, 0.04, 0.94));

  // Combined Exact 1m LiDAR Sunset Self-Shadowing + Live 2K PCF Bridge/Car/Tree Shadows!
  let lidarSunVis = shadowAo.r;
  let horizonAo = shadowAo.g;
  let sunVis = lidarSunVis * liveShadow;

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;
  let F0 = vec3<f32>(0.04);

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

  // Deep cool-azure shadow troughs + warm sunlit bounce — high-contrast golden-hour drama!
  let cavPow = pow(clamp(cavity, 0.0, 1.0), 1.12);
  let combinedAo = mix(0.28, 1.0, cavPow * horizonAo);
  let skyFill = mix(vec3<f32>(0.09, 0.08, 0.095), vec3<f32>(0.18, 0.29, 0.54), 0.5 + 0.5 * N.y);
  let warmBounce = vec3<f32>(0.16, 0.095, 0.045) * clamp(-N.y * 0.4 + 0.45, 0.0, 1.0) * (0.35 + 0.65 * lidarSunVis);
  var color = lo * mix(0.65, 1.0, cavPow) + albedo * (skyFill + warmBounce) * combinedAo;

  // Clean golden coastal atmospheric perspective (preserves razor-sharp foreground contrast!)
  let viewDir = -V;
  let skyHaze = evalOpenWorldSky(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.025), viewDir.z)), sunDir, true);
  let heightAtten = exp(-max(y, 0.0) * 0.0042);
  let fogAmt = clamp((1.0 - exp(-dist * 0.00021 * (0.42 + 0.58 * heightAtten))) * 0.60, 0.0, 0.60);
  color = mix(color, skyHaze * 0.88, fogAmt);
  return color;
}

// Solaris Alpine Hydraulically Eroded World PBR (returns linear HDR!)
fn shadeSolarisWorldLinear(
  worldPos: vec3<f32>,
  baseN: vec3<f32>,
  cavity: f32,
  sdf: vec4<f32>,
  liveShadow: f32,
  aspDiff: vec3<f32>,
  aspNor: vec3<f32>,
  cliffDiff: vec3<f32>,
  cliffNor: vec3<f32>,
  chapNor: vec3<f32>
) -> vec3<f32> {
  let camPos = uniforms.camPosAndProjScale.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);

  let sunDir = normalize(wl.sunDirAndMode.xyz);
  let sunCol = vec3<f32>(3.85, 3.18, 2.38);

  let signedOff = sdf.x;
  let absOff = abs(signedOff);
  let phase = atan2(sdf.z, sdf.y);
  let phase01 = fract(phase / 6.2831853);
  let turnAmt = abs(sdf.w);
  let fwOff = max(fwidth(signedOff), 0.025);

  let detailFade = 1.0 - smoothstep(85.0, 400.0, dist);
  let nMacro = valueNoise2(worldPos.xz * 0.022);
  let nMeso  = valueNoise2(worldPos.xz * 0.14 + vec2<f32>(7.3, -2.1));

  let y = worldPos.y;
  let slopeUp = clamp(baseN.y, 0.0, 1.0);
  let cavPow = pow(clamp(cavity, 0.0, 1.0), 1.15);

  let wetBasalt = vec3<f32>(0.06, 0.08, 0.10);
  let beachSand = vec3<f32>(0.64, 0.54, 0.36) * (0.90 + 0.16 * nMeso);

  let meadowBright = vec3<f32>(0.20, 0.38, 0.12);
  let pineDeep     = vec3<f32>(0.065, 0.16, 0.075);
  let oliveDry     = vec3<f32>(0.32, 0.35, 0.15);
  var grassCol = mix(pineDeep, meadowBright, clamp(cavPow * 0.75 + nMacro * 0.45, 0.0, 1.0));
  grassCol = mix(grassCol, oliveDry, smoothstep(0.45, 0.85, nMacro) * 0.45);

  let strata = 0.5 + 0.5 * sin(y * 0.22 + nMacro * 9.5 + nMeso * 3.8);
  let terracotta = mix(vec3<f32>(0.32, 0.20, 0.14), vec3<f32>(0.48, 0.33, 0.23), strata * 0.45 + nMeso * 0.55);
  let alpineGranite = mix(vec3<f32>(0.18, 0.20, 0.24), vec3<f32>(0.38, 0.40, 0.44), strata * 0.35 + nMeso * 0.65);
  let alpineBlend = smoothstep(42.0, 105.0, y) * 0.78 + smoothstep(140.0, -140.0, worldPos.z) * 0.22;
  var rockCol = mix(terracotta, alpineGranite, clamp(alpineBlend, 0.0, 1.0)) * mix(vec3<f32>(0.88), cliffDiff * 2.25, 0.52 * detailFade + 0.15);

  let sandMask = smoothstep(0.4, 2.2, y) * (1.0 - smoothstep(5.5, 11.5, y)) * smoothstep(0.74, 0.90, slopeUp);
  let grassMask = smoothstep(3.5, 11.0, y) * (1.0 - smoothstep(82.0, 130.0, y)) * smoothstep(0.68, 0.86, slopeUp);

  var terrainAlbedo = mix(wetBasalt, rockCol, smoothstep(-1.0, 3.8, y));
  terrainAlbedo = mix(terrainAlbedo, beachSand, sandMask);
  terrainAlbedo = mix(terrainAlbedo, grassCol, grassMask);

  let snowLine = 92.0 + (nMacro - 0.5) * 20.0 - (1.0 - slopeUp) * 34.0;
  let snowMask = smoothstep(snowLine, snowLine + 18.0, y) * smoothstep(0.42, 0.70, slopeUp);
  terrainAlbedo = mix(terrainAlbedo, vec3<f32>(0.88, 0.92, 0.97), snowMask);

  let wetRim = 1.0 - smoothstep(0.2, 2.1, y);
  terrainAlbedo = mix(terrainAlbedo, terrainAlbedo * 0.44, wetRim * 0.65);

  var N = normalize(baseN + mix(vec3<f32>(cliffNor.x, 0.0, cliffNor.y), vec3<f32>(chapNor.x, 0.0, chapNor.y), grassMask) * (0.40 * detailFade));
  var albedo = terrainAlbedo;
  var baseRoughness = mix(0.84, 0.68, smoothstep(0.6, 0.95, slopeUp));
  baseRoughness = mix(baseRoughness, 0.34, snowMask);
  baseRoughness = mix(baseRoughness, 0.20, wetRim);

  let asphaltMask = 1.0 - smoothstep(7.22 - fwOff, 7.45 + fwOff, absOff);
  if (asphaltMask > 0.001) {
    let lineFade = 1.0 - smoothstep(130.0, 340.0, dist);
    let tireGroove = exp(-pow((absOff - 3.35) / 1.15, 2.0));
    var roadCol = vec3<f32>(0.075, 0.080, 0.090) * mix(vec3<f32>(0.92), aspDiff * 2.6, 0.55 * detailFade) * (1.0 - 0.18 * tireGroove);
    let edgeLine = 1.0 - smoothstep(0.13 - fwOff * 0.5, 0.17 + fwOff * 0.5, abs(absOff - 6.65));
    roadCol = mix(roadCol, vec3<f32>(0.90, 0.91, 0.92), edgeLine * 0.90 * lineFade);
    let centerLine = 1.0 - smoothstep(0.11 - fwOff * 0.5, 0.16 + fwOff * 0.5, absOff);
    let dashMask = smoothstep(0.04, 0.08, phase01) * (1.0 - smoothstep(0.50, 0.54, phase01));
    roadCol = mix(roadCol, vec3<f32>(0.96, 0.72, 0.16), centerLine * dashMask * 0.92 * lineFade);
    if (worldPos.x > 460.0 && abs(worldPos.z + 14.0) < 2.25 && absOff < 6.45) {
      let cx = floor((worldPos.x - 460.0) / 0.85);
      let cz = floor((worldPos.z + 16.25) / 0.85);
      let isWhite = (i32(cx + cz) & 1) == 0;
      roadCol = select(vec3<f32>(0.04, 0.04, 0.05), vec3<f32>(0.95, 0.95, 0.96), isWhite);
    }
    albedo = mix(albedo, roadCol, asphaltMask);
    baseRoughness = mix(baseRoughness, 0.50 - 0.12 * tireGroove, asphaltMask);
    N = normalize(mix(N, normalize(baseN + vec3<f32>(aspNor.x, 0.0, aspNor.y) * (0.38 * detailFade)), asphaltMask));
  }

  let curbZone = smoothstep(7.22 - fwOff, 7.38 + fwOff, absOff) * (1.0 - smoothstep(8.42 - fwOff, 8.62 + fwOff, absOff));
  let cornerMask = smoothstep(0.32, 0.72, turnAmt);
  if (curbZone > 0.001) {
    let stripeA = smoothstep(0.46, 0.54, fract(phase01 * 4.0));
    let curbPainted = mix(vec3<f32>(0.78, 0.09, 0.11), vec3<f32>(0.93, 0.92, 0.90), stripeA);
    let shoulderGravel = vec3<f32>(0.34, 0.32, 0.29) * (0.9 + 0.2 * nMeso);
    albedo = mix(albedo, mix(shoulderGravel, curbPainted, cornerMask), curbZone);
    baseRoughness = mix(baseRoughness, mix(0.82, 0.48, cornerMask), curbZone);
  }

  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = clamp(0.24 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.30);
  let roughness = sqrt(clamp(baseRoughness * baseRoughness + variance, 0.04, 0.94));

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;
  let F0 = vec3<f32>(0.04);

  var lo = vec3<f32>(0.0);
  if (NdotL > 0.0) {
    let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
    let Gv = NdotV / (NdotV * (1.0 - k) + k);
    let Gl = NdotL / (NdotL * (1.0 - k) + k);
    let F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    let spec = (D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 0.001);
    let kD = vec3<f32>(1.0) - F;
    lo = (kD * albedo / 3.14159265 + spec) * sunCol * NdotL * liveShadow;
  }

  let skyFill = mix(vec3<f32>(0.14, 0.12, 0.11), vec3<f32>(0.26, 0.42, 0.72), 0.5 + 0.5 * N.y);
  let ao = mix(0.26, 1.0, cavPow);
  var color = lo * mix(0.55, 1.0, ao) + albedo * skyFill * ao;

  let viewDir = -V;
  let skyHaze = evalOpenWorldSky(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.04), viewDir.z)), sunDir, false);
  let heightAtten = exp(-max(y, 0.0) * 0.0052);
  let fogAmt = clamp((1.0 - exp(-dist * 0.00032 * (0.42 + 0.58 * heightAtten))) * 0.62, 0.0, 0.62);
  color = mix(color, skyHaze * 0.90, fogAmt);
  return color;
}

fn shadeStudioPbr(worldPos: vec3<f32>, N: vec3<f32>, cavity: f32) -> vec3<f32> {
  let V = normalize(uniforms.camPosAndProjScale.xyz - worldPos);

  let normY = clamp((worldPos.y - uniforms.aabbMinAndPageStride.y) / max(uniforms.aabbExtentAndTotalClusters.y, 0.01), 0.0, 1.0);
  let strataBand = 0.5 + 0.5 * sin(worldPos.y * 16.0 + sin(worldPos.x * 2.6 + worldPos.z * 2.6) * 1.8);
  let cavPow = pow(clamp(cavity, 0.0, 1.0), 1.35);

  let obsidianCrevice = vec3<f32>(0.024, 0.028, 0.038);
  let volcanicBasalt  = vec3<f32>(0.095, 0.105, 0.125);
  let warmSandstone   = vec3<f32>(0.34, 0.25, 0.17);
  let gildedBronze    = vec3<f32>(0.72, 0.54, 0.30);

  var albedo = mix(obsidianCrevice, volcanicBasalt, smoothstep(0.12, 0.58, cavPow));
  albedo = mix(albedo, warmSandstone, (smoothstep(0.38, 0.88, normY) * 0.42 + strataBand * 0.16) * smoothstep(0.20, 0.72, cavPow));
  let ridgeMask = smoothstep(0.66, 0.94, cavity);
  albedo = mix(albedo, gildedBronze, ridgeMask * 0.58);

  let baseRoughness = clamp(0.62 - 0.36 * smoothstep(0.40, 0.92, cavity), 0.18, 0.78);
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = clamp(0.28 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.32);
  let roughness = sqrt(clamp(baseRoughness * baseRoughness + variance, 0.04, 0.92));
  let metallic = ridgeMask * 0.48;
  let F0 = mix(vec3<f32>(0.045), albedo, metallic);

  let L1 = normalize(vec3<f32>(0.74, 0.56, 0.36));
  let C1 = vec3<f32>(3.35, 2.72, 2.02);
  let L2 = normalize(vec3<f32>(-0.78, 0.36, -0.51));
  let C2 = vec3<f32>(0.52, 0.88, 1.48);
  let L3 = normalize(vec3<f32>(-0.18, -0.62, 0.76));
  let C3 = vec3<f32>(0.48, 0.32, 0.24);

  let NdotV = max(dot(N, V), 0.001);
  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;

  var lo = vec3<f32>(0.0);
  let lightsDir = array<vec3<f32>, 3>(L1, L2, L3);
  let lightsCol = array<vec3<f32>, 3>(C1, C2, C3);
  for (var i = 0u; i < 3u; i = i + 1u) {
    let L = lightsDir[i];
    let H = normalize(V + L);
    let NdotL = max(dot(N, L), 0.0);
    if (NdotL > 0.0) {
      let NdotH = max(dot(N, H), 0.0);
      let VdotH = max(dot(V, H), 0.0);
      let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
      let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
      let Gv = NdotV / (NdotV * (1.0 - k) + k);
      let Gl = NdotL / (NdotL * (1.0 - k) + k);
      let F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
      let spec = (D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 0.001);
      let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
      lo += (kD * albedo / 3.14159265 + spec) * lightsCol[i] * NdotL;
    }
  }

  let skyMix = 0.5 + 0.5 * N.y;
  let hemiCol = mix(vec3<f32>(0.035, 0.042, 0.058), vec3<f32>(0.14, 0.22, 0.36), skyMix);
  let ao = mix(0.14, 1.0, cavPow);
  let rim = pow(1.0 - NdotV, 3.2) * smoothstep(0.18, 0.92, cavity) * 0.65;
  let rimColor = vec3<f32>(0.38, 0.72, 1.05);

  let color = lo * mix(0.32, 1.0, ao) + albedo * hemiCol * ao + rim * rimColor;
  let mapped = acesFilm(color * 1.15);
  return pow(mapped, vec3<f32>(1.0 / 2.2));
}

fn finalizeOpenWorldPbr(linCol: vec3<f32>) -> vec3<f32> {
  if (wl.shadowParams.z > 0.5) {
    return max(linCol, vec3<f32>(0.0));
  }
  let mapped = acesFilm(linCol * 1.04);
  return pow(mapped, vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNormal);
  let visMode = uniforms.params0.y;
  let isOpenWorld = (uniforms.params0.z & 64u) != 0u;
  let isBigSur = (uniforms.params0.z & 128u) != 0u;

  var sdf = vec4<f32>(100.0, 0.0, 0.0, 0.0);
  var orthoSrgb = vec3<f32>(0.5);
  var shadowAo = vec4<f32>(1.0);
  let sunDir = normalize(wl.sunDirAndMode.xyz);
  var liveShadow = 1.0;
  var aspDiff = vec3<f32>(0.5);
  var aspNor = vec3<f32>(0.0, 0.0, 1.0);
  var cliffDiff = vec3<f32>(0.5);
  var cliffNor = vec3<f32>(0.0, 0.0, 1.0);
  var chapDiff = vec3<f32>(0.5);
  var chapNor = vec3<f32>(0.0, 0.0, 1.0);

  // `isOpenWorld` is derived strictly from uniform buffer -> 100% uniform control flow!
  // Skips 12 unused terrain texture fetches + 9-tap shadow PCF on every pixel of Studio models!
  if (isOpenWorld) {
    let worldUv = clamp(
      (in.worldPos.xz - uniforms.aabbMinAndPageStride.xz) / max(uniforms.aabbExtentAndTotalClusters.xz, vec2<f32>(0.01)),
      vec2<f32>(0.0),
      vec2<f32>(1.0)
    );
    sdf = textureSampleLevel(roadSdfTex, roadSdfSampler, worldUv, 0.0);
    orthoSrgb = textureSample(orthoTex, orthoSampler, worldUv).rgb;
    shadowAo = textureSample(shadowAoTex, clampSampler, worldUv);
    liveShadow = sampleLiveShadowPCF(in.worldPos, N, sunDir);

    aspDiff = pow(textureSample(detailDiffArray, detailSampler, in.worldPos.xz * 0.16, 0).rgb, vec3<f32>(2.2));
    aspNor  = textureSample(detailNorArray, detailSampler, in.worldPos.xz * 0.16, 0).xyz * 2.0 - 1.0;

    let wTri = pow(abs(N), vec3<f32>(4.0));
    let ws = wTri / max(wTri.x + wTri.y + wTri.z, 1e-4);
    let cDx = textureSample(detailDiffArray, detailSampler, in.worldPos.zy * 0.055, 1).rgb;
    let cDy = textureSample(detailDiffArray, detailSampler, in.worldPos.xz * 0.055, 1).rgb;
    let cDz = textureSample(detailDiffArray, detailSampler, in.worldPos.xy * 0.055, 1).rgb;
    cliffDiff = pow(cDx * ws.x + cDy * ws.y + cDz * ws.z, vec3<f32>(2.2));
    let cNx = textureSample(detailNorArray, detailSampler, in.worldPos.zy * 0.055, 1).xyz * 2.0 - 1.0;
    let cNz = textureSample(detailNorArray, detailSampler, in.worldPos.xy * 0.055, 1).xyz * 2.0 - 1.0;
    cliffNor = cNx * ws.x + cNz * (1.0 - ws.x);

    chapDiff = pow(textureSample(detailDiffArray, detailSampler, in.worldPos.xz * 0.085, 2).rgb, vec3<f32>(2.2));
    chapNor  = textureSample(detailNorArray, detailSampler, in.worldPos.xz * 0.085, 2).xyz * 2.0 - 1.0;
  }

  let Lkey = select(normalize(vec3<f32>(0.62, 0.72, 0.32)), sunDir, isOpenWorld);
  let ndl = 0.34 + 0.66 * max(dot(N, Lkey), 0.0);

  var rgb = vec3<f32>(0.0);

  if (visMode == 0u) {
    if (isBigSur) {
      let lin = shadeBigSurLidarLinear(
        in.worldPos, N, in.cavity, sdf, orthoSrgb, shadowAo, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapDiff, chapNor
      );
      rgb = finalizeOpenWorldPbr(lin);
    } else if (isOpenWorld) {
      let lin = shadeSolarisWorldLinear(
        in.worldPos, N, in.cavity, sdf, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapNor
      );
      rgb = finalizeOpenWorldPbr(lin);
    } else {
      rgb = shadeStudioPbr(in.worldPos, N, in.cavity);
    }
  } else if (visMode == 1u) {
    let h = hashU32(in.clusterId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.58 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.74 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    var base = hsvToRgb(hue, sat, val);
    if (isOpenWorld && abs(sdf.x) < 7.4) {
      base = mix(base, base * 0.58 + vec3<f32>(0.08), 0.38);
    }
    rgb = base * ndl * mix(0.65, 1.05, in.cavity);
  } else if (visMode == 2u) {
    var base = lodHeatmapColor(in.lodLevel);
    if (isOpenWorld && abs(sdf.x) < 7.4) {
      base = mix(base, vec3<f32>(1.0), 0.14);
    }
    rgb = base * ndl * mix(0.68, 1.05, in.cavity);
  } else if (visMode == 3u) {
    var pbr: vec3<f32>;
    if (isBigSur) {
      let lin = shadeBigSurLidarLinear(
        in.worldPos, N, in.cavity, sdf, orthoSrgb, shadowAo, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapDiff, chapNor
      );
      pbr = pow(acesFilm(lin * 1.04), vec3<f32>(1.0 / 2.2));
    } else if (isOpenWorld) {
      let lin = shadeSolarisWorldLinear(
        in.worldPos, N, in.cavity, sdf, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapNor
      );
      pbr = pow(acesFilm(lin * 1.04), vec3<f32>(1.0 / 2.2));
    } else {
      pbr = shadeStudioPbr(in.worldPos, N, in.cavity);
    }
    let dBary = fwidth(in.bary);
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, in.bary);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    let derivMag = clamp(length(dBary) * 1.65, 0.0, 1.0);
    let wireCol = mix(vec3<f32>(0.22, 0.94, 1.0), vec3<f32>(1.0, 0.68, 0.20), derivMag);
    rgb = mix(pbr * 0.80, wireCol, edgeFactor * 0.72);
  } else if (visMode == 4u) {
    var pbr: vec3<f32>;
    if (isBigSur) {
      let lin = shadeBigSurLidarLinear(
        in.worldPos, N, in.cavity, sdf, orthoSrgb, shadowAo, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapDiff, chapNor
      );
      pbr = pow(acesFilm(lin * 1.04), vec3<f32>(1.0 / 2.2));
    } else if (isOpenWorld) {
      let lin = shadeSolarisWorldLinear(
        in.worldPos, N, in.cavity, sdf, liveShadow,
        aspDiff, aspNor, cliffDiff, cliffNor, chapNor
      );
      pbr = pow(acesFilm(lin * 1.04), vec3<f32>(1.0 / 2.2));
    } else {
      pbr = shadeStudioPbr(in.worldPos, N, in.cavity);
    }
    let loadFrame = pageLoadFrames[in.pageId];
    let curFrame = uniforms.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 48.0);
    let isRoot = in.pageId == 0u;
    let pageTint = select(vec3<f32>(0.12, 0.96, 1.0), vec3<f32>(0.98, 0.52, 0.14), isRoot);
    rgb = mix(pbr * 0.68, pageTint * 1.35, clamp(pulse * 0.92 + select(0.0, 0.22, isRoot), 0.0, 1.0));
  } else {
    rgb = N * 0.5 + 0.5;
  }

  return vec4<f32>(rgb, 1.0);
}

struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) ndc: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var out: SkyOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 1.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  out.ndc = vec2<f32>(x, y);
  return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
  let isOpenWorld = (uniforms.params0.z & 64u) != 0u;
  let isBigSur = (uniforms.params0.z & 128u) != 0u;
  let visMode = uniforms.params0.y;
  if (isOpenWorld) {
    let pNear = uniforms.invViewProj * vec4<f32>(in.ndc, 0.0, 1.0);
    let pFar  = uniforms.invViewProj * vec4<f32>(in.ndc, 1.0, 1.0);
    let dir = normalize((pFar.xyz / pFar.w) - (pNear.xyz / pNear.w));
    let sunDir = normalize(wl.sunDirAndMode.xyz);
    let skyLin = evalOpenWorldSky(dir, sunDir, isBigSur);
    if (visMode == 0u && wl.shadowParams.z > 0.5) {
      return vec4<f32>(max(skyLin, vec3<f32>(0.0)), 0.0);
    }
    let mapped = acesFilm(skyLin * 1.02);
    return vec4<f32>(pow(mapped, vec3<f32>(1.0 / 2.2)), 0.0);
  }

  let center = vec2<f32>(0.48, 0.45);
  let d = length((in.uv - center) * vec2<f32>(1.25, 1.0));
  let topCol = vec3<f32>(0.015, 0.022, 0.038);
  let midCol = vec3<f32>(0.068, 0.088, 0.132);
  let warmHorizon = vec3<f32>(0.085, 0.058, 0.042);
  let botCol = vec3<f32>(0.012, 0.015, 0.022);
  let vertical = mix(topCol, botCol, smoothstep(0.0, 1.0, in.uv.y));
  let halo = mix(midCol, vertical, smoothstep(0.04, 0.88, d));
  let rimWarm = warmHorizon * exp(-pow((in.uv.y - 0.56) * 4.5, 2.0)) * (1.0 - smoothstep(0.15, 0.95, d)) * 0.55;
  return vec4<f32>(halo + rimWarm, 0.0);
}
