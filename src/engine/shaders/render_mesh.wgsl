// GPU-Driven Programmable Vertex Pulling Renderer + Studio PBR & Diagnostic Visualizations

struct Uniforms {
  viewProj: mat4x4<f32>,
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
  params0: vec4<u32>, // x = frameIndex, y = visMode, z = flags, w = maxVisibleClusters
  params1: vec4<f32>, // x = timeSec, y = nearPlane, z = viewportW, w = viewportH
  hizInfo: vec4<u32>, // x = hizW0, y = hizH0, z = maxMip, w = prevHizValid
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
  if (n.z < 0.0) {
    let oldX = n.x;
    n.x = (1.0 - abs(n.y)) * select(-1.0, 1.0, oldX >= 0.0);
    n.y = (1.0 - abs(oldX)) * select(-1.0, 1.0, n.y >= 0.0);
  }
  return normalize(n);
}

fn decodeOctNormal12(w2: u32) -> vec3<f32> {
  let ox = (f32(w2 & 0xFFFu) - 2048.0) / 2047.0;
  let oy = (f32((w2 >> 12u) & 0xFFFu) - 2048.0) / 2047.0;
  return decodeOctNormal(ox, oy);
}

fn decodeOctNormal10(w1: u32) -> vec3<f32> {
  let ox = (f32((w1 >> 4u) & 0x3FFu) - 512.0) / 511.0;
  let oy = (f32((w1 >> 14u) & 0x3FFu) - 512.0) / 511.0;
  return decodeOctNormal(ox, oy);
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
  let vertCount = cl.vertCountTriCnt & 0xFFFFu;
  let triCount = (cl.vertCountTriCnt >> 16u) & 0x7FFFu;
  let isWide = (cl.vertCountTriCnt & 0x80000000u) != 0u;

  let triIdx = vertexIndex / 3u;
  let corner = vertexIndex - triIdx * 3u;

  if (triIdx >= triCount) {
    // Degenerate vertex outside clip volume -> zero fragment work
    out.clipPos = vec4<f32>(0.0, 0.0, 2.0, 1.0);
    return out;
  }

  let pageStrideWords = bitcast<u32>(uniforms.aabbMinAndPageStride.w);
  let clusterBaseWord = vis.pageSlot * pageStrideWords + cl.clusterDataOff;

  let vertSectionWords = select(2u + vertCount * 2u, vertCount * 3u, isWide);
  let idxByte = triIdx * 3u + corner;
  let idxWord = pagePool[clusterBaseWord + vertSectionWords + (idxByte >> 2u)];
  let localVert = (idxWord >> ((idxByte & 3u) * 8u)) & 0xFFu;

  var gx: u32;
  var gy: u32;
  var gz: u32;
  var worldNormal: vec3<f32>;
  var cavity: f32;

  if (isWide) {
    // Wide 12-byte vertex on exact 18-bit global lattice
    let vBase = clusterBaseWord + localVert * 3u;
    let w0 = pagePool[vBase + 0u];
    let w1 = pagePool[vBase + 1u];
    let w2 = pagePool[vBase + 2u];
    gx = w0 & 0x3FFFFu;
    gy = (w0 >> 18u) | ((w1 & 0xFu) << 14u);
    gz = (w1 >> 4u) & 0x3FFFFu;
    worldNormal = decodeOctNormal12(w2);
    cavity = f32((w2 >> 24u) & 0xFFu) / 255.0;
  } else {
    // Compact 8-byte vertex: 2-word 18-bit origin + 12-bit local delta -> bit-exact 18-bit global lattice!
    let h0 = pagePool[clusterBaseWord + 0u];
    let h1 = pagePool[clusterBaseWord + 1u];
    let ox = h0 & 0x3FFFFu;
    let oy = (h0 >> 18u) | ((h1 & 0xFu) << 14u);
    let oz = (h1 >> 4u) & 0x3FFFFu;

    let vBase = clusterBaseWord + 2u + localVert * 2u;
    let w0 = pagePool[vBase + 0u];
    let w1 = pagePool[vBase + 1u];
    let dx = w0 & 0xFFFu;
    let dy = (w0 >> 12u) & 0xFFFu;
    let dz = (w0 >> 24u) | ((w1 & 0xFu) << 8u);
    gx = ox + dx;
    gy = oy + dy;
    gz = oz + dz;
    worldNormal = decodeOctNormal10(w1);
    cavity = f32((w1 >> 24u) & 0xFFu) / 255.0;
  }

  let invMax = 1.0 / 65535.0;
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

// Perceptual hash color for Micro-LOD cluster visualization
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
    case 0u: { return vec3<f32>(0.24, 0.94, 0.98); } // LOD 0: electric cyan (full native detail)
    case 1u: { return vec3<f32>(0.22, 0.88, 0.56); } // LOD 1: emerald
    case 2u: { return vec3<f32>(0.68, 0.90, 0.24); } // LOD 2: chartreuse
    case 3u: { return vec3<f32>(0.98, 0.78, 0.18); } // LOD 3: amber gold
    case 4u: { return vec3<f32>(0.98, 0.45, 0.18); } // LOD 4: tangerine
    case 5u: { return vec3<f32>(0.92, 0.20, 0.38); } // LOD 5: crimson
    case 6u: { return vec3<f32>(0.68, 0.16, 0.72); } // LOD 6: orchid
    default: { return vec3<f32>(0.36, 0.18, 0.78); } // LOD 7+: deep violet (coarse root)
  }
}

fn acesFilm(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51;
  let b = 0.03;
  let c = 2.43;
  let d = 0.59;
  let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn shadeStudioPbr(worldPos: vec3<f32>, N: vec3<f32>, cavity: f32) -> vec3<f32> {
  let V = normalize(uniforms.camPosAndProjScale.xyz - worldPos);

  // Sculpted dark obsidian basalt in crevices, weathered bronze-travertine strata on cliffs,
  // and subtle gilded mineral sheen on sharp chiseled crests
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
  // Geometric Specular Anti-Aliasing (screen-space normal variance roughness filtering)
  // Eliminates sub-pixel specular shimmering during motion and across micro-LOD transitions!
  let dndu = dpdx(N);
  let dndv = dpdy(N);
  let variance = clamp(0.28 * (dot(dndu, dndu) + dot(dndv, dndv)), 0.0, 0.32);
  let roughness = sqrt(clamp(baseRoughness * baseRoughness + variance, 0.04, 0.92));
  let metallic = ridgeMask * 0.48;
  let F0 = mix(vec3<f32>(0.045), albedo, metallic);

  // Dramatic gallery 3-point lighting: raking golden key sun, cool cobalt sky fill, luminous rim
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

  // Rich crevice AO + cool azure Fresnel edge rim + subtle vertical elevation bounce
  let skyMix = 0.5 + 0.5 * N.y;
  let hemiCol = mix(vec3<f32>(0.035, 0.042, 0.058), vec3<f32>(0.14, 0.22, 0.36), skyMix);
  let ao = mix(0.14, 1.0, cavPow);
  let rim = pow(1.0 - NdotV, 3.2) * smoothstep(0.18, 0.92, cavity) * 0.65;
  let rimColor = vec3<f32>(0.38, 0.72, 1.05);

  let color = lo * mix(0.32, 1.0, ao) + albedo * hemiCol * ao + rim * rimColor;
  let mapped = acesFilm(color * 1.15);
  return pow(mapped, vec3<f32>(1.0 / 2.2));
}

@fragment
fn fs_main(in: VsOut) -> @location(0) vec4<f32> {
  let N = normalize(in.worldNormal);
  let visMode = uniforms.params0.y;
  let Lkey = normalize(vec3<f32>(0.62, 0.72, 0.32));
  let ndl = 0.32 + 0.68 * max(dot(N, Lkey), 0.0);

  var rgb = vec3<f32>(0.0);

  if (visMode == 0u) {
    rgb = shadeStudioPbr(in.worldPos, N, in.cavity);
  } else if (visMode == 1u) {
    // Micro-LOD Cluster Colorization
    let h = hashU32(in.clusterId * 2654435761u + 17u);
    let hue = f32(h & 0xFFFFu) / 65535.0;
    let sat = 0.58 + 0.28 * (f32((h >> 16u) & 0xFFu) / 255.0);
    let val = 0.74 + 0.22 * (f32((h >> 24u) & 0xFFu) / 255.0);
    let base = hsvToRgb(hue, sat, val);
    rgb = base * ndl * mix(0.65, 1.05, in.cavity);
  } else if (visMode == 2u) {
    // Micro-LOD Depth Heatmap
    let base = lodHeatmapColor(in.lodLevel);
    rgb = base * ndl * mix(0.68, 1.05, in.cavity);
  } else if (visMode == 3u) {
    // Analytical Wireframe & Adaptive Triangle Density Overlay
    let pbr = shadeStudioPbr(in.worldPos, N, in.cavity);
    let dBary = fwidth(in.bary);
    let edgeDist = smoothstep(vec3<f32>(0.0), dBary * 0.95, in.bary);
    let edgeFactor = 1.0 - min(min(edgeDist.x, edgeDist.y), edgeDist.z);
    let derivMag = clamp(length(dBary) * 1.65, 0.0, 1.0);
    let wireCol = mix(vec3<f32>(0.22, 0.94, 1.0), vec3<f32>(1.0, 0.68, 0.20), derivMag);
    rgb = mix(pbr * 0.82, wireCol, edgeFactor * 0.68);
  } else if (visMode == 4u) {
    // Streaming & Residency Pulse (glows cyan/gold for newly arrived pages!)
    let pbr = shadeStudioPbr(in.worldPos, N, in.cavity);
    let loadFrame = pageLoadFrames[in.pageId];
    let curFrame = uniforms.params0.x;
    let age = select(1000u, curFrame - loadFrame, curFrame >= loadFrame);
    let pulse = exp(-f32(age) / 38.0);
    let isRoot = in.pageId == 0u;
    let pageTint = select(vec3<f32>(0.18, 0.92, 1.0), vec3<f32>(0.95, 0.55, 0.15), isRoot);
    rgb = mix(pbr * 0.75, pageTint * 1.25, pulse * 0.82 + select(0.0, 0.18, isRoot));
  } else {
    // World Normal inspection
    rgb = N * 0.5 + 0.5;
  }

  // Alpha = 1.0 marks valid rendered geometry pixels (enables exact 0-pixel crack/hole verification)
  return vec4<f32>(rgb, 1.0);
}

// Clean atmospheric dark-studio backdrop (alpha = 0.0 so benchmark masks geometry pixels with 100% precision)
struct SkyOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
};

@vertex
fn vs_sky(@builtin(vertex_index) vid: u32) -> SkyOut {
  var out: SkyOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 0.99999, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  return out;
}

@fragment
fn fs_sky(in: SkyOut) -> @location(0) vec4<f32> {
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
