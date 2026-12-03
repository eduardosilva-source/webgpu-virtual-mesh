// Open-World Companion Shaders (Golden-Hour California Pacific Sunset + Live 2K PCF Shadows + Linear HDR):
//   1. Animated Pacific / Mediterranean Ocean Surface with Breaking Coastal Surf & Golden Sunset Glitter
//   2. Physical Dual-Lobe Clearcoat Automotive PBR (Khronos 203K-Tri Supercar), Textured Bixby Bridge (Poly Haven PBR),
//      & 4,200 Instanced California Monterey Cypress / Coastal Pine Trees with Sunset Subsurface Backlighting
//   3. Depth-Only 2048x2048 Directional Sun Shadow Caster Pass (Bridge + Guardrails + Supercar + 4,200 Trees!)
//   4. Electric-Cyan 3D Frozen Frustum Wireframe Visualizer for "Freeze & Fly Up" X-Ray mode!

struct SceneUniforms {
  viewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,  // xyz = camPos, w = timeSec
  sunDirAndVis: vec4<f32>,   // xyz = sunDir, w = visMode (0 = PBR, >0 = X-Ray tint)
  worldBounds: vec4<f32>,    // xy = aabbMin.xz, zw = aabbExtent.xz
};

struct WorldLightUniforms {
  shadowViewProj: mat4x4<f32>,
  sunDirAndMode: vec4<f32>,  // xyz = sunDir, w = isBigSur (1.0 or 0.0)
  shadowParams: vec4<f32>,   // x = 1/2048, y = halfExtent, z = hdrOutput (1.0 or 0.0), w = hasLiveShadow
  fogAndTime: vec4<f32>,     // x = timeSec, y = exposure, z = pad, w = pad
};

struct ObjectUniforms {
  model: mat4x4<f32>,
  emissiveBoost: vec4<f32>,  // x = emissive scale (e.g. brake light flare!), yzw = tint
};

struct TreeInstance {
  posAndScale: vec4<f32>,    // xyz = world pos, w = scale
  rotAndTint: vec4<f32>,     // x = cosRot, y = sinRot, z = tint01, w = pad
};

struct ShadowPassUniforms {
  shadowViewProj: mat4x4<f32>,
};

@group(0) @binding(0) var<uniform> scene: SceneUniforms;

@group(1) @binding(0) var<uniform> wl: WorldLightUniforms;
@group(1) @binding(1) var shadowMapTex: texture_depth_2d;
@group(1) @binding(2) var shadowCmpSampler: sampler_comparison;
@group(1) @binding(3) var shadowAoTex: texture_2d<f32>;
@group(1) @binding(4) var clampSampler: sampler;
@group(1) @binding(5) var detailDiffArray: texture_2d_array<f32>;
@group(1) @binding(6) var detailNorArray: texture_2d_array<f32>;
@group(1) @binding(7) var detailSampler: sampler;

@group(2) @binding(0) var<uniform> obj: ObjectUniforms;
@group(2) @binding(1) var<storage, read> treeInstances: array<TreeInstance>;

fn acesFilm(x: vec3<f32>) -> vec3<f32> {
  let a = 2.51; let b = 0.03; let c = 2.43; let d = 0.59; let e = 0.14;
  return clamp((x * (a * x + b)) / (x * (c * x + d) + e), vec3<f32>(0.0), vec3<f32>(1.0));
}

fn finalizeOutput(linCol: vec3<f32>) -> vec4<f32> {
  if (wl.shadowParams.z > 0.5) {
    return vec4<f32>(max(linCol, vec3<f32>(0.0)), 1.0);
  }
  let mapped = acesFilm(linCol * 1.02);
  return vec4<f32>(pow(mapped, vec3<f32>(1.0 / 2.2)), 1.0);
}

fn evalAtmosphereSky(dir: vec3<f32>, sunDir: vec3<f32>, isBigSur: bool) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);

  if (isBigSur) {
    // Cinematic Golden-Hour California Pacific Sunset Sky!
    let zenithCol = vec3<f32>(0.048, 0.125, 0.34);
    let midCol    = vec3<f32>(0.22, 0.30, 0.52);
    let coolHoriz = vec3<f32>(0.54, 0.50, 0.58);
    let warmHoriz = vec3<f32>(1.18, 0.56, 0.24);

    let midT = pow(1.0 - up, 1.45);
    let horizT = pow(1.0 - up, 4.2);
    var sky = mix(zenithCol, midCol, midT);
    let horizTint = mix(coolHoriz, warmHoriz, pow(sunDot, 1.8) * 0.85 + 0.15);
    sky = mix(sky, horizTint, horizT * 0.90);

    // Rich golden Mie forward scattering + warm solar halo
    sky += vec3<f32>(1.45, 0.68, 0.24) * pow(sunDot, 6.0) * 0.42;
    sky += vec3<f32>(2.20, 1.25, 0.52) * pow(sunDot, 42.0) * 0.85;
    return sky;
  }

  let horizon = pow(1.0 - up, 3.6);
  let midSky = pow(1.0 - up, 1.4);
  var sky = mix(vec3<f32>(0.075, 0.25, 0.68), vec3<f32>(0.26, 0.52, 0.88), midSky);
  sky = mix(sky, vec3<f32>(0.82, 0.86, 0.92), horizon * 0.78);
  sky += vec3<f32>(1.25, 0.82, 0.44) * (pow(sunDot, 5.0) * 0.36 + pow(sunDot, 38.0) * 0.72);
  return sky;
}

// 3x3 PCF live directional shadow sampling (100% uniform control flow for WGSL validation!)
fn sampleLiveShadowPCF(worldPos: vec3<f32>, N: vec3<f32>, sunDir: vec3<f32>) -> f32 {
  let biasPos = worldPos + N * 0.28 + sunDir * 0.18;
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

fn worldToTerrainUv(xz: vec2<f32>) -> vec2<f32> {
  return clamp((xz - scene.worldBounds.xy) / max(scene.worldBounds.zw, vec2<f32>(1.0)), vec2<f32>(0.0), vec2<f32>(1.0));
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
  return mix(
    mix(hash21(i), hash21(i + vec2<f32>(1.0, 0.0)), u.x),
    mix(hash21(i + vec2<f32>(0.0, 1.0)), hash21(i + vec2<f32>(1.0, 1.0)), u.x),
    u.y
  );
}

// =========================================================================
// 1. ANIMATED PACIFIC GOLDEN-HOUR OCEAN + BREAKING WHITE COASTAL SURF
// =========================================================================
struct OceanOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
};

@vertex
fn vs_ocean(@builtin(vertex_index) vid: u32) -> OceanOut {
  // Huge 32km x 32km Pacific Ocean horizon plane -> ZERO hard distant water cutoff edge!
  let corners = array<vec2<f32>, 6>(
    vec2<f32>(-16000.0, -16000.0),
    vec2<f32>(-16000.0,  16000.0),
    vec2<f32>( 16000.0,  16000.0),
    vec2<f32>(-16000.0, -16000.0),
    vec2<f32>( 16000.0,  16000.0),
    vec2<f32>( 16000.0, -16000.0)
  );
  let p = corners[vid];
  let wp = vec3<f32>(p.x, 0.0, p.y);
  var out: OceanOut;
  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  return out;
}

@fragment
fn fs_ocean(in: OceanOut) -> @location(0) vec4<f32> {
  let camPos = scene.camPosAndTime.xyz;
  let t = scene.camPosAndTime.w;
  let sunDir = normalize(wl.sunDirAndMode.xyz);
  let isBigSur = wl.sunDirAndMode.w > 0.5;
  let visMode = u32(scene.sunDirAndVis.w + 0.5);

  let toCam = camPos - in.worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);

  // Sample coastline proximity mask (B channel of big_sur_shadow_ao.png) + live bridge/rock shadow!
  let wUv = worldToTerrainUv(in.worldPos.xz);
  let inDomain = step(scene.worldBounds.x, in.worldPos.x) *
                 step(in.worldPos.x, scene.worldBounds.x + scene.worldBounds.z) *
                 step(scene.worldBounds.y, in.worldPos.z) *
                 step(in.worldPos.z, scene.worldBounds.y + scene.worldBounds.w);
  let shadowAo = textureSample(shadowAoTex, clampSampler, wUv);
  let coastProx = shadowAo.b * inDomain;
  let liveShadow = sampleLiveShadowPCF(in.worldPos, vec3<f32>(0.0, 1.0, 0.0), sunDir);

  // Rich multi-octave Pacific swell + crisp wind chop normal contrast (visible even looking East!)
  let atten = 1.0 / ((1.0 + dist * 0.0022) * (1.0 + dist * 0.0022));
  let p = in.worldPos.xz;
  let d1 = vec2<f32>( 0.88,  0.47);
  let d2 = vec2<f32>(-0.56,  0.83);
  let d3 = vec2<f32>( 0.24, -0.97);
  let d4 = vec2<f32>(-0.94, -0.34);
  let d5 = vec2<f32>( 0.69, -0.72);

  let c1 = cos(dot(p, d1) * 0.085 + t * 1.10) * 0.068;
  let c2 = cos(dot(p, d2) * 0.19  - t * 1.45) * 0.052;
  let c3 = cos(dot(p, d3) * 0.42  + t * 1.95) * 0.036 * (1.0 - smoothstep(260.0, 880.0, dist));
  let c4 = cos(dot(p, d4) * 0.88  - t * 2.45) * 0.024 * (1.0 - smoothstep(120.0, 380.0, dist));
  let c5 = cos(dot(p, d5) * 1.85  + t * 3.10) * 0.016 * (1.0 - smoothstep(55.0, 175.0, dist));

  let gx = (d1.x * c1 + d2.x * c2 + d3.x * c3 + d4.x * c4 + d5.x * c5) * atten;
  let gz = (d1.y * c1 + d2.y * c2 + d3.y * c3 + d4.y * c4 + d5.y * c5) * atten;
  let N = normalize(vec3<f32>(gx, 1.0, gz));

  // Rich California Pacific Ocean palette: deep sapphire-indigo offshore -> emerald-turquoise cove bathymetry!
  let deepCol = select(vec3<f32>(0.006, 0.044, 0.145), vec3<f32>(0.005, 0.034, 0.115), isBigSur);
  let coveCol = select(vec3<f32>(0.015, 0.22, 0.30), vec3<f32>(0.012, 0.195, 0.245), isBigSur);
  let swellTint = 0.5 + 0.5 * sin(dot(p, d1) * 0.085 + t * 1.10);
  let shallowBlend = clamp(coastProx * 1.65 + (1.0 - smoothstep(420.0, 1080.0, length(in.worldPos.xz))) * 0.32, 0.0, 1.0);
  var waterBase = mix(deepCol, coveCol, shallowBlend);
  // Subtle turquoise subsurface light scatter through sunlit wave crests!
  waterBase += vec3<f32>(0.008, 0.065, 0.085) * pow(swellTint, 2.2) * (0.45 + 0.55 * shallowBlend);

  // Schlick Fresnel sky reflection + blazing molten-gold Pacific sunset glitter ribbon!
  let NdotV = max(dot(N, V), 0.001);
  let fresnel = 0.022 + 0.978 * pow(1.0 - NdotV, 4.5);
  let R = reflect(-V, N);
  let skyRefl = evalAtmosphereSky(vec3<f32>(R.x, max(R.y, 0.02), R.z), sunDir, isBigSur);

  let H = normalize(V + sunDir);
  let specTight = pow(max(dot(N, H), 0.0), 420.0) * 9.5 * (0.28 + 0.72 * atten);
  let specBroad = pow(max(dot(N, H), 0.0), 42.0) * 0.55;
  let sunSpecCol = select(vec3<f32>(1.45, 1.08, 0.68), vec3<f32>(2.60, 1.32, 0.48), isBigSur);
  let sunSpec = sunSpecCol * (specTight + specBroad) * liveShadow;

  var color = mix(waterBase, skyRefl * 0.76, clamp(fresnel * 0.78, 0.04, 0.88)) + sunSpec;

  // Animated breaking white Pacific coastal surf & lacy sea foam bands crashing along Big Sur coves & sea stacks!
  if (isBigSur) {
    let nSurf = valueNoise2(in.worldPos.xz * 0.11 + vec2<f32>(t * 0.32, -t * 0.20));
    let nFine = valueNoise2(in.worldPos.xz * 0.48 - vec2<f32>(t * 0.45, t * 0.24));
    let swellBreak = 0.5 + 0.5 * sin(coastProx * 26.0 - t * 2.3 + nSurf * 6.0);
    let lacyOuter = smoothstep(0.06, 0.62, coastProx) * smoothstep(0.42, 0.86, swellBreak * 0.68 + nFine * 0.45);
    let foamInner = smoothstep(0.46, 0.90, coastProx) * (0.48 + 0.52 * nFine);
    // Crisp fine directional wind-chop whitecaps (no blurry low-frequency circles!)
    let chopA = valueNoise2(in.worldPos.xz * 0.42 + vec2<f32>(t * 0.35, -t * 0.15));
    let chopB = valueNoise2(in.worldPos.xz * 1.15 - vec2<f32>(t * 0.40, t * 0.30));
    let whitecap = smoothstep(0.78, 0.94, chopA * 0.6 + chopB * 0.4) * pow(swellTint, 3.0) * 0.22 * (1.0 - smoothstep(260.0, 900.0, dist));
    let foamAmt = clamp(max(max(lacyOuter * 0.88, foamInner), whitecap), 0.0, 0.94);
    let foamCol = mix(vec3<f32>(0.68, 0.76, 0.84), vec3<f32>(1.28, 1.02, 0.82), 0.62 * liveShadow);
    color = mix(color, foamCol, foamAmt);
  }

  // Smooth horizon atmospheric blend into endless golden Pacific sunset sky!
  let viewDir = -V;
  let horizonSky = evalAtmosphereSky(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.02), viewDir.z)), sunDir, isBigSur);
  let fogAmt = clamp(1.0 - exp(-dist * 0.00022), 0.0, 0.95);
  color = mix(color, horizonSky * 0.90, fogAmt);

  if (visMode != 0u) {
    return vec4<f32>(vec3<f32>(0.028, 0.062, 0.115), 1.0);
  }

  return finalizeOutput(color);
}

// =========================================================================
// 2. SHARED WORLD MESHES (Bixby Bridge + Khronos 203K-Tri Supercar + 4,200 Cypress Trees)
// =========================================================================
struct MeshIn {
  @location(0) pos: vec3<f32>,
  @location(1) normal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) matParams: vec3<f32>, // x = metallic, y = roughness, z = emissive (>=0) or matTag (<0)
};

struct MeshOut {
  @builtin(position) clipPos: vec4<f32>,
  @location(0) worldPos: vec3<f32>,
  @location(1) worldNormal: vec3<f32>,
  @location(2) color: vec3<f32>,
  @location(3) matParams: vec3<f32>,
};

@vertex
fn vs_mesh(in: MeshIn) -> MeshOut {
  let wp4 = obj.model * vec4<f32>(in.pos, 1.0);
  let wn = normalize((obj.model * vec4<f32>(in.normal, 0.0)).xyz);
  var out: MeshOut;
  out.clipPos = scene.viewProj * wp4;
  out.worldPos = wp4.xyz;
  out.worldNormal = wn;
  out.color = in.color * obj.emissiveBoost.yzw;
  // Scale only positive emissive values; preserve negative material tags (-1 concrete, -2 asphalt, -3 timber)
  let emOrTag = select(in.matParams.z, in.matParams.z * obj.emissiveBoost.x, in.matParams.z >= 0.0);
  out.matParams = vec3<f32>(in.matParams.x, in.matParams.y, emOrTag);
  return out;
}

@vertex
fn vs_tree(in: MeshIn, @builtin(instance_index) instIdx: u32) -> MeshOut {
  let tr = treeInstances[instIdx];
  let sc = tr.posAndScale.w;
  let c = tr.rotAndTint.x;
  let s = tr.rotAndTint.y;
  let tint = tr.rotAndTint.z;

  // Natural non-uniform height vs canopy spread variation so coastal groves feel wild & organic!
  let scXZ = sc * (0.86 + 0.34 * fract(tint * 3.7));
  let scY  = sc * (0.88 + 0.30 * fract(tint * 2.3 + 0.4));
  let rx = (in.pos.x * c + in.pos.z * s) * scXZ;
  let ry = in.pos.y * scY;
  let rz = (-in.pos.x * s + in.pos.z * c) * scXZ;
  let wp = tr.posAndScale.xyz + vec3<f32>(rx, ry, rz);

  let nx = in.normal.x * c + in.normal.z * s;
  let nz = -in.normal.x * s + in.normal.z * c;
  let wn = normalize(vec3<f32>(nx, in.normal.y, nz));

  // Natural Big Sur coastal Monterey Cypress / Redwood evergreen tone variation (rich deep evergreen, never lime!)
  let warmTint = mix(vec3<f32>(0.74, 0.92, 0.88), vec3<f32>(1.02, 0.96, 0.78), tint);
  var out: MeshOut;
  out.clipPos = scene.viewProj * vec4<f32>(wp, 1.0);
  out.worldPos = wp;
  out.worldNormal = wn;
  out.color = in.color * warmTint;
  out.matParams = in.matParams;
  return out;
}

fn perturbNormalTriplanar(N: vec3<f32>, worldPos: vec3<f32>, layer: i32, scale: f32, strength: f32) -> vec3<f32> {
  let w = pow(abs(N), vec3<f32>(4.0));
  let ws = w / max(w.x + w.y + w.z, 1e-4);
  let nx = textureSample(detailNorArray, detailSampler, worldPos.zy * scale, layer).xyz * 2.0 - 1.0;
  let ny = textureSample(detailNorArray, detailSampler, worldPos.xz * scale, layer).xyz * 2.0 - 1.0;
  let nz = textureSample(detailNorArray, detailSampler, worldPos.xy * scale, layer).xyz * 2.0 - 1.0;
  let worldPerturb = vec3<f32>(
    ny.x * ws.y + nz.x * ws.z,
    nx.y * ws.x + nz.y * ws.z,
    nx.x * ws.x + ny.y * ws.y
  );
  return normalize(N + worldPerturb * strength);
}

fn sampleTriplanarDiff(N: vec3<f32>, worldPos: vec3<f32>, layer: i32, scale: f32) -> vec3<f32> {
  let w = pow(abs(N), vec3<f32>(4.0));
  let ws = w / max(w.x + w.y + w.z, 1e-4);
  let cx = textureSample(detailDiffArray, detailSampler, worldPos.zy * scale, layer).rgb;
  let cy = textureSample(detailDiffArray, detailSampler, worldPos.xz * scale, layer).rgb;
  let cz = textureSample(detailDiffArray, detailSampler, worldPos.xy * scale, layer).rgb;
  return pow(cx * ws.x + cy * ws.y + cz * ws.z, vec3<f32>(2.2));
}

@fragment
fn fs_mesh(in: MeshOut) -> @location(0) vec4<f32> {
  let baseN = normalize(in.worldNormal);
  let camPos = scene.camPosAndTime.xyz;
  let toCam = camPos - in.worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let sunDir = normalize(wl.sunDirAndMode.xyz);
  let isBigSur = wl.sunDirAndMode.w > 0.5;
  let visMode = u32(scene.sunDirAndVis.w + 0.5);

  // Sample all detail textures & shadow maps UNCONDITIONALLY (WGSL uniform control flow!)
  let detailFade = 1.0 - smoothstep(140.0, 520.0, dist);
  let concDiff = sampleTriplanarDiff(baseN, in.worldPos, 3, 0.14);
  let concN = perturbNormalTriplanar(baseN, in.worldPos, 3, 0.14, 0.45 * detailFade);
  let aspDiff = pow(textureSample(detailDiffArray, detailSampler, in.worldPos.xz * 0.17, 0).rgb, vec3<f32>(2.2));
  let aspNor = textureSample(detailNorArray, detailSampler, in.worldPos.xz * 0.17, 0).xyz * 2.0 - 1.0;
  let aspN = normalize(baseN + vec3<f32>(aspNor.x, 0.0, aspNor.y) * (0.42 * detailFade));

  let wUv = worldToTerrainUv(in.worldPos.xz);
  let shadowAo = textureSample(shadowAoTex, clampSampler, wUv);
  let liveShadow = sampleLiveShadowPCF(in.worldPos, baseN, sunDir);

  let matTag = in.matParams.z;
  let isConcrete = matTag < -0.5 && matTag > -1.5;
  let isAsphalt = matTag < -1.5 && matTag > -2.5;
  let isFoliage = matTag < -3.5;
  let emissive = max(matTag, 0.0);

  var N = baseN;
  var albedo = in.color;
  var metallic = clamp(in.matParams.x, 0.0, 1.0);
  var roughness = clamp(in.matParams.y, 0.04, 0.96);

  if (isConcrete) {
    // Real Poly Haven weathered concrete (Bixby Creek Arch Bridge!) + subtle coastal salt weathering
    N = concN;
    let concTone = mix(vec3<f32>(0.82), concDiff * 2.25, 0.62 * detailFade + 0.25);
    let weatherBand = 0.90 + 0.10 * valueNoise2(in.worldPos.xz * 0.09 + vec2<f32>(in.worldPos.y * 0.15, 0.0));
    albedo = in.color * concTone * weatherBand;
    roughness = clamp(0.76 + (0.5 - concDiff.g) * 0.25, 0.58, 0.92);
  } else if (isAsphalt) {
    // Real Poly Haven aggregate tarmac on Bixby Creek Bridge deck!
    N = aspN;
    let aspTone = mix(vec3<f32>(0.95), aspDiff * 2.6, 0.58 * detailFade + 0.18);
    albedo = in.color * aspTone;
    roughness = clamp(0.54 + (0.5 - aspDiff.r) * 0.22, 0.36, 0.78);
  } else if (isFoliage) {
    // Organic botanical needle-cluster micro-normal & dappled leaf-tuft shading (breaks up smooth canopy shapes!)
    let leafFade = 1.0 - smoothstep(80.0, 320.0, dist);
    let f1 = valueNoise2(in.worldPos.xz * 1.45 + vec2<f32>(in.worldPos.y * 1.15, -in.worldPos.y * 0.7));
    let f2 = valueNoise2(in.worldPos.xz * 3.80 - vec2<f32>(in.worldPos.y * 2.4, in.worldPos.x * 1.2));
    let f3 = valueNoise2(in.worldPos.xy * 2.25 + vec2<f32>(in.worldPos.z * 1.8, 0.0));
    let tuft = f1 * 0.55 + f2 * 0.30 + f3 * 0.15;
    N = normalize(baseN + vec3<f32>(f2 - 0.5, (f1 - 0.5) * 0.7, f3 - 0.5) * (0.95 * leafFade + 0.25));
    albedo = in.color * (0.64 + 0.72 * tuft);
    roughness = 0.86;
  }

  // Combine LiDAR terrain shadow (for canyon trees & low bridge piers) with live 2K PCF shadow!
  let terrainVis = select(1.0, shadowAo.r, isBigSur && isFoliage);
  let sunVis = liveShadow * terrainVis;

  let NdotV = max(dot(N, V), 0.001);
  let NdotL = max(dot(N, sunDir), 0.0);
  let H = normalize(V + sunDir);
  let NdotH = max(dot(N, H), 0.0);
  let VdotH = max(dot(V, H), 0.0);

  let F0 = mix(vec3<f32>(0.045), albedo, metallic);
  let a = roughness * roughness;
  let a2 = a * a;
  let k = ((roughness + 1.0) * (roughness + 1.0)) / 8.0;

  let sunCol = select(vec3<f32>(3.8, 3.15, 2.38), vec3<f32>(4.75, 2.85, 1.48), isBigSur);
  var lo = vec3<f32>(0.0);
  if (NdotL > 0.0) {
    let denomD = (NdotH * NdotH * (a2 - 1.0) + 1.0);
    let D = a2 / (3.14159265 * denomD * denomD + 1e-5);
    let Gv = NdotV / (NdotV * (1.0 - k) + k);
    let Gl = NdotL / (NdotL * (1.0 - k) + k);
    let F = F0 + (1.0 - F0) * pow(1.0 - VdotH, 5.0);
    let spec = (D * Gv * Gl * F) / max(4.0 * NdotV * NdotL, 0.001);
    let kD = (vec3<f32>(1.0) - F) * (1.0 - metallic);
    lo = (kD * albedo / 3.14159265 + spec) * sunCol * NdotL * sunVis;
  }

  // Dual-Lobe Physical Automotive Clearcoat & Smoked Glass Reflections (NO pale milky washout!)
  let R = reflect(-V, N);
  let envRaw = evalAtmosphereSky(vec3<f32>(R.x, max(R.y, 0.015), R.z), sunDir, isBigSur);
  // Darken lower-hemisphere reflection so sculpted car doors reflect dark asphalt & horizon cleanly!
  let groundRefl = select(vec3<f32>(0.055, 0.058, 0.068), vec3<f32>(0.045, 0.042, 0.048), isBigSur);
  let envRefl = mix(groundRefl, envRaw, smoothstep(-0.18, 0.16, R.y));

  let isCarPaint = (matTag >= 0.0) && (metallic > 0.55) && (roughness < 0.22);
  let isGlass = (matTag >= 0.0) && (metallic < 0.20) && (roughness < 0.09);

  var envContrib = vec3<f32>(0.0);
  if (isCarPaint) {
    // Rich Carmine Metallic base coat reflection (colored by deep red paint) + crisp dielectric clearcoat!
    let fMetal = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - NdotV, 5.0);
    let fCoat = 0.04 + 0.96 * pow(1.0 - NdotV, 5.0);
    // Razor-sharp clearcoat sun highlight!
    let coatSpec = pow(NdotH, 320.0) * 4.5 * sunVis * NdotL;
    envContrib = envRefl * (fMetal * 0.24 + vec3<f32>(fCoat * 0.52)) + sunCol * coatSpec * 0.25;
  } else if (isGlass) {
    let fGlass = 0.05 + 0.95 * pow(1.0 - NdotV, 4.5);
    let glassSun = pow(NdotH, 420.0) * 5.0 * sunVis * NdotL;
    envContrib = envRefl * fGlass * 0.82 + sunCol * glassSun * 0.30;
  } else {
    let fBase = F0 + (vec3<f32>(1.0) - F0) * pow(1.0 - NdotV, 5.0);
    envContrib = envRefl * fBase * mix(0.38, 0.02, roughness);
  }

  // Deep cool-indigo sunset sky hemisphere ambient fill + subtle warm ground bounce
  let skyFill = select(
    mix(vec3<f32>(0.12, 0.11, 0.11), vec3<f32>(0.24, 0.38, 0.64), 0.5 + 0.5 * N.y),
    mix(vec3<f32>(0.08, 0.075, 0.09), vec3<f32>(0.16, 0.26, 0.48), 0.5 + 0.5 * N.y),
    isBigSur
  );
  let aoHint = select(1.0, mix(0.45, 1.0, shadowAo.g), isBigSur && isFoliage);
  var color = lo + albedo * skyFill * (1.0 - metallic * 0.72) * aoHint + envContrib;

  // Golden-hour sunset subsurface translucency backlighting through Monterey Cypress pine boughs!
  if (isFoliage) {
    let backLit = pow(max(dot(V, -sunDir), 0.0), 3.0) * sunVis;
    let wrapSun = max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * sunVis;
    color += albedo * vec3<f32>(1.85, 1.15, 0.35) * (backLit * 0.65 + wrapSun * 0.18);
  }

  // HDR Emissive LED brake lights, turn signals, headlights & boost flames!
  color += albedo * emissive;

  // Atmospheric coastal sunset aerial perspective (light & clean so foreground bridge & car stay crisp!)
  let viewDir = -V;
  let skyHaze = evalAtmosphereSky(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir, isBigSur);
  let fogDensity = select(0.00032, 0.00020, isBigSur);
  let fogAmt = clamp((1.0 - exp(-dist * fogDensity)) * 0.58, 0.0, 0.58);
  color = mix(color, skyHaze * 0.90, fogAmt);

  if (visMode != 0u && !isFoliage && emissive <= 0.0) {
    // Clean neutral shading in X-Ray modes so terrain meshlets stand out clearly
    let mapped = acesFilm(color * 0.85);
    return vec4<f32>(pow(mapped, vec3<f32>(1.0 / 2.2)), 1.0);
  } else if (visMode != 0u) {
    let mapped = acesFilm(color * 0.92);
    return vec4<f32>(pow(mapped, vec3<f32>(1.0 / 2.2)), 1.0);
  }

  return finalizeOutput(color);
}

// =========================================================================
// 3. GLOWING ELECTRIC-CYAN 3D FROZEN FRUSTUM WIREFRAME (Freeze & Fly Up!)
// =========================================================================
@vertex
fn vs_frustum(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return scene.viewProj * vec4<f32>(pos, 1.0);
}

@fragment
fn fs_frustum() -> @location(0) vec4<f32> {
  return vec4<f32>(0.24, 0.98, 1.0, 0.96);
}
