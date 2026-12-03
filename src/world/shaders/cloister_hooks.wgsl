// Demo Showcase Shader Hooks — "Emerald Canopy Cloister"
// Composed at pipeline creation with the generic `virtual_mesh_scene.wgsl` engine core.

fn evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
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

fn evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let base = mix(vec3<f32>(0.035, 0.135, 0.115), vec3<f32>(0.095, 0.245, 0.195), pow(1.0 - up, 1.35));
  let hTint = mix(vec3<f32>(0.24, 0.39, 0.29), vec3<f32>(0.98, 0.90, 0.52), pow(sunDot, 2.2) * 0.78 + 0.08);
  return mix(base, hTint, pow(1.0 - up, 3.2) * 0.85) + vec3<f32>(1.15, 1.05, 0.52) * pow(sunDot, 6.0) * 0.48;
}

fn modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface {
  var out = surf;
  // Thick velvety emerald jungle moss on upward ledges + rain-slicked wet limestone
  let mossNoise = 0.72 + 0.28 * vnoise2(worldPos.xz * 0.42);
  let mossMask = smoothstep(0.42, 0.82, clamp(out.normal.y, 0.0, 1.0)) * mossNoise;
  out.albedo = mix(out.albedo, vec3<f32>(0.055, 0.165, 0.038), mossMask * 0.62);
  let dampZone = smoothstep(2.0, 0.1, worldPos.y);
  out.albedo *= mix(1.0, 0.62, dampZone);
  out.roughness = clamp(mix(out.roughness * 0.78, 0.20, dampZone * 0.75), 0.16, 0.90);
  return out;
}

fn buildSceneTriplanarSurface(
  baseN: vec3<f32>,
  triDiffLinear: vec3<f32>,
  triPerturb: vec3<f32>,
  cavity: f32,
  cavPow: f32,
  matTint: vec3<f32>,
  roughScale: f32
) -> SceneSurface {
  var s: SceneSurface;
  let darkCrevice = vec3<f32>(0.032, 0.052, 0.038);
  let carvedStone = triDiffLinear * matTint * 1.52;
  let wornBronze = vec3<f32>(0.34, 0.44, 0.34) * matTint;
  var albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
  albedo = mix(albedo, wornBronze, smoothstep(0.66, 0.95, cavity) * 0.44);
  let mossCap = smoothstep(0.46, 0.86, clamp(baseN.y, 0.0, 1.0));
  s.albedo = mix(albedo, vec3<f32>(0.055, 0.18, 0.042), mossCap * 0.56);
  s.normal = normalize(baseN + triPerturb * 0.28);
  s.matAo = mix(0.20, 1.0, cavPow);
  s.roughness = clamp(roughScale - 0.24 * smoothstep(0.50, 0.92, cavity), 0.22, 0.82);
  return s;
}

fn shadeSceneSurfaceCore(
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
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  let sunCol = vec3<f32>(4.65, 4.10, 2.48);
  let lo = evalSunCookTorrance(N, V, sunDir, albedo, roughnessIn, normalVariance, vec3<f32>(0.042), sunCol, sunVis);

  // Rainforest canopy sky + emerald pool bounce + warm shrine torchlight
  let canopySky = vec3<f32>(0.10, 0.24, 0.16) * clamp(N.y * 0.55 + 0.45, 0.10, 1.0);
  let poolBounce = vec3<f32>(0.05, 0.16, 0.10) * clamp(-N.y * 0.55 + 0.45, 0.0, 1.0);
  let flicker = 0.92 + 0.08 * sin(timeSec * 6.2 + 1.1);
  let toB = vec3<f32>(0.0, 3.2, -22.5) - worldPos;
  let bD = length(toB);
  let bAtt = (1.0 / (1.0 + bD * bD * 0.0065)) * flicker;
  let bNdot = max(dot(N, toB / max(bD, 0.25)) * 0.65 + 0.35, 0.0);
  let shrineGlow = vec3<f32>(1.55, 0.88, 0.30) * bAtt * bNdot * 1.25;

  let indirect = (canopySky + poolBounce + shrineGlow) * albedo * aoCombined;
  let NdotV = max(dot(N, V), 0.001);
  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + vec3<f32>(0.82, 1.08, 0.52) * rim * aoCombined * 0.28;

  if (dist > 34.0) {
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    let mistCol = mix(vec3<f32>(0.065, 0.155, 0.115), skyHaze * 0.48, 0.38);
    let fogAmt = clamp((1.0 - exp(-(dist - 34.0) * 0.0032)) * 0.54, 0.0, 0.54);
    color = mix(color, mistCol, fogAmt);
  }
  return color;
}

fn shadeSceneFloor(
  worldPos: vec3<f32>,
  clipXY: vec2<f32>,
  diffSrgb: vec3<f32>,
  norRaw: vec3<f32>,
  gtao: f32,
  sunDir: vec3<f32>,
  timeSec: f32
) -> vec3<f32> {
  // Shallow dark emerald temple mirror-pool over sunken mossy flagstones
  let camPos = clight.camPosAndTime.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let p = worldPos.xz;
  let rip1 = vnoise2(p * 0.75 + vec2<f32>(timeSec * 0.20, -timeSec * 0.15));
  let rip2 = vnoise2(p * 2.10 + vec2<f32>(-timeSec * 0.30, timeSec * 0.26));
  let rdx = (vnoise2(p * 0.75 + vec2<f32>(0.07 + timeSec * 0.20, -timeSec * 0.15)) - rip1) * 0.15
          + (vnoise2(p * 2.10 + vec2<f32>(0.07 - timeSec * 0.30, timeSec * 0.26)) - rip2) * 0.08;
  let rdz = (vnoise2(p * 0.75 + vec2<f32>(timeSec * 0.20, 0.07 - timeSec * 0.15)) - rip1) * 0.15
          + (vnoise2(p * 2.10 + vec2<f32>(-timeSec * 0.30, 0.07 + timeSec * 0.26)) - rip2) * 0.08;
  let waterN = normalize(vec3<f32>(-rdx, 1.0, -rdz));
  let stoneN = normalize(vec3<f32>(norRaw.x * 0.45, 1.0, norRaw.y * 0.45));
  let sunVis = sampleSceneShadowPCF(worldPos, stoneN, sunDir, clipXY);

  let stoneAlb = srgbToLinear(diffSrgb) * vec3<f32>(0.14, 0.22, 0.15);
  let submergedLit = shadeSceneSurface(worldPos, stoneN, stoneAlb, 0.55, gtao, sunVis) * vec3<f32>(0.32, 0.58, 0.44);

  let NdotV = max(dot(waterN, V), 0.001);
  let fresnel = 0.05 + 0.95 * pow(1.0 - NdotV, 3.8);
  let R = reflect(-V, waterN);
  let reflSky = evalSceneSky(normalize(vec3<f32>(R.x, max(R.y, 0.06), R.z)), sunDir, timeSec);
  let H = normalize(V + sunDir);
  let spec = pow(max(dot(waterN, H), 0.0), 180.0) * sunVis * vec3<f32>(3.6, 3.4, 1.8);
  let toB = vec3<f32>(0.0, 3.2, -22.5) - worldPos;
  let bD = length(toB);
  let shrineRefl = vec3<f32>(1.25, 0.78, 0.26) * (1.0 / (1.0 + bD * bD * 0.010)) * (0.35 + 0.65 * fresnel);

  var col = mix(submergedLit, reflSky * vec3<f32>(0.52, 0.76, 0.60), clamp(fresnel * 0.78, 0.10, 0.78)) * mix(0.45, 1.0, gtao) + spec + shrineRefl;
  let fogDist = max(dist - 34.0, 0.0);
  if (fogDist > 0.0) {
    let fogAmt = clamp((1.0 - exp(-fogDist * 0.0032)) * 0.54, 0.0, 0.54);
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    col = mix(col, mix(vec3<f32>(0.065, 0.155, 0.115), skyHaze * 0.48, 0.38), fogAmt);
  }
  return col;
}
