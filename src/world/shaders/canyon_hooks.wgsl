// Demo Showcase Shader Hooks — "Sanctum of the Sun Canyon"
// Composed at pipeline creation with the generic `virtual_mesh_scene.wgsl` engine core.

fn evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32> {
  _ = timeSec;
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let zenithCol = vec3<f32>(0.032, 0.135, 0.44);
  let midCol    = vec3<f32>(0.15, 0.34, 0.64);
  let dustHoriz = vec3<f32>(1.15, 0.66, 0.36);
  let coolHoriz = vec3<f32>(0.52, 0.56, 0.68);

  var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.45));
  let hTint = mix(coolHoriz, dustHoriz, pow(sunDot, 1.4) * 0.78 + 0.22);
  sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 4.2) * 0.88);

  sky += vec3<f32>(1.65, 0.92, 0.40) * pow(sunDot, 6.0) * 0.48;
  sky += vec3<f32>(2.80, 1.72, 0.82) * pow(sunDot, 44.0) * 1.10;
  sky += vec3<f32>(16.0, 11.0, 6.0) * smoothstep(0.9990, 0.9998, sunDot);
  return sky;
}

fn evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let base = mix(vec3<f32>(0.032, 0.135, 0.44), vec3<f32>(0.15, 0.34, 0.64), pow(1.0 - up, 1.45));
  let hTint = mix(vec3<f32>(0.52, 0.56, 0.68), vec3<f32>(1.15, 0.66, 0.36), pow(sunDot, 1.4) * 0.78 + 0.22);
  return mix(base, hTint, pow(1.0 - up, 4.2) * 0.88) + vec3<f32>(1.65, 0.92, 0.40) * pow(sunDot, 6.0) * 0.48;
}

fn modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface {
  _ = worldPos;
  var out = surf;
  // Golden desert sand accumulation on flat upward rock shelves
  let sandDust = smoothstep(0.58, 0.92, clamp(out.normal.y, 0.0, 1.0));
  out.albedo = mix(out.albedo, vec3<f32>(0.42, 0.24, 0.13), sandDust * 0.26);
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
  let darkCrevice = vec3<f32>(0.08, 0.055, 0.042);
  let carvedStone = triDiffLinear * matTint * 1.55;
  let wornEdge = vec3<f32>(0.58, 0.44, 0.30) * matTint;
  var albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.65, cavPow));
  albedo = mix(albedo, wornEdge, smoothstep(0.68, 0.96, cavity) * 0.42);
  let dustMask = smoothstep(0.55, 0.92, clamp(baseN.y, 0.0, 1.0));
  s.albedo = mix(albedo, vec3<f32>(0.46, 0.27, 0.15), dustMask * 0.28);
  s.normal = normalize(baseN + triPerturb * 0.26);
  s.matAo = mix(0.22, 1.0, cavPow);
  s.roughness = clamp(roughScale - 0.22 * smoothstep(0.55, 0.95, cavity), 0.28, 0.88);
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
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let sunDir = normalize(clight.sunDirAndShadow.xyz);

  let sunCol = vec3<f32>(5.40, 3.65, 2.02);
  let lo = evalSunCookTorrance(N, V, sunDir, albedo, roughnessIn, normalVariance, vec3<f32>(0.042), sunCol, sunVis);

  // Multi-bounce warm sunlit desert canyon GI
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

  let indirect = (skyFill + floorBounce * (0.35 + 0.65 * outsideFactor) + portalBounce * 0.42 + cavernSunBounce) * albedo * aoCombined;
  let NdotV = max(dot(N, V), 0.001);
  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + vec3<f32>(1.05, 0.52, 0.18) * rim * aoCombined * 0.28;

  if (dist > 44.0) {
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    let dustCol = mix(vec3<f32>(0.72, 0.38, 0.20), skyHaze * 0.58, 0.42);
    let fogAmt = clamp((1.0 - exp(-(dist - 44.0) * 0.0022)) * 0.48, 0.0, 0.48);
    color = mix(color, dustCol, fogAmt);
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
  _ = timeSec;
  let N = normalize(vec3<f32>(norRaw.x * 0.65, 1.0, norRaw.y * 0.65));
  let sunVis = sampleSceneShadowPCF(worldPos, N, sunDir, clipXY);
  let albedo = srgbToLinear(diffSrgb) * vec3<f32>(0.82, 0.54, 0.36);
  return shadeSceneSurface(worldPos, N, albedo, 0.88, gtao, sunVis);
}
