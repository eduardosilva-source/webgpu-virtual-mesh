// Demo Showcase Shader Hooks — "Aurelian Spire Archipelago"
// Composed at pipeline creation with the generic `virtual_mesh_scene.wgsl` engine core.

fn evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let zenithCol  = vec3<f32>(0.016, 0.056, 0.215);
  let midCol     = vec3<f32>(0.115, 0.245, 0.465);
  let roseHoriz  = vec3<f32>(0.88, 0.46, 0.36);
  let coralGold  = vec3<f32>(1.18, 0.64, 0.34);

  var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.25));

  // Sunlit high Aegean sunset cirrus ribbons
  if (dir.y > 0.01) {
    let cloudProj = dir.xz / (dir.y + 0.28);
    let t = timeSec * 0.012;
    let c1 = fbm2(cloudProj * 0.62 + vec2<f32>(t, -t * 0.55));
    let c2 = fbm2(cloudProj * 1.45 - vec2<f32>(t * 0.7, t * 0.4));
    let cloudMask = smoothstep(0.42, 0.78, c1 * 0.72 + c2 * 0.28) * smoothstep(0.02, 0.22, dir.y) * smoothstep(0.95, 0.28, dir.y);
    let cloudLit = mix(vec3<f32>(0.58, 0.38, 0.48), vec3<f32>(1.42, 0.78, 0.48), pow(sunDot, 2.0) * 0.85 + 0.15);
    sky = mix(sky, cloudLit, cloudMask * 0.48);
  }

  let hTint = mix(roseHoriz, coralGold, pow(sunDot, 1.8) * 0.74 + 0.12);
  sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 3.8) * 0.86);

  sky += vec3<f32>(1.35, 0.68, 0.36) * pow(sunDot, 8.0) * 0.42;
  sky += vec3<f32>(2.60, 1.52, 0.78) * pow(sunDot, 48.0) * 0.95;
  sky += vec3<f32>(14.0, 10.2, 5.8) * smoothstep(0.9989, 0.9997, sunDot);
  return sky;
}

fn evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let base = mix(vec3<f32>(0.016, 0.056, 0.215), vec3<f32>(0.115, 0.245, 0.465), pow(1.0 - up, 1.25));
  let hTint = mix(vec3<f32>(0.88, 0.46, 0.36), vec3<f32>(1.18, 0.64, 0.34), pow(sunDot, 1.8) * 0.74 + 0.12);
  return mix(base, hTint, pow(1.0 - up, 3.8) * 0.86) + vec3<f32>(1.35, 0.68, 0.36) * pow(sunDot, 8.0) * 0.42;
}

fn modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface {
  var out = surf;
  // Sun-bleached Aegean cream limestone dusting on flat ledges + wet wave-washed shoreline tide belt
  let bleachMask = smoothstep(0.58, 0.92, clamp(out.normal.y, 0.0, 1.0)) * smoothstep(2.0, 5.5, worldPos.y);
  let karstVar = 0.88 + 0.12 * vnoise2(worldPos.xz * 0.32);
  out.albedo = mix(out.albedo, vec3<f32>(0.68, 0.58, 0.45) * karstVar, bleachMask * 0.34);

  let tideZone = smoothstep(2.1, 0.15, worldPos.y);
  out.albedo *= mix(1.0, 0.52, tideZone);
  out.roughness = mix(out.roughness, 0.16, tideZone * 0.84);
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
  // Sun-warmed Pentelic ivory marble & Aegean sea-weathered classical stone
  let darkCrevice = vec3<f32>(0.075, 0.072, 0.078);
  let carvedMarble = triDiffLinear * matTint * 1.56;
  let sunlitCrest = vec3<f32>(0.84, 0.76, 0.66) * matTint;
  var albedo = mix(darkCrevice, carvedMarble, smoothstep(0.08, 0.64, cavPow));
  albedo = mix(albedo, sunlitCrest, smoothstep(0.66, 0.96, cavity) * 0.46);
  let saltSheen = smoothstep(0.58, 0.92, clamp(baseN.y, 0.0, 1.0));
  s.albedo = mix(albedo, vec3<f32>(0.78, 0.72, 0.64) * matTint, saltSheen * 0.25);
  s.normal = normalize(baseN + triPerturb * 0.22);
  s.matAo = mix(0.24, 1.0, cavPow);
  s.roughness = clamp(roughScale - 0.24 * smoothstep(0.50, 0.94, cavity), 0.20, 0.80);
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
  let sunDir = clight.sunDirAndShadow.xyz;

  // Golden-coral Mediterranean sunset key light
  let sunCol = vec3<f32>(5.35, 3.45, 2.25);
  let lo = evalSunCookTorrance(N, V, sunDir, albedo, roughnessIn, normalVariance, vec3<f32>(0.048), sunCol, sunVis);

  // Twilight azure-rose sky dome + luminous turquoise Aegean sea caustic bounce + warm harbor brazier glow
  let skyFill = vec3<f32>(0.16, 0.24, 0.40) * clamp(N.y * 0.55 + 0.45, 0.12, 1.0);
  let seaBounce = vec3<f32>(0.07, 0.34, 0.36) * clamp(-N.y * 0.65 + 0.42, 0.0, 1.0) * exp(-max(worldPos.y, 0.0) * 0.055);
  let flicker = 0.92 + 0.08 * sin(timeSec * 6.8) * cos(timeSec * 10.4);
  let toB = vec3<f32>(0.0, 3.6, -20.0) - worldPos;
  let bD = length(toB);
  let bAtt = (1.0 / (1.0 + bD * bD * 0.0055)) * flicker;
  let bNdot = max(dot(N, toB / max(bD, 0.25)) * 0.65 + 0.35, 0.0);
  let beaconGlow = vec3<f32>(1.85, 0.86, 0.30) * bAtt * bNdot * 1.15;

  let indirect = (skyFill + seaBounce + beaconGlow) * albedo * aoCombined;
  let NdotV = max(dot(N, V), 0.001);
  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.10 + 0.45 * sunVis);
  var color = lo + indirect + vec3<f32>(1.25, 0.70, 0.42) * rim * aoCombined * 0.30;

  if (dist > 44.0) {
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    let mistCol = mix(vec3<f32>(0.36, 0.30, 0.38), skyHaze * 0.56, 0.48);
    let fogAmt = clamp((1.0 - exp(-(dist - 44.0) * 0.0022)) * 0.48, 0.0, 0.48);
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
  _ = diffSrgb;
  _ = norRaw;
  // Crystal Aegean turquoise-emerald sea with coral sunset glitter, reef shallows & shoreline foam
  let camPos = clight.camPosAndTime.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let p = worldPos.xz;

  let w1 = vnoise2(p * 0.24 + vec2<f32>(timeSec * 0.42, -timeSec * 0.28));
  let w2 = vnoise2(p * 0.72 + vec2<f32>(-timeSec * 0.58, timeSec * 0.46));
  let w3 = vnoise2(p * 2.15 + vec2<f32>(timeSec * 0.85, timeSec * 0.64));
  let dx = (vnoise2(p * 0.24 + vec2<f32>(0.08 + timeSec * 0.42, -timeSec * 0.28)) - w1) * 0.44
         + (vnoise2(p * 0.72 + vec2<f32>(0.08 - timeSec * 0.58, timeSec * 0.46)) - w2) * 0.26
         + (vnoise2(p * 2.15 + vec2<f32>(0.08 + timeSec * 0.85, timeSec * 0.64)) - w3) * 0.14;
  let dz = (vnoise2(p * 0.24 + vec2<f32>(timeSec * 0.42, 0.08 - timeSec * 0.28)) - w1) * 0.44
         + (vnoise2(p * 0.72 + vec2<f32>(-timeSec * 0.58, 0.08 + timeSec * 0.46)) - w2) * 0.26
         + (vnoise2(p * 2.15 + vec2<f32>(timeSec * 0.85, 0.08 + timeSec * 0.64)) - w3) * 0.14;
  let fade = exp(-dist * 0.0042);
  let N = normalize(vec3<f32>(-dx * fade, 1.0, -dz * fade));
  let sunVis = sampleSceneShadowPCF(worldPos, vec3<f32>(0.0, 1.0, 0.0), sunDir, clipXY);

  let NdotV = max(dot(N, V), 0.001);
  let fresnel = 0.025 + 0.975 * pow(1.0 - NdotV, 4.2);
  let R = reflect(-V, N);
  let reflSky = evalSceneSky(normalize(vec3<f32>(R.x, max(R.y, 0.06), R.z)), sunDir, timeSec);

  // Translucent aquamarine reef shallows brightening naturally around islands, piers & sea-stacks!
  let deepAegean = vec3<f32>(0.008, 0.115, 0.195);
  let reefTurquoise = vec3<f32>(0.022, 0.56, 0.52);
  let shoalFactor = clamp(1.0 - gtao, 0.0, 1.0);
  let causticRipple = 0.84 + 0.16 * w2;
  let waterBody = mix(deepAegean, reefTurquoise * causticRipple, pow(shoalFactor, 0.72) * 0.88) * (0.58 + 0.42 * sunVis);

  let H = normalize(V + sunDir);
  let spec = pow(max(dot(N, H), 0.0), 190.0) * sunVis * vec3<f32>(5.6, 3.4, 2.0);
  let toB = vec3<f32>(0.0, 3.6, -20.0) - worldPos;
  let bD = length(toB);
  let beaconRefl = vec3<f32>(1.45, 0.70, 0.26) * (1.0 / (1.0 + bD * bD * 0.010)) * (0.35 + 0.65 * fresnel);

  let foamNoise = vnoise2(p * 1.55 + vec2<f32>(timeSec * 0.22, -timeSec * 0.14));
  let shoreFoam = smoothstep(0.38, 0.74, shoalFactor * (0.80 + 0.45 * foamNoise)) * vec3<f32>(0.84, 0.92, 0.90) * 0.55;

  var col = mix(waterBody, reflSky * vec3<f32>(0.54, 0.70, 0.78), clamp(fresnel * 0.58, 0.05, 0.54)) * mix(0.66, 1.0, gtao) + spec + beaconRefl + shoreFoam;
  let fogDist = max(dist - 44.0, 0.0);
  if (fogDist > 0.0) {
    let fogAmt = clamp((1.0 - exp(-fogDist * 0.0022)) * 0.48, 0.0, 0.48);
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.02), viewDir.z)), sunDir);
    col = mix(col, mix(vec3<f32>(0.36, 0.30, 0.38), skyHaze * 0.56, 0.48), fogAmt);
  }
  return col;
}
