// Demo Showcase Shader Hooks — "Rimefrost Fjord Sanctuary"
// Composed at pipeline creation with the generic `virtual_mesh_scene.wgsl` engine core.

fn evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let zenithCol = vec3<f32>(0.008, 0.022, 0.082);
  let midCol    = vec3<f32>(0.028, 0.088, 0.215);
  let iceHoriz  = vec3<f32>(0.10, 0.26, 0.44);
  let roseHoriz = vec3<f32>(0.58, 0.34, 0.42);

  var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.35));
  let hTint = mix(iceHoriz, roseHoriz, pow(sunDot, 3.2) * 0.72);
  sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 3.4) * 0.88);

  sky += vec3<f32>(1.15, 0.62, 0.45) * pow(sunDot, 10.0) * 0.42;
  sky += vec3<f32>(2.40, 1.50, 1.05) * pow(sunDot, 56.0) * 0.95;
  sky += vec3<f32>(12.0, 9.2, 7.0) * smoothstep(0.9990, 0.9998, sunDot);

  // Shimmering Aurora Borealis curtains & pinpoint stars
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

fn evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let hFac = pow(1.0 - up, 3.4) * 0.88;
  let base = mix(vec3<f32>(0.008, 0.022, 0.082), vec3<f32>(0.028, 0.088, 0.215), pow(1.0 - up, 1.35));
  let hTint = mix(vec3<f32>(0.10, 0.26, 0.44), vec3<f32>(0.58, 0.34, 0.42), pow(sunDot, 3.2) * 0.72);
  return mix(base, hTint, hFac) + vec3<f32>(1.15, 0.62, 0.45) * pow(sunDot, 10.0) * 0.42;
}

fn modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface {
  var out = surf;
  // Wind-packed snow blankets upward rock shelves; wet wave-splashed dark basalt near water
  let snowMask = smoothstep(0.54, 0.86, clamp(out.normal.y, 0.0, 1.0)) * smoothstep(1.4, 3.8, worldPos.y);
  let snowDrift = 0.78 + 0.22 * vnoise2(worldPos.xz * 0.28);
  out.albedo = mix(out.albedo, vec3<f32>(0.74, 0.84, 0.94) * snowDrift, snowMask * 0.86);
  out.roughness = mix(out.roughness, 0.48, snowMask * 0.75);
  let wetZone = smoothstep(2.4, 0.15, worldPos.y);
  out.albedo *= mix(1.0, 0.48, wetZone);
  out.roughness = mix(out.roughness, 0.16, wetZone * 0.82);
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
  let darkCrevice = vec3<f32>(0.05, 0.09, 0.13);
  let carvedMarble = triDiffLinear * matTint * 1.48;
  let frostEdge = vec3<f32>(0.68, 0.82, 0.92) * matTint;
  var albedo = mix(darkCrevice, carvedMarble, smoothstep(0.08, 0.62, cavPow));
  albedo = mix(albedo, frostEdge, smoothstep(0.65, 0.96, cavity) * 0.45);
  let rimeMask = smoothstep(0.52, 0.90, clamp(baseN.y, 0.0, 1.0));
  s.albedo = mix(albedo, vec3<f32>(0.76, 0.87, 0.96), rimeMask * 0.54);
  s.normal = normalize(baseN + triPerturb * 0.22);
  s.matAo = mix(0.24, 1.0, cavPow);
  s.roughness = clamp(roughScale - 0.28 * smoothstep(0.52, 0.95, cavity), 0.18, 0.78);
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

  let sunCol = vec3<f32>(4.45, 3.15, 2.65);
  let lo = evalSunCookTorrance(N, V, sunDir, albedo, roughnessIn, normalVariance, vec3<f32>(0.055), sunCol, sunVis);

  // Luminous cyan-emerald Aurora sky fill + glacial water caustic bounce + warm hearth brazier
  let auroraFill = vec3<f32>(0.09, 0.28, 0.38) * clamp(N.y * 0.55 + 0.45, 0.10, 1.0);
  let glacialWaterBounce = vec3<f32>(0.06, 0.22, 0.30) * clamp(-N.y * 0.65 + 0.40, 0.0, 1.0) * exp(-max(worldPos.y, 0.0) * 0.06);
  let flicker = 0.90 + 0.10 * sin(timeSec * 7.5) * cos(timeSec * 11.3);
  let toB = vec3<f32>(0.0, 2.8, -18.0) - worldPos;
  let bD = length(toB);
  let bAtt = (1.0 / (1.0 + bD * bD * 0.0065)) * flicker;
  let bNdot = max(dot(N, toB / max(bD, 0.25)) * 0.65 + 0.35, 0.0);
  let brazierGlow = vec3<f32>(1.75, 0.72, 0.24) * bAtt * bNdot * 1.35;

  let indirect = (auroraFill + glacialWaterBounce + brazierGlow) * albedo * aoCombined;
  let NdotV = max(dot(N, V), 0.001);
  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + vec3<f32>(0.42, 0.88, 1.18) * rim * aoCombined * 0.28;

  if (dist > 38.0) {
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    let mistCol = mix(vec3<f32>(0.06, 0.16, 0.28), skyHaze * 0.55, 0.42);
    let fogAmt = clamp((1.0 - exp(-(dist - 38.0) * 0.0026)) * 0.50, 0.0, 0.50);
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
  // Mirror-reflective glacial fjord water with animated ripples & Aurora reflections
  let camPos = clight.camPosAndTime.xyz;
  let toCam = camPos - worldPos;
  let dist = length(toCam);
  let V = toCam / max(dist, 0.001);
  let p = worldPos.xz;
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
  let sunVis = sampleSceneShadowPCF(worldPos, vec3<f32>(0.0, 1.0, 0.0), sunDir, clipXY);

  let NdotV = max(dot(N, V), 0.001);
  let fresnel = 0.025 + 0.975 * pow(1.0 - NdotV, 4.4);
  let R = reflect(-V, N);
  let reflSky = evalSceneSky(normalize(vec3<f32>(R.x, max(R.y, 0.08), R.z)), sunDir, timeSec);

  let deepWater = vec3<f32>(0.006, 0.038, 0.078);
  let shoalIce = vec3<f32>(0.035, 0.24, 0.34);
  let shoalFactor = clamp(1.0 - gtao, 0.0, 1.0);
  let waterBody = mix(deepWater, shoalIce, shoalFactor * 0.78) * (0.48 + 0.52 * sunVis);

  let H = normalize(V + sunDir);
  let spec = pow(max(dot(N, H), 0.0), 220.0) * sunVis * vec3<f32>(5.5, 4.2, 3.6);
  let toB = vec3<f32>(0.0, 2.8, -18.0) - worldPos;
  let bD = length(toB);
  let hearthRefl = vec3<f32>(1.45, 0.62, 0.20) * (1.0 / (1.0 + bD * bD * 0.012)) * (0.35 + 0.65 * fresnel);
  let foamNoise = vnoise2(p * 1.4 + vec2<f32>(timeSec * 0.15, 0.0));
  let shoreFoam = smoothstep(0.38, 0.76, shoalFactor * (0.78 + 0.45 * foamNoise)) * vec3<f32>(0.58, 0.80, 0.92) * 0.55;

  var col = mix(waterBody, reflSky * vec3<f32>(0.68, 0.92, 1.05), clamp(fresnel * 0.78, 0.06, 0.76)) * mix(0.55, 1.0, gtao) + spec + hearthRefl + shoreFoam;
  let fogDist = max(dist - 40.0, 0.0);
  if (fogDist > 0.0) {
    let fogAmt = clamp((1.0 - exp(-fogDist * 0.0026)) * 0.50, 0.0, 0.50);
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.02), viewDir.z)), sunDir);
    col = mix(col, mix(vec3<f32>(0.06, 0.16, 0.28), skyHaze * 0.55, 0.42), fogAmt);
  }
  return col;
}
