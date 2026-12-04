// Demo Showcase Shader Hooks — "Amberwood Alpine Cathedral"
// Composed at pipeline creation with the generic `virtual_mesh_scene.wgsl` engine core.

fn evalSceneSky(dir: vec3<f32>, sunDir: vec3<f32>, timeSec: f32) -> vec3<f32> {
  let up = clamp(dir.y, -0.1, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  // Crisp high-altitude cerulean alpine autumn sky
  let zenithCol = vec3<f32>(0.036, 0.165, 0.52);
  let midCol    = vec3<f32>(0.185, 0.425, 0.78);
  let coolHoriz = vec3<f32>(0.58, 0.72, 0.86);
  let warmHoriz = vec3<f32>(1.04, 0.88, 0.64);

  var sky = mix(zenithCol, midCol, pow(1.0 - clamp(up, 0.0, 1.0), 1.35));

  // Crisp sunlit alpine cumulus wisps drifting high above the ridge
  if (dir.y > 0.02) {
    let cloudProj = dir.xz / (dir.y + 0.30);
    let t = timeSec * 0.010;
    let c = fbm2(cloudProj * 0.58 + vec2<f32>(t, t * 0.35));
    let puff = smoothstep(0.46, 0.80, c) * smoothstep(0.03, 0.24, dir.y) * smoothstep(0.95, 0.32, dir.y);
    let puffCol = mix(vec3<f32>(0.76, 0.82, 0.90), vec3<f32>(1.28, 1.16, 0.94), pow(sunDot, 2.2) * 0.65 + 0.25);
    sky = mix(sky, puffCol, puff * 0.48);
  }

  let hTint = mix(coolHoriz, warmHoriz, pow(sunDot, 1.8) * 0.72 + 0.15);
  sky = mix(sky, hTint, pow(1.0 - clamp(up, 0.0, 1.0), 3.8) * 0.86);

  sky += vec3<f32>(1.45, 1.15, 0.65) * pow(sunDot, 7.0) * 0.44;
  sky += vec3<f32>(2.75, 2.25, 1.30) * pow(sunDot, 48.0) * 1.05;
  sky += vec3<f32>(15.0, 13.0, 8.8) * smoothstep(0.9988, 0.9997, sunDot);
  return sky;
}

fn evalSceneHorizonHaze(dir: vec3<f32>, sunDir: vec3<f32>) -> vec3<f32> {
  let up = clamp(dir.y, 0.0, 1.0);
  let sunDot = max(dot(dir, sunDir), 0.0);
  let base = mix(vec3<f32>(0.036, 0.165, 0.52), vec3<f32>(0.185, 0.425, 0.78), pow(1.0 - up, 1.35));
  let hTint = mix(vec3<f32>(0.58, 0.72, 0.86), vec3<f32>(1.04, 0.88, 0.64), pow(sunDot, 1.8) * 0.72 + 0.15);
  return mix(base, hTint, pow(1.0 - up, 3.8) * 0.86) + vec3<f32>(1.45, 1.15, 0.65) * pow(sunDot, 7.0) * 0.44;
}

fn modifySceneUvSurface(surf: SceneSurface, worldPos: vec3<f32>) -> SceneSurface {
  var out = surf;
  // Preserve vibrant alpine spruce-fir 3D needles while dusting non-foliage granite ledges & roots with autumn pine-needles/lichen!
  let greenness = out.albedo.g - max(out.albedo.r, out.albedo.b);
  let isFoliage = smoothstep(0.008, 0.035, greenness);
  let ledgeUp = smoothstep(0.54, 0.88, clamp(out.normal.y, 0.0, 1.0));
  let autumnNoise = 0.75 + 0.25 * vnoise2(worldPos.xz * 0.45);
  let leafDustCol = mix(vec3<f32>(0.34, 0.18, 0.065), vec3<f32>(0.48, 0.28, 0.095), autumnNoise);
  // Low forest-floor rocks/roots gather russet-gold autumn leaf litter; upper cliffs gather pale alpine moss-lichen
  let lowZone = smoothstep(7.0, 1.0, worldPos.y);
  let topTint = mix(vec3<f32>(0.24, 0.30, 0.22), leafDustCol, lowZone);
  out.albedo = mix(out.albedo, topTint, ledgeUp * (1.0 - isFoliage) * 0.38);
  // Subtle crisp sunlit lift on 3D fir needles
  out.albedo = mix(out.albedo, out.albedo * vec3<f32>(0.92, 1.12, 0.82), isFoliage * 0.45);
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
  // Ancient carved alpine abbey sandstone & lichen-silvered cathedral granite
  let darkCrevice = vec3<f32>(0.055, 0.048, 0.042);
  let carvedStone = triDiffLinear * matTint * 1.54;
  let warmHighlight = vec3<f32>(0.76, 0.66, 0.50) * matTint;
  var albedo = mix(darkCrevice, carvedStone, smoothstep(0.08, 0.64, cavPow));
  albedo = mix(albedo, warmHighlight, smoothstep(0.66, 0.95, cavity) * 0.42);
  let lichenCap = smoothstep(0.56, 0.90, clamp(baseN.y, 0.0, 1.0));
  s.albedo = mix(albedo, vec3<f32>(0.30, 0.34, 0.24), lichenCap * 0.34);
  s.normal = normalize(baseN + triPerturb * 0.24);
  s.matAo = mix(0.22, 1.0, cavPow);
  s.roughness = clamp(roughScale - 0.22 * smoothstep(0.52, 0.94, cavity), 0.24, 0.84);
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

  // Crisp warm golden autumn mountain sun
  let sunCol = vec3<f32>(5.20, 4.35, 2.85);
  let lo = evalSunCookTorrance(N, V, sunDir, albedo, roughnessIn, normalVariance, vec3<f32>(0.042), sunCol, sunVis);

  // Cool cerulean alpine sky fill + warm russet autumn leaf-litter bounce + subtle abbey altar hearth glow
  let skyFill = vec3<f32>(0.14, 0.26, 0.46) * clamp(N.y * 0.55 + 0.45, 0.12, 1.0);
  let autumnBounce = vec3<f32>(0.30, 0.16, 0.065) * clamp(-N.y * 0.60 + 0.45, 0.0, 1.0) * exp(-max(worldPos.y, 0.0) * 0.05);
  let flicker = 0.93 + 0.07 * sin(timeSec * 5.8 + 0.7) * cos(timeSec * 9.2);
  let toH = vec3<f32>(0.0, 2.2, -16.0) - worldPos;
  let hD = length(toH);
  let hAtt = (1.0 / (1.0 + hD * hD * 0.0085)) * flicker;
  let hNdot = max(dot(N, toH / max(hD, 0.25)) * 0.65 + 0.35, 0.0);
  let hearthGlow = vec3<f32>(1.65, 0.82, 0.26) * hAtt * hNdot * 0.95;

  let indirect = (skyFill + autumnBounce + hearthGlow) * albedo * aoCombined;
  let NdotV = max(dot(N, V), 0.001);
  let r1 = 1.0 - NdotV;
  let r2 = r1 * r1;
  let rim = (r2 * r2) * max(dot(N, sunDir) * 0.5 + 0.5, 0.0) * (0.08 + 0.42 * sunVis);
  var color = lo + indirect + vec3<f32>(1.15, 0.88, 0.48) * rim * aoCombined * 0.26;

  if (dist > 40.0) {
    let viewDir = -V;
    let skyHaze = evalSceneHorizonHaze(normalize(vec3<f32>(viewDir.x, max(viewDir.y, 0.03), viewDir.z)), sunDir);
    let mistCol = mix(vec3<f32>(0.44, 0.56, 0.68), skyHaze * 0.62, 0.52);
    let fogAmt = clamp((1.0 - exp(-(dist - 40.0) * 0.0024)) * 0.48, 0.0, 0.48);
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
  _ = timeSec;
  // Crisp russet-gold autumn leaf-litter forest floor with natural organic patch variation
  let N = normalize(vec3<f32>(norRaw.x * 0.72, 1.0, norRaw.y * 0.72));
  let sunVis = sampleSceneShadowPCF(worldPos, N, sunDir, clipXY);
  let patchVar = fbm2(worldPos.xz * 0.09);
  let leafTint = mix(vec3<f32>(0.76, 0.54, 0.34), vec3<f32>(1.04, 0.76, 0.42), smoothstep(0.28, 0.72, patchVar));
  let albedo = srgbToLinear(diffSrgb) * leafTint;
  let rough = mix(0.86, 0.68, smoothstep(0.55, 0.82, patchVar));
  return shadeSceneSurface(worldPos, N, albedo, rough, gtao, sunVis);
}
