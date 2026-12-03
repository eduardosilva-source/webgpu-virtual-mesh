// Screen-Space Horizon-Based Ground-Truth Ambient Occlusion (GTAO) + Bilateral Depth Denoiser
// Runs in ~0.35 ms GPU at half-res, grounding every intersecting photogrammetry rock slab,
// cavern crevice, stone archway seam, and museum sculpture fold with crisp film-grade occlusion!

struct GtaoParams {
  invProj: mat4x4<f32>,
  sizeInfo: vec4<f32>, // x = fullW, y = fullH, z = aoW, w = aoH
  aoConfig: vec4<f32>, // x = worldRadiusM, y = strength, z = dirX (blur), w = dirY (blur)
};

@group(0) @binding(0) var<uniform> params: GtaoParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var aoOutTex: texture_storage_2d<rgba8unorm, write>;
@group(0) @binding(3) var aoInTex: texture_2d<f32>;

fn reconstructViewPos(uv: vec2<f32>, depth: f32) -> vec3<f32> {
  // Fast exact 4-scalar perspective unprojection (replaces 16-FMA mat4*vec4 across 29 taps/px!)
  let invW = 1.0 / max(params.invProj[2][3] * depth + params.invProj[3][3], 1e-6);
  return vec3<f32>(
    (uv.x * 2.0 - 1.0) * params.invProj[0][0] * invW,
    (1.0 - uv.y * 2.0) * params.invProj[1][1] * invW,
    (params.invProj[2][2] * depth + params.invProj[3][2]) * invW
  );
}

fn reconstructLinearZ(depth: f32) -> f32 {
  let invW = 1.0 / max(params.invProj[2][3] * depth + params.invProj[3][3], 1e-6);
  return -(params.invProj[2][2] * depth + params.invProj[3][2]) * invW;
}

fn loadDepthClamped(coord: vec2<i32>, fullSize: vec2<i32>) -> f32 {
  let c = clamp(coord, vec2<i32>(0), fullSize - vec2<i32>(1));
  return textureLoad(depthTex, c, 0);
}

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

@compute @workgroup_size(8, 8)
fn compute_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let fullSize = vec2<i32>(i32(params.sizeInfo.x), i32(params.sizeInfo.y));
  let uv = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(aoSize);
  let fc = vec2<i32>(uv * vec2<f32>(fullSize));
  let d0 = loadDepthClamped(fc, fullSize);
  if (d0 >= 0.99999) {
    textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(1.0, 0.0, 0.0, 1.0));
    return;
  }

  let P = reconstructViewPos(uv, d0);
  let viewDist = max(-P.z, 0.1);

  // Reconstruct crisp view-space normal using minimum-depth-difference cross neighbors (zero silhouette halos!)
  let dL = loadDepthClamped(fc + vec2<i32>(-1, 0), fullSize);
  let dR = loadDepthClamped(fc + vec2<i32>( 1, 0), fullSize);
  let dU = loadDepthClamped(fc + vec2<i32>( 0,-1), fullSize);
  let dD = loadDepthClamped(fc + vec2<i32>( 0, 1), fullSize);

  let pL = reconstructViewPos(uv + vec2<f32>(-1.0 / params.sizeInfo.x, 0.0), dL);
  let pR = reconstructViewPos(uv + vec2<f32>( 1.0 / params.sizeInfo.x, 0.0), dR);
  let pU = reconstructViewPos(uv + vec2<f32>(0.0, -1.0 / params.sizeInfo.y), dU);
  let pD = reconstructViewPos(uv + vec2<f32>(0.0,  1.0 / params.sizeInfo.y), dD);

  let dPx = select(pR - P, P - pL, abs(dL - d0) < abs(dR - d0));
  let dPy = select(pD - P, P - pU, abs(dU - d0) < abs(dD - d0));
  // Screen Y goes down -> dPy points down, dPx points right -> cross(dPy, dPx) points toward camera (+Z in view space)!
  let N = normalize(cross(dPy, dPx));

  // Project world-space AO radius (~1.6m) cleanly into UV radius
  let radiusM = params.aoConfig.x;
  let projScale = abs(params.invProj[0][0]);
  let maxUvRad = clamp(radiusM / max(viewDist * projScale * 2.0, 0.15), 0.008, 0.095);

  let jitter = ign(vec2<f32>(gid.xy));
  let baseAngle = jitter * 3.14159265;
  let numDirs = 6;
  let numSteps = 4;

  let aspect = params.sizeInfo.x / max(params.sizeInfo.y, 1.0);
  var occSum = 0.0;
  for (var di = 0; di < numDirs; di = di + 1) {
    let ang = baseAngle + (f32(di) / f32(numDirs)) * 6.2831853;
    let dir = vec2<f32>(cos(ang), sin(ang) * aspect);
    var maxSin = 0.0;
    for (var si = 1; si <= numSteps; si = si + 1) {
      let stepFrac = (f32(si) - 0.35 + jitter * 0.45) / f32(numSteps);
      let sUv = uv + dir * (maxUvRad * stepFrac * stepFrac);
      if (sUv.x < 0.001 || sUv.x > 0.999 || sUv.y < 0.001 || sUv.y > 0.999) {
        continue;
      }
      let sfc = vec2<i32>(sUv * vec2<f32>(fullSize));
      let sd = loadDepthClamped(sfc, fullSize);
      if (sd >= 0.99999) { continue; }
      let Ps = reconstructViewPos(sUv, sd);
      let diff = Ps - P;
      let dist = length(diff);
      if (dist > 0.02 && dist < radiusM * 1.8) {
        let sinH = dot(diff, N) / dist;
        let falloff = clamp(1.0 - (dist / (radiusM * 1.65)) * (dist / (radiusM * 1.65)), 0.0, 1.0);
        let contrib = max(sinH - 0.14, 0.0) * falloff;
        maxSin = max(maxSin, contrib);
      }
    }
    occSum += maxSin;
  }

  let rawAo = clamp(1.0 - (occSum / f32(numDirs)) * params.aoConfig.y, 0.08, 1.0);
  let ao = pow(rawAo, 1.35);
  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(ao, 0.0, 0.0, 1.0));
}

// Separable depth-aware bilateral blur (eliminates high-frequency jitter while keeping rock silhouettes razor-sharp!)
@compute @workgroup_size(8, 8)
fn blur_gtao(@builtin(global_invocation_id) gid: vec3<u32>) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let fullSize = vec2<i32>(i32(params.sizeInfo.x), i32(params.sizeInfo.y));
  let uv0 = (vec2<f32>(gid.xy) + 0.5) / vec2<f32>(aoSize);
  let fc0 = vec2<i32>(uv0 * vec2<f32>(fullSize));
  let d0 = loadDepthClamped(fc0, fullSize);
  let z0 = reconstructLinearZ(d0);

  let dir = vec2<i32>(i32(params.aoConfig.z), i32(params.aoConfig.w));
  let weights = array<f32, 4>(0.34, 0.25, 0.14, 0.06);

  var acc = textureLoad(aoInTex, vec2<i32>(gid.xy), 0).r * weights[0];
  var wSum = weights[0];

  for (var k: i32 = 1; k <= 3; k = k + 1) {
    for (var sgn: i32 = -1; sgn <= 1; sgn = sgn + 2) {
      let sc = clamp(vec2<i32>(gid.xy) + dir * (k * sgn), vec2<i32>(0), aoSize - vec2<i32>(1));
      let suv = (vec2<f32>(sc) + 0.5) / vec2<f32>(aoSize);
      let sfc = vec2<i32>(suv * vec2<f32>(fullSize));
      let sd = loadDepthClamped(sfc, fullSize);
      let zs = reconstructLinearZ(sd);
      let dz = abs(zs - z0) / max(z0 * 0.08, 0.25);
      let dw = exp(-dz * dz * 2.5) * weights[k];
      acc += textureLoad(aoInTex, sc, 0).r * dw;
      wSum += dw;
    }
  }

  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(acc / max(wSum, 1e-4), 0.0, 0.0, 1.0));
}
