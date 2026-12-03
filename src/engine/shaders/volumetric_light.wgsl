// Shadow-Mapped 3D Volumetric Desert Sunbeams / God-Rays
// Ray-marches 36 interleaved-gradient-jittered 3D samples through the live 2048x2048 virtualized
// Sun Shadow Map so authentic shafts of golden desert sunlight pour right through the jagged
// cavern skylight fissure and ruined canyon portal!

struct VolParams {
  invViewProj: mat4x4<f32>,
  shadowViewProj: mat4x4<f32>,
  camPosAndTime: vec4<f32>,     // xyz = camPos, w = timeSec
  sunDirAndStrength: vec4<f32>, // xyz = sunDir, w = intensity
  resInfo: vec4<f32>,           // x = fullW, y = fullH, z = maxRayDist, w = visMode
  beamColorAndTheme: vec4<f32>, // xyz = RGB beam color, w = themeId
};

@group(0) @binding(0) var<uniform> vp: VolParams;
@group(0) @binding(1) var depthTex: texture_depth_2d;
@group(0) @binding(2) var shadowMapTex: texture_depth_2d;
@group(0) @binding(3) var shadowCmpSampler: sampler_comparison;

struct VsOut {
  @builtin(position) pos: vec4<f32>,
  @location(0) uv: vec2<f32>,
  @location(1) ndc: vec2<f32>,
};

@vertex
fn vs_vol(@builtin(vertex_index) vid: u32) -> VsOut {
  var out: VsOut;
  let x = f32((vid << 1u) & 2u) * 2.0 - 1.0;
  let y = f32(vid & 2u) * 2.0 - 1.0;
  out.pos = vec4<f32>(x, y, 0.0, 1.0);
  out.uv = vec2<f32>(x * 0.5 + 0.5, 0.5 - y * 0.5);
  out.ndc = vec2<f32>(x, y);
  return out;
}

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

fn henyeyGreenstein(cosTheta: f32, g: f32) -> f32 {
  let g2 = g * g;
  let denom = max(1.0 + g2 - 2.0 * g * cosTheta, 0.05);
  return (1.0 - g2) / (4.0 * 3.14159265 * denom * sqrt(denom));
}

@fragment
fn fs_vol(in: VsOut) -> @location(0) vec4<f32> {
  let fullSize = vec2<i32>(i32(vp.resInfo.x), i32(vp.resInfo.y));
  let fc = clamp(vec2<i32>(in.uv * vec2<f32>(fullSize)), vec2<i32>(0), fullSize - vec2<i32>(1));
  let depth = textureLoad(depthTex, fc, 0);

  let pHit = vp.invViewProj * vec4<f32>(in.ndc, min(depth, 0.99995), 1.0);
  let worldHit = pHit.xyz / pHit.w;

  let rayVec = worldHit - vp.camPosAndTime.xyz;
  let hitDist = length(rayVec);
  let rayDir = rayVec / max(hitDist, 1e-4);
  let marchDist = min(hitDist, vp.resInfo.z);

  let sunDir = vp.sunDirAndStrength.xyz;
  let cosTheta = dot(rayDir, sunDir);
  // Crisp anisotropic desert dust forward scattering (zero uniform milky veil over shadowed cavern rock!)
  let phase = henyeyGreenstein(cosTheta, 0.68) * 1.55 + 0.07;

  let jitter = ign(in.pos.xy);
  let numSteps: i32 = 28;
  let dt = marchDist / f32(numSteps);
  let themeId = i32(round(vp.beamColorAndTheme.w));

  // Pre-bake orthographic shadow UV + depth step ONCE outside the 28-step march loop!
  let sCam = (vp.shadowViewProj * vec4<f32>(vp.camPosAndTime.xyz, 1.0)).xyz;
  let sDir = (vp.shadowViewProj * vec4<f32>(rayDir * dt, 0.0)).xyz;
  let uvCam = vec3<f32>(sCam.x * 0.5 + 0.5, 0.5 - sCam.y * 0.5, sCam.z - 0.0008);
  let uvDir = vec3<f32>(sDir.x * 0.5, -sDir.y * 0.5, sDir.z);
  let suv0 = uvCam + uvDir * jitter;
  let wStep = rayDir * dt;
  let wp0 = vp.camPosAndTime.xyz + wStep * jitter;

  // Analytically clip step interval [0..numSteps-1] to the shadow box [0.005..0.995]x[0.005..0.995]x[0..1]
  // -> skips out-of-box iterations with ZERO per-step bounds checks inside the loop!
  let bMin = vec3<f32>(0.005, 0.005, 0.0);
  let bMax = vec3<f32>(0.995, 0.995, 1.0);
  var tLo = 0.0;
  var tHi = f32(numSteps - 1);
  for (var ax = 0; ax < 3; ax = ax + 1) {
    let d = uvDir[ax];
    let o = suv0[ax];
    if (abs(d) < 1e-7) {
      if (o < bMin[ax] || o > bMax[ax]) {
        return vec4<f32>(0.0, 0.0, 0.0, 1.0);
      }
    } else {
      let invD = 1.0 / d;
      let t0 = (bMin[ax] - o) * invD;
      let t1 = (bMax[ax] - o) * invD;
      tLo = max(tLo, min(t0, t1));
      tHi = min(tHi, max(t0, t1));
    }
  }
  let iStart = max(0, i32(ceil(tLo)));
  let iEnd = min(numSteps - 1, i32(floor(tHi)));
  if (iStart > iEnd) {
    return vec4<f32>(0.0, 0.0, 0.0, 1.0);
  }

  var suvPos = suv0 + uvDir * f32(iStart);
  var wp = wp0 + wStep * f32(iStart);
  var accum = 0.0;
  for (var i: i32 = iStart; i <= iEnd; i = i + 1) {
    let lit = textureSampleCompareLevel(
      shadowMapTex,
      shadowCmpSampler,
      suvPos.xy,
      suvPos.z
    );
    if (lit > 0.001) {
      let hDens = exp(-max(wp.y - 0.5, 0.0) * 0.048);
      var zoneBoost = 0.28 + 1.45 * smoothstep(-28.0, -10.0, wp.z) * smoothstep(20.0, 4.0, wp.z);
      if (themeId == 1) {
        zoneBoost = 0.58 + 0.65 * exp(-max(wp.y, 0.0) * 0.08);
      } else if (themeId == 2) {
        zoneBoost = 0.72 + 0.75 * smoothstep(-90.0, -35.0, wp.z) * smoothstep(28.0, -4.0, wp.z);
      }
      accum += lit * hDens * zoneBoost;
    }
    suvPos += uvDir;
    wp += wStep;
  }

  let beamStrength = accum * dt * phase * vp.sunDirAndStrength.w * select(1.0, 0.0, vp.resInfo.w > 0.5);
  let beamCol = vp.beamColorAndTheme.xyz * min(beamStrength, 1.15);
  return vec4<f32>(beamCol, 1.0);
}

// 4-tap hardware-bilinear rotated tent upsample (16-texel Gaussian footprint in 4 fetches vs 9!)
@group(0) @binding(0) var volHalfTex: texture_2d<f32>;
@group(0) @binding(1) var volLinSampler: sampler;
@group(0) @binding(2) var<uniform> volCompParams: vec4<f32>; // xy = invHalfSize, z = strength, w = pad

@fragment
fn fs_vol_composite(in: VsOut) -> @location(0) vec4<f32> {
  let dx = volCompParams.x * 0.72;
  let dy = volCompParams.y * 0.72;
  let uv = in.uv;
  let s0 = textureSample(volHalfTex, volLinSampler, uv + vec2<f32>( dx,  dy)).rgb;
  let s1 = textureSample(volHalfTex, volLinSampler, uv + vec2<f32>(-dx,  dy)).rgb;
  let s2 = textureSample(volHalfTex, volLinSampler, uv + vec2<f32>( dx, -dy)).rgb;
  let s3 = textureSample(volHalfTex, volLinSampler, uv + vec2<f32>(-dx, -dy)).rgb;
  return vec4<f32>((s0 + s1 + s2 + s3) * (0.25 * volCompParams.z), 1.0);
}
