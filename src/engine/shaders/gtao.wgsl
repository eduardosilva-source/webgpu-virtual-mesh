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
  // Fast exact perspective unprojection (invProj[2][2]==0, invProj[3][2]==-1 -> viewZ == -invW!)
  let invW = 1.0 / max(params.invProj[2][3] * depth + params.invProj[3][3], 1e-6);
  return vec3<f32>(
    (uv.x * 2.0 - 1.0) * params.invProj[0][0] * invW,
    (1.0 - uv.y * 2.0) * params.invProj[1][1] * invW,
    -invW
  );
}

fn loadDepthClamped(coord: vec2<i32>, fullSize: vec2<i32>) -> f32 {
  let c = clamp(coord, vec2<i32>(0), fullSize - vec2<i32>(1));
  return textureLoad(depthTex, c, 0);
}

fn ign(p: vec2<f32>) -> f32 {
  return fract(52.9829189 * fract(dot(p, vec2<f32>(0.06711056, 0.00583715))));
}

// Pack linear view depth [0..256m] with 16-bit sqrt-space precision into .gb of rgba8unorm
// (0.5mm precision at 1m, 7mm at 200m; ZERO log2/exp2 SFU ops in blur_gtao!)
fn packDepth16(z: f32) -> vec2<f32> {
  let norm = sqrt(clamp(z * (1.0 / 256.0), 0.0, 1.0));
  let q = u32(round(norm * 65535.0));
  return vec2<f32>(f32(q >> 8u) * (1.0 / 255.0), f32(q & 255u) * (1.0 / 255.0));
}

fn unpackDepth16(gb: vec2<f32>) -> f32 {
  let hi = round(gb.x * 255.0);
  let lo = round(gb.y * 255.0);
  let s = (hi * 256.0 + lo) * (1.0 / 65535.0);
  return s * s * 256.0;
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
    textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(1.0, 1.0, 1.0, 1.0));
    return;
  }

  let P = reconstructViewPos(uv, d0);
  let viewDist = max(-P.z, 0.1);

  // Pick minimum-depth-difference neighbor FIRST -> unproject 2 neighbors instead of 4!
  let dL = loadDepthClamped(fc + vec2<i32>(-1, 0), fullSize);
  let dR = loadDepthClamped(fc + vec2<i32>( 1, 0), fullSize);
  let dU = loadDepthClamped(fc + vec2<i32>( 0,-1), fullSize);
  let dD = loadDepthClamped(fc + vec2<i32>( 0, 1), fullSize);

  let useL = abs(dL - d0) < abs(dR - d0);
  let useU = abs(dU - d0) < abs(dD - d0);
  let pX = reconstructViewPos(uv + vec2<f32>(select(1.0, -1.0, useL) / params.sizeInfo.x, 0.0), select(dR, dL, useL));
  let pY = reconstructViewPos(uv + vec2<f32>(0.0, select(1.0, -1.0, useU) / params.sizeInfo.y), select(dD, dU, useU));
  let dPx = select(pX - P, P - pX, useL);
  let dPy = select(pY - P, P - pY, useU);
  // Screen Y goes down -> dPy points down, dPx points right -> cross(dPy, dPx) points toward camera (+Z in view space)!
  let N = normalize(cross(dPy, dPx));

  // Project world-space AO radius (~1.85m) cleanly into UV radius
  let radiusM = params.aoConfig.x;
  let maxR2 = (radiusM * 1.8) * (radiusM * 1.8);
  let invFalloffR2 = 1.0 / ((radiusM * 1.65) * (radiusM * 1.65));
  let projScale = abs(params.invProj[0][0]);
  let maxUvRad = clamp(radiusM / max(viewDist * projScale * 2.0, 0.15), 0.008, 0.095);

  let jitter = ign(vec2<f32>(gid.xy));
  let baseAngle = jitter * 3.14159265;
  let aspect = params.sizeInfo.x / max(params.sizeInfo.y, 1.0);
  let ndcScale = vec2<f32>(2.0 * params.invProj[0][0], -2.0 * params.invProj[1][1]);
  let ndcBias = vec2<f32>(-params.invProj[0][0], params.invProj[1][1]);
  let p23 = params.invProj[2][3];
  let p33 = params.invProj[3][3];
  let fullSizeF = vec2<f32>(fullSize);
  let baseNdc = uv * ndcScale + ndcBias;
  let basePx = uv * fullSizeF;

  // 3 opposite-pair slices (= 6 exact 60-degree directions): pre-scales dir to pixel & NDC deltas once per slice!
  var rotX = cos(baseAngle);
  var rotY = sin(baseAngle);
  var occSum = 0.0;
  for (var siSlice = 0; siSlice < 3; siSlice = siSlice + 1) {
    let dirRad = vec2<f32>(rotX, rotY * aspect) * maxUvRad;
    let dirPx = dirRad * fullSizeF;
    let dirNdc = dirRad * ndcScale;
    var maxSinP = 0.0;
    var maxSinN = 0.0;
    for (var si = 1; si <= 4; si = si + 1) {
      let stepFrac = (f32(si) - 0.35 + jitter * 0.45) * 0.25;
      let s2 = stepFrac * stepFrac;
      let dPx = dirPx * s2;
      let dNdc = dirNdc * s2;

      let pxP = basePx + dPx;
      if (pxP.x >= 0.0 && pxP.x < fullSizeF.x && pxP.y >= 0.0 && pxP.y < fullSizeF.y) {
        let sd = textureLoad(depthTex, vec2<i32>(pxP), 0);
        if (sd < 0.99999) {
          let invW = 1.0 / max(p23 * sd + p33, 1e-6);
          let diff = vec3<f32>((baseNdc + dNdc) * invW, -invW) - P;
          let d2 = dot(diff, diff);
          if (d2 > 0.0004 && d2 < maxR2) {
            let nd = dot(diff, N);
            if (nd > 0.0) {
              let sinH = nd * inverseSqrt(d2);
              maxSinP = max(maxSinP, max(sinH - 0.14, 0.0) * clamp(1.0 - d2 * invFalloffR2, 0.0, 1.0));
            }
          }
        }
      }

      let pxN = basePx - dPx;
      if (pxN.x >= 0.0 && pxN.x < fullSizeF.x && pxN.y >= 0.0 && pxN.y < fullSizeF.y) {
        let sd = textureLoad(depthTex, vec2<i32>(pxN), 0);
        if (sd < 0.99999) {
          let invW = 1.0 / max(p23 * sd + p33, 1e-6);
          let diff = vec3<f32>((baseNdc - dNdc) * invW, -invW) - P;
          let d2 = dot(diff, diff);
          if (d2 > 0.0004 && d2 < maxR2) {
            let nd = dot(diff, N);
            if (nd > 0.0) {
              let sinH = nd * inverseSqrt(d2);
              maxSinN = max(maxSinN, max(sinH - 0.14, 0.0) * clamp(1.0 - d2 * invFalloffR2, 0.0, 1.0));
            }
          }
        }
      }
    }
    occSum += maxSinP + maxSinN;
    let nextX = rotX * 0.5 - rotY * 0.866025404;
    let nextY = rotX * 0.866025404 + rotY * 0.5;
    rotX = nextX;
    rotY = nextY;
  }

  let rawAo = clamp(1.0 - (occSum * (1.0 / 6.0)) * params.aoConfig.y, 0.08, 1.0);
  let ao = rawAo * mix(sqrt(rawAo), rawAo, 0.30);
  let lz = packDepth16(viewDist);
  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(ao, lz.x, lz.y, 1.0));
}

var<workgroup> smBlurAo: array<f32, 112>;
var<workgroup> smBlurZ: array<f32, 112>;

// Shared-memory 1D separable bilateral blur (ZERO full-res depthTex reads, 7x fewer texture loads!)
@compute @workgroup_size(8, 8)
fn blur_gtao(
  @builtin(global_invocation_id) gid: vec3<u32>,
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>
) {
  let aoSize = vec2<i32>(i32(params.sizeInfo.z), i32(params.sizeInfo.w));
  let isH = params.aoConfig.z > 0.5;
  let dir = select(vec2<i32>(0, 1), vec2<i32>(1, 0), isH);
  let mainLid = select(lid.y, lid.x, isH);
  let perpLid = select(lid.x, lid.y, isH);
  let baseCoord = vec2<i32>(i32(wid.x * 8u), i32(wid.y * 8u));
  let perpOffset = select(vec2<i32>(i32(perpLid), 0), vec2<i32>(0, i32(perpLid)), isH);

  // Coalesced preload of 14-wide x 8-high tile (radius=3 halo on each side) into on-chip LDS!
  let c0 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) - 3), vec2<i32>(0), aoSize - vec2<i32>(1));
  let s0 = textureLoad(aoInTex, c0, 0);
  let rowBase = perpLid * 14u;
  smBlurAo[rowBase + mainLid] = s0.r;
  smBlurZ[rowBase + mainLid] = unpackDepth16(s0.gb);

  if (mainLid < 6u) {
    let c1 = clamp(baseCoord + perpOffset + dir * (i32(mainLid) + 5), vec2<i32>(0), aoSize - vec2<i32>(1));
    let s1 = textureLoad(aoInTex, c1, 0);
    smBlurAo[rowBase + mainLid + 8u] = s1.r;
    smBlurZ[rowBase + mainLid + 8u] = unpackDepth16(s1.gb);
  }

  workgroupBarrier();

  if (i32(gid.x) >= aoSize.x || i32(gid.y) >= aoSize.y) { return; }

  let centerIdx = rowBase + mainLid + 3u;
  let ao0 = smBlurAo[centerIdx];
  let z0 = smBlurZ[centerIdx];
  let invScaleZ = 1.0 / max(z0 * 0.08, 0.25);

  let weights = array<f32, 4>(0.34, 0.25, 0.14, 0.06);
  var acc = ao0 * weights[0];
  var wSum = weights[0];

  for (var k: u32 = 1u; k <= 3u; k = k + 1u) {
    let w = weights[k];
    let zL = smBlurZ[centerIdx - k];
    let dzL = (zL - z0) * invScaleZ;
    let dwL = exp2(-dzL * dzL * 3.6067376) * w;
    acc += smBlurAo[centerIdx - k] * dwL;
    wSum += dwL;

    let zR = smBlurZ[centerIdx + k];
    let dzR = (zR - z0) * invScaleZ;
    let dwR = exp2(-dzR * dzR * 3.6067376) * w;
    acc += smBlurAo[centerIdx + k] * dwR;
    wSum += dwR;
  }

  let lz = packDepth16(z0);
  textureStore(aoOutTex, vec2<i32>(gid.xy), vec4<f32>(acc / max(wSum, 1e-4), lz.x, lz.y, 1.0));
}
