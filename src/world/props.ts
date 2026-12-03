import { mat4Invert, type Mat4, type Vec3 } from '../engine/math.ts';
import type { MeshGeometry } from './car.ts';
import type { SolarisTrack } from './track.ts';

function pushTri(
  out: number[],
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive: number
): void {
  const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
  let fnx = e1y * e2z - e1z * e2y;
  let fny = e1z * e2x - e1x * e2z;
  let fnz = e1x * e2y - e1y * e2x;
  const len = Math.hypot(fnx, fny, fnz) || 1;
  fnx /= len; fny /= len; fnz /= len;
  for (const p of [p0, p1, p2]) {
    out.push(p[0], p[1], p[2], fnx, fny, fnz, col[0], col[1], col[2], metallic, roughness, emissive);
  }
}

function pushQuad(
  out: number[],
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  p3: Vec3,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive: number
): void {
  pushTri(out, p0, p1, p2, col, metallic, roughness, emissive);
  pushTri(out, p0, p2, p3, col, metallic, roughness, emissive);
}

// Transform local (rightOff, upOff, fwdOff) into world space at a track sample
function makeLocalBox(
  out: number[],
  origin: Vec3,
  rx: number, rz: number,
  tx: number, tz: number,
  cx: number, cy: number, cz: number,
  hx: number, hy: number, hz: number,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive = 0
): void {
  // Basis: local X = Left = (-rx, 0, -rz), local Y = (0, 1, 0), local Z = Fwd = (tx, 0, tz) -> det = +1!
  const lx = -rx, lz = -rz;
  const pt = (x: number, y: number, z: number): Vec3 => [
    origin[0] + lx * x + tx * z,
    origin[1] + y,
    origin[2] + lz * x + tz * z,
  ];
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;

  pushQuad(out, pt(x0, y1, z0), pt(x0, y1, z1), pt(x1, y1, z1), pt(x1, y1, z0), col, metallic, roughness, emissive);
  pushQuad(out, pt(x0, y0, z1), pt(x0, y0, z0), pt(x1, y0, z0), pt(x1, y0, z1), col, metallic, roughness, emissive);
  pushQuad(out, pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1), col, metallic, roughness, emissive);
  pushQuad(out, pt(x1, y0, z0), pt(x0, y0, z0), pt(x0, y1, z0), pt(x1, y1, z0), col, metallic, roughness, emissive);
  pushQuad(out, pt(x1, y0, z1), pt(x1, y0, z0), pt(x1, y1, z0), pt(x1, y1, z1), col, metallic, roughness, emissive);
  pushQuad(out, pt(x0, y0, z0), pt(x0, y0, z1), pt(x0, y1, z1), pt(x0, y1, z0), col, metallic, roughness, emissive);
}

/**
 * Build all static trackside racing architecture strictly aligned to the exact road shoulder
 * (zero floating/buried props, rendered in 1 draw call!):
 *  - Grand Start/Finish Gantry Arch + 2 Sector Timing Arches (Canyon & Alpine Summit)
 *  - High-contrast Corner Brake-Board Chevrons around sharp turns
 *  - Sleek curved roadside light stanchions around the 2.96 km loop
 */
export function buildSolarisTrackProps(track: SolarisTrack): MeshGeometry {
  const verts: number[] = [];

  const steel: Vec3 = [0.22, 0.25, 0.30];
  const darkSteel: Vec3 = [0.09, 0.11, 0.14];
  const cyanGlow: Vec3 = [0.16, 0.92, 1.0];
  const amberGlow: Vec3 = [1.0, 0.68, 0.18];
  const yellowSign: Vec3 = [0.96, 0.78, 0.10];
  const crimsonAccent: Vec3 = [0.85, 0.12, 0.16];
  const whitePaint: Vec3 = [0.94, 0.95, 0.97];

  const addGantryArch = (sMeters: number, isStartFinish: boolean) => {
    const sp = track.sampleAtS(sMeters);
    const len2 = Math.hypot(sp.tx, sp.tz) || 1;
    const htx = sp.tx / len2, htz = sp.tz / len2;
    const origin: Vec3 = [sp.x, sp.y, sp.z];
    const spanHalf = 8.95;
    const height = isStartFinish ? 7.6 : 6.8;

    // Left & Right concrete/steel pylon bases embedded cleanly -1.2m into shoulder
    for (const side of [-1, 1]) {
      const px = side * spanHalf;
      makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, px, height * 0.5 - 0.6, 0, 0.55, height * 0.5 + 0.6, 0.65, steel, 0.65, 0.38);
      makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, px, 1.1, 0, 0.72, 1.2, 0.82, darkSteel, 0.3, 0.65);
      // Glowing vertical accent strip facing oncoming traffic
      makeLocalBox(
        verts, origin, sp.rx, sp.rz, htx, htz,
        px * 0.95, height * 0.52, -0.68,
        0.10, height * 0.34, 0.06,
        isStartFinish ? cyanGlow : amberGlow, 0.1, 0.2, 2.2
      );
    }

    // Overhead sleek bridge beam spanning the full highway
    makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, 0, height, 0, spanHalf + 0.7, 0.85, 0.72, darkSteel, 0.55, 0.34);
    // Top aerodynamic crown rail
    makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, 0, height + 0.92, 0, spanHalf + 0.8, 0.12, 0.80, whitePaint, 0.4, 0.28);

    // Glowing overhead LED strip visible from 400m away on both approaches!
    const ledCol = isStartFinish ? cyanGlow : amberGlow;
    makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, 0, height - 0.42, -0.75, spanHalf - 0.8, 0.16, 0.06, ledCol, 0.1, 0.1, 2.8);
    makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, 0, height - 0.42,  0.75, spanHalf - 0.8, 0.16, 0.06, ledCol, 0.1, 0.1, 2.8);

    // Checkered racing fascia blocks on Start/Finish arch!
    if (isStartFinish) {
      const blocks = 14;
      const bw = (spanHalf * 1.75) / blocks;
      for (let b = 0; b < blocks; b++) {
        const bx = -spanHalf * 0.875 + (b + 0.5) * bw;
        const col = (b & 1) === 0 ? whitePaint : crimsonAccent;
        makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, bx, height + 0.22, -0.76, bw * 0.48, 0.30, 0.05, col, 0.2, 0.35);
        makeLocalBox(verts, origin, sp.rx, sp.rz, htx, htz, bx, height + 0.22,  0.76, bw * 0.48, 0.30, 0.05, col, 0.2, 0.35);
      }
    }
  };

  // 1. Grand Start/Finish Gantry + 2 Scenic Sector Arches (Canyon Climb & Alpine Summit Pass)
  addGantryArch(0.0, true);
  addGantryArch(track.totalLength * 0.34, false);
  addGantryArch(track.totalLength * 0.62, false);

  // 2. High-Contrast Corner Brake-Board Chevrons along outside of sharp turns
  const chevronStep = 24.0;
  for (let s = 40.0; s < track.totalLength - 40.0; s += chevronStep) {
    const sp = track.sampleAtS(s);
    if (Math.abs(sp.turnRight) < 0.0042) continue;

    // Place chevron board on the OUTSIDE of the turn (if turning right turnRight > 0, outside is left -> local +X!)
    const outSide = sp.turnRight > 0 ? 1.0 : -1.0;
    const surf = track.sampleRoadSurface(s, -outSide * 8.6);
    const len2 = Math.hypot(sp.tx, sp.tz) || 1;
    const htx = sp.tx / len2, htz = sp.tz / len2;
    const base: Vec3 = [surf.x, surf.y, surf.z];

    // Twin steel legs grounded cleanly -0.8m
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, outSide * 0.35, 0.65, -0.35, 0.07, 1.35, 0.07, steel, 0.5, 0.45);
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, outSide * 0.35, 0.65,  0.35, 0.07, 1.35, 0.07, steel, 0.5, 0.45);
    // High-vis yellow racing chevron panel angled toward oncoming cars
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, outSide * 0.25, 1.55, 0.0, 0.10, 0.56, 0.85, yellowSign, 0.15, 0.38, 0.22);
    // Crisp dark directional bar across board
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, outSide * 0.12, 1.55, 0.0, 0.04, 0.34, 0.26, darkSteel, 0.2, 0.5);
  }

  // 3. Sleek Trackside Racing Light Pylons every 115m along outer cliff shoulder (huge 240 km/h speed sensation!)
  const poleStep = 115.0;
  for (let s = 55.0; s < track.totalLength - 30.0; s += poleStep) {
    const sp = track.sampleAtS(s);
    const surf = track.sampleRoadSurface(s, 8.75); // right/outer shoulder
    const len2 = Math.hypot(sp.tx, sp.tz) || 1;
    const htx = sp.tx / len2, htz = sp.tz / len2;
    const base: Vec3 = [surf.x, surf.y, surf.z];

    // Vertical slim charcoal mast (-0.8m .. +6.4m)
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, 0, 2.8, 0, 0.11, 3.6, 0.11, steel, 0.6, 0.4);
    // Cantilevered arm reaching slightly over road shoulder (+X = left = toward road center!)
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, 0.95, 6.35, 0, 1.05, 0.08, 0.12, steel, 0.6, 0.38);
    // Warm sunlit LED luminaire head
    makeLocalBox(verts, base, sp.rx, sp.rz, htx, htz, 1.85, 6.24, 0, 0.36, 0.06, 0.18, whitePaint, 0.1, 0.1, 1.8);
  }

  return {
    vertices: new Float32Array(verts),
    vertexCount: verts.length / 12,
  };
}

/**
 * Build 16 glowing electric-cyan 3D line segments (32 vertices x 3 floats) depicting the
 * exact frozen LOD/culling camera frustum pyramid in world space!
 */
export function buildFrustumWireframeVertices(cullViewProj: Mat4, maxVisualDepthFrac = 0.9965): Float32Array {
  const invVP = new Float32Array(16);
  mat4Invert(invVP, cullViewProj);

  const unproject = (nx: number, ny: number, nz: number): Vec3 => {
    const x = invVP[0] * nx + invVP[4] * ny + invVP[8] * nz + invVP[12];
    const y = invVP[1] * nx + invVP[5] * ny + invVP[9] * nz + invVP[13];
    const z = invVP[2] * nx + invVP[6] * ny + invVP[10] * nz + invVP[14];
    const w = invVP[3] * nx + invVP[7] * ny + invVP[11] * nz + invVP[15];
    const iw = Math.abs(w) > 1e-9 ? 1.0 / w : 1.0;
    return [x * iw, y * iw, z * iw];
  };

  // Near plane (WebGPU NDC z = 0) & capped visual far plane (so frustum pyramid frames the island clearly!)
  const zNear = 0.0;
  const zFar = maxVisualDepthFrac;

  const nBL = unproject(-1, -1, zNear);
  const nBR = unproject( 1, -1, zNear);
  const nTR = unproject( 1,  1, zNear);
  const nTL = unproject(-1,  1, zNear);

  // Clamp ray lengths to a crisp 780m visual cone so frustum edges read cleanly from Helicopter view!
  const clampFar = (nearP: Vec3, rawFar: Vec3, maxDist: number): Vec3 => {
    const dx = rawFar[0] - nearP[0];
    const dy = rawFar[1] - nearP[1];
    const dz = rawFar[2] - nearP[2];
    const len = Math.hypot(dx, dy, dz) || 1;
    const d = Math.min(len, maxDist);
    return [nearP[0] + (dx / len) * d, nearP[1] + (dy / len) * d, nearP[2] + (dz / len) * d];
  };

  const fBL = clampFar(nBL, unproject(-1, -1, zFar), 780.0);
  const fBR = clampFar(nBR, unproject( 1, -1, zFar), 780.0);
  const fTR = clampFar(nTR, unproject( 1,  1, zFar), 780.0);
  const fTL = clampFar(nTL, unproject(-1,  1, zFar), 780.0);

  // Mid-distance cross-ring at 180m so the 3D cone depth reads unmistakably!
  const mBL = clampFar(nBL, fBL, 180.0);
  const mBR = clampFar(nBR, fBR, 180.0);
  const mTR = clampFar(nTR, fTR, 180.0);
  const mTL = clampFar(nTL, fTL, 180.0);

  const segs: Array<[Vec3, Vec3]> = [
    // Near rectangle
    [nBL, nBR], [nBR, nTR], [nTR, nTL], [nTL, nBL],
    // Mid distance rectangle (180m)
    [mBL, mBR], [mBR, mTR], [mTR, mTL], [mTL, mBL],
    // Far rectangle (780m)
    [fBL, fBR], [fBR, fTR], [fTR, fTL], [fTL, fBL],
    // 4 pyramid corner rays
    [nBL, fBL], [nBR, fBR], [nTR, fTR], [nTL, fTL],
  ];

  const out = new Float32Array(segs.length * 2 * 3);
  let k = 0;
  for (const [a, b] of segs) {
    out[k++] = a[0]; out[k++] = a[1]; out[k++] = a[2];
    out[k++] = b[0]; out[k++] = b[1]; out[k++] = b[2];
  }
  return out;
}
