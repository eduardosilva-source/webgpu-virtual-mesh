import type { Vec3 } from '../engine/math.ts';
import type { MeshGeometry } from './car.ts';

// Negative emissive tags interpreted by world_scene.wgsl:
//   -4.0 = California Monterey Cypress / Coastal Pine foliage (botanical micro-normal + sunset subsurface glow!)
//   -3.0 = Gnarled dark redwood / cypress bark
const MAT_FOLIAGE = -4.0;
const MAT_BARK = -3.0;

function norm3(x: number, y: number, z: number): Vec3 {
  const l = Math.hypot(x, y, z) || 1;
  return [x / l, y / l, z / l];
}

function pushTri(
  out: number[],
  p0: Vec3, p1: Vec3, p2: Vec3,
  n0: Vec3, n1: Vec3, n2: Vec3,
  c0: Vec3, c1: Vec3, c2: Vec3,
  roughness: number, matTag: number
): void {
  out.push(
    p0[0], p0[1], p0[2], n0[0], n0[1], n0[2], c0[0], c0[1], c0[2], 0.01, roughness, matTag,
    p1[0], p1[1], p1[2], n1[0], n1[1], n1[2], c1[0], c1[1], c1[2], 0.01, roughness, matTag,
    p2[0], p2[1], p2[2], n2[0], n2[1], n2[2], c2[0], c2[1], c2[2], 0.01, roughness, matTag
  );
}

function addTaperedBranch(
  out: number[],
  p0: Vec3, r0: number,
  p1: Vec3, r1: number,
  segs: number,
  col0: Vec3, col1: Vec3
): void {
  const dx = p1[0] - p0[0], dy = p1[1] - p0[1], dz = p1[2] - p0[2];
  const axis = norm3(dx, dy, dz);
  const ref: Vec3 = Math.abs(axis[1]) < 0.9 ? [0, 1, 0] : [1, 0, 0];
  // u = normalize(cross(ref, axis)), v = cross(axis, u)
  const u = norm3(
    ref[1] * axis[2] - ref[2] * axis[1],
    ref[2] * axis[0] - ref[0] * axis[2],
    ref[0] * axis[1] - ref[1] * axis[0]
  );
  const v: Vec3 = [
    axis[1] * u[2] - axis[2] * u[1],
    axis[2] * u[0] - axis[0] * u[2],
    axis[0] * u[1] - axis[1] * u[0],
  ];

  for (let s = 0; s < segs; s++) {
    const a0 = (s / segs) * Math.PI * 2;
    const a1 = ((s + 1) / segs) * Math.PI * 2;
    const c0 = Math.cos(a0), s0 = Math.sin(a0);
    const c1 = Math.cos(a1), s1 = Math.sin(a1);
    const d0: Vec3 = [u[0] * c0 + v[0] * s0, u[1] * c0 + v[1] * s0, u[2] * c0 + v[2] * s0];
    const d1: Vec3 = [u[0] * c1 + v[0] * s1, u[1] * c1 + v[1] * s1, u[2] * c1 + v[2] * s1];

    const v00: Vec3 = [p0[0] + d0[0] * r0, p0[1] + d0[1] * r0, p0[2] + d0[2] * r0];
    const v10: Vec3 = [p0[0] + d1[0] * r0, p0[1] + d1[1] * r0, p0[2] + d1[2] * r0];
    const v01: Vec3 = [p1[0] + d0[0] * r1, p1[1] + d0[1] * r1, p1[2] + d0[2] * r1];
    const v11: Vec3 = [p1[0] + d1[0] * r1, p1[1] + d1[1] * r1, p1[2] + d1[2] * r1];

    // Outward CCW around axis
    pushTri(out, v00, v01, v11, d0, d0, d1, col0, col1, col1, 0.92, MAT_BARK);
    pushTri(out, v00, v11, v10, d0, d1, d1, col0, col1, col0, 0.92, MAT_BARK);
  }
}

// Base icosahedron (20 faces) subdivided once into organic ruffled foliage billow (80 tris or 20 tris)
const PHI = (1 + Math.sqrt(5)) * 0.5;
const ICO_RAW_V: Vec3[] = [
  [-1, PHI, 0], [1, PHI, 0], [-1, -PHI, 0], [1, -PHI, 0],
  [0, -1, PHI], [0, 1, PHI], [0, -1, -PHI], [0, 1, -PHI],
  [PHI, 0, -1], [PHI, 0, 1], [-PHI, 0, -1], [-PHI, 0, 1],
].map((p) => norm3(p[0], p[1], p[2]));

const ICO_F: Array<[number, number, number]> = [
  [0, 11, 5], [0, 5, 1], [0, 1, 7], [0, 7, 10], [0, 10, 11],
  [1, 5, 9], [5, 11, 4], [11, 10, 2], [10, 7, 6], [7, 1, 8],
  [3, 9, 4], [3, 4, 2], [3, 2, 6], [3, 6, 8], [3, 8, 9],
  [4, 9, 5], [2, 4, 11], [6, 2, 10], [8, 6, 7], [9, 8, 1],
];

// Subdivide icosahedron 1x -> 80 smooth organic triangles for billowing Monterey Cypress foliage clouds!
function buildUnitIcoSubdiv1(): Array<[Vec3, Vec3, Vec3]> {
  const tris: Array<[Vec3, Vec3, Vec3]> = [];
  for (const [ia, ib, ic] of ICO_F) {
    const a = ICO_RAW_V[ia], b = ICO_RAW_V[ib], c = ICO_RAW_V[ic];
    const ab = norm3(a[0] + b[0], a[1] + b[1], a[2] + b[2]);
    const bc = norm3(b[0] + c[0], b[1] + c[1], b[2] + c[2]);
    const ca = norm3(c[0] + a[0], c[1] + a[1], c[2] + a[2]);
    tris.push([a, ab, ca], [b, bc, ab], [c, ca, bc], [ab, bc, ca]);
  }
  return tris;
}

const SUBDIV_SPHERE_TRIS = buildUnitIcoSubdiv1();

function addFoliageBillow(
  out: number[],
  cx: number, cy: number, cz: number,
  rx: number, ry: number, rz: number,
  seed: number,
  canopyCenterY: number,
  colDeep: Vec3, colMid: Vec3, colSun: Vec3
): void {
  const deform = (u: Vec3): { pos: Vec3; nrm: Vec3; col: Vec3 } => {
    // Organic botanical foliage-tuft sculpting (flattened wind-swept bottom, tufted billowing top!)
    const f1 = Math.sin(u[0] * 3.8 + seed) * Math.cos(u[2] * 3.4 - seed * 1.3);
    const f2 = Math.sin(u[1] * 5.2 + u[0] * 4.1 + seed * 2.1);
    const f3 = Math.cos(u[2] * 6.4 - u[1] * 4.7 + seed * 0.7);
    const bump = 1.0 + 0.16 * f1 + 0.10 * f2 + 0.06 * f3;

    // Flatten underside slightly like authentic wind-sculpted Big Sur Monterey Cypress boughs!
    const yScale = u[1] < 0 ? ry * 0.62 : ry * 1.05;
    const px = cx + u[0] * rx * bump;
    const py = cy + u[1] * yScale * bump;
    const pz = cz + u[2] * rz * bump;

    // Blend radial canopy normal with bough surface normal for plush soft volumetric tree lighting!
    const radialN = norm3(px * 0.55, (py - canopyCenterY) * 0.85 + 1.4, pz * 0.55);
    const nrm = norm3(u[0] * 0.62 + radialN[0] * 0.38, u[1] * 0.62 + radialN[1] * 0.38, u[2] * 0.62 + radialN[2] * 0.38);

    // Baked interior canopy ambient occlusion: deep dark pine shadows underneath, olive-emerald mid, sunlit tips on top!
    const h01 = Math.max(0, Math.min(1, (u[1] * 0.5 + 0.5) * 0.72 + (py - 3.5) / 11.0 * 0.35));
    const tuftVar = 0.88 + 0.24 * (0.5 + 0.5 * f2);
    let r: number, g: number, b: number;
    if (h01 < 0.48) {
      const t = h01 / 0.48;
      r = colDeep[0] + (colMid[0] - colDeep[0]) * t;
      g = colDeep[1] + (colMid[1] - colDeep[1]) * t;
      b = colDeep[2] + (colMid[2] - colDeep[2]) * t;
    } else {
      const t = (h01 - 0.48) / 0.52;
      r = colMid[0] + (colSun[0] - colMid[0]) * t;
      g = colMid[1] + (colSun[1] - colMid[1]) * t;
      b = colMid[2] + (colSun[2] - colMid[2]) * t;
    }
    return { pos: [px, py, pz], nrm, col: [r * tuftVar, g * tuftVar, b * tuftVar] };
  };

  for (const [ua, ub, uc] of SUBDIV_SPHERE_TRIS) {
    const a = deform(ua);
    const b = deform(ub);
    const c = deform(uc);
    // Verify outward CCW orientation relative to cluster center
    const e1x = b.pos[0] - a.pos[0], e1y = b.pos[1] - a.pos[1], e1z = b.pos[2] - a.pos[2];
    const e2x = c.pos[0] - a.pos[0], e2y = c.pos[1] - a.pos[1], e2z = c.pos[2] - a.pos[2];
    const fnx = e1y * e2z - e1z * e2y;
    const fny = e1z * e2x - e1x * e2z;
    const fnz = e1x * e2y - e1y * e2x;
    const midx = (a.pos[0] + b.pos[0] + c.pos[0]) / 3 - cx;
    const midy = (a.pos[1] + b.pos[1] + c.pos[1]) / 3 - cy;
    const midz = (a.pos[2] + b.pos[2] + c.pos[2]) / 3 - cz;
    if (fnx * midx + fny * midy + fnz * midz >= 0) {
      pushTri(out, a.pos, b.pos, c.pos, a.nrm, b.nrm, c.nrm, a.col, b.col, c.col, 0.84, MAT_FOLIAGE);
    } else {
      pushTri(out, a.pos, c.pos, b.pos, a.nrm, c.nrm, b.nrm, a.col, c.col, b.col, 0.84, MAT_FOLIAGE);
    }
  }
}

/**
 * Build a lush, sculptural California Monterey Cypress / Coastal Live Oak & Pine 3D tree mesh (~850 smooth tris):
 *   - Gnarled multi-segment leaning dark redwood-gray trunk + 4 organic spreading structural limbs
 *   - 10 overlapping wind-sculpted irregular foliage cloud billows (subdivided ruffled icospheres, ZERO N64 cones!)
 *   - Soft spherical canopy normals + baked dark interior foliage AO + golden-hour sunset translucency!
 */
export function buildMontereyCypressGeometry(): MeshGeometry {
  const verts: number[] = [];

  const barkBase: Vec3 = [0.068, 0.052, 0.042];
  const barkMid: Vec3  = [0.098, 0.076, 0.060];
  const barkLimb: Vec3 = [0.088, 0.068, 0.054];

  // 1. Gnarled wind-swept trunk + 4 spreading cypress bough limbs
  const p0: Vec3 = [0.0, -0.9, 0.0];
  const p1: Vec3 = [0.16, 1.8, -0.08];
  const p2: Vec3 = [0.30, 4.1, -0.16];
  const p3: Vec3 = [0.12, 6.8, 0.05];
  addTaperedBranch(verts, p0, 0.40, p1, 0.28, 6, barkBase, barkMid);
  addTaperedBranch(verts, p1, 0.28, p2, 0.20, 6, barkMid, barkMid);
  addTaperedBranch(verts, p2, 0.20, p3, 0.11, 5, barkMid, barkLimb);

  // Spreading structural limbs holding up the broad wind-swept umbrella canopy!
  addTaperedBranch(verts, p2, 0.16, [ 2.05, 5.8,  1.05], 0.07, 5, barkMid, barkLimb);
  addTaperedBranch(verts, p2, 0.15, [-1.95, 6.0, -1.10], 0.07, 5, barkMid, barkLimb);
  addTaperedBranch(verts, p2, 0.14, [ 0.72, 6.9, -1.85], 0.06, 5, barkMid, barkLimb);
  addTaperedBranch(verts, p2, 0.14, [-1.35, 7.1,  1.50], 0.06, 5, barkMid, barkLimb);

  // 2. 10 Overlapping Sculpted Monterey Cypress / Coastal Pine Billowing Foliage Clusters!
  // Rich photographic California coastal dark pine / evergreen cypress palette (earthy, never chartreuse!)
  const deepCore: Vec3  = [0.011, 0.024, 0.016];
  const midPine: Vec3   = [0.030, 0.064, 0.034];
  const sunlitTip: Vec3 = [0.062, 0.104, 0.046];
  const canopyMidY = 6.2;

  const billows: Array<[number, number, number, number, number, number, number]> = [
    // Broad wind-sculpted lower-mid umbrella pads (lowered slightly for natural lush coastal fullness!)
    [ 2.05, 5.4,  1.05, 2.45, 1.45, 2.25, 1.1],
    [-2.00, 5.6, -1.10, 2.50, 1.45, 2.30, 2.4],
    [ 0.75, 6.3, -1.95, 2.25, 1.38, 2.15, 3.8],
    [-1.40, 6.4,  1.60, 2.30, 1.42, 2.10, 5.1],
    // Inner fuller bough mass
    [ 0.85, 7.2,  0.45, 2.35, 1.60, 2.20, 6.4],
    [-0.90, 7.5, -0.35, 2.25, 1.55, 2.15, 7.9],
    // Crown summit billowing tiers
    [ 0.25, 8.7, -0.65, 2.00, 1.48, 1.90, 9.2],
    [-0.45, 9.0,  0.55, 1.90, 1.42, 1.85, 10.6],
    [ 0.15, 10.2, 0.05, 1.58, 1.32, 1.52, 12.1],
    // Low side-skirt foliage tuft
    [-0.35, 4.3,  1.15, 1.95, 1.25, 1.85, 13.7],
  ];

  for (const [cx, cy, cz, rx, ry, rz, seed] of billows) {
    addFoliageBillow(verts, cx, cy, cz, rx, ry, rz, seed, canopyMidY, deepCore, midPine, sunlitTip);
  }

  return {
    vertices: new Float32Array(verts),
    vertexCount: verts.length / 12,
  };
}

export interface TreeInstancesData {
  // 8 floats per instance (aligned 32 bytes for GPU storage buffer):
  //   [x, y, z, scale, cosRot, sinRot, tint, pad]
  data: Float32Array;
  count: number;
}

export async function loadBigSurTreeInstances(url = '/assets/big_sur_trees.bin'): Promise<TreeInstancesData> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch tree instances ${url}: HTTP ${resp.status}`);
  }
  const buf = await resp.arrayBuffer();
  const dv = new DataView(buf);
  const magic =
    String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'TRE1') {
    throw new Error(`Invalid tree file magic: ${magic}`);
  }
  const count = dv.getUint32(4, true);
  const src = new Float32Array(buf, 8, count * 6);
  const data = new Float32Array(count * 8);
  for (let i = 0; i < count; i++) {
    const x = src[i * 6 + 0];
    const y = src[i * 6 + 1];
    const z = src[i * 6 + 2];
    const sc = src[i * 6 + 3] * 1.12; // Slightly taller lush California Monterey Cypress presence!
    const rot = src[i * 6 + 4];
    const tint = src[i * 6 + 5];
    data[i * 8 + 0] = x;
    data[i * 8 + 1] = y;
    data[i * 8 + 2] = z;
    data[i * 8 + 3] = sc;
    data[i * 8 + 4] = Math.cos(rot);
    data[i * 8 + 5] = Math.sin(rot);
    data[i * 8 + 6] = tint;
    data[i * 8 + 7] = 0;
  }
  return { data, count };
}
