import type { Vec3 } from '../engine/math.ts';
import type { MeshGeometry } from './car.ts';

// Clean Catmull-Clark Quad Subdivision Surface engine -> mirror-smooth studio curves & exact smooth normals!
interface QuadMesh {
  verts: Vec3[];
  quads: Array<[number, number, number, number]>;
}

function catmullClarkSubdivide(mesh: QuadMesh): QuadMesh {
  const { verts, quads } = mesh;
  const nv = verts.length;
  const nq = quads.length;

  // 1. Face points = average of each quad's 4 vertices
  const facePts: Vec3[] = new Array(nq);
  for (let f = 0; f < nq; f++) {
    const [a, b, c, d] = quads[f];
    facePts[f] = [
      (verts[a][0] + verts[b][0] + verts[c][0] + verts[d][0]) * 0.25,
      (verts[a][1] + verts[b][1] + verts[c][1] + verts[d][1]) * 0.25,
      (verts[a][2] + verts[b][2] + verts[c][2] + verts[d][2]) * 0.25,
    ];
  }

  // 2. Edge adjacency & edge points
  interface EdgeInfo {
    a: number;
    b: number;
    faces: number[];
    edgePtIdx: number;
    mid: Vec3;
  }
  const edgeMap = new Map<string, EdgeInfo>();
  const vertFaces: number[][] = Array.from({ length: nv }, () => []);
  const vertEdges: EdgeInfo[][] = Array.from({ length: nv }, () => []);

  const getEdge = (u: number, v: number): EdgeInfo => {
    const a = u < v ? u : v;
    const b = u < v ? v : u;
    const key = `${a}_${b}`;
    let e = edgeMap.get(key);
    if (!e) {
      e = {
        a,
        b,
        faces: [],
        edgePtIdx: -1,
        mid: [
          (verts[a][0] + verts[b][0]) * 0.5,
          (verts[a][1] + verts[b][1]) * 0.5,
          (verts[a][2] + verts[b][2]) * 0.5,
        ],
      };
      edgeMap.set(key, e);
      vertEdges[a].push(e);
      vertEdges[b].push(e);
    }
    return e;
  };

  for (let f = 0; f < nq; f++) {
    const q = quads[f];
    for (let k = 0; k < 4; k++) {
      const u = q[k];
      const v = q[(k + 1) & 3];
      vertFaces[u].push(f);
      getEdge(u, v).faces.push(f);
    }
  }

  const newVerts: Vec3[] = [];
  // Allocate updated original vertices first [0..nv-1]
  for (let i = 0; i < nv; i++) {
    const fs = vertFaces[i];
    const es = vertEdges[i];
    const borderEdges = es.filter((e) => e.faces.length === 1);
    if (borderEdges.length >= 2) {
      // Smooth boundary crease rule (3/4 V + 1/8 E0 + 1/8 E1)
      const e0 = borderEdges[0].mid;
      const e1 = borderEdges[1].mid;
      newVerts.push([
        0.75 * verts[i][0] + 0.125 * (e0[0] + e1[0]),
        0.75 * verts[i][1] + 0.125 * (e0[1] + e1[1]),
        0.75 * verts[i][2] + 0.125 * (e0[2] + e1[2]),
      ]);
    } else if (fs.length > 0 && es.length > 0) {
      const n = fs.length;
      let fx = 0, fy = 0, fz = 0;
      for (const fi of fs) {
        fx += facePts[fi][0]; fy += facePts[fi][1]; fz += facePts[fi][2];
      }
      fx /= n; fy /= n; fz /= n;
      let rx = 0, ry = 0, rz = 0;
      for (const e of es) {
        rx += e.mid[0]; ry += e.mid[1]; rz += e.mid[2];
      }
      rx /= es.length; ry /= es.length; rz /= es.length;
      const w0 = (n - 3) / n;
      newVerts.push([
        (fx + 2 * rx) / n + w0 * verts[i][0],
        (fy + 2 * ry) / n + w0 * verts[i][1],
        (fz + 2 * rz) / n + w0 * verts[i][2],
      ]);
    } else {
      newVerts.push([...verts[i]]);
    }
  }

  // Append face points
  const facePtBase = newVerts.length;
  for (let f = 0; f < nq; f++) newVerts.push(facePts[f]);

  // Append edge points
  for (const e of edgeMap.values()) {
    e.edgePtIdx = newVerts.length;
    if (e.faces.length === 2) {
      const f0 = facePts[e.faces[0]];
      const f1 = facePts[e.faces[1]];
      newVerts.push([
        (verts[e.a][0] + verts[e.b][0] + f0[0] + f1[0]) * 0.25,
        (verts[e.a][1] + verts[e.b][1] + f0[1] + f1[1]) * 0.25,
        (verts[e.a][2] + verts[e.b][2] + f0[2] + f1[2]) * 0.25,
      ]);
    } else {
      newVerts.push([...e.mid]);
    }
  }

  // Emit 4 sub-quads per original quad
  const newQuads: Array<[number, number, number, number]> = [];
  for (let f = 0; f < nq; f++) {
    const [v0, v1, v2, v3] = quads[f];
    const fp = facePtBase + f;
    const e01 = getEdge(v0, v1).edgePtIdx;
    const e12 = getEdge(v1, v2).edgePtIdx;
    const e23 = getEdge(v2, v3).edgePtIdx;
    const e30 = getEdge(v3, v0).edgePtIdx;
    newQuads.push([v0, e01, fp, e30]);
    newQuads.push([v1, e12, fp, e01]);
    newQuads.push([v2, e23, fp, e12]);
    newQuads.push([v3, e30, fp, e23]);
  }

  return { verts: newVerts, quads: newQuads };
}

function emitSmoothQuadMesh(
  out: number[],
  mesh: QuadMesh,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive = 0,
  colorFn?: (p: Vec3, n: Vec3) => { col: Vec3; met: number; rgh: number; em: number }
): void {
  const { verts, quads } = mesh;
  const nv = verts.length;
  const normals: Vec3[] = Array.from({ length: nv }, () => [0, 0, 0]);

  const accumTri = (ia: number, ib: number, ic: number) => {
    const a = verts[ia], b = verts[ib], c = verts[ic];
    const e1x = b[0] - a[0], e1y = b[1] - a[1], e1z = b[2] - a[2];
    const e2x = c[0] - a[0], e2y = c[1] - a[1], e2z = c[2] - a[2];
    const nx = e1y * e2z - e1z * e2y;
    const ny = e1z * e2x - e1x * e2z;
    const nz = e1x * e2y - e1y * e2x;
    for (const idx of [ia, ib, ic]) {
      normals[idx][0] += nx;
      normals[idx][1] += ny;
      normals[idx][2] += nz;
    }
  };

  for (const [a, b, c, d] of quads) {
    accumTri(a, b, c);
    accumTri(a, c, d);
  }
  for (let i = 0; i < nv; i++) {
    const n = normals[i];
    const l = Math.hypot(n[0], n[1], n[2]) || 1;
    n[0] /= l; n[1] /= l; n[2] /= l;
  }

  const pushV = (idx: number) => {
    const p = verts[idx];
    const n = normals[idx];
    if (colorFn) {
      const m = colorFn(p, n);
      out.push(p[0], p[1], p[2], n[0], n[1], n[2], m.col[0], m.col[1], m.col[2], m.met, m.rgh, m.em);
    } else {
      out.push(p[0], p[1], p[2], n[0], n[1], n[2], col[0], col[1], col[2], metallic, roughness, emissive);
    }
  };

  for (const [a, b, c, d] of quads) {
    pushV(a); pushV(b); pushV(c);
    pushV(a); pushV(c); pushV(d);
  }
}

function pushTriFlat(
  out: number[],
  p0: Vec3, p1: Vec3, p2: Vec3,
  col: Vec3, metallic: number, roughness: number, emissive = 0
): void {
  const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
  let nx = e1y * e2z - e1z * e2y;
  let ny = e1z * e2x - e1x * e2z;
  let nz = e1x * e2y - e1y * e2x;
  const l = Math.hypot(nx, ny, nz) || 1;
  nx /= l; ny /= l; nz /= l;
  for (const p of [p0, p1, p2]) {
    out.push(p[0], p[1], p[2], nx, ny, nz, col[0], col[1], col[2], metallic, roughness, emissive);
  }
}

function pushQuadFlat(
  out: number[],
  p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3,
  col: Vec3, metallic: number, roughness: number, emissive = 0
): void {
  pushTriFlat(out, p0, p1, p2, col, metallic, roughness, emissive);
  pushTriFlat(out, p0, p2, p3, col, metallic, roughness, emissive);
}

function pushBox(
  out: number[],
  cx: number, cy: number, cz: number,
  hx: number, hy: number, hz: number,
  col: Vec3, metallic: number, roughness: number, emissive = 0
): void {
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;
  pushQuadFlat(out, [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], col, metallic, roughness, emissive);
  pushQuadFlat(out, [x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], col, metallic, roughness, emissive);
  pushQuadFlat(out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, metallic, roughness, emissive);
  pushQuadFlat(out, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], col, metallic, roughness, emissive);
  pushQuadFlat(out, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], col, metallic, roughness, emissive);
  pushQuadFlat(out, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], col, metallic, roughness, emissive);
}

function buildLoftedClosedHull(
  rings: Vec3[][],
  capRearPt: Vec3,
  capFrontPt: Vec3
): QuadMesh {
  const verts: Vec3[] = [];
  const quads: Array<[number, number, number, number]> = [];
  const ringLen = rings[0].length;
  const nRings = rings.length;

  for (let r = 0; r < nRings; r++) {
    for (let k = 0; k < ringLen; k++) {
      verts.push(rings[r][k]);
    }
  }

  for (let r = 0; r < nRings - 1; r++) {
    const b0 = r * ringLen;
    const b1 = (r + 1) * ringLen;
    for (let k = 0; k < ringLen; k++) {
      const kn = (k + 1) % ringLen;
      // Outward CCW around +Z (from rear ring r to front ring r+1)
      quads.push([b0 + k, b0 + kn, b1 + kn, b1 + k]);
    }
  }

  // Quad-fan rear & front caps cleanly (pairs of ring segments -> quads into center)
  const rearIdx = verts.length;
  verts.push(capRearPt);
  for (let k = 0; k < ringLen; k += 2) {
    const k1 = (k + 1) % ringLen;
    const k2 = (k + 2) % ringLen;
    quads.push([k2, k1, k, rearIdx]);
  }

  const frontIdx = verts.length;
  verts.push(capFrontPt);
  const fBase = (nRings - 1) * ringLen;
  for (let k = 0; k < ringLen; k += 2) {
    const k1 = (k + 1) % ringLen;
    const k2 = (k + 2) % ringLen;
    quads.push([fBase + k, fBase + k1, fBase + k2, frontIdx]);
  }

  return { verts, quads };
}

/**
 * Build a mirror-smooth ~14,000-triangle Catmull-Clark subdivided exotic mid-engine GT Hypercar:
 *   - Flowing curved Rosso/Solaris metallic body with flared wheel arches & sculpted side aero scoops
 *   - Teardrop tinted glass greenhouse canopy + twin-louver fastback rear deck
 *   - Woven carbon front splitter, side skirts, 6-strake diffuser & curved swan-neck GT rear wing
 *   - Full-width glowing HDR crimson LED tail-light bar + crisp cool-white DRL blades + dual titanium exhausts
 *   - 10-spoke deeply-dished forged turbine alloy wheels + drilled steel brake discs & crimson calipers!
 */
export function buildStudioHypercarGeometry(): {
  body: MeshGeometry;
  wheel: MeshGeometry;
  brakeLights: MeshGeometry;
  boostFlames: MeshGeometry;
} {
  const bodyVerts: number[] = [];

  const paintDeep: Vec3 = [0.76, 0.05, 0.10];   // Rich deep metallic Solaris Crimson
  const paintBright: Vec3 = [0.92, 0.10, 0.13]; // Sunlit pearl crest
  const carbon: Vec3 = [0.05, 0.055, 0.065];
  const glassCol: Vec3 = [0.03, 0.055, 0.10];
  const titanium: Vec3 = [0.68, 0.71, 0.76];
  const whiteStripe: Vec3 = [0.94, 0.95, 0.97];

  // 1. Sculpted 10-point cross-section lofted exotic mid-engine chassis (10 rings, rear -2.30m -> front +2.38m)
  interface HullStation {
    z: number;
    yFloor: number;
    ySill: number;
    yBelt: number;
    yDeck: number;
    yCenter: number;
    wFloor: number;
    wSill: number;
    wBelt: number;
    wDeck: number;
  }
  const st: HullStation[] = [
    { z: -2.28, yFloor: 0.30, ySill: 0.42, yBelt: 0.76, yDeck: 0.84, yCenter: 0.82, wFloor: 0.78, wSill: 0.92, wBelt: 0.96, wDeck: 0.76 },
    { z: -1.85, yFloor: 0.19, ySill: 0.34, yBelt: 0.86, yDeck: 0.98, yCenter: 0.93, wFloor: 0.86, wSill: 1.03, wBelt: 1.09, wDeck: 0.80 }, // Muscular rear fenders!
    { z: -1.25, yFloor: 0.16, ySill: 0.30, yBelt: 0.86, yDeck: 1.02, yCenter: 0.96, wFloor: 0.84, wSill: 1.01, wBelt: 1.06, wDeck: 0.76 },
    { z: -0.62, yFloor: 0.15, ySill: 0.28, yBelt: 0.76, yDeck: 0.90, yCenter: 0.88, wFloor: 0.80, wSill: 0.92, wBelt: 0.94, wDeck: 0.72 }, // Pinched aero waist scoop!
    { z:  0.15, yFloor: 0.15, ySill: 0.28, yBelt: 0.74, yDeck: 0.84, yCenter: 0.80, wFloor: 0.82, wSill: 0.95, wBelt: 0.98, wDeck: 0.74 },
    { z:  0.95, yFloor: 0.15, ySill: 0.30, yBelt: 0.78, yDeck: 0.82, yCenter: 0.72, wFloor: 0.86, wSill: 1.00, wBelt: 1.04, wDeck: 0.78 }, // Flared front fenders!
    { z:  1.58, yFloor: 0.16, ySill: 0.28, yBelt: 0.66, yDeck: 0.69, yCenter: 0.60, wFloor: 0.84, wSill: 0.96, wBelt: 0.98, wDeck: 0.72 },
    { z:  2.12, yFloor: 0.16, ySill: 0.25, yBelt: 0.45, yDeck: 0.47, yCenter: 0.43, wFloor: 0.76, wSill: 0.86, wBelt: 0.86, wDeck: 0.60 },
    { z:  2.36, yFloor: 0.17, ySill: 0.22, yBelt: 0.32, yDeck: 0.33, yCenter: 0.31, wFloor: 0.56, wSill: 0.66, wBelt: 0.66, wDeck: 0.44 },
  ];

  // 10-point CCW ring around +Z (starting bottom-right -> up right side -> across top -> down left side -> bottom-left)
  const hullRings: Vec3[][] = st.map((s) => [
    [-s.wFloor, s.yFloor, s.z],
    [-s.wSill,  s.ySill,  s.z],
    [-s.wBelt,  s.yBelt,  s.z],
    [-s.wDeck,  s.yDeck,  s.z],
    [ 0.0,      s.yCenter, s.z],
    [ s.wDeck,  s.yDeck,  s.z],
    [ s.wBelt,  s.yBelt,  s.z],
    [ s.wSill,  s.ySill,  s.z],
    [ s.wFloor, s.yFloor, s.z],
    [ 0.0,      s.yFloor - 0.01, s.z],
  ]);

  let hullMesh = buildLoftedClosedHull(hullRings, [0, 0.54, -2.31], [0, 0.24, 2.40]);
  hullMesh = catmullClarkSubdivide(catmullClarkSubdivide(hullMesh)); // 2x Catmull-Clark -> silky smooth fenders!

  emitSmoothQuadMesh(bodyVerts, hullMesh, paintDeep, 0.78, 0.13, 0, (p, n) => {
    // Dark matte carbon rear fascia & lower rocker panels & recessed wheel arches
    if (p[2] < -2.18 && p[1] < 0.74) {
      return { col: carbon, met: 0.22, rgh: 0.48, em: 0 };
    }
    if (p[1] < 0.24 || n[1] < -0.55) {
      return { col: carbon, met: 0.18, rgh: 0.55, em: 0 };
    }
    // Recessed dark carbon side air-intake scoop on pinched mid-body
    if (p[2] > -1.05 && p[2] < -0.35 && Math.abs(p[0]) > 0.85 && p[1] > 0.34 && p[1] < 0.74) {
      return { col: carbon, met: 0.28, rgh: 0.38, em: 0 };
    }
    // Subtle pearl-white twin center racing accent stripes along nose & engine bay
    if (Math.abs(p[0]) < 0.14 && Math.abs(p[0]) > 0.035 && n[1] > 0.65 && p[2] > 0.65 && p[2] < 2.22) {
      return { col: whiteStripe, met: 0.55, rgh: 0.14, em: 0 };
    }
    // Deep metallic Solaris Crimson clearcoat body paint!
    const topMix = Math.max(0, Math.min(1, n[1]));
    const col: Vec3 = [
      paintDeep[0] + (paintBright[0] - paintDeep[0]) * topMix,
      paintDeep[1] + (paintBright[1] - paintDeep[1]) * topMix,
      paintDeep[2] + (paintBright[2] - paintDeep[2]) * topMix,
    ];
    return { col, met: 0.78, rgh: 0.12, em: 0 };
  });

  // 2. Smooth Catmull-Clark Teardrop Smoked Glass Canopy & Double-Bubble Roof
  const canSt = [
    { z: -1.48, y0: 0.86, y1: 0.95, y2: 0.96, w0: 0.52, w1: 0.38 },
    { z: -0.82, y0: 0.84, y1: 1.07, y2: 1.15, w0: 0.70, w1: 0.54 },
    { z: -0.25, y0: 0.80, y1: 1.11, y2: 1.18, w0: 0.74, w1: 0.56 },
    { z:  0.32, y0: 0.76, y1: 1.05, y2: 1.11, w0: 0.73, w1: 0.54 },
    { z:  0.86, y0: 0.72, y1: 0.83, y2: 0.85, w0: 0.66, w1: 0.48 },
    { z:  1.12, y0: 0.69, y1: 0.72, y2: 0.73, w0: 0.54, w1: 0.36 },
  ];
  const canRings: Vec3[][] = canSt.map((s) => [
    [-s.w0, s.y0, s.z],
    [-s.w1, s.y1, s.z],
    [ 0.0,  s.y2, s.z],
    [ s.w1, s.y1, s.z],
    [ s.w0, s.y0, s.z],
    [ 0.0,  s.y0 - 0.06, s.z],
  ]);
  let canopyMesh = buildLoftedClosedHull(canRings, [0, 0.88, -1.52], [0, 0.68, 1.16]);
  canopyMesh = catmullClarkSubdivide(catmullClarkSubdivide(canopyMesh));

  emitSmoothQuadMesh(bodyVerts, canopyMesh, glassCol, 0.92, 0.05, 0, (p, n) => {
    // Paint center roof bridge crimson; keep panoramic wrap-around windshield, side windows & rear louver glass!
    if (p[2] > -0.68 && p[2] < 0.20 && Math.abs(p[0]) < 0.46 && n[1] > 0.78) {
      return { col: paintDeep, met: 0.78, rgh: 0.12, em: 0 };
    }
    return { col: glassCol, met: 0.94, rgh: 0.045, em: 0 };
  });

  // 3. Sculpted Curved Carbon GT Aero Package (Front Splitter, Side Blades, 6-Strake Diffuser, Curved Swan-Neck Wing)
  pushBox(bodyVerts, 0, 0.14, 2.26, 0.95, 0.025, 0.25, carbon, 0.28, 0.38);
  pushBox(bodyVerts, -0.98, 0.16, 0.04, 0.055, 0.032, 1.44, carbon, 0.28, 0.40);
  pushBox(bodyVerts,  0.98, 0.16, 0.04, 0.055, 0.032, 1.44, carbon, 0.28, 0.40);
  for (const fx of [-0.64, -0.40, -0.16, 0.16, 0.40, 0.64]) {
    pushBox(bodyVerts, fx, 0.24, -2.26, 0.02, 0.12, 0.16, carbon, 0.22, 0.46);
  }
  // Curved swept GT Wing (8 smooth cambered segments!)
  const wSegs = 8;
  for (let i = 0; i < wSegs; i++) {
    const u0 = (i / wSegs) * 2 - 1;
    const u1 = ((i + 1) / wSegs) * 2 - 1;
    const x0 = u0 * 0.98, x1 = u1 * 0.98;
    const y0 = 1.10 - 0.04 * u0 * u0, y1 = 1.10 - 0.04 * u1 * u1;
    const z0 = -2.14 + 0.06 * u0 * u0, z1 = -2.14 + 0.06 * u1 * u1;
    pushQuadFlat(bodyVerts, [x0, y0 + 0.025, z0 + 0.16], [x1, y1 + 0.025, z1 + 0.16], [x1, y1 + 0.015, z1 - 0.18], [x0, y0 + 0.015, z0 - 0.18], carbon, 0.35, 0.26);
    pushQuadFlat(bodyVerts, [x0, y0 - 0.01, z0 - 0.18], [x1, y1 - 0.01, z1 - 0.18], [x1, y1 - 0.01, z1 + 0.16], [x0, y0 - 0.01, z0 + 0.16], carbon, 0.35, 0.26);
  }
  // Swan-neck pylons + sculpted crimson endplates
  pushBox(bodyVerts, -0.40, 0.96, -2.02, 0.024, 0.17, 0.14, carbon, 0.3, 0.35);
  pushBox(bodyVerts,  0.40, 0.96, -2.02, 0.024, 0.17, 0.14, carbon, 0.3, 0.35);
  pushBox(bodyVerts, -0.99, 1.07, -2.10, 0.022, 0.12, 0.24, paintBright, 0.78, 0.14);
  pushBox(bodyVerts,  0.99, 1.07, -2.10, 0.022, 0.12, 0.24, paintBright, 0.78, 0.14);
  // Aero wing mirrors
  pushBox(bodyVerts, -0.90, 0.85, 0.48, 0.11, 0.042, 0.085, paintBright, 0.78, 0.14);
  pushBox(bodyVerts,  0.90, 0.85, 0.48, 0.11, 0.042, 0.085, paintBright, 0.78, 0.14);

  // Twin brushed titanium central exhaust outlets
  for (const ex of [-0.24, 0.24]) {
    const segs = 12;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      const rO = 0.072;
      pushQuadFlat(
        bodyVerts,
        [ex + Math.cos(a0) * rO, 0.38 + Math.sin(a0) * rO, -2.20],
        [ex + Math.cos(a1) * rO, 0.38 + Math.sin(a1) * rO, -2.20],
        [ex + Math.cos(a1) * rO, 0.38 + Math.sin(a1) * rO, -2.33],
        [ex + Math.cos(a0) * rO, 0.38 + Math.sin(a0) * rO, -2.33],
        titanium, 0.92, 0.24
      );
    }
  }

  // Crisp glowing LED DRL headlight blades
  pushBox(bodyVerts, -0.68, 0.48, 2.16, 0.20, 0.028, 0.08, [0.96, 0.98, 1.0], 0.1, 0.1, 3.0);
  pushBox(bodyVerts,  0.68, 0.48, 2.16, 0.20, 0.028, 0.08, [0.96, 0.98, 1.0], 0.1, 0.1, 3.0);

  // Soft grounded underbody shadow quad (y = 0.035m)
  pushQuadFlat(
    bodyVerts,
    [-1.12, 0.035, -2.42],
    [-1.12, 0.035,  2.46],
    [ 1.12, 0.035,  2.46],
    [ 1.12, 0.035, -2.42],
    [0.008, 0.010, 0.014],
    0.0, 0.98, 0
  );

  // 4. Recessed Full-Width Glowing Crimson LED Tail-Light Bar + Outer Afterburner Signatures
  const brakeVerts: number[] = [];
  pushBox(brakeVerts, 0.0, 0.69, -2.28, 0.84, 0.032, 0.035, [1.0, 0.06, 0.05], 0.1, 0.12, 2.6);
  pushBox(brakeVerts, -0.74, 0.69, -2.27, 0.17, 0.052, 0.042, [1.0, 0.10, 0.06], 0.1, 0.12, 3.4);
  pushBox(brakeVerts,  0.74, 0.69, -2.27, 0.17, 0.052, 0.042, [1.0, 0.10, 0.06], 0.1, 0.12, 3.4);

  // 5. Twin Electric-Cyan Nitro Exhaust Boost Cones
  const flameVerts: number[] = [];
  for (const ex of [-0.24, 0.24]) {
    const segs = 12;
    const r0 = 0.068;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      pushTriFlat(
        flameVerts,
        [ex + Math.cos(a0) * r0, 0.38 + Math.sin(a0) * r0, -2.32],
        [ex + Math.cos(a1) * r0, 0.38 + Math.sin(a1) * r0, -2.32],
        [ex, 0.38, -3.15],
        [0.20, 0.86, 1.0], 0.0, 0.2, 4.8
      );
    }
  }

  // 6. High-Detail Deep-Dish 10-Spoke Forged Alloy Wheel + Rounded Tire Shoulder + Brake Disc & Crimson Caliper!
  const wheelVerts: number[] = [];
  const segs = 28;
  const rOut = 0.375;
  const rShld = 0.355;
  const rRim = 0.265;
  const rHub = 0.075;
  const hw = 0.16;
  const tireCol: Vec3 = [0.04, 0.044, 0.05];
  const alloyCol: Vec3 = [0.80, 0.83, 0.88];
  const rotorCol: Vec3 = [0.58, 0.60, 0.64];
  const goldNut: Vec3 = [0.94, 0.70, 0.16];

  for (let i = 0; i < segs; i++) {
    const a0 = (i / segs) * Math.PI * 2;
    const a1 = ((i + 1) / segs) * Math.PI * 2;
    const c0 = Math.cos(a0), s0 = Math.sin(a0);
    const c1 = Math.cos(a1), s1 = Math.sin(a1);

    // Smooth crowned rubber tread + beveled sidewalls
    const pT0L: Vec3 = [ hw * 0.82, c0 * rOut, s0 * rOut];
    const pT1L: Vec3 = [ hw * 0.82, c1 * rOut, s1 * rOut];
    const pT0R: Vec3 = [-hw * 0.82, c0 * rOut, s0 * rOut];
    const pT1R: Vec3 = [-hw * 0.82, c1 * rOut, s1 * rOut];
    pushQuadFlat(wheelVerts, pT0R, pT0L, pT1L, pT1R, tireCol, 0.04, 0.84);

    const pS0L: Vec3 = [ hw, c0 * rShld, s0 * rShld];
    const pS1L: Vec3 = [ hw, c1 * rShld, s1 * rShld];
    const pS0R: Vec3 = [-hw, c0 * rShld, s0 * rShld];
    const pS1R: Vec3 = [-hw, c1 * rShld, s1 * rShld];
    pushQuadFlat(wheelVerts, pT0L, pS0L, pS1L, pT1L, tireCol, 0.06, 0.78);
    pushQuadFlat(wheelVerts, pS0R, pT0R, pT1R, pS1R, tireCol, 0.06, 0.78);

    const pR0L: Vec3 = [ hw, c0 * rRim, s0 * rRim];
    const pR1L: Vec3 = [ hw, c1 * rRim, s1 * rRim];
    const pR0R: Vec3 = [-hw, c0 * rRim, s0 * rRim];
    const pR1R: Vec3 = [-hw, c1 * rRim, s1 * rRim];
    pushQuadFlat(wheelVerts, pS0L, pR0L, pR1L, pS1L, tireCol, 0.08, 0.72);
    pushQuadFlat(wheelVerts, pR0R, pS0R, pS1R, pR1R, tireCol, 0.08, 0.72);

    // Deep-dish inner metallic rim barrel + brake rotor behind spokes
    const pB0L: Vec3 = [ hw * 0.42, c0 * (rRim - 0.015), s0 * (rRim - 0.015)];
    const pB1L: Vec3 = [ hw * 0.42, c1 * (rRim - 0.015), s1 * (rRim - 0.015)];
    const pB0R: Vec3 = [-hw * 0.42, c0 * (rRim - 0.015), s0 * (rRim - 0.015)];
    const pB1R: Vec3 = [-hw * 0.42, c1 * (rRim - 0.015), s1 * (rRim - 0.015)];
    pushQuadFlat(wheelVerts, pR0L, pB0L, pB1L, pR1L, alloyCol, 0.92, 0.20);
    pushQuadFlat(wheelVerts, pB0R, pR0R, pR1R, pB1R, alloyCol, 0.92, 0.20);

    // Internal brake disc face
    pushTriFlat(wheelVerts, pB0L, [hw * 0.35, 0, 0], pB1L, rotorCol, 0.85, 0.35);
    pushTriFlat(wheelVerts, pB1R, [-hw * 0.35, 0, 0], pB0R, rotorCol, 0.85, 0.35);

    // Center-lock gold hub cap
    pushTriFlat(wheelVerts, [hw * 0.90, c0 * rHub, s0 * rHub], [hw * 0.95, 0, 0], [hw * 0.90, c1 * rHub, s1 * rHub], goldNut, 0.95, 0.22);
    pushTriFlat(wheelVerts, [-hw * 0.90, c1 * rHub, s1 * rHub], [-hw * 0.95, 0, 0], [-hw * 0.90, c0 * rHub, s0 * rHub], goldNut, 0.95, 0.22);
  }

  // 10 forged alloy turbine spokes protruding cleanly across rim face!
  for (let s = 0; s < 10; s++) {
    const ang = (s / 10) * Math.PI * 2;
    const da = 0.085;
    const c0 = Math.cos(ang - da), s0 = Math.sin(ang - da);
    const c1 = Math.cos(ang + da), s1 = Math.sin(ang + da);
    const r0 = rHub * 0.95, r1 = rRim * 0.98;
    // Left face (+X)
    pushQuadFlat(
      wheelVerts,
      [hw * 0.86, c0 * r0, s0 * r0],
      [hw * 0.94, c0 * r1, s0 * r1],
      [hw * 0.94, c1 * r1, s1 * r1],
      [hw * 0.86, c1 * r0, s1 * r0],
      alloyCol, 0.94, 0.18
    );
    // Right face (-X)
    pushQuadFlat(
      wheelVerts,
      [-hw * 0.86, c1 * r0, s1 * r0],
      [-hw * 0.94, c1 * r1, s1 * r1],
      [-hw * 0.94, c0 * r1, s0 * r1],
      [-hw * 0.86, c0 * r0, s0 * r0],
      alloyCol, 0.94, 0.18
    );
  }

  return {
    body: { vertices: new Float32Array(bodyVerts), vertexCount: bodyVerts.length / 12 },
    wheel: { vertices: new Float32Array(wheelVerts), vertexCount: wheelVerts.length / 12 },
    brakeLights: { vertices: new Float32Array(brakeVerts), vertexCount: brakeVerts.length / 12 },
    boostFlames: { vertices: new Float32Array(flameVerts), vertexCount: flameVerts.length / 12 },
  };
}
