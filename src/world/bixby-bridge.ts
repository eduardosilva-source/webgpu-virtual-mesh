import type { Vec3 } from '../engine/math.ts';
import type { MeshGeometry } from './car.ts';
import type { SolarisTrack } from './track.ts';

// Negative emissive channel encodes surface material tag in world_scene.wgsl without changing vertex layout:
//   -1.0 = Weathered California Concrete (samples Poly Haven tex_concrete_diff/nor tri-planar!)
//   -2.0 = Pacific Coast Highway Asphalt Deck (samples Poly Haven tex_asphalt_diff/nor!)
//   -3.0 = Weathered Coastal Timber Guardrail Post
const MAT_CONCRETE = -1.0;
const MAT_ASPHALT = -2.0;
const MAT_TIMBER = -3.0;

function pushTri(
  out: number[],
  p0: Vec3, p1: Vec3, p2: Vec3,
  col: Vec3, metallic: number, roughness: number, matTag = 0
): void {
  const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
  let nx = e1y * e2z - e1z * e2y;
  let ny = e1z * e2x - e1x * e2z;
  let nz = e1x * e2y - e1y * e2x;
  const l = Math.hypot(nx, ny, nz) || 1;
  nx /= l; ny /= l; nz /= l;
  for (const p of [p0, p1, p2]) {
    out.push(p[0], p[1], p[2], nx, ny, nz, col[0], col[1], col[2], metallic, roughness, matTag);
  }
}

/**
 * Push a quad GUARANTEED to have CCW outward winding aligned with `expectN`.
 * Automatically flips diagonal orientation if dot(computedNormal, expectN) < 0 so no face is ever backface-culled!
 */
function pushQuadOriented(
  out: number[],
  p0: Vec3, p1: Vec3, p2: Vec3, p3: Vec3,
  expectN: Vec3,
  col: Vec3, metallic: number, roughness: number, matTag = 0
): void {
  const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
  const nx = e1y * e2z - e1z * e2y;
  const ny = e1z * e2x - e1x * e2z;
  const nz = e1x * e2y - e1y * e2x;
  const d = nx * expectN[0] + ny * expectN[1] + nz * expectN[2];
  if (d >= 0) {
    pushTri(out, p0, p1, p2, col, metallic, roughness, matTag);
    pushTri(out, p0, p2, p3, col, metallic, roughness, matTag);
  } else {
    pushTri(out, p0, p3, p2, col, metallic, roughness, matTag);
    pushTri(out, p0, p2, p1, col, metallic, roughness, matTag);
  }
}

function addLocalBox(
  out: number[],
  origin: Vec3,
  rx: number, rz: number,
  tx: number, tz: number,
  cx: number, cy: number, cz: number,
  hx: number, hy: number, hz: number,
  col: Vec3, metallic: number, roughness: number, matTag = 0
): void {
  const lx = -rx, lz = -rz;
  const pt = (x: number, y: number, z: number): Vec3 => [
    origin[0] + lx * x + tx * z,
    origin[1] + y,
    origin[2] + lz * x + tz * z,
  ];
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;
  pushQuadOriented(out, pt(x0, y1, z0), pt(x0, y1, z1), pt(x1, y1, z1), pt(x1, y1, z0), [0, 1, 0], col, metallic, roughness, matTag);
  pushQuadOriented(out, pt(x0, y0, z1), pt(x0, y0, z0), pt(x1, y0, z0), pt(x1, y0, z1), [0, -1, 0], col, metallic, roughness, matTag);
  pushQuadOriented(out, pt(x0, y0, z1), pt(x1, y0, z1), pt(x1, y1, z1), pt(x0, y1, z1), [tx, 0, tz], col, metallic, roughness, matTag);
  pushQuadOriented(out, pt(x1, y0, z0), pt(x0, y0, z0), pt(x0, y1, z0), pt(x1, y1, z0), [-tx, 0, -tz], col, metallic, roughness, matTag);
  pushQuadOriented(out, pt(x1, y0, z1), pt(x1, y0, z0), pt(x1, y1, z0), pt(x1, y1, z1), [lx, 0, lz], col, metallic, roughness, matTag);
  pushQuadOriented(out, pt(x0, y0, z0), pt(x0, y0, z1), pt(x0, y1, z1), pt(x0, y1, z0), [-lx, 0, -lz], col, metallic, roughness, matTag);
}

/**
 * Build iconic 3D Open-Spandrel Concrete Arch Viaduct Bridges (Bixby Creek Bridge + canyon spans!)
 * with Poly Haven weathered concrete & asphalt material tags, guaranteed outward CCW winding,
 * fluted Art-Deco arch towers, twin parabolic arch ribs with cross-bracing, and coastal guardrails!
 */
export function buildBigSurBridgesAndProps(track: SolarisTrack): MeshGeometry {
  const verts: number[] = [];

  // Warm weathered Big Sur travertine-limestone concrete (looks iconic in Pacific golden-hour sunset!)
  const concreteBright: Vec3 = [0.74, 0.69, 0.61];
  const concreteMid: Vec3 = [0.60, 0.56, 0.49];
  const concreteUnder: Vec3 = [0.42, 0.39, 0.35]; // Architectural underside crevice AO tint
  const asphalt: Vec3 = [0.095, 0.100, 0.108];
  const yellowLine: Vec3 = [0.98, 0.72, 0.10];
  const whiteLine: Vec3 = [0.92, 0.93, 0.94];
  const woodPost: Vec3 = [0.28, 0.20, 0.14];
  const galvRail: Vec3 = [0.52, 0.55, 0.59];

  const samples = track.samples;
  const N = samples.length;
  const rw = track.roadHalfWidth; // 6.8m

  // 1. Find contiguous open-air bridge spans (isBridge > 0.5)
  interface Span { start: number; end: number; }
  const spans: Span[] = [];
  let inSpan = false;
  let spanStart = 0;
  for (let i = 0; i < N; i++) {
    const br = samples[i].isBridge > 0.5;
    if (br && !inSpan) {
      inSpan = true;
      spanStart = i;
    } else if (!br && inSpan) {
      inSpan = false;
      if (i - spanStart >= 6) {
        spans.push({ start: Math.max(0, spanStart - 3), end: Math.min(N - 1, i + 3) });
      }
    }
  }
  if (inSpan && N - spanStart >= 6) {
    spans.push({ start: Math.max(0, spanStart - 3), end: N - 1 });
  }

  const deckPt = (idx: number, lat: number, yOff: number): Vec3 => {
    const sp = samples[(idx + N) % N];
    return [sp.x + sp.rx * lat, sp.y + yOff, sp.z + sp.rz * lat];
  };

  const UP: Vec3 = [0, 1, 0];
  const DOWN: Vec3 = [0, -1, 0];

  // 2. Construct authentic Open-Spandrel Parabolic Concrete Arch Bridges over EVERY canyon span!
  for (const span of spans) {
    const count = span.end - span.start;
    if (count < 4) continue;

    let minGround = 1e9;
    let maxDeck = -1e9;
    for (let i = span.start; i <= span.end; i++) {
      minGround = Math.min(minGround, samples[i].groundY);
      maxDeck = Math.max(maxDeck, samples[i].y);
    }
    const canyonDrop = Math.max(12.0, maxDeck - minGround);
    const isHeroBixby = canyonDrop > 45.0;

    // Continuous curved asphalt roadway deck + painted double-yellow centerline + concrete fascia girders!
    const deckStep = 2;
    for (let i = span.start; i < span.end; i += deckStep) {
      const iNext = Math.min(span.end, i + deckStep);
      const spMid = samples[Math.min(N - 1, i + 1)];
      const rDir: Vec3 = [spMid.rx, 0, spMid.rz];
      const lDir: Vec3 = [-spMid.rx, 0, -spMid.rz];
      const deckThick = 1.45;

      // Top asphalt deck (+0.03m crown matching car surface!) — GUARANTEED upward +Y CCW!
      pushQuadOriented(
        verts,
        deckPt(i, -rw, 0.03), deckPt(i, rw, 0.03), deckPt(iNext, rw, 0.03), deckPt(iNext, -rw, 0.03),
        UP, asphalt, 0.04, 0.54, MAT_ASPHALT
      );
      // Double-yellow Highway 1 centerline strips
      for (const yl of [-0.18, 0.18]) {
        pushQuadOriented(
          verts,
          deckPt(i, yl - 0.075, 0.055), deckPt(i, yl + 0.075, 0.055),
          deckPt(iNext, yl + 0.075, 0.055), deckPt(iNext, yl - 0.075, 0.055),
          UP, yellowLine, 0.04, 0.48, 0
        );
      }
      // White coastal edge fog lines
      for (const side of [-1, 1]) {
        const xl = side * (rw - 0.65);
        pushQuadOriented(
          verts,
          deckPt(i, xl - 0.095, 0.055), deckPt(i, xl + 0.095, 0.055),
          deckPt(iNext, xl + 0.095, 0.055), deckPt(iNext, xl - 0.095, 0.055),
          UP, whiteLine, 0.04, 0.48, 0
        );
      }

      // Concrete curb sidewalks + molded fascia sides + top & bottom Art-Deco handrails!
      const outerW = rw + 0.92;
      for (const side of [-1, 1]) {
        const wIn = side * rw;
        const wOut = side * outerW;
        const wRailIn = side * (outerW - 0.30);
        const outDir: Vec3 = side > 0 ? rDir : lDir;
        const inDir: Vec3 = side > 0 ? lDir : rDir;

        // Curb top walkway (+Y)
        pushQuadOriented(
          verts, deckPt(i, wIn, 0.26), deckPt(i, wOut, 0.26), deckPt(iNext, wOut, 0.26), deckPt(iNext, wIn, 0.26),
          UP, concreteBright, 0.04, 0.78, MAT_CONCRETE
        );
        // Inner vertical curb face facing roadway
        pushQuadOriented(
          verts, deckPt(i, wIn, 0.02), deckPt(iNext, wIn, 0.02), deckPt(iNext, wIn, 0.26), deckPt(i, wIn, 0.26),
          inDir, concreteMid, 0.04, 0.80, MAT_CONCRETE
        );
        // Outer fascia beam wall facing canyon/ocean
        pushQuadOriented(
          verts, deckPt(i, wOut, -deckThick), deckPt(iNext, wOut, -deckThick), deckPt(iNext, wOut, 0.26), deckPt(i, wOut, 0.26),
          outDir, concreteBright, 0.04, 0.78, MAT_CONCRETE
        );
        // Decorative cantilevered Art-Deco deck cornice ledge protruding slightly at y = 0.05..0.26
        const wCornice = side * (outerW + 0.22);
        pushQuadOriented(
          verts, deckPt(i, wOut, 0.26), deckPt(i, wCornice, 0.26), deckPt(iNext, wCornice, 0.26), deckPt(iNext, wOut, 0.26),
          UP, concreteBright, 0.04, 0.76, MAT_CONCRETE
        );
        pushQuadOriented(
          verts, deckPt(i, wCornice, 0.04), deckPt(iNext, wCornice, 0.04), deckPt(iNext, wCornice, 0.26), deckPt(i, wCornice, 0.26),
          outDir, concreteBright, 0.04, 0.76, MAT_CONCRETE
        );
        pushQuadOriented(
          verts, deckPt(i, wOut, 0.04), deckPt(i, wCornice, 0.04), deckPt(iNext, wCornice, 0.04), deckPt(iNext, wOut, 0.04),
          DOWN, concreteUnder, 0.04, 0.86, MAT_CONCRETE
        );

        // Continuous Art-Deco top concrete handrail bar (y = +1.08..+1.26m)
        pushQuadOriented(
          verts, deckPt(i, wRailIn, 1.26), deckPt(i, wOut, 1.26), deckPt(iNext, wOut, 1.26), deckPt(iNext, wRailIn, 1.26),
          UP, concreteBright, 0.04, 0.74, MAT_CONCRETE
        );
        pushQuadOriented(
          verts, deckPt(i, wRailIn, 1.08), deckPt(i, wOut, 1.08), deckPt(iNext, wOut, 1.08), deckPt(iNext, wRailIn, 1.08),
          DOWN, concreteUnder, 0.04, 0.84, MAT_CONCRETE
        );
        pushQuadOriented(
          verts, deckPt(i, wOut, 1.08), deckPt(iNext, wOut, 1.08), deckPt(iNext, wOut, 1.26), deckPt(i, wOut, 1.26),
          outDir, concreteBright, 0.04, 0.76, MAT_CONCRETE
        );
        pushQuadOriented(
          verts, deckPt(i, wRailIn, 1.08), deckPt(iNext, wRailIn, 1.08), deckPt(iNext, wRailIn, 1.26), deckPt(i, wRailIn, 1.26),
          inDir, concreteMid, 0.04, 0.78, MAT_CONCRETE
        );
      }

      // Underside concrete soffit (-Y)
      pushQuadOriented(
        verts, deckPt(i, -outerW, -deckThick), deckPt(i, outerW, -deckThick), deckPt(iNext, outerW, -deckThick), deckPt(iNext, -outerW, -deckThick),
        DOWN, concreteUnder, 0.04, 0.88, MAT_CONCRETE
      );

      // Open-balustrade railing posts every ~5.5m so golden Pacific sunset shines right through!
      if ((i - span.start) % 2 === 0) {
        const sp = samples[i];
        const l2 = Math.hypot(sp.tx, sp.tz) || 1;
        const htx = sp.tx / l2, htz = sp.tz / l2;
        for (const side of [-1, 1]) {
          addLocalBox(
            verts, [sp.x, sp.y, sp.z], sp.rx, sp.rz, htx, htz,
            side * (rw + 0.75), 0.67, 0, 0.13, 0.43, 0.16,
            concreteBright, 0.04, 0.76, MAT_CONCRETE
          );
        }
      }
    }

    // Twin Massive Graceful Parabolic Concrete Arch Ribs springing directly from the canyon-rim Art-Deco Towers!
    // Authentic 1932 Bixby Creek Bridge proportions: central parabolic main arch (~60% of viaduct length)
    // flanked by sleek concrete approach viaduct bents anchoring smoothly onto both headlands!
    const archMargin = isHeroBixby ? 0.21 : 0.12;
    const archStart = span.start + Math.floor(count * archMargin);
    const archEnd = span.end - Math.floor(count * archMargin);
    const archCount = Math.max(4, archEnd - archStart);
    const archRise = Math.min(canyonDrop * 0.76, isHeroBixby ? 56.0 : 30.0);
    const ribLat = rw - 1.35;
    const ribHalfW = isHeroBixby ? 1.25 : 0.85;
    const ribDepth = isHeroBixby ? 2.65 : 1.75;

    const archYAt = (idx: number): number => {
      const u = (idx - archStart) / archCount;
      const para = 4.0 * u * (1.0 - u);
      return samples[idx].y - 1.8 - archRise * (1.0 - para);
    };

    // Approach viaduct piers outside the twin Art-Deco towers (North & South headland spans)
    if (isHeroBixby) {
      const appStep = Math.max(3, Math.floor((archStart - span.start) / 3));
      const addApproachBent = (idx: number) => {
        const sp = samples[idx];
        const l2 = Math.hypot(sp.tx, sp.tz) || 1;
        const htx = sp.tx / l2, htz = sp.tz / l2;
        const yBot = sp.groundY - 6.0;
        const yTop = sp.y - 1.25;
        const h = yTop - yBot;
        if (h > 2.0) {
          for (const side of [-1, 1]) {
            addLocalBox(
              verts, [sp.x, yBot + h * 0.5, sp.z], sp.rx, sp.rz, htx, htz,
              side * ribLat, 0, 0, 0.72, h * 0.5, 0.78,
              concreteBright, 0.04, 0.78, MAT_CONCRETE
            );
          }
          addLocalBox(
            verts, [sp.x, yTop - 0.85, sp.z], sp.rx, sp.rz, htx, htz,
            0, 0, 0, ribLat + 0.65, 0.78, 0.65,
            concreteMid, 0.04, 0.82, MAT_CONCRETE
          );
        }
      };
      for (let i = span.start + appStep; i < archStart - 1; i += appStep) addApproachBent(i);
      for (let i = archEnd + appStep; i < span.end - 1; i += appStep) addApproachBent(i);
    }

    for (let i = archStart; i < archEnd; i += 2) {
      const iNext = Math.min(archEnd, i + 2);
      const y0 = archYAt(i);
      const y1 = archYAt(iNext);
      const sp0 = samples[i];
      const sp1 = samples[iNext];
      const rDir: Vec3 = [sp0.rx, 0, sp0.rz];
      const lDir: Vec3 = [-sp0.rx, 0, -sp0.rz];

      for (const side of [-1, 1]) {
        const lat = side * ribLat;
        const aTopL: Vec3 = [sp0.x + sp0.rx * (lat - ribHalfW), y0, sp0.z + sp0.rz * (lat - ribHalfW)];
        const aTopR: Vec3 = [sp0.x + sp0.rx * (lat + ribHalfW), y0, sp0.z + sp0.rz * (lat + ribHalfW)];
        const bTopL: Vec3 = [sp1.x + sp1.rx * (lat - ribHalfW), y1, sp1.z + sp1.rz * (lat - ribHalfW)];
        const bTopR: Vec3 = [sp1.x + sp1.rx * (lat + ribHalfW), y1, sp1.z + sp1.rz * (lat + ribHalfW)];

        const aBotL: Vec3 = [aTopL[0], y0 - ribDepth, aTopL[2]];
        const aBotR: Vec3 = [aTopR[0], y0 - ribDepth, aTopR[2]];
        const bBotL: Vec3 = [bTopL[0], y1 - ribDepth, bTopL[2]];
        const bBotR: Vec3 = [bTopR[0], y1 - ribDepth, bTopR[2]];

        pushQuadOriented(verts, aTopL, aTopR, bTopR, bTopL, UP, concreteMid, 0.04, 0.80, MAT_CONCRETE);
        pushQuadOriented(verts, aBotL, aBotR, bBotR, bBotL, DOWN, concreteUnder, 0.04, 0.88, MAT_CONCRETE);
        pushQuadOriented(verts, aBotR, bBotR, bTopR, aTopR, rDir, concreteBright, 0.04, 0.76, MAT_CONCRETE);
        pushQuadOriented(verts, aBotL, bBotL, bTopL, aTopL, lDir, concreteBright, 0.04, 0.76, MAT_CONCRETE);
      }

      // Structural horizontal concrete cross-struts tying the twin parabolic arch ribs together!
      if ((i - archStart) % 6 === 0) {
        const l2 = Math.hypot(sp0.tx, sp0.tz) || 1;
        const htx = sp0.tx / l2, htz = sp0.tz / l2;
        addLocalBox(
          verts, [sp0.x, y0 - ribDepth * 0.5, sp0.z], sp0.rx, sp0.rz, htx, htz,
          0, 0, 0, ribLat - ribHalfW * 0.5, ribDepth * 0.34, 0.65,
          concreteUnder, 0.04, 0.84, MAT_CONCRETE
        );
      }
    }

    // Slender Vertical Concrete Spandrel Columns & Cross-Beams from Arch Ribs up to Deck!
    const colStep = Math.max(3, Math.floor(archCount / 14));
    for (let i = archStart + colStep; i < archEnd; i += colStep) {
      const sp = samples[i];
      const l2 = Math.hypot(sp.tx, sp.tz) || 1;
      const htx = sp.tx / l2, htz = sp.tz / l2;
      const yArch = archYAt(i) - 0.5;
      const yDeck = sp.y - 1.25;
      const colH = yDeck - yArch;
      if (colH > 1.8) {
        for (const side of [-1, 1]) {
          addLocalBox(
            verts, [sp.x, yArch + colH * 0.5, sp.z], sp.rx, sp.rz, htx, htz,
            side * ribLat, 0, 0, 0.58, colH * 0.5, 0.64,
            concreteBright, 0.04, 0.78, MAT_CONCRETE
          );
        }
        // Horizontal concrete cross-beam tying the twin columns together cleanly under the deck
        addLocalBox(
          verts, [sp.x, yDeck - 0.75, sp.z], sp.rx, sp.rz, htx, htz,
          0, 0, 0, ribLat + 0.55, 0.72, 0.58,
          concreteMid, 0.04, 0.82, MAT_CONCRETE
        );
        // Sculpted Art-Deco horizontal concrete cross-brace halfway down tall spandrel columns!
        if (colH > 16.0) {
          addLocalBox(
            verts, [sp.x, yArch + colH * 0.48, sp.z], sp.rx, sp.rz, htx, htz,
            0, 0, 0, ribLat - 0.35, 0.55, 0.45,
            concreteUnder, 0.04, 0.85, MAT_CONCRETE
          );
        }
      }
    }

    // Massive Grounded Concrete Arch Thrust Abutments & Twin Iconic Art-Deco Fluted Arch Towers!
    // Plunges deep (-26m) straight into the rocky canyon walls so the parabolic arch springs solidly from bedrock!
    for (const towerIdx of [archStart, archEnd]) {
      const sp = samples[towerIdx];
      const l2 = Math.hypot(sp.tx, sp.tz) || 1;
      const htx = sp.tx / l2, htz = sp.tz / l2;
      const archSpringY = archYAt(towerIdx);
      const towerBot = Math.min(sp.groundY - 22.0, archSpringY - 24.0);
      const towerTop = sp.y + (isHeroBixby ? 3.8 : 2.1);
      const th = towerTop - towerBot;
      for (const side of [-1, 1]) {
        // Main fluted Art-Deco tower shaft
        addLocalBox(
          verts, [sp.x, towerBot + th * 0.5, sp.z], sp.rx, sp.rz, htx, htz,
          side * (rw + 0.55), 0, 0, 1.48, th * 0.5, 2.05,
          concreteBright, 0.04, 0.76, MAT_CONCRETE
        );
        // Art-Deco vertical architectural buttress pilaster on outer tower face
        addLocalBox(
          verts, [sp.x, towerBot + th * 0.48, sp.z], sp.rx, sp.rz, htx, htz,
          side * (rw + 1.92), 0, 0, 0.48, th * 0.48, 0.92,
          concreteMid, 0.04, 0.78, MAT_CONCRETE
        );
        // Stepped Art-Deco tower crown cap
        addLocalBox(
          verts, [sp.x, towerTop + 0.35, sp.z], sp.rx, sp.rz, htx, htz,
          side * (rw + 0.55), 0, 0, 1.15, 0.38, 1.52,
          concreteBright, 0.04, 0.72, MAT_CONCRETE
        );
        // Massive arch thrust skewback block anchoring the parabolic arch rib solidly into canyon cliff!
        const abTop = archSpringY + 2.8;
        const abH = Math.max(8.0, abTop - towerBot);
        addLocalBox(
          verts, [sp.x, towerBot + abH * 0.5, sp.z], sp.rx, sp.rz, htx, htz,
          side * ribLat, 0, 0, ribHalfW + 0.85, abH * 0.5, 3.4,
          concreteMid, 0.04, 0.84, MAT_CONCRETE
        );
      }
      // Solid bridge pier tie-wall beneath deck
      const tieH = Math.max(8.0, (sp.y - 1.3) - towerBot);
      addLocalBox(
        verts, [sp.x, towerBot + tieH * 0.5, sp.z], sp.rx, sp.rz, htx, htz,
        0, 0, 0, rw - 0.3, tieH * 0.5, 1.55,
        concreteUnder, 0.04, 0.86, MAT_CONCRETE
      );
    }
  }

  // 3. Authentic California Highway 1 Coastal Redwood-Post + Corrugated W-Beam Galvanized Guardrails!
  const galvShadow: Vec3 = [0.24, 0.26, 0.29];
  for (let i = 0; i < N; i += 3) {
    const sp = samples[i];
    if (sp.isBridge > 0.35) continue;
    if (sp.x < -160.0) {
      const l2 = Math.hypot(sp.tx, sp.tz) || 1;
      const htx = sp.tx / l2, htz = sp.tz / l2;
      const surf = track.sampleRoadSurface(sp.s, rw + 0.72);
      // Dark weathered California coastal redwood guardrail post
      addLocalBox(
        verts, [surf.x, surf.y + 0.32, surf.z], sp.rx, sp.rz, htx, htz,
        0, 0, 0, 0.095, 0.56, 0.095, woodPost, 0.02, 0.90, MAT_TIMBER
      );
      const spNext = samples[(i + 3) % N];
      if (spNext.isBridge <= 0.35 && spNext.x < -160.0) {
        const surfNext = track.sampleRoadSurface(spNext.s, rw + 0.72);
        // 3-band corrugated W-Beam galvanized steel rail (bright top/bottom ribs + recessed dark center valley!)
        const bands: Array<[number, number, number, Vec3]> = [
          [0.42, 0.52, -0.06, galvRail],
          [0.52, 0.64, -0.01, galvShadow],
          [0.64, 0.74, -0.06, galvRail],
        ];
        for (const [y0, y1, latShift, col] of bands) {
          const p0: Vec3 = [surf.x + sp.rx * latShift, surf.y + y0, surf.z + sp.rz * latShift];
          const p1: Vec3 = [surfNext.x + spNext.rx * latShift, surfNext.y + y0, surfNext.z + spNext.rz * latShift];
          const p2: Vec3 = [surfNext.x + spNext.rx * latShift, surfNext.y + y1, surfNext.z + spNext.rz * latShift];
          const p3: Vec3 = [surf.x + sp.rx * latShift, surf.y + y1, surf.z + sp.rz * latShift];
          pushQuadOriented(verts, p0, p1, p2, p3, [sp.rx, 0, sp.rz], col, 0.65, 0.44, 0);
          pushQuadOriented(verts, p0, p1, p2, p3, [-sp.rx, 0, -sp.rz], col, 0.65, 0.44, 0);
        }
      }
    }
  }

  return {
    vertices: new Float32Array(verts),
    vertexCount: verts.length / 12,
  };
}
