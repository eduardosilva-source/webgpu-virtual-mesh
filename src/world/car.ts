import type { Vec3 } from '../engine/math.ts';
import {
  type RoadSurfaceSample,
  type SolarisTrack,
} from './track.ts';

export type WorldCameraMode = 'chase' | 'hood' | 'helicopter' | 'orbit';

export interface DriveInputs {
  throttle: boolean;
  brake: boolean;
  left: boolean;
  right: boolean;
  boost: boolean;
  drift: boolean;
}

export interface CarTelemetry {
  speedKmh: number;
  gear: number;
  rpm01: number;
  braking: boolean;
  boosting: boolean;
  drifting: boolean;
  aiDriven: boolean;
  lapProgress01: number;
  lapCount: number;
  sectorName: string;
}

export interface MeshGeometry {
  // Interleaved per vertex (12 floats = 48 bytes):
  //   pos(3), normal(3), color(3), params(metallic, roughness, emissive, ...) -> 12 floats:
  //   [px, py, pz, nx, ny, nz, r, g, b, metallic, roughness, emissive]
  vertices: Float32Array;
  vertexCount: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function pushTri(
  out: number[],
  p0: Vec3,
  p1: Vec3,
  p2: Vec3,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive: number,
  n0?: Vec3,
  n1?: Vec3,
  n2?: Vec3
): void {
  const e1x = p1[0] - p0[0], e1y = p1[1] - p0[1], e1z = p1[2] - p0[2];
  const e2x = p2[0] - p0[0], e2y = p2[1] - p0[1], e2z = p2[2] - p0[2];
  let fnx = e1y * e2z - e1z * e2y;
  let fny = e1z * e2x - e1x * e2z;
  let fnz = e1x * e2y - e1y * e2x;
  const len = Math.hypot(fnx, fny, fnz) || 1;
  fnx /= len;
  fny /= len;
  fnz /= len;

  const verts: Array<[Vec3, Vec3]> = [
    [p0, n0 ?? [fnx, fny, fnz]],
    [p1, n1 ?? [fnx, fny, fnz]],
    [p2, n2 ?? [fnx, fny, fnz]],
  ];
  for (const [p, n] of verts) {
    out.push(
      p[0], p[1], p[2],
      n[0], n[1], n[2],
      col[0], col[1], col[2],
      metallic, roughness, emissive
    );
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

function pushBox(
  out: number[],
  cx: number,
  cy: number,
  cz: number,
  hx: number,
  hy: number,
  hz: number,
  col: Vec3,
  metallic: number,
  roughness: number,
  emissive = 0
): void {
  const x0 = cx - hx, x1 = cx + hx;
  const y0 = cy - hy, y1 = cy + hy;
  const z0 = cz - hz, z1 = cz + hz;
  // +Y
  pushQuad(out, [x0, y1, z0], [x0, y1, z1], [x1, y1, z1], [x1, y1, z0], col, metallic, roughness, emissive);
  // -Y
  pushQuad(out, [x0, y0, z1], [x0, y0, z0], [x1, y0, z0], [x1, y0, z1], col, metallic, roughness, emissive);
  // +Z (front)
  pushQuad(out, [x0, y0, z1], [x1, y0, z1], [x1, y1, z1], [x0, y1, z1], col, metallic, roughness, emissive);
  // -Z (rear)
  pushQuad(out, [x1, y0, z0], [x0, y0, z0], [x0, y1, z0], [x1, y1, z0], col, metallic, roughness, emissive);
  // +X (left in car local space if +Z forward and +Y up -> right is -X; outward CCW!)
  pushQuad(out, [x1, y0, z1], [x1, y0, z0], [x1, y1, z0], [x1, y1, z1], col, metallic, roughness, emissive);
  // -X
  pushQuad(out, [x0, y0, z0], [x0, y0, z1], [x0, y1, z1], [x0, y1, z0], col, metallic, roughness, emissive);
}

// Build a sculpted aerodynamic mid-engine hypercar in local car space:
//   +Z = forward, +Y = up, +X = left, -X = right (right-handed! cross(Right=-X, Up=+Y) = +Z? Wait: cross(+X, +Y) = +Z,
//   so we use basis: col0 = Right, col1 = Up, col2 = Forward, wait: det([R, U, F]) = dot(cross(R, U), F).
//   In track.ts: Right = cross(Forward, Up), so cross(Up, Right) = Forward -> cross(Right, Up) = -Forward!
//   Therefore to keep right-handed det = +1, local +X = Left = -Right, local +Y = Up, local +Z = Forward!
//   Verify: cross(Left, Up) = cross(-Right, Up) = +Forward -> det = +1 (preserves CCW front-facing!).
export function buildHypercarGeometry(): {
  body: MeshGeometry;
  wheel: MeshGeometry;
  brakeLights: MeshGeometry;
  boostFlames: MeshGeometry;
} {
  const bodyVerts: number[] = [];

  const paint: Vec3 = [0.84, 0.09, 0.14];      // Solaris Crimson Pearl metallic
  const paintAccent: Vec3 = [0.96, 0.18, 0.18]; // Bright sculpted highlights
  const carbon: Vec3 = [0.06, 0.068, 0.08];    // Matte carbon aero splitter/diffuser/wing
  const glass: Vec3 = [0.04, 0.08, 0.14];      // Glossy tinted teardrop cockpit canopy
  const headlight: Vec3 = [0.95, 0.98, 1.0];   // Crisp LED white DRL blades
  const shadowCol: Vec3 = [0.01, 0.012, 0.018];

  // 1. Sculpted multi-station lofted hypercar lower body (Z from -2.28 rear to +2.32 front)
  interface Station {
    z: number;
    yBot: number;
    yBelt: number;
    yTop: number;
    wBot: number;
    wBelt: number;
    wTop: number;
  }
  const stations: Station[] = [
    { z: -2.26, yBot: 0.28, yBelt: 0.72, yTop: 0.78, wBot: 0.88, wBelt: 0.96, wTop: 0.80 }, // Rear deck / tail
    { z: -1.75, yBot: 0.22, yBelt: 0.84, yTop: 0.94, wBot: 0.98, wBelt: 1.06, wTop: 0.82 }, // Rear haunches
    { z: -1.10, yBot: 0.18, yBelt: 0.82, yTop: 1.04, wBot: 0.96, wBelt: 1.04, wTop: 0.74 }, // Engine bay / intake
    { z: -0.35, yBot: 0.17, yBelt: 0.74, yTop: 0.92, wBot: 0.92, wBelt: 0.98, wTop: 0.76 }, // Mid doors
    { z:  0.55, yBot: 0.18, yBelt: 0.76, yTop: 0.84, wBot: 0.94, wBelt: 1.02, wTop: 0.78 }, // Front fender swell
    { z:  1.45, yBot: 0.18, yBelt: 0.66, yTop: 0.70, wBot: 0.94, wBelt: 1.00, wTop: 0.76 }, // Front arch
    { z:  2.05, yBot: 0.16, yBelt: 0.46, yTop: 0.50, wBot: 0.86, wBelt: 0.90, wTop: 0.68 }, // Nose taper
    { z:  2.34, yBot: 0.17, yBelt: 0.34, yTop: 0.36, wBot: 0.68, wBelt: 0.72, wTop: 0.54 }, // Front splitter nose
  ];

  const ringPts = (s: Station): Vec3[] => [
    [-s.wBot,  s.yBot,  s.z],
    [-s.wBelt, s.yBelt, s.z],
    [-s.wTop,  s.yTop,  s.z],
    [ 0.0,     s.yTop + 0.03, s.z],
    [ s.wTop,  s.yTop,  s.z],
    [ s.wBelt, s.yBelt, s.z],
    [ s.wBot,  s.yBot,  s.z],
  ];

  for (let i = 0; i < stations.length - 1; i++) {
    const a = ringPts(stations[i]);
    const b = ringPts(stations[i + 1]);
    for (let k = 0; k < a.length - 1; k++) {
      const isTopDeck = k >= 1 && k <= 4;
      const col = isTopDeck ? paintAccent : paint;
      const rough = isTopDeck ? 0.14 : 0.18;
      // Outward CCW around +Z axis (from rear a to front b)
      pushQuad(bodyVerts, a[k], a[k + 1], b[k + 1], b[k], col, 0.72, rough, 0);
    }
    // Underbody dark floor
    pushQuad(bodyVerts, a[a.length - 1], a[0], b[0], b[b.length - 1], carbon, 0.15, 0.75, 0);
  }

  // Front nose cap (+Z)
  const fn = ringPts(stations[stations.length - 1]);
  const noseCenter: Vec3 = [0, 0.25, 2.36];
  for (let k = 0; k < fn.length - 1; k++) {
    pushTri(bodyVerts, fn[k], fn[k + 1], noseCenter, carbon, 0.25, 0.55, 0);
  }
  pushTri(bodyVerts, fn[fn.length - 1], fn[0], noseCenter, carbon, 0.25, 0.55, 0);

  // Rear fascia cap (-Z, aggressive carbon diffuser & vent grille)
  const rn = ringPts(stations[0]);
  const rearCenter: Vec3 = [0, 0.48, -2.28];
  for (let k = 0; k < rn.length - 1; k++) {
    pushTri(bodyVerts, rn[k + 1], rn[k], rearCenter, carbon, 0.20, 0.50, 0);
  }
  pushTri(bodyVerts, rn[0], rn[rn.length - 1], rearCenter, carbon, 0.20, 0.50, 0);

  // 2. Sculpted Teardrop Glass Cockpit Canopy
  const canopyStations: Station[] = [
    { z: -1.35, yBot: 0.90, yBelt: 0.96, yTop: 0.98, wBot: 0.50, wBelt: 0.44, wTop: 0.30 }, // Fastback louver tail
    { z: -0.55, yBot: 0.84, yBelt: 1.06, yTop: 1.15, wBot: 0.72, wBelt: 0.62, wTop: 0.44 }, // Rear cabin
    { z:  0.15, yBot: 0.80, yBelt: 1.06, yTop: 1.14, wBot: 0.74, wBelt: 0.64, wTop: 0.48 }, // Windshield peak
    { z:  0.98, yBot: 0.74, yBelt: 0.78, yTop: 0.80, wBot: 0.68, wBelt: 0.62, wTop: 0.46 }, // Windshield base
  ];
  for (let i = 0; i < canopyStations.length - 1; i++) {
    const a = ringPts(canopyStations[i]);
    const b = ringPts(canopyStations[i + 1]);
    for (let k = 0; k < a.length - 1; k++) {
      const isRoof = (k === 2 || k === 3) && i === 1;
      const col = isRoof ? paint : glass;
      const met = isRoof ? 0.75 : 0.92;
      const rgh = isRoof ? 0.14 : 0.06;
      pushQuad(bodyVerts, a[k], a[k + 1], b[k + 1], b[k], col, met, rgh, 0);
    }
  }
  // Front windshield bottom lip & rear louver cap
  const cb = ringPts(canopyStations[canopyStations.length - 1]);
  pushQuad(bodyVerts, cb[0], cb[2], cb[4], cb[6], glass, 0.9, 0.06, 0);

  // 3. Aggressive Carbon Aero: Front Splitter, Side Skirts, Rear Diffuser Fins & Twin-Pylon GT Wing!
  pushBox(bodyVerts, 0, 0.15, 2.24, 0.94, 0.03, 0.24, carbon, 0.25, 0.42); // Front splitter
  pushBox(bodyVerts, -0.98, 0.17, 0.05, 0.06, 0.04, 1.38, carbon, 0.25, 0.45); // Right side skirt
  pushBox(bodyVerts,  0.98, 0.17, 0.05, 0.06, 0.04, 1.38, carbon, 0.25, 0.45); // Left side skirt
  // Rear diffuser vertical strakes
  for (const fx of [-0.55, -0.22, 0.22, 0.55]) {
    pushBox(bodyVerts, fx, 0.25, -2.26, 0.025, 0.12, 0.14, carbon, 0.2, 0.5);
  }
  // Swan-neck GT Rear Wing + Endplates
  pushBox(bodyVerts, -0.44, 0.92, -2.06, 0.03, 0.18, 0.14, carbon, 0.3, 0.4); // Right pylon
  pushBox(bodyVerts,  0.44, 0.92, -2.06, 0.03, 0.18, 0.14, carbon, 0.3, 0.4); // Left pylon
  pushBox(bodyVerts,  0.00, 1.09, -2.14, 0.96, 0.028, 0.19, carbon, 0.35, 0.32); // Main wing blade
  pushBox(bodyVerts, -0.97, 1.08, -2.14, 0.025, 0.11, 0.23, paintAccent, 0.72, 0.16); // Right endplate
  pushBox(bodyVerts,  0.97, 1.08, -2.14, 0.025, 0.11, 0.23, paintAccent, 0.72, 0.16); // Left endplate

  // Side aero mirrors
  pushBox(bodyVerts, -0.92, 0.86, 0.52, 0.12, 0.05, 0.09, paint, 0.7, 0.15);
  pushBox(bodyVerts,  0.92, 0.86, 0.52, 0.12, 0.05, 0.09, paint, 0.7, 0.15);

  // 4. Emissive Cool-White LED Headlight Blades
  pushBox(bodyVerts, -0.68, 0.46, 2.18, 0.19, 0.035, 0.08, headlight, 0.1, 0.1, 2.8);
  pushBox(bodyVerts,  0.68, 0.46, 2.18, 0.19, 0.035, 0.08, headlight, 0.1, 0.1, 2.8);

  // Subtle racing stripe down the center hood & roof
  pushBox(bodyVerts, 0.0, 0.74, 1.32, 0.11, 0.01, 0.62, [0.96, 0.96, 0.98], 0.5, 0.18);

  // 5. Grounded Contact Shadow Quad tucked right under chassis (y = 0.04m)
  pushQuad(
    bodyVerts,
    [-1.12, 0.04, -2.42],
    [-1.12, 0.04,  2.45],
    [ 1.12, 0.04,  2.45],
    [ 1.12, 0.04, -2.42],
    shadowCol,
    0.0,
    0.98,
    0
  );

  // 6. Full-Width Glowing LED Crimson Tail-Light Bar (separate mesh so brake intensity flares live!)
  const brakeVerts: number[] = [];
  pushBox(brakeVerts, 0.0, 0.68, -2.27, 0.84, 0.042, 0.04, [1.0, 0.08, 0.06], 0.1, 0.15, 2.4);
  pushBox(brakeVerts, -0.72, 0.68, -2.26, 0.16, 0.06, 0.05, [1.0, 0.12, 0.08], 0.1, 0.15, 3.2);
  pushBox(brakeVerts,  0.72, 0.68, -2.26, 0.16, 0.06, 0.05, [1.0, 0.12, 0.08], 0.1, 0.15, 3.2);

  // 7. Twin Electric-Cyan Nitro Exhaust Boost Cones (shown when boosting!)
  const flameVerts: number[] = [];
  for (const ex of [-0.30, 0.30]) {
    const segs = 10;
    const r0 = 0.075;
    const z0 = -2.28;
    const z1 = -3.05;
    for (let i = 0; i < segs; i++) {
      const a0 = (i / segs) * Math.PI * 2;
      const a1 = ((i + 1) / segs) * Math.PI * 2;
      const p0: Vec3 = [ex + Math.cos(a0) * r0, 0.33 + Math.sin(a0) * r0, z0];
      const p1: Vec3 = [ex + Math.cos(a1) * r0, 0.33 + Math.sin(a1) * r0, z0];
      const tip: Vec3 = [ex, 0.33, z1];
      pushTri(flameVerts, p0, p1, tip, [0.22, 0.85, 1.0], 0.0, 0.2, 4.5);
    }
  }

  // 8. Sculpted Multi-Spoke Alloy Wheel (centered at origin, axle along X, radius 0.37m, width 0.30m)
  const wheelVerts: number[] = [];
  const wSegs = 20;
  const rTire = 0.37;
  const rRim = 0.255;
  const halfW = 0.155;
  const tireCol: Vec3 = [0.045, 0.048, 0.055];
  const rimCol: Vec3 = [0.76, 0.79, 0.84];
  const hubCol: Vec3 = [0.92, 0.68, 0.16]; // Gold center-lock racing nut

  for (let i = 0; i < wSegs; i++) {
    const a0 = (i / wSegs) * Math.PI * 2;
    const a1 = ((i + 1) / wSegs) * Math.PI * 2;
    const c0 = Math.cos(a0), s0 = Math.sin(a0);
    const c1 = Math.cos(a1), s1 = Math.sin(a1);

    // Outer tire tread cylinder
    const tL0: Vec3 = [ halfW, c0 * rTire, s0 * rTire];
    const tL1: Vec3 = [ halfW, c1 * rTire, s1 * rTire];
    const tR0: Vec3 = [-halfW, c0 * rTire, s0 * rTire];
    const tR1: Vec3 = [-halfW, c1 * rTire, s1 * rTire];
    pushQuad(wheelVerts, tR0, tL0, tL1, tR1, tireCol, 0.05, 0.85, 0);

    // Sidewalls (+X and -X)
    const rL0: Vec3 = [ halfW, c0 * rRim, s0 * rRim];
    const rL1: Vec3 = [ halfW, c1 * rRim, s1 * rRim];
    const rR0: Vec3 = [-halfW, c0 * rRim, s0 * rRim];
    const rR1: Vec3 = [-halfW, c1 * rRim, s1 * rRim];
    pushQuad(wheelVerts, tL0, rL0, rL1, tL1, tireCol, 0.08, 0.78, 0);
    pushQuad(wheelVerts, rR0, tR0, tR1, rR1, tireCol, 0.08, 0.78, 0);

    // Forged alloy dish / spokes (alternating spokes for visible rotation!)
    const isSpoke = (i % 2) === 0;
    const dishCol = isSpoke ? rimCol : [0.12, 0.14, 0.18] as Vec3;
    const dishMet = isSpoke ? 0.92 : 0.4;
    const dishRgh = isSpoke ? 0.22 : 0.55;
    pushTri(wheelVerts, rL0, [halfW - 0.03, 0, 0], rL1, dishCol, dishMet, dishRgh, 0);
    pushTri(wheelVerts, rR1, [-halfW + 0.03, 0, 0], rR0, dishCol, dishMet, dishRgh, 0);

    // Center-lock gold racing cap
    const hL0: Vec3 = [halfW + 0.005, c0 * 0.075, s0 * 0.075];
    const hL1: Vec3 = [halfW + 0.005, c1 * 0.075, s1 * 0.075];
    const hR0: Vec3 = [-halfW - 0.005, c0 * 0.075, s0 * 0.075];
    const hR1: Vec3 = [-halfW - 0.005, c1 * 0.075, s1 * 0.075];
    pushTri(wheelVerts, hL0, [halfW + 0.015, 0, 0], hL1, hubCol, 0.95, 0.22, 0);
    pushTri(wheelVerts, hR1, [-halfW - 0.015, 0, 0], hR0, hubCol, 0.95, 0.22, 0);
  }

  return {
    body: { vertices: new Float32Array(bodyVerts), vertexCount: bodyVerts.length / 12 },
    wheel: { vertices: new Float32Array(wheelVerts), vertexCount: wheelVerts.length / 12 },
    brakeLights: { vertices: new Float32Array(brakeVerts), vertexCount: brakeVerts.length / 12 },
    boostFlames: { vertices: new Float32Array(flameVerts), vertexCount: flameVerts.length / 12 },
  };
}

export class HypercarController {
  readonly track: SolarisTrack;

  // Curvilinear track coordinates
  s = 32.0; // Start just past Start/Finish straight on the sunlit Coastal Promenade!
  lateralOff = 0.0; // meters from road centerline (>0 right, <0 left)
  speedMps = 48.0; // ~173 km/h rolling start!
  headingSlip = 0.0; // visual drift yaw relative to track tangent (rad)
  steerAngle = 0.0;
  wheelSpin = 0.0;
  bodyRoll = 0.0;
  bodyPitch = 0.0;

  aiDriven = true;
  braking = false;
  boosting = false;
  drifting = false;
  lapCount = 1;

  // Smooth chase camera state
  private camPos: Vec3 = [0, 20, 0];
  private camLook: Vec3 = [0, 15, 10];
  private camInitialized = false;
  private smoothFov = 58.0;

  // Latest computed world transform (column-major 4x4) for body & 4 wheels
  readonly bodyMatrix = new Float32Array(16);
  readonly wheelMatrices: Float32Array[] = [
    new Float32Array(16),
    new Float32Array(16),
    new Float32Array(16),
    new Float32Array(16),
  ];
  private wheelOffsets: Array<[number, number, number, boolean]> = [
    [ 0.90, 0.37,  1.40, true],
    [-0.90, 0.37,  1.40, true],
    [ 0.93, 0.37, -1.40, false],
    [-0.93, 0.37, -1.40, false],
  ];
  readonly worldPos: Vec3 = [0, 0, 0];
  readonly forwardDir: Vec3 = [0, 0, 1];
  readonly rightDir: Vec3 = [-1, 0, 0];
  readonly upDir: Vec3 = [0, 1, 0];

  constructor(track: SolarisTrack) {
    this.track = track;
    this.s = track.startS;
    this.updateMatrices(track.sampleRoadSurface(this.s, this.lateralOff));
  }

  setWheelPivots(
    pivots: [
      [number, number, number],
      [number, number, number],
      [number, number, number],
      [number, number, number],
    ]
  ): void {
    this.wheelOffsets = [
      [pivots[0][0], pivots[0][1], pivots[0][2], true],
      [pivots[1][0], pivots[1][1], pivots[1][2], true],
      [pivots[2][0], pivots[2][1], pivots[2][2], false],
      [pivots[3][0], pivots[3][1], pivots[3][2], false],
    ];
    this.updateMatrices(this.track.sampleRoadSurface(this.s, this.lateralOff));
  }

  resetToStart(ai = true): void {
    this.s = this.track.startS;
    this.lateralOff = 0.0;
    this.speedMps = ai ? 48.0 : 0.0;
    this.headingSlip = 0.0;
    this.steerAngle = 0.0;
    this.bodyRoll = 0.0;
    this.bodyPitch = 0.0;
    this.aiDriven = ai;
    this.camInitialized = false;
    this.updateMatrices(this.track.sampleRoadSurface(this.s, this.lateralOff));
  }

  setTrackLocation(sMeters: number, speedMps = 52.0): void {
    this.s = this.track.wrapS(sMeters);
    this.lateralOff = 0.0;
    this.speedMps = speedMps;
    this.headingSlip = 0.0;
    this.camInitialized = false;
    this.updateMatrices(this.track.sampleRoadSurface(this.s, this.lateralOff));
  }

  step(dtSec: number, inputs: DriveInputs): void {
    const dt = Math.min(Math.max(dtSec, 0.001), 0.05);

    // Instant seamless manual takeover if the user presses any driving key!
    if (inputs.throttle || inputs.brake || inputs.left || inputs.right || inputs.boost || inputs.drift) {
      this.aiDriven = false;
    }

    const spNow = this.track.sampleAtS(this.s);
    const spLookNear = this.track.sampleAtS(this.s + 55.0);
    const spLookFar = this.track.sampleAtS(this.s + 135.0);

    let accelCmd = 0;
    let steerCmd = 0;
    this.braking = false;
    this.boosting = false;
    this.drifting = false;

    if (this.aiDriven) {
      // Smooth pro-racing AI: brakes into sharp canyon corners, hits apexes, blasts coastal straights!
      const peakCurv = Math.max(
        Math.abs(spNow.turnRight),
        Math.abs(spLookNear.turnRight) * 1.15,
        Math.abs(spLookFar.turnRight) * 0.9
      );
      const targetSpeed = clamp(74.0 - peakCurv * 2700.0, 34.0, 72.0); // ~122..260 km/h
      const speedErr = targetSpeed - this.speedMps;

      if (speedErr > 1.5) {
        accelCmd = clamp(speedErr * 0.25, 0.2, 1.0);
        this.boosting = peakCurv < 0.0022 && this.speedMps > 56.0;
      } else if (speedErr < -2.0) {
        accelCmd = clamp(speedErr * 0.35, -1.0, -0.15);
        this.braking = true;
      }

      // Racing apex line: lean smoothly toward the inside of upcoming corners
      const apexTarget = clamp(spLookNear.turnRight * 340.0, -3.6, 3.6);
      const latErr = apexTarget - this.lateralOff;
      steerCmd = clamp(latErr * 0.22, -0.65, 0.65);
      this.drifting = peakCurv > 0.0085 && this.speedMps > 42.0;
    } else {
      if (inputs.throttle) accelCmd += 1.0;
      if (inputs.brake) {
        accelCmd -= 1.0;
        if (this.speedMps > 2.0) this.braking = true;
      }
      if (inputs.left) steerCmd -= 1.0;
      if (inputs.right) steerCmd += 1.0;
      this.boosting = inputs.boost && inputs.throttle;
      this.drifting = inputs.drift && Math.abs(this.speedMps) > 16.0;
    }

    // Longitudinal acceleration + aerodynamic drag + nitro boost
    const maxSpeed = this.boosting ? 86.0 : 73.0; // up to 310 km/h with Nitro!
    const engineAccel = this.boosting ? 32.0 : 21.5;
    const brakeDecel = 38.0;
    const drag = 0.0024 * this.speedMps * Math.abs(this.speedMps) + 1.4 * Math.sign(this.speedMps);

    let dv = 0;
    if (accelCmd > 0) {
      dv = accelCmd * engineAccel - drag;
    } else if (accelCmd < 0) {
      if (this.speedMps > 1.0) {
        dv = accelCmd * brakeDecel - drag;
      } else {
        // Reverse gear up to -18 m/s
        dv = accelCmd * 12.0 - drag;
      }
    } else {
      dv = -drag * 1.45;
    }

    // Slight realistic gravity pull on steep mountain climbs/descents
    dv -= spNow.ty * 9.2;

    this.speedMps = clamp(this.speedMps + dv * dt, -18.0, maxSpeed);
    if (!inputs.throttle && !inputs.brake && !this.aiDriven && Math.abs(this.speedMps) < 0.35) {
      this.speedMps = 0;
    }

    // Smooth steering, lateral velocity, drift slip & soft stone-parapet guardrail deflection
    const targetSteer = steerCmd * 0.44;
    this.steerAngle += (targetSteer - this.steerAngle) * (1.0 - Math.exp(-dt * 12.0));

    const driftMult = this.drifting ? 1.55 : 1.0;
    const speedFactor = clamp(Math.abs(this.speedMps) / 14.0, 0.0, 1.0);
    const latSpeed = steerCmd * (11.5 + 0.08 * Math.abs(this.speedMps)) * speedFactor * driftMult;
    const centrifugal = -spNow.turnRight * this.speedMps * this.speedMps * 0.065 * (this.drifting ? 1.35 : 0.45);
    this.lateralOff += (latSpeed + centrifugal) * dt;

    // Keep smoothly inside the coastal guardrails / bridge parapets with gentle bounce damping
    const wallLimit = this.track.roadHalfWidth - 0.85;
    if (this.lateralOff > wallLimit) {
      this.lateralOff = wallLimit;
      this.speedMps *= 0.992;
    } else if (this.lateralOff < -wallLimit) {
      this.lateralOff = -wallLimit;
      this.speedMps *= 0.992;
    }

    // Advance arc length along circuit
    const prevS = this.s;
    this.s = this.track.wrapS(this.s + this.speedMps * dt);
    if (prevS > this.track.totalLength * 0.85 && this.s < this.track.totalLength * 0.15) {
      this.lapCount++;
    }

    // Visual drift yaw slip, suspension roll & braking pitch
    const desiredSlip =
      steerCmd * (this.drifting ? 0.32 : 0.12) * speedFactor -
      spNow.turnRight * this.speedMps * (this.drifting ? 0.42 : 0.14);
    this.headingSlip += (clamp(desiredSlip, -0.45, 0.45) - this.headingSlip) * (1.0 - Math.exp(-dt * 9.0));

    const desiredRoll = clamp(-steerCmd * 0.065 * speedFactor - spNow.turnRight * this.speedMps * 0.045, -0.09, 0.09);
    const desiredPitch = clamp(dv * 0.0022, -0.045, 0.045);
    this.bodyRoll += (desiredRoll - this.bodyRoll) * (1.0 - Math.exp(-dt * 10.0));
    this.bodyPitch += (desiredPitch - this.bodyPitch) * (1.0 - Math.exp(-dt * 10.0));

    this.wheelSpin += (this.speedMps / 0.37) * dt;

    const surf = this.track.sampleRoadSurface(this.s, this.lateralOff);
    this.updateMatrices(surf);
  }

  private updateMatrices(surf: RoadSurfaceSample): void {
    // Rotate horizontal tangent & right vectors by drift yaw `headingSlip` around surface up
    const cs = Math.cos(this.headingSlip);
    const sn = Math.sin(this.headingSlip);

    // Local forward = T*cos + R*sin, local right = R*cos - T*sin
    const fx = surf.tx * cs + surf.rx * sn;
    const fy = surf.ty * cs + surf.ry * sn;
    const fz = surf.tz * cs + surf.rz * sn;

    const rx = surf.rx * cs - surf.tx * sn;
    const ry = surf.ry * cs - surf.ty * sn;
    const rz = surf.rz * cs - surf.tz * sn;

    const ux = surf.ux, uy = surf.uy, uz = surf.uz;

    this.worldPos[0] = surf.x;
    this.worldPos[1] = surf.y;
    this.worldPos[2] = surf.z;
    this.forwardDir[0] = fx; this.forwardDir[1] = fy; this.forwardDir[2] = fz;
    this.rightDir[0] = rx; this.rightDir[1] = ry; this.rightDir[2] = rz;
    this.upDir[0] = ux; this.upDir[1] = uy; this.upDir[2] = uz;

    // Apply subtle suspension roll & pitch to chassis body basis (keeping det = +1: local +X = Left = -R!)
    const lx = -rx, ly = -ry, lz = -rz;
    const cr = Math.cos(this.bodyRoll), sr = Math.sin(this.bodyRoll);
    const cp = Math.cos(this.bodyPitch), sp = Math.sin(this.bodyPitch);

    // Roll around forward axis
    const rlX = lx * cr + ux * sr, rlY = ly * cr + uy * sr, rlZ = lz * cr + uz * sr;
    const ruX = ux * cr - lx * sr, ruY = uy * cr - ly * sr, ruZ = uz * cr - lz * sr;
    // Pitch around rolled left axis
    const pfX = fx * cp + ruX * sp, pfY = fy * cp + ruY * sp, pfZ = fz * cp + ruZ * sp;
    const puX = ruX * cp - fx * sp, puY = ruY * cp - fy * sp, puZ = ruZ * cp - fz * sp;

    const m = this.bodyMatrix;
    m[0] = rlX; m[1] = rlY; m[2] = rlZ; m[3] = 0;
    m[4] = puX; m[5] = puY; m[6] = puZ; m[7] = 0;
    m[8] = pfX; m[9] = pfY; m[10] = pfZ; m[11] = 0;
    m[12] = surf.x; m[13] = surf.y; m[14] = surf.z; m[15] = 1;

    const wheelOffsets = this.wheelOffsets;
    const cw = Math.cos(this.wheelSpin), sw = Math.sin(this.wheelSpin);

    for (let i = 0; i < 4; i++) {
      const [ox, oy, oz, isFront] = wheelOffsets[i];
      const st = isFront ? -this.steerAngle : 0.0;
      const cst = Math.cos(st), sst = Math.sin(st);

      // Steered wheel basis in car frame (local +X = Left)
      const wlX = lx * cst + fx * sst, wlY = ly * cst + fy * sst, wlZ = lz * cst + fz * sst;
      const wfX = fx * cst - lx * sst, wfY = fy * cst - ly * sst, wfZ = fz * cst - lz * sst;

      // Spin around wheel axle (wl)
      const suX = ux * cw + wfX * sw, suY = uy * cw + wfY * sw, suZ = uz * cw + wfZ * sw;
      const sfX = wfX * cw - ux * sw, sfY = wfY * cw - uy * sw, sfZ = wfZ * cw - uz * sw;

      const wx = surf.x + lx * ox + ux * oy + fx * oz;
      const wy = surf.y + ly * ox + uy * oy + fy * oz;
      const wz = surf.z + lz * ox + uz * oy + fz * oz;

      const wm = this.wheelMatrices[i];
      wm[0] = wlX; wm[1] = wlY; wm[2] = wlZ; wm[3] = 0;
      wm[4] = suX; wm[5] = suY; wm[6] = suZ; wm[7] = 0;
      wm[8] = sfX; wm[9] = sfY; wm[10] = sfZ; wm[11] = 0;
      wm[12] = wx; wm[13] = wy; wm[14] = wz; wm[15] = 1;
    }
  }

  /**
   * Compute silky-smooth camera eye, target, up & dynamic FOV for Chase / Hood / Helicopter views.
   */
  computeCamera(
    mode: WorldCameraMode,
    dtSec: number
  ): { eye: Vec3; target: Vec3; up: Vec3; fovYDeg: number } {
    const dt = Math.min(Math.max(dtSec, 0.001), 0.08);
    const sp = this.track.sampleAtS(this.s);
    const speed01 = clamp(Math.abs(this.speedMps) / 75.0, 0, 1);

    if (mode === 'hood') {
      const eye: Vec3 = [
        this.worldPos[0] + this.forwardDir[0] * 0.85 + this.upDir[0] * 1.28,
        this.worldPos[1] + this.forwardDir[1] * 0.85 + this.upDir[1] * 1.28,
        this.worldPos[2] + this.forwardDir[2] * 0.85 + this.upDir[2] * 1.28,
      ];
      const target: Vec3 = [
        eye[0] + this.forwardDir[0] * 36.0,
        eye[1] + this.forwardDir[1] * 36.0 - 0.5,
        eye[2] + this.forwardDir[2] * 36.0,
      ];
      const fov = 64.0 + speed01 * 10.0 + (this.boosting ? 5.0 : 0.0);
      this.smoothFov += (fov - this.smoothFov) * (1.0 - Math.exp(-dt * 8.0));
      return { eye, target, up: [0, 1, 0], fovYDeg: this.smoothFov };
    }

    if (mode === 'helicopter') {
      // Sweeping cinematic aerial TV broadcast helicopter view showing the whole valley & peaks!
      const desiredEye: Vec3 = [
        this.worldPos[0] - sp.tx * 72.0 + sp.rx * 54.0,
        this.worldPos[1] + 74.0,
        this.worldPos[2] - sp.tz * 72.0 + sp.rz * 54.0,
      ];
      const desiredLook: Vec3 = [
        this.worldPos[0] + sp.tx * 28.0,
        this.worldPos[1] + 4.0,
        this.worldPos[2] + sp.tz * 28.0,
      ];
      if (!this.camInitialized) {
        this.camPos = [...desiredEye];
        this.camLook = [...desiredLook];
        this.camInitialized = true;
      } else {
        const a = 1.0 - Math.exp(-dt * 4.5);
        for (let k = 0; k < 3; k++) {
          this.camPos[k] += (desiredEye[k] - this.camPos[k]) * a;
          this.camLook[k] += (desiredLook[k] - this.camLook[k]) * a;
        }
      }
      return { eye: [...this.camPos], target: [...this.camLook], up: [0, 1, 0], fovYDeg: 50.0 };
    }

    // Default: Exhilarating low-slung Forza-style Chase Camera!
    const followDist = 7.4 + speed01 * 1.4 + (this.boosting ? 1.0 : 0.0);
    const followHeight = 2.55 + speed01 * 0.25;
    // Blend car forward and road tangent so camera swings cinematically outside drifts
    let dirX = sp.tx * 0.65 + this.forwardDir[0] * 0.35;
    let dirY = sp.ty * 0.55 + this.forwardDir[1] * 0.45;
    let dirZ = sp.tz * 0.65 + this.forwardDir[2] * 0.35;
    const dLen = Math.hypot(dirX, dirY, dirZ) || 1;
    dirX /= dLen; dirY /= dLen; dirZ /= dLen;

    const desiredEye: Vec3 = [
      this.worldPos[0] - dirX * followDist,
      this.worldPos[1] - dirY * followDist + followHeight,
      this.worldPos[2] - dirZ * followDist,
    ];
    const desiredLook: Vec3 = [
      this.worldPos[0] + dirX * 22.0,
      this.worldPos[1] + dirY * 22.0 + 1.45,
      this.worldPos[2] + dirZ * 22.0,
    ];

    if (!this.camInitialized) {
      this.camPos = [...desiredEye];
      this.camLook = [...desiredLook];
      this.camInitialized = true;
    } else {
      const aPos = 1.0 - Math.exp(-dt * 9.5);
      const aLook = 1.0 - Math.exp(-dt * 14.0);
      for (let k = 0; k < 3; k++) {
        this.camPos[k] += (desiredEye[k] - this.camPos[k]) * aPos;
        this.camLook[k] += (desiredLook[k] - this.camLook[k]) * aLook;
      }
    }

    const desiredFov = 56.0 + speed01 * 8.5 + (this.boosting ? 5.5 : 0.0);
    this.smoothFov += (desiredFov - this.smoothFov) * (1.0 - Math.exp(-dt * 7.0));
    return {
      eye: [...this.camPos],
      target: [...this.camLook],
      up: [0, 1, 0],
      fovYDeg: this.smoothFov,
    };
  }

  getTelemetry(): CarTelemetry {
    const kmh = Math.abs(this.speedMps) * 3.6;
    let gear = 1;
    let lo = 0, hi = 62;
    if (kmh > 245) { gear = 6; lo = 245; hi = 320; }
    else if (kmh > 195) { gear = 5; lo = 195; hi = 250; }
    else if (kmh > 148) { gear = 4; lo = 148; hi = 200; }
    else if (kmh > 104) { gear = 3; lo = 104; hi = 152; }
    else if (kmh > 58)  { gear = 2; lo = 58;  hi = 108; }
    const rpm01 = clamp(0.24 + ((kmh - lo) / Math.max(1, hi - lo)) * 0.72, 0.18, 0.98);

    const prog = this.s / this.track.totalLength;
    const sectorName = this.track.getSectorName(this.s);

    return {
      speedKmh: kmh,
      gear,
      rpm01,
      braking: this.braking,
      boosting: this.boosting,
      drifting: this.drifting,
      aiDriven: this.aiDriven,
      lapProgress01: prog,
      lapCount: this.lapCount,
      sectorName,
    };
  }
}
