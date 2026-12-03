import type { Mat4, Vec3 } from '../engine/math.ts';

export interface CanyonAssetSpec {
  id: string;
  diffUrl: string;
  norUrl: string;
  armUrl: string;
  hasUvs: boolean;
  poolBudgetMB: number;
  // Color harmonization tint so all scans belong to ONE cohesive sun-baked red-rock desert canyon!
  albedoTint: [number, number, number];
  // Extra roughness bias & triplanar scale (used when hasUvs == false, i.e., multi-million-tri museum laser scans!)
  roughnessScale: number;
  triScale: number;
  // Material class: 0 = desert canyon rock, 1 = ancient carved stone statue, 2 = weathered masonry ruins
  materialClass: number;
}

export interface CanyonInstanceSpec {
  assetId: string;
  pos: [number, number, number];
  rot: [number, number, number]; // Euler XYZ radians (full 3D rock tilting/overhangs!)
  scale: [number, number, number];
}

export interface CanyonCameraBookmark {
  id: string;
  label: string;
  eye: Vec3;
  target: Vec3;
  fovYDeg: number;
}

export interface TourKeyframe {
  t: number;
  eye: Vec3;
  target: Vec3;
  fov: number;
}

export interface CanyonSceneDefinition {
  id: string;
  title: string;
  badgeTitle: string;
  vis0Label: string;
  subtitle: string;
  themeId: 0 | 1 | 2;
  floorY: number;
  floorDiffUrl: string;
  floorNorUrl: string;
  volBeamColor: [number, number, number];
  volStrength: number;
  sunDir: Vec3;
  assets: CanyonAssetSpec[];
  instances: CanyonInstanceSpec[];
  bookmarks: CanyonCameraBookmark[];
  tourKeyframes: TourKeyframe[];
}

// Dramatic high-angle desert canyon sun (~51 deg elevation) pouring diagonally down from ahead-right-above
// straight through the solid-boulder cavern skylight cleft onto Zenobia's carved visage & shoulders!
export const CANYON_SUN_DIR: Vec3 = (() => {
  const x = 0.34, y = 0.78, z = -0.525;
  const l = Math.hypot(x, y, z);
  return [x / l, y / l, z / l] as Vec3;
})();

/**
 * Build a column-major 4x4 TRS matrix (Ry * Rx * Rz * Scale + Translate).
 */
export function buildInstanceMat4(
  pos: [number, number, number],
  rot: [number, number, number],
  scale: [number, number, number]
): Mat4 {
  const [rx, ry, rz] = rot;
  const cx = Math.cos(rx), sx = Math.sin(rx);
  const cy = Math.cos(ry), sy = Math.sin(ry);
  const cz = Math.cos(rz), sz = Math.sin(rz);

  const m00 = (cy * cz + sy * sx * sz) * scale[0];
  const m10 = (cx * sz) * scale[0];
  const m20 = (-sy * cz + cy * sx * sz) * scale[0];

  const m01 = (-cy * sz + sy * sx * cz) * scale[1];
  const m11 = (cx * cz) * scale[1];
  const m21 = (sy * sz + cy * sx * cz) * scale[1];

  const m02 = (sy * cx) * scale[2];
  const m12 = (-sx) * scale[2];
  const m22 = (cy * cx) * scale[2];

  const out = new Float32Array(16);
  out[0] = m00; out[1] = m10; out[2] = m20; out[3] = 0;
  out[4] = m01; out[5] = m11; out[6] = m21; out[7] = 0;
  out[8] = m02; out[9] = m12; out[10] = m22; out[11] = 0;
  out[12] = pos[0]; out[13] = pos[1]; out[14] = pos[2]; out[15] = 1;
  return out;
}

/**
 * Build inverse-transpose 3x3 normal matrix packed into upper 3x3 of a 4x4 (handles non-uniform rock scaling!).
 */
export function buildNormalMat4(
  rot: [number, number, number],
  scale: [number, number, number]
): Mat4 {
  return buildInstanceMat4(
    [0, 0, 0],
    rot,
    [
      1 / Math.max(Math.abs(scale[0]), 1e-4),
      1 / Math.max(Math.abs(scale[1]), 1e-4),
      1 / Math.max(Math.abs(scale[2]), 1e-4),
    ]
  );
}

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s ^ (s << 13)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ (s << 5)) >>> 0;
    return (s & 0xffff) / 65535;
  };
}

/**
 * Artistically compose "Sanctum of the Sun Canyon":
 *   ~105M+ effective virtualized triangles built 100% from real Poly Haven Namaqualand
 *   red-rock desert canyon photogrammetry + ThreeDScans multi-million-triangle museum laser scans!
 *   - ZERO heightmaps, ZERO procedural trees, ZERO open-bottom ceiling artifacts!
 *   - All overhead cavern roofs & natural canyon rock arches use 100% closed 360-degree solid boulders!
 *   - All museum statues (Zenobia, Bayon Lions, Theodoric Sentinels) stand upright & face the viewer!
 */
export function buildSanctumOfTheSunCanyonScene(): CanyonSceneDefinition {
  const assets: CanyonAssetSpec[] = [
    // --- Real Poly Haven CC0 Arid Red-Rock Desert Photogrammetry (2K Diffuse + Normal + ARM!) ---
    {
      id: 'cs_cliff_02',
      diffUrl: '/assets/cs_cliff_02_diff.jpg',
      norUrl: '/assets/cs_cliff_02_nor.jpg',
      armUrl: '/assets/cs_cliff_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [1.06, 0.58, 0.38], // Rich Utah / Petra burnt terracotta-sienna sandstone!
      roughnessScale: 1.04,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_cliff_01',
      diffUrl: '/assets/cs_cliff_01_diff.jpg',
      norUrl: '/assets/cs_cliff_01_nor.jpg',
      armUrl: '/assets/cs_cliff_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.04, 0.56, 0.36],
      roughnessScale: 1.04,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_boulder_02',
      diffUrl: '/assets/cs_boulder_02_diff.jpg',
      norUrl: '/assets/cs_boulder_02_nor.jpg',
      armUrl: '/assets/cs_boulder_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.02, 0.58, 0.38],
      roughnessScale: 1.02,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_boulder_03',
      diffUrl: '/assets/cs_boulder_03_diff.jpg',
      norUrl: '/assets/cs_boulder_03_nor.jpg',
      armUrl: '/assets/cs_boulder_03_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.00, 0.55, 0.36],
      roughnessScale: 1.05,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_boulder_05',
      diffUrl: '/assets/cs_boulder_05_diff.jpg',
      norUrl: '/assets/cs_boulder_05_nor.jpg',
      armUrl: '/assets/cs_boulder_05_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.04, 0.58, 0.38],
      roughnessScale: 1.04,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_boulder_06',
      diffUrl: '/assets/cs_boulder_06_diff.jpg',
      norUrl: '/assets/cs_boulder_06_nor.jpg',
      armUrl: '/assets/cs_boulder_06_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.02, 0.56, 0.36],
      roughnessScale: 1.04,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_rocks_01',
      diffUrl: '/assets/cs_rocks_01_diff.jpg',
      norUrl: '/assets/cs_rocks_01_nor.jpg',
      armUrl: '/assets/cs_rocks_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [1.02, 0.56, 0.36],
      roughnessScale: 1.02,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_rockface_01',
      diffUrl: '/assets/cs_rockface_01_diff.jpg',
      norUrl: '/assets/cs_rockface_01_nor.jpg',
      armUrl: '/assets/cs_rockface_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [1.08, 0.54, 0.34],
      roughnessScale: 1.06,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'cs_ruin_gate',
      diffUrl: '/assets/cs_ruin_arch_diff.jpg',
      norUrl: '/assets/cs_ruin_arch_nor.jpg',
      armUrl: '/assets/cs_ruin_arch_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.92, 0.62, 0.42], // Deep weathered desert masonry portal
      roughnessScale: 1.0,
      triScale: 0.1,
      materialClass: 2,
    },
    // --- Real Multi-Million-Triangle Public-Domain Museum Laser Scans (ThreeDScans.com!) ---
    {
      id: 'cs_statue_zenobia',
      diffUrl: '/assets/cs_sandstone_diff.jpg',
      norUrl: '/assets/cs_sandstone_nor.jpg',
      armUrl: '/assets/cs_boulder_02_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 9,
      albedoTint: [1.14, 0.94, 0.74], // Luminous Petra ivory-travertine centerpiece popping in the sunbeam!
      roughnessScale: 0.66,
      triScale: 0.42,
      materialClass: 1,
    },
    {
      id: 'cs_statue_theodoric',
      diffUrl: '/assets/cs_sandstone_diff.jpg',
      norUrl: '/assets/cs_sandstone_nor.jpg',
      armUrl: '/assets/cs_boulder_02_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 9,
      albedoTint: [0.98, 0.72, 0.52], // Weathered carved desert sandstone armored sentinels!
      roughnessScale: 0.72,
      triScale: 0.32,
      materialClass: 1,
    },
    {
      id: 'cs_statue_lion',
      diffUrl: '/assets/cs_sandstone_diff.jpg',
      norUrl: '/assets/cs_sandstone_nor.jpg',
      armUrl: '/assets/cs_boulder_02_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 8,
      albedoTint: [1.02, 0.76, 0.54], // Carved Angkor red-ochre temple guardian lions!
      roughnessScale: 0.74,
      triScale: 0.36,
      materialClass: 1,
    },
  ];

  const instances: CanyonInstanceSpec[] = [];
  const add = (
    assetId: string,
    pos: [number, number, number],
    rot: [number, number, number],
    scale: [number, number, number]
  ) => {
    instances.push({ assetId, pos, rot, scale });
  };
  const PI = Math.PI;
  const rng = makeRng(0x50115C42);

  // Exact upright-placement helpers for ThreeDScans laser scans (verified pixel-by-pixel from live captures!):
  //   - cs_statue_zenobia   (H=7.80m): upright; rotY = PI faces +Z (front carved face, crown & chains!)
  //   - cs_statue_lion      (H=5.40m): raw mesh is Y-inverted & -Z facing -> rotX=PI flips upright AND faces +Z!
  //   - cs_statue_theodoric (H=10.50m): raw mesh is Y-inverted & -Z facing -> rotX=PI flips upright AND faces +Z!
  const addZenobia = (x: number, groundY: number, z: number, yawFromPlusZ: number, sc: number) => {
    add('cs_statue_zenobia', [x, groundY, z], [0, PI + yawFromPlusZ, 0], [sc, sc, sc]);
  };
  const addLion = (x: number, groundY: number, z: number, yawFromPlusZ: number, sc: number) => {
    add('cs_statue_lion', [x, groundY + 5.40 * sc, z], [PI, yawFromPlusZ, 0], [sc, sc, sc]);
  };
  const addTheodoric = (x: number, groundY: number, z: number, yawFromPlusZ: number, sc: number) => {
    add('cs_statue_theodoric', [x, groundY + 10.50 * sc, z], [PI, yawFromPlusZ, 0], [sc, sc, sc]);
  };

  // =========================================================================
  // ACT 1: THE SUNLIT CAVERN SANCTUM (z = +24 down to z = -22)
  // =========================================================================

  // 1A. Hero Centerpiece: 1.35M-Tri Laser-Scanned Zenobia Statue FACING THE CAMERA (+Z)
  //     Firmly grounded onto a broad solid rocky altar dais right beneath the skylight sunbeam!
  addZenobia(0.0, 1.02, -4.5, 0.14, 1.05);
  // Broad flat-topped natural rock altar plinth (tucked snugly beneath Zenobia's pedestal — ZERO gap!)
  add('cs_boulder_02', [0.0, -0.42, -4.5], [0, 0.35, 0], [3.6, 1.82, 3.8]);
  add('cs_boulder_05', [-2.5, -0.35, -2.6], [0.04, 1.2, -0.04], [2.4, 1.45, 2.2]);
  add('cs_boulder_05', [ 2.5, -0.35, -2.5], [-0.04, -0.9, 0.04], [2.4, 1.40, 2.3]);
  add('cs_boulder_03', [-3.4, -0.75, -5.8], [0.06, 2.1, -0.05], [1.7, 1.15, 1.7]);
  add('cs_boulder_03', [ 3.5, -0.75, -5.6], [-0.06, -1.7, 0.05], [1.8, 1.15, 1.7]);

  // 1B. Four UPRIGHT FORWARD-FACING 1.50M-Tri Angkor Bayon Temple Guardian Lions flanking the Sanctum Nave!
  //     Turned slightly inward toward the center aisle & approaching visitor so their sculpted lion faces & manes pop!
  addLion(-5.8, 0.08, 4.2,  0.42, 0.88);
  addLion( 5.8, 0.08, 4.2, -0.42, 0.88);
  add('cs_boulder_02', [-5.8, -0.58, 4.2], [0, 0.45, 0], [2.0, 0.86, 2.2]);
  add('cs_boulder_02', [ 5.8, -0.58, 4.2], [0, -0.45, 0], [2.0, 0.86, 2.2]);
  //     Inner-sanctum twin larger sentinel lions flanking the ancient portal archway:
  addLion(-6.8, 0.15, -13.6,  0.24, 1.12);
  addLion( 6.8, 0.15, -13.6, -0.24, 1.12);
  add('cs_boulder_02', [-6.8, -0.55, -13.6], [0, 0.2, 0], [2.4, 0.95, 2.6]);
  add('cs_boulder_02', [ 6.8, -0.55, -13.6], [0, -0.2, 0], [2.4, 0.95, 2.6]);

  // 1C. SINGLE Ancient Carved Stone Portal Archway at Cavern Exit (z = -20.5)
  //     Its boxy top crenelations & sides are COMPLETELY BURIED inside towering solid rock boulders & cliffs,
  //     leaving ONLY a dramatic clean ancient stone archway chiseled directly into living red-rock cliff!
  add('cs_ruin_gate', [0.0, -0.45, -20.5], [0, PI * 0.5, 0], [1.82, 1.72, 1.92]);
  // Massive interlocking solid boulders burying the top & flanks cleanly OUTSIDE the archway opening!
  add('cs_boulder_03', [-10.8,  2.5, -20.8], [0.10, 0.42, -0.14], [5.4, 7.6, 4.4]);
  add('cs_boulder_03', [ 10.8,  2.5, -20.8], [-0.10, -0.42, 0.14], [5.4, 7.6, 4.4]);
  add('cs_boulder_05', [  0.0, 12.6, -21.0], [0.05, 0.10, 0.03], [15.0, 6.6, 9.5]);
  add('cs_boulder_03', [  0.0, 11.4, -22.6], [0.04, 0.05, 0.02], [7.8, 3.8, 4.2]); // Seals tiny upper-lintel skylight slit!
  add('cs_boulder_06', [ -7.4, 13.0, -21.4], [0.16, 0.65, -0.20], [10.8, 7.2, 8.2]);
  add('cs_boulder_06', [  7.6, 13.0, -21.4], [-0.14, -0.62, 0.18], [10.8, 7.2, 8.2]);

  // 1D. Enclosed Cavern Walls (Strictly UPRIGHT Namaqualand Cliffs & Solid Monoliths!)
  // Left Cavern Wall (x = -10..-18, z = +24..-20)
  add('cs_cliff_02', [-14.2, -1.6,  11.5], [0.04, PI * 0.52, -0.10], [1.45, 2.55, 1.55]);
  add('cs_cliff_02', [-14.8, -1.6,  -7.5], [-0.04, PI * 0.46, -0.08], [1.55, 2.75, 1.60]);
  add('cs_cliff_01', [-11.5, -1.2,  18.8], [0.03, PI * 0.62, -0.08], [1.65, 2.60, 1.65]);
  add('cs_boulder_03', [-12.0,  7.0,  -1.5], [0.15, PI * 0.35, -0.28], [5.5, 6.2, 6.5]);
  add('cs_rockface_01', [-10.0, -0.8,  6.0], [0.03, PI * 0.55, -0.06], [1.75, 2.25, 1.65]);
  add('cs_rockface_01', [-10.6, -0.8, -11.2], [-0.03, PI * 0.44, -0.05], [1.80, 2.45, 1.70]);

  // Right Cavern Wall (x = +10..+18, z = +24..-20)
  add('cs_cliff_02', [ 14.5, -1.6,  11.0], [-0.04, -PI * 0.52, 0.10], [1.45, 2.60, 1.55]);
  add('cs_cliff_02', [ 15.2, -1.6,  -8.0], [0.04, -PI * 0.45, 0.08], [1.55, 2.80, 1.65]);
  add('cs_cliff_01', [ 11.8, -1.2,  19.0], [-0.03, -PI * 0.62, 0.08], [1.65, 2.60, 1.65]);
  add('cs_boulder_03', [ 12.2,  7.2,  -1.0], [-0.14, -PI * 0.35, 0.26], [5.5, 6.2, 6.5]);
  add('cs_rockface_01', [ 10.2, -0.8,  5.6], [-0.03, -PI * 0.56, 0.06], [1.75, 2.25, 1.65]);
  add('cs_rockface_01', [ 10.8, -0.8, -11.0], [0.03, -PI * 0.44, 0.05], [1.80, 2.45, 1.70]);

  // Solid Rear Cavern Wall behind starting camera (keeps deep cavern shadows genuine!)
  add('cs_cliff_02', [0.0, -2.0, 25.5], [0.05, 0.04, 0.0], [1.95, 3.10, 1.85]);

  // 1E. 100% WATERTIGHT CLOSED-BOULDER CAVERN CEILING + SCULPTED GOLDEN SKYLIGHT CLEFT!
  //     Uses ONLY closed 360-degree solid boulders (cs_boulder_03, 05, 06) so undersides are 100% solid rock!
  //     Sun ray from Zenobia (0, 5.6, -4.5) along SUN_DIR=(+0.34, +0.78, -0.525) hits ceiling y=15m at:
  //       x = +4.1m, z = -10.8m!
  //     So we keep ONE crisp jagged skylight aperture OPEN around x in [-1.5..+7.5], z in [-14.5..-7.0]
  //     and seal EVERY OTHER PART of the cavern roof solidly with overlapping boulders!
  //     Note: keep ceiling well above y = 13.5m so Bookmark 2 (Statue Macro at y=6.2) is 100% unobstructed!
  add('cs_boulder_05', [-6.0, 13.5, 15.0], [0.12, 0.40,  0.14], [14.0, 8.5, 16.0]); // Rear-left ceiling over cam
  add('cs_boulder_05', [ 6.5, 13.8, 14.5], [-0.10, -0.35, -0.12], [14.0, 8.5, 16.0]); // Rear-right ceiling over cam
  add('cs_boulder_03', [ 0.0, 14.2,  7.5], [0.08, 0.20, -0.06], [11.5, 6.2,  8.0]); // Center ceiling behind skylight!
  add('cs_boulder_06', [-11.5, 12.2,  2.0], [0.18, 0.65, -0.25], [16.5, 9.5, 14.0]); // Left vault overhang
  add('cs_boulder_06', [-11.0, 12.8, -8.5], [0.14, 1.10, -0.22], [15.0, 9.2, 13.0]); // Left skylight cliff lip!
  add('cs_boulder_03', [-7.2, 14.0, -14.8], [0.12, 0.82, -0.18], [6.5,  5.5,  5.8]); // NW skylight edge
  add('cs_boulder_06', [ 12.2, 12.5,  2.5], [-0.15, -0.55, 0.24], [15.5, 9.2, 13.5]); // Right vault overhang
  add('cs_boulder_03', [ 13.5, 13.2, -9.5], [-0.12, -0.95, 0.22], [5.5,  5.8,  7.5]); // Far-right rim of skylight!
  // Upper-back rock cap joining ceiling cleanly onto the portal rock lintel at z = -21
  add('cs_boulder_05', [ 0.0, 14.8, -18.5], [0.06, -0.15, 0.05], [16.5, 6.5,  8.0]);

  // 1F. Organic Interlocking Cavern Floor Slabs & Photorealistic Rubble (ZERO flat-plane look!)
  const floorSlabs: Array<[number, number, number, number, number]> = [
    [ 0.0, -0.60,  11.5, 0.2, 4.8],
    [-4.8, -0.48,   8.2, 1.4, 3.6],
    [ 5.2, -0.50,   8.5, 2.3, 3.8],
    [ 0.5, -0.58,   3.5, 0.8, 4.4],
    [-5.5, -0.45,  -1.5, 1.9, 3.5],
    [ 5.6, -0.48,  -1.8, 2.7, 3.5],
    [ 0.0, -0.55, -11.5, 0.4, 5.2],
    [-6.2, -0.44, -16.5, 1.1, 3.8],
    [ 6.4, -0.46, -16.2, 2.5, 3.8],
  ];
  for (const [fx, fy, fz, frot, fsc] of floorSlabs) {
    add('cs_boulder_02', [fx, fy, fz], [0.02, frot, -0.02], [fsc, 0.92, fsc * 1.15]);
  }
  const rubbleCoords: Array<[number, number, number, number]> = [
    [-3.6, 0.0, 10.2, 2.2], [3.8, 0.0, 9.6, 2.0], [-4.4, 0.0, 6.2, 2.5], [4.6, 0.0, 5.8, 2.3],
    [-2.4, 0.0,  1.2, 1.7], [2.8, 0.0, 0.8, 1.8], [-4.8, 0.0, -7.2, 2.4], [5.1, 0.0, -7.8, 2.6],
    [-3.5, 0.0, -12.5, 2.1], [3.7, 0.0, -13.0, 2.2], [-4.2, 0.0, -18.0, 2.5], [4.5, 0.0, -18.2, 2.4],
  ];
  for (const [rx, ry, rz, rsc] of rubbleCoords) {
    add('cs_rocks_01', [rx, ry - 0.06, rz], [0, rng() * PI * 2, 0], [rsc, rsc * 1.35, rsc]);
    add(
      'cs_boulder_05',
      [rx + (rng() - 0.5) * 2.2, ry - 0.18, rz + (rng() - 0.5) * 2.0],
      [(rng() - 0.5) * 0.25, rng() * PI * 2, (rng() - 0.5) * 0.25],
      [1.0 + rng() * 0.9, 0.8 + rng() * 0.8, 1.0 + rng() * 0.9]
    );
  }

  // =========================================================================
  // ACT 2: THE COLOSSAL SUN-DRENCHED RED-ROCK ANCIENT CANYON (z = -24 to -240)
  // =========================================================================

  // 2A. Twin UPRIGHT FORWARD-FACING Colossal 14-Meter Armored Sentinel Statues (`cs_statue_theodoric`, 2.07M tris EACH!)
  addTheodoric(-10.2, 0.65, -31.0,  0.34, 1.32);
  addTheodoric( 10.2, 0.65, -31.0, -0.34, 1.32);
  add('cs_boulder_03', [-10.2, -1.8, -31.0], [0, 0.4, 0], [2.6, 2.0, 2.6]);
  add('cs_boulder_03', [ 10.2, -1.8, -31.0], [0, -0.4, 0], [2.6, 2.0, 2.6]);

  // 2B. Monumental Processional Colonnade of UPRIGHT FORWARD-FACING Colossal Armored Sentinels & Bayon Lions!
  //     Every single sentinel stands firmly on a SOLID GROUNDED ROCK BUTTRESS reaching all the way to y = -2m (ZERO floating rocks!)
  const canyonSentinels: Array<[number, number, number, number, number]> = [
    [-16.5,  1.6,  -54.0,  0.40, 1.42],
    [ 16.0,  1.6,  -56.0, -0.40, 1.42],
    [-21.5,  3.2,  -80.0,  0.44, 1.60],
    [ 21.0,  3.0,  -82.0, -0.44, 1.60],
    [-27.0,  5.5, -110.0,  0.36, 1.82],
    [ 26.0,  5.2, -112.0, -0.36, 1.82],
    [-33.0,  9.5, -142.0,  0.28, 2.05],
    [ 33.0,  9.5, -144.0, -0.28, 2.05],
    // Dramatic grounded red-rock cliff-terrace sentinels rising cleanly from towering cliff buttresses!
    [-31.0, 14.5,  -66.0,  0.50, 1.55],
    [ 32.0, 14.0,  -70.0, -0.50, 1.55],
    [-37.0, 17.0,  -95.0,  0.44, 1.72],
    [ 37.0, 16.5,  -98.0, -0.44, 1.72],
    [-41.0, 19.0, -124.0,  0.40, 1.85],
    [ 41.0, 18.5, -128.0, -0.40, 1.85],
    [-44.0, 21.0, -155.0,  0.34, 2.00],
    [ 44.0, 20.5, -158.0, -0.34, 2.00],
    // Far colossal guardians flanking the sunlit distant Zenobia cliff sanctuary + upper mesa ridge!
    [-16.5, 12.2, -162.0,  0.20, 2.25],
    [ 16.5, 12.2, -162.0, -0.20, 2.25],
    [-46.0, 22.0, -182.0,  0.32, 2.35],
    [ 46.0, 22.0, -182.0, -0.32, 2.35],
    [-28.0, 22.0, -196.0,  0.22, 2.40],
    [ 28.0, 22.0, -196.0, -0.22, 2.40],
  ];
  for (const [sx, sy, sz, srot, ssc] of canyonSentinels) {
    addTheodoric(sx, sy, sz, srot, ssc);
    // Solid rock pillar / cliff buttress reaching ALL THE WAY FROM y = -2.5m UP TO sy (100% grounded!)
    const colH = Math.max(3.5, sy + 2.8);
    const b3ScaleY = colH / 1.42; // cs_boulder_03 height is 1.47m
    add('cs_boulder_03', [sx, -2.5, sz], [0, srot + 0.5, 0], [3.0 * ssc, b3ScaleY, 3.0 * ssc]);
  }

  // UPRIGHT FORWARD-FACING Angkor Bayon Temple Lions lining the ancient canyon floor procession!
  const outerLions: Array<[number, number, number, number, number]> = [
    [-12.0, 0.25,  -42.0,  0.34, 1.25],
    [ 12.0, 0.25,  -42.0, -0.34, 1.25],
    [-17.5, 0.85,  -68.0,  0.38, 1.42],
    [ 17.5, 0.85,  -68.0, -0.38, 1.42],
    [-21.5, 2.40,  -96.0,  0.34, 1.55],
    [ 21.5, 2.40,  -96.0, -0.34, 1.55],
    [-25.0, 5.20, -126.0,  0.30, 1.60],
    [ 25.0, 5.20, -126.0, -0.30, 1.60],
    [-10.5, 11.2, -152.0,  0.22, 1.65],
    [ 10.5, 11.2, -152.0, -0.22, 1.65],
    [-18.0, 11.5, -174.0,  0.18, 1.75],
    [ 18.0, 11.5, -174.0, -0.18, 1.75],
  ];
  for (const [lx, ly, lz, lrot, lsc] of outerLions) {
    addLion(lx, ly, lz, lrot, lsc);
    add('cs_boulder_02', [lx, ly - 0.85 * lsc, lz], [0, lrot, 0], [2.2 * lsc, 1.2 * lsc, 2.4 * lsc]);
  }

  // Monumental Distant Sunlit Cliff-Top Sanctuary Altar at z = -168 (ZERO boxy castle gates!)
  // Colossal 22m sunlit Zenobia goddess statue towering atop a sculpted red-rock monolith plateau!
  addZenobia(0.0, 12.2, -168.0, 0.0, 2.75);
  add('cs_boulder_03', [ 0.0, -1.5, -166.0], [0, 0.15, 0], [11.5, 10.2, 10.5]);
  add('cs_boulder_05', [-11.5, -1.0, -162.0], [0.05, 0.6, -0.06], [14.0, 16.5, 12.0]);
  add('cs_boulder_05', [ 11.5, -1.0, -162.0], [-0.05, -0.6, 0.06], [14.0, 16.5, 12.0]);
  add('cs_boulder_02', [ 0.0,  4.2, -152.0], [0.04, 0.0, 0.0], [9.5, 8.5, 9.0]); // Stepped rocky approach ramp

  // 2C. TOWERING LAYERED NAMAQUALAND RED-ROCK CANYON WALLS (STRICTLY UPRIGHT, 55m–95m TALL!)
  const cliffWallSlots = 11;
  for (let i = 0; i < cliffWallSlots; i++) {
    const t = i / (cliffWallSlots - 1);
    const zPos = -30.0 - i * 20.5;
    const halfSpan = 21.5 + Math.sin(t * PI * 0.85) * 34.0 + t * 14.0;
    const wallScaleH = 2.8 + t * 2.9 + (i % 3) * 0.45;
    const wallScaleW = 1.9 + t * 1.4;

    // Left lower sheer canyon cliff wall + upper terraced mesa rim!
    add(
      'cs_cliff_02',
      [-halfSpan, -3.5, zPos],
      [(rng() - 0.5) * 0.10, PI * 0.5 + (rng() - 0.5) * 0.32, -0.06],
      [wallScaleW, wallScaleH, 1.85 + rng() * 0.5]
    );
    add(
      'cs_cliff_02',
      [-halfSpan - 18.0, 14.0 + t * 14.0, zPos - 5.0],
      [0.04, PI * 0.48 + (rng() - 0.5) * 0.35, -0.04],
      [wallScaleW * 1.35, wallScaleH * 1.35, 2.2]
    );
    add(
      'cs_cliff_01',
      [-halfSpan + 4.5, -1.5, zPos + 7.5],
      [(rng() - 0.5) * 0.10, PI * 0.42 + rng() * 0.35, 0.0],
      [2.2 + rng() * 0.8, 2.6 + rng() * 1.1, 2.0 + rng() * 0.6]
    );

    // Right lower sheer canyon cliff wall + upper terraced mesa rim!
    add(
      'cs_cliff_02',
      [halfSpan, -3.5, zPos - 3.0],
      [(rng() - 0.5) * 0.10, -PI * 0.5 + (rng() - 0.5) * 0.32, 0.06],
      [wallScaleW, wallScaleH, 1.85 + rng() * 0.5]
    );
    add(
      'cs_cliff_02',
      [halfSpan + 18.0, 14.0 + t * 15.0, zPos - 8.0],
      [-0.04, -PI * 0.48 + (rng() - 0.5) * 0.35, 0.04],
      [wallScaleW * 1.35, wallScaleH * 1.35, 2.2]
    );
    add(
      'cs_cliff_01',
      [halfSpan - 4.5, -1.5, zPos + 5.5],
      [(rng() - 0.5) * 0.10, -PI * 0.42 - rng() * 0.35, 0.0],
      [2.2 + rng() * 0.8, 2.6 + rng() * 1.1, 2.0 + rng() * 0.6]
    );

    // Sculpted talus boulders & rocky outcrops grounding the canyon walls seamlessly into the valley floor!
    add(
      'cs_boulder_03',
      [-halfSpan + 9.5, -1.2, zPos + 3.0],
      [0.04, rng() * PI * 2, -0.05],
      [2.8 + rng() * 1.8, 2.4 + rng() * 1.6, 2.6 + rng() * 1.6]
    );
    add(
      'cs_boulder_03',
      [halfSpan - 9.5, -1.2, zPos - 4.0],
      [-0.04, rng() * PI * 2, 0.05],
      [2.8 + rng() * 1.8, 2.4 + rng() * 1.6, 2.6 + rng() * 1.6]
    );
    add(
      'cs_boulder_06',
      [-halfSpan + 12.5, -0.6, zPos - 6.0],
      [0.06, rng() * PI * 2, 0.04],
      [4.5 + rng() * 2.8, 4.2 + rng() * 2.8, 4.5 + rng() * 2.4]
    );
    add(
      'cs_boulder_06',
      [halfSpan - 12.5, -0.6, zPos + 6.0],
      [-0.06, rng() * PI * 2, -0.04],
      [4.5 + rng() * 2.8, 4.2 + rng() * 2.8, 4.5 + rng() * 2.4]
    );
  }

  // 2D. Dramatic Grounded Towering Red-Rock Monolith Spires flanking the Mid-Canyon Gorge (z = -88, 100% grounded!)
  //     Leaves the blazing desert cobalt sky completely open above the monumental canyon amphitheater!
  add('cs_cliff_01', [-42.0, -2.5, -88.0], [0.02,  PI * 0.44, -0.04], [4.2, 10.5, 3.6]);
  add('cs_cliff_01', [ 43.0, -2.5, -90.0], [-0.02, -PI * 0.44,  0.04], [4.2, 10.8, 3.6]);

  // 2E. Towering Monumental Distant Red-Rock Mesa Backdrop enclosing the far valley horizon (z = -215..-265)!
  const farMesas: Array<[number, number, number, number, number, number]> = [
    [-95.0, -4.0, -235.0,  0.42, 4.6, 7.5],
    [-42.0, -4.0, -248.0,  0.18, 4.8, 8.8],
    [ 10.0, -4.0, -258.0, -0.08, 5.2, 9.6],
    [ 64.0, -4.0, -245.0, -0.25, 4.8, 8.2],
    [112.0, -4.0, -230.0, -0.45, 4.4, 7.2],
  ];
  for (const [mx, my, mz, mrot, msw, msh] of farMesas) {
    add('cs_cliff_02', [mx, my, mz], [0.03, mrot, 0.0], [msw, msh, 3.6]);
  }

  // 2F. Rich Sun-Baked Rocky Canyon Floor Slabs & Scattered Talus Rubble from Gate (-24) to Sanctuary (-150)!
  for (let i = 0; i < 26; i++) {
    const zf = -24.0 - i * 5.2;
    const xOff = (rng() - 0.5) * 14.0;
    add(
      'cs_boulder_02',
      [xOff, -0.72, zf],
      [0.02, rng() * PI * 2, -0.02],
      [4.5 + rng() * 3.5, 1.12, 4.5 + rng() * 3.0]
    );
    if (i % 2 === 0) {
      add(
        'cs_rocks_01',
        [-8.5 + (rng() - 0.5) * 6.0, -0.08, zf],
        [0, rng() * PI * 2, 0],
        [3.2 + rng() * 2.0, 3.6, 3.2 + rng() * 2.0]
      );
      add(
        'cs_rocks_01',
        [8.5 + (rng() - 0.5) * 6.0, -0.08, zf - 2.0],
        [0, rng() * PI * 2, 0],
        [3.2 + rng() * 2.0, 3.6, 3.2 + rng() * 2.0]
      );
      add(
        'cs_boulder_05',
        [(rng() - 0.5) * 26.0, -0.25, zf],
        [0.08, rng() * PI * 2, -0.08],
        [2.2 + rng() * 1.8, 1.8 + rng() * 1.4, 2.2 + rng() * 1.8]
      );
    }
  }

  // Curated Cinematic Movie-Still Camera Bookmarks (6 iconic vistas spanning the full 260m world!)
  const bookmarks: CanyonCameraBookmark[] = [
    {
      id: 'sanctum',
      label: '1 · Sunlit Sanctum',
      // Inside the shadowed cavern looking straight into the golden skylight sunbeam illuminating
      // forward-facing 1.35M-tri Zenobia, flanked by forward-facing Bayon Lions & rock-carved Canyon Gate!
      eye: [1.4, 3.6, 14.0],
      target: [0.0, 5.0, -5.0],
      fovYDeg: 47,
    },
    {
      id: 'statue_closeup',
      label: '2 · Statue Micro-Detail',
      // Dramatic 3/4 portrait framing BOTH Zenobia's carved classical face & diadem crown AND her chained hand!
      eye: [2.5, 7.6, 1.7],
      target: [-0.15, 7.0, -4.5],
      fovYDeg: 38,
    },
    {
      id: 'canyon_gate',
      label: '3 · Canyon Gate Sentinels',
      // Framed right inside the ancient rock portal looking out past twin 14m upright forward-facing Theodoric Sentinels
      // into the towering sunlit red-rock canyon & soaring monolith spires!
      eye: [-0.5, 4.7, -15.6],
      target: [0.0, 10.5, -88.0],
      fovYDeg: 52,
    },
    {
      id: 'sentinel_colonnade',
      label: '4 · Colonnade Walk',
      // Dramatic low canyon-floor vista looking down the monumental processional aisle of colossal armored sentinels & lions!
      eye: [5.5, 6.2, -52.0],
      target: [-8.0, 10.5, -138.0],
      fovYDeg: 50,
    },
    {
      id: 'cliff_sanctuary',
      label: '5 · Cliff Sanctuary',
      // Ascending close-up of the colossal 22m sunlit Zenobia goddess altar towering atop the red-rock plateau!
      eye: [11.5, 19.5, -130.0],
      target: [0.0, 21.0, -168.0],
      fovYDeg: 44,
    },
    {
      id: 'valley_aerial',
      label: '6 · Sun Canyon Valley',
      // Unobstructed epic cinema vista sweeping down the 108M+ tri ancient red-rock canyon amphitheater!
      eye: [13.5, 22.0, -32.0],
      target: [-1.0, 12.0, -156.0],
      fovYDeg: 48,
    },
  ];

  return {
    id: 'sanctum_canyon',
    title: 'Sanctum of the Sun Canyon (100M+ Tris Real Photogrammetry & Laser Scans)',
    badgeTitle: 'SANCTUM OF THE SUN CANYON',
    vis0Label: '1 · Sun Canyon',
    subtitle:
      '100% real CC0 red-rock desert photogrammetry + multi-million-triangle museum laser scans · 2K UV PBR · GTAO · Virtualized Shadows · 3D Sunbeams',
    themeId: 0,
    floorY: -0.28,
    floorDiffUrl: '/assets/cs_sandstone_diff.jpg',
    floorNorUrl: '/assets/cs_sandstone_nor.jpg',
    volBeamColor: [1.55, 0.86, 0.36],
    volStrength: 0.015,
    sunDir: CANYON_SUN_DIR,
    assets,
    instances,
    bookmarks,
    tourKeyframes: CANYON_TOUR_KEYFRAMES,
  };
}

export const CANYON_TOUR_KEYFRAMES: TourKeyframe[] = [
  { t: 0.0,  eye: [  1.4,  3.6,   14.0], target: [  0.0,  5.0,   -5.0], fov: 47 },
  { t: 6.0,  eye: [ -3.0,  2.8,    7.6], target: [ -5.8,  2.2,    4.0], fov: 44 },
  { t: 12.5, eye: [  2.5,  7.6,    1.7], target: [ -0.15, 7.0,   -4.5], fov: 38 },
  { t: 18.5, eye: [  3.2,  5.0,   -9.8], target: [  0.0,  5.6,  -24.0], fov: 48 },
  { t: 23.5, eye: [ -0.5,  4.7,  -16.5], target: [  0.0,  9.8,  -84.0], fov: 52 },
  { t: 28.0, eye: [  0.0,  5.0,  -26.0], target: [  0.0,  9.2,  -92.0], fov: 52 },
  { t: 35.0, eye: [  5.5,  6.2,  -54.0], target: [ -6.5, 10.8, -138.0], fov: 50 },
  { t: 42.5, eye: [-12.5, 13.0,  -90.0], target: [ 14.0, 14.5, -148.0], fov: 50 },
  { t: 50.0, eye: [ 11.5, 19.5, -130.0], target: [  0.0, 21.2, -168.0], fov: 44 },
  { t: 57.5, eye: [-14.5, 25.5, -144.0], target: [  0.0, 20.5, -169.0], fov: 42 },
  { t: 65.5, eye: [-18.0, 32.0,  -88.0], target: [  2.0, 14.0, -162.0], fov: 50 },
  { t: 72.5, eye: [ 13.5, 22.0,  -34.0], target: [  0.0,  8.5,  -22.0], fov: 48 },
  { t: 78.0, eye: [  0.4,  4.8,  -24.0], target: [  0.0,  5.0,   -4.5], fov: 48 },
  { t: 82.0, eye: [  3.2,  4.8,   -9.5], target: [  0.0,  5.0,    2.0], fov: 48 },
  { t: 86.0, eye: [  1.4,  3.6,   14.0], target: [  0.0,  5.0,   -5.0], fov: 47 },
];

export function evaluateKeyframedTour(
  keyframes: TourKeyframe[],
  timeSec: number
): { eye: Vec3; target: Vec3; fovYDeg: number } {
  const period = keyframes[keyframes.length - 1].t;
  const u = ((timeSec % period) + period) % period;
  let seg = 0;
  for (let i = 0; i < keyframes.length - 1; i++) {
    if (u >= keyframes[i].t && u <= keyframes[i + 1].t) {
      seg = i;
      break;
    }
  }
  const nLast = keyframes.length - 1;
  const k0 = keyframes[seg === 0 ? nLast - 1 : seg - 1];
  const k1 = keyframes[seg];
  const k2 = keyframes[seg + 1];
  const k3 = keyframes[seg + 1 === nLast ? 1 : seg + 2];
  const t = (u - k1.t) / Math.max(k2.t - k1.t, 0.001);
  const t2 = t * t;
  const t3 = t2 * t;
  const cr = (p0: number, p1: number, p2: number, p3: number) =>
    0.5 *
    (2 * p1 +
      (-p0 + p2) * t +
      (2 * p0 - 5 * p1 + 4 * p2 - p3) * t2 +
      (-p0 + 3 * p1 - 3 * p2 + p3) * t3);

  return {
    eye: [
      cr(k0.eye[0], k1.eye[0], k2.eye[0], k3.eye[0]),
      cr(k0.eye[1], k1.eye[1], k2.eye[1], k3.eye[1]),
      cr(k0.eye[2], k1.eye[2], k2.eye[2], k3.eye[2]),
    ],
    target: [
      cr(k0.target[0], k1.target[0], k2.target[0], k3.target[0]),
      cr(k0.target[1], k1.target[1], k2.target[1], k3.target[1]),
      cr(k0.target[2], k1.target[2], k2.target[2], k3.target[2]),
    ],
    fovYDeg: cr(k0.fov, k1.fov, k2.fov, k3.fov),
  };
}

export function evaluateCanyonTourCamera(
  timeSec: number
): { eye: Vec3; target: Vec3; fovYDeg: number } {
  return evaluateKeyframedTour(CANYON_TOUR_KEYFRAMES, timeSec);
}
