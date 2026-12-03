import type {
  SceneCameraBookmark,
  SceneTourKeyframe,
  Vec3,
  VirtualMeshAssetSpec,
  VirtualMeshInstanceSpec,
  VirtualMeshSceneDefinition,
} from '../engine/index.ts';
import fjordHooksWgsl from './shaders/fjord_hooks.wgsl?raw';

const FJORD_VOL_DENSITY_WGSL = `
fn evalVolumetricZoneDensity(wp: vec3<f32>) -> f32 {
  let hDens = exp(-max(wp.y - 0.5, 0.0) * 0.048);
  return hDens * (0.58 + 0.65 * exp(-max(wp.y, 0.0) * 0.08));
}
`;

// Low dramatic Arctic twilight sun (~20 deg elevation) from ahead-left-above, raking sharply across
// snow-dusted basalt sea-stacks & casting a golden-rose glitter path across the mirror fjord water!
export const FJORD_SUN_DIR: Vec3 = (() => {
  const x = -0.52;
  const y = 0.34;
  const z = -0.784;
  const l = Math.hypot(x, y, z);
  return [x / l, y / l, z / l] as Vec3;
})();

function makeRng(seed: number): () => number {
  let s = seed >>> 0;
  return () => {
    s = (s ^ (s << 13)) >>> 0;
    s = (s ^ (s >>> 17)) >>> 0;
    s = (s ^ (s << 5)) >>> 0;
    return (s & 0xffff) / 65535;
  };
}

const FJORD_TOUR_KEYFRAMES: SceneTourKeyframe[] = [
  // 1. Hero Aurora Fjord entry over glacial mirror water
  { t: 0.0,  eye: [  3.2,  4.4,   11.0], target: [  0.0,  7.4,  -18.0], fov: 48 },
  // 2. Low skim past foreground icy shoal toward Neptune Island
  { t: 6.5,  eye: [ -6.5,  3.2,   -2.5], target: [  0.0,  7.8,  -18.0], fov: 46 },
  // 3. Neptune 2.69M-tri micro-detail sculpture portrait
  { t: 13.0, eye: [  3.5, 10.2,  -10.6], target: [  0.0,  9.5,  -18.0], fov: 38 },
  // 4. Sweep up to Storm-Eagle perched on snow-capped crag
  { t: 20.0, eye: [ -3.0, 14.2,   -5.2], target: [-11.5, 14.0,  -14.0], fov: 42 },
  // 5. Glide past Neptune into the Twin Titans' Strait
  { t: 27.5, eye: [  1.5,  7.2,  -25.0], target: [  0.0,  9.0,  -74.0], fov: 50 },
  // 6. Close pass by colossal 2.0M-tri Oceanus Sea-Titan
  { t: 34.5, eye: [ -7.2,  7.5,  -29.5], target: [-16.2,  6.8,  -38.5], fov: 44 },
  // 7. Dramatic dive beneath the Natural Glacial Sea-Arch
  { t: 42.0, eye: [  6.0,  8.5,  -55.0], target: [  0.0, 10.5, -138.0], fov: 52 },
  // 8. Sweep out into the open Arctic bay & towering basalt sea-stacks
  { t: 50.0, eye: [-18.0, 14.0,  -95.0], target: [  0.0, 15.0, -148.0], fov: 50 },
  // 9. Ascent around the colossal 19m Outer Fjord Sea-Lord monolith
  { t: 58.0, eye: [ 14.0, 22.5, -116.0], target: [  0.0, 19.5, -148.0], fov: 45 },
  // 10. High polar panorama looking back across the entire aurora-lit fjord amphitheater
  { t: 66.5, eye: [ 34.0, 36.0,  -62.0], target: [ -2.0, 10.0,  -45.0], fov: 50 },
  // 11. Swoop down over eastern snow-capped cliff rim back toward harbor
  { t: 75.0, eye: [ 18.0, 17.0,   -4.0], target: [  0.0,  8.0,  -22.0], fov: 48 },
  // 12. Smooth closed-loop settle back to Aurora Fjord hero entry
  { t: 82.0, eye: [  3.2,  4.4,   11.0], target: [  0.0,  7.4,  -18.0], fov: 48 },
];

/**
 * World 2 — "Rimefrost Fjord Sanctuary":
 *   ~120M+ effective virtualized triangles built 100% from real Poly Haven CC0 dark coastal basalt
 *   sea-cliffs & volcanic sea-stacks + ThreeDScans multi-million-triangle museum laser scans
 *   (Neptune 2.69M tris, Oceanus 2.00M tris, Striding Storm-Eagle 541K tris)!
 *   Framed by polar twilight, live shimmering Aurora Borealis, and mirror-reflective glacial water.
 */
export function buildRimefrostFjordScene(): VirtualMeshSceneDefinition {
  const assets: VirtualMeshAssetSpec[] = [
    // --- Real Poly Haven CC0 Dark Coastal Basalt Sea-Cliffs & Volcanic Sea-Stacks ---
    {
      id: 'rf_cliff_04',
      diffUrl: '/assets/rf_cliff_04_diff.jpg',
      norUrl: '/assets/rf_cliff_04_nor.jpg',
      armUrl: '/assets/rf_cliff_04_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [0.58, 0.64, 0.74], // Dark cold Nordic slate-basalt!
      roughnessScale: 0.92,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_cliff_02',
      diffUrl: '/assets/rf_cliff_02_diff.jpg',
      norUrl: '/assets/rf_cliff_02_nor.jpg',
      armUrl: '/assets/rf_cliff_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 5,
      albedoTint: [0.54, 0.60, 0.70],
      roughnessScale: 0.92,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_cliff_01',
      diffUrl: '/assets/rf_cliff_01_diff.jpg',
      norUrl: '/assets/rf_cliff_01_nor.jpg',
      armUrl: '/assets/rf_cliff_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [0.56, 0.63, 0.73],
      roughnessScale: 0.94,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_sea_rocks_01',
      diffUrl: '/assets/rf_sea_rocks_01_diff.jpg',
      norUrl: '/assets/rf_sea_rocks_01_nor.jpg',
      armUrl: '/assets/rf_sea_rocks_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [0.52, 0.58, 0.68],
      roughnessScale: 0.86,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_sea_rocks_02',
      diffUrl: '/assets/rf_sea_rocks_02_diff.jpg',
      norUrl: '/assets/rf_sea_rocks_02_nor.jpg',
      armUrl: '/assets/rf_sea_rocks_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 5,
      albedoTint: [0.50, 0.57, 0.66],
      roughnessScale: 0.85,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_sea_rocks_05',
      diffUrl: '/assets/rf_sea_rocks_05_diff.jpg',
      norUrl: '/assets/rf_sea_rocks_05_nor.jpg',
      armUrl: '/assets/rf_sea_rocks_05_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [0.54, 0.62, 0.74],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'rf_erratic_01',
      diffUrl: '/assets/rf_erratic_01_diff.jpg',
      norUrl: '/assets/rf_erratic_01_nor.jpg',
      armUrl: '/assets/rf_erratic_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.58, 0.66, 0.78],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    // --- Real ThreeDScans Multi-Million-Triangle Museum Laser Scans (Seamless Frosted Glacier Stone & Pewter!) ---
    {
      id: 'rf_statue_neptune',
      diffUrl: '/assets/rf_snow_diff.jpg',
      norUrl: '/assets/rf_slate_nor.jpg',
      armUrl: '/assets/rf_erratic_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 10,
      albedoTint: [0.76, 0.86, 0.96], // Seamless pale frosted glacial marble (zero tile seams!)
      roughnessScale: 0.54,
      triScale: 0.45,
      materialClass: 1,
    },
    {
      id: 'rf_statue_oceanus',
      diffUrl: '/assets/rf_snow_diff.jpg',
      norUrl: '/assets/rf_slate_nor.jpg',
      armUrl: '/assets/rf_erratic_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 9,
      albedoTint: [0.64, 0.76, 0.88], // Weathered frosted Nordic sea-stone!
      roughnessScale: 0.60,
      triScale: 0.38,
      materialClass: 1,
    },
    {
      id: 'rf_statue_eagle',
      diffUrl: '/assets/rf_slate_diff.jpg',
      norUrl: '/assets/rf_slate_nor.jpg',
      armUrl: '/assets/rf_erratic_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 5,
      albedoTint: [0.78, 0.84, 0.94], // Tarnished silver-pewter storm-eagle!
      roughnessScale: 0.44,
      triScale: 0.55,
      materialClass: 1,
    },
  ];

  const instances: VirtualMeshInstanceSpec[] = [];
  const add = (
    assetId: string,
    pos: [number, number, number],
    rot: [number, number, number] = [0, 0, 0],
    scale: [number, number, number] = [1, 1, 1]
  ) => {
    instances.push({ assetId, pos, rot, scale });
  };

  // =========================================================================
  // 1. CENTRAL GLACIAL ISLAND SHRINE (z = -18): NEPTUNE + SOLID BASALT ISLAND
  // =========================================================================
  // 100% CLOSED 360-degree solid basalt boulder island plunging cleanly BELOW the mirror water (zero floating edges!)
  add('rf_erratic_01', [0.0, -2.2, -18.2], [0.02, 0.25, -0.02], [10.5, 5.2, 8.2]);
  add('rf_erratic_01', [-4.6, -1.6, -14.8], [0.04, 0.6, -0.05], [5.4, 3.4, 4.4]);
  add('rf_erratic_01', [4.4, -1.6, -15.0], [-0.04, -0.5, 0.04], [5.2, 3.2, 4.2]);
  add('rf_erratic_01', [0.0, -1.5, -13.0], [0.02, 1.2, 0.02], [6.2, 3.1, 4.2]);
  add('rf_erratic_01', [0.0, 1.4, -18.0], [0.02, 0.4, -0.02], [4.6, 2.7, 3.8]);

  // HERO CENTERPIECE: 2.69M-tri Laser-Scanned NEPTUNE rotated Math.PI to face front-on toward viewer!
  add('rf_statue_neptune', [0.0, 3.8, -18.0], [0.0, Math.PI, 0.0], [1.08, 1.08, 1.08]);

  // Foreground glacial shoal framing corners (keeps center water reflection 100% open & unobstructed!)
  add('rf_erratic_01', [-10.8, -1.0, 4.5], [0.05, 0.8, -0.04], [4.6, 3.8, 4.0]);
  add('rf_erratic_01', [11.4, -1.0, 3.8], [-0.04, -1.1, 0.05], [4.8, 4.0, 4.2]);
  add('rf_erratic_01', [-7.2, -0.7, 9.2], [0.08, 1.2, -0.05], [2.6, 1.8, 2.2]);
  add('rf_erratic_01', [8.4, -0.6, 8.6], [-0.05, 2.1, 0.06], [2.8, 1.9, 2.4]);

  // Twin solid snow-capped volcanic sea-stack crags flanking Neptune, grounding BOTH Storm-Eagles solidly!
  add('rf_erratic_01', [-11.5, -1.2, -14.0], [0.04, 0.45, -0.06], [5.8, 9.2, 4.6]);
  add('rf_sea_rocks_05', [-11.5, -0.6, -13.6], [0.0, 1.5, 0.0], [2.4, 3.2, 2.4]);
  add('rf_statue_eagle', [-11.5, 7.6, -14.0], [0.0, 0.48, 0.0], [0.95, 0.95, 0.95]);

  add('rf_erratic_01', [12.2, -1.2, -14.8], [-0.04, -0.55, 0.06], [6.0, 9.8, 4.8]);
  add('rf_sea_rocks_05', [12.2, -0.6, -14.4], [0.0, -1.1, 0.0], [2.5, 3.4, 2.5]);
  add('rf_statue_eagle', [12.2, 8.2, -14.8], [0.0, -0.52, 0.0], [0.95, 0.95, 0.95]);

  // =========================================================================
  // 2. TWIN TITANS' STRAIT (z = -38 .. -75): UPRIGHT OCEANUS GUARDIANS + GRAND SEA-ARCH
  // =========================================================================
  // Left & Right solid basalt pedestals holding upright 2.0M-tri OCEANUS Sea-Titans (rotX = Math.PI flips upright!)
  add('rf_erratic_01', [-16.2, -1.2, -38.5], [0.0, 0.8, 0.0], [7.2, 4.2, 6.4]);
  add('rf_statue_oceanus', [-16.2, 2.5 + 8.6 * 1.15, -38.5], [Math.PI, 0.55, 0.0], [1.15, 1.15, 1.15]);

  add('rf_erratic_01', [16.2, -1.2, -38.5], [0.0, -0.8, 0.0], [7.2, 4.2, 6.4]);
  add('rf_statue_oceanus', [16.2, 2.5 + 8.6 * 1.15, -38.5], [Math.PI, -0.55, 0.0], [1.15, 1.15, 1.15]);

  // Colossal Natural Basalt Sea-Arch at z = -72 (100% closed 360-deg solid boulders — zero spiky stretched needles!)
  add('rf_erratic_01', [-15.8, -1.5, -72.0], [0.04, 0.25, -0.10], [8.8, 19.5, 7.2]);
  add('rf_erratic_01', [15.8, -1.5, -72.0], [-0.04, -0.30, 0.10], [8.8, 19.5, 7.2]);
  // Solid closed boulder keystone lintels arching smoothly overhead at y = 16..22m!
  add('rf_erratic_01', [-9.8, 15.6, -72.0], [0.06, 0.3, -0.22], [9.8, 5.4, 6.4]);
  add('rf_erratic_01', [9.8, 15.6, -72.0], [-0.05, -0.4, 0.22], [9.8, 5.4, 6.4]);
  add('rf_erratic_01', [0.0, 17.5, -72.0], [0.04, 0.15, 0.02], [11.8, 4.8, 6.2]);
  // Giant Storm-Eagle solidly perched atop the snowy glacial sea-arch!
  add('rf_statue_eagle', [0.0, 21.8, -72.0], [0.0, 0.0, 0.0], [1.45, 1.45, 1.45]);

  // =========================================================================
  // 3. TOWERING SNOW-CAPPED FJORD AMPHITHEATER WALLS (z = +25 .. -195)
  // =========================================================================
  // Left western fjord wall (sweeping natural dark volcanic cliffs!)
  add('rf_cliff_02', [-30.0, -1.5, -8.0], [0.0, 1.38, 0.04], [1.15, 2.35, 1.8]);
  add('rf_cliff_04', [-42.0, -1.8, -58.0], [0.0, 1.46, 0.05], [1.18, 2.75, 1.55]);
  add('rf_cliff_01', [-58.0, -2.0, -128.0], [0.0, 1.32, 0.03], [1.22, 3.10, 2.0]);

  // Right eastern fjord wall
  add('rf_cliff_02', [32.0, -1.5, -10.0], [0.0, -1.42, -0.04], [1.15, 2.45, 1.8]);
  add('rf_cliff_04', [44.0, -1.8, -62.0], [0.0, -1.48, -0.05], [1.20, 2.85, 1.55]);
  add('rf_cliff_01', [60.0, -2.0, -132.0], [0.0, -1.30, -0.03], [1.24, 3.20, 2.0]);

  // Low foreground/mid-fjord volcanic reef shelves kissing the shoreline
  add('rf_sea_rocks_01', [-28.0, -1.1, -22.0], [0.0, 0.85, 0.0], [0.85, 1.35, 0.85]);
  add('rf_sea_rocks_02', [29.0, -1.1, -26.0], [0.0, -0.70, 0.0], [0.90, 1.35, 0.90]);
  add('rf_sea_rocks_01', [-38.0, -1.1, -86.0], [0.0, 1.25, 0.0], [1.05, 1.65, 1.05]);
  add('rf_sea_rocks_02', [40.0, -1.1, -92.0], [0.0, -1.15, 0.0], [1.10, 1.70, 1.10]);

  // =========================================================================
  // 4. OPEN ARCTIC BAY, SOARING SEA-STACKS & COLOSSAL OUTER SEA-LORD (z = -100 .. -210)
  // =========================================================================
  // Colossal 19m Outer Fjord Neptune Spire facing forward toward the sea-arch!
  add('rf_sea_rocks_02', [0.0, -1.0, -148.0], [0.0, 0.4, 0.0], [1.25, 2.2, 1.25]);
  add('rf_erratic_01', [0.0, 2.5, -148.0], [0.0, 0.15, 0.0], [11.0, 9.2, 9.5]);
  add('rf_statue_neptune', [0.0, 11.2, -148.0], [0.0, Math.PI, 0.0], [2.05, 2.05, 2.05]);

  // Outer upright Oceanus Guardians flanking the open Arctic bay
  add('rf_erratic_01', [-28.0, -1.2, -108.0], [0.0, 0.6, 0.0], [9.0, 5.8, 8.2]);
  add('rf_statue_oceanus', [-28.0, 4.2 + 8.6 * 1.45, -108.0], [Math.PI, 0.65, 0.0], [1.45, 1.45, 1.45]);
  add('rf_erratic_01', [28.0, -1.2, -112.0], [0.0, -0.8, 0.0], [9.0, 5.8, 8.2]);
  add('rf_statue_oceanus', [28.0, 4.2 + 8.6 * 1.45, -112.0], [Math.PI, -0.65, 0.0], [1.45, 1.45, 1.45]);

  // Dramatic distant curving polar headland mountain rim framing the aurora horizon
  add('rf_cliff_04', [-46.0, -2.5, -196.0], [0.0, 0.42, 0.0], [1.45, 3.6, 1.8]);
  add('rf_cliff_04', [48.0, -2.5, -198.0], [0.0, -0.45, 0.0], [1.45, 3.8, 1.8]);
  add('rf_cliff_01', [0.0, -3.0, -222.0], [0.0, 0.05, 0.0], [1.55, 3.4, 2.2]);

  // Deterministic procedural scattering of proportional Icelandic basalt sea-stacks & glacial erratics!
  const rng = makeRng(20261203);
  const stackPositions: Array<[number, number, number]> = [
    [-22, -55, 11.5], [23, -58, 12.2], [-32, -88, 14.0], [34, -84, 13.5],
    [-19, -124, 13.0], [21, -128, 14.0], [-44, -146, 16.5], [45, -152, 17.5],
    [-26, 2, 9.5], [27, 4, 10.2], [-36, -34, 13.0], [37, -36, 12.5],
  ];
  for (let i = 0; i < stackPositions.length; i++) {
    const [sx, sz, h] = stackPositions[i];
    const yaw = rng() * Math.PI * 2;
    const tiltX = (rng() - 0.5) * 0.10;
    const tiltZ = (rng() - 0.5) * 0.10;
    add(
      'rf_erratic_01',
      [sx, -1.2, sz],
      [tiltX, yaw, tiltZ],
      [h * (0.48 + rng() * 0.18), h, h * (0.44 + rng() * 0.18)]
    );
  }

  // Scattered icy foreground & shoreline basalt erratics
  for (let i = 0; i < 24; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (11.0 + rng() * 24.0);
    const z = 14.0 - rng() * 155.0;
    const sc = 1.6 + rng() * 2.8;
    add('rf_erratic_01', [x, -0.5, z], [(rng() - 0.5) * 0.3, rng() * Math.PI * 2, (rng() - 0.5) * 0.3], [sc * 1.2, sc * 0.85, sc]);
  }

  const bookmarks: SceneCameraBookmark[] = [
    {
      id: 'fjord_sanctum',
      label: '1 · Aurora Fjord',
      eye: [3.2, 4.4, 11.0],
      target: [0.0, 7.4, -18.0],
      fovYDeg: 48,
    },
    {
      id: 'neptune_macro',
      label: '2 · Neptune Macro',
      eye: [3.5, 10.2, -10.6],
      target: [0.0, 9.5, -18.0],
      fovYDeg: 38,
    },
    {
      id: 'titan_channel',
      label: '3 · Titans Strait',
      eye: [0.0, 6.8, -24.5],
      target: [0.0, 9.2, -74.0],
      fovYDeg: 50,
    },
    {
      id: 'eagle_crag',
      label: '4 · Storm Eagle',
      eye: [-3.2, 11.2, -5.2],
      target: [-11.5, 11.0, -14.0],
      fovYDeg: 42,
    },
    {
      id: 'sea_arch',
      label: '5 · Glacial Arch',
      eye: [11.5, 9.4, -52.0],
      target: [0.0, 12.2, -142.0],
      fovYDeg: 50,
    },
    {
      id: 'arctic_aerial',
      label: '6 · Polar Vista',
      eye: [34.0, 36.0, -56.0],
      target: [0.0, 10.0, -68.0],
      fovYDeg: 50,
    },
  ];

  return {
    id: 'rimefrost_fjord',
    title: 'Rimefrost Fjord Sanctuary (120M+ Tris Arctic Basalt & Aurora)',
    badgeTitle: 'RIMEFROST FJORD SANCTUARY',
    vis0Label: '1 · Frost Fjord',
    subtitle:
      '100% real CC0 dark coastal basalt sea-cliffs + multi-million-triangle museum laser scans (Neptune, Oceanus, Storm-Eagle) · Live Aurora Borealis · Glacial Mirror Water',
    floorY: 0.0,
    floorDiffUrl: '/assets/rf_slate_diff.jpg',
    floorNorUrl: '/assets/rf_slate_nor.jpg',
    sunDir: FJORD_SUN_DIR,
    volumetric: {
      beamColor: [0.58, 1.08, 1.48],
      strength: 0.011,
      maxRayDist: 88.0,
    },
    computeShadowBounds: (eye, target) => ({
      halfExtent: 92.0,
      depthRange: 320.0,
      focus: [
        target[0] * 0.55 + eye[0] * 0.45,
        6.0,
        target[2] * 0.55 + eye[2] * 0.45,
      ],
    }),
    shaderHooks: {
      materialAndEnvWgsl: fjordHooksWgsl,
      volumetricDensityWgsl: FJORD_VOL_DENSITY_WGSL,
      proceduralFloor: true,
    },
    assets,
    instances,
    bookmarks,
    tourKeyframes: FJORD_TOUR_KEYFRAMES,
  };
}
