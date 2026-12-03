import type {
  SceneCameraBookmark,
  SceneTourKeyframe,
  Vec3,
  VirtualMeshAssetSpec,
  VirtualMeshInstanceSpec,
  VirtualMeshSceneDefinition,
} from '../engine/index.ts';
import cloisterHooksWgsl from './shaders/cloister_hooks.wgsl?raw';

const CLOISTER_VOL_DENSITY_WGSL = `
fn evalVolumetricZoneDensity(wp: vec3<f32>) -> f32 {
  let hDens = exp(-max(wp.y - 0.5, 0.0) * 0.048);
  return hDens * (0.72 + 0.75 * smoothstep(-90.0, -35.0, wp.z) * smoothstep(28.0, -4.0, wp.z));
}
`;

// Warm golden tropical sun-break piercing diagonally down through the misty emerald rainforest canopy!
export const CLOISTER_SUN_DIR: Vec3 = (() => {
  const x = 0.44;
  const y = 0.72;
  const z = -0.536;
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

const CLOISTER_TOUR_KEYFRAMES: SceneTourKeyframe[] = [
  // 1. Hero Mirror Cloister entry over dark flooded jade temple pool
  { t: 0.0,  eye: [  1.6,  3.2,   13.8], target: [  0.0,  5.6,  -23.5], fov: 48 },
  // 2. Intimate glide past the 2.0M-tri prowling Panther crouched on wet mossy boulders
  { t: 6.5,  eye: [ -0.4,  2.8,    9.8], target: [ -5.6,  2.8,    4.2], fov: 42 },
  // 3. Extreme close-up on the 2.1M-tri Angkor Ta Prohm carved dancers & pediment
  { t: 13.5, eye: [  2.4,  6.5,  -13.2], target: [ -0.2,  6.2,  -23.5], fov: 38 },
  // 4. Low sweep past the 1.98M-tri Lolei Temple Gatekeeper & gnarled strangler roots
  { t: 20.5, eye: [ -2.2,  4.2,   -3.5], target: [ -8.2,  4.6,  -10.5], fov: 44 },
  // 5. Curve around Ta Prohm toward the mossy Khmer temple gateway
  { t: 28.0, eye: [  4.8,  4.4,  -29.5], target: [  0.0,  6.2,  -58.0], fov: 50 },
  // 6. Close pass beneath the Prasat Krahom Vishnu Narasimha carved temple lintel
  { t: 35.5, eye: [  0.0,  5.0,  -41.5], target: [  0.0,  7.4,  -55.5], fov: 46 },
  // 7. Processional flooded avenue flanked by Lolei guardians & overhanging rainforest cliffs
  { t: 43.0, eye: [ -3.5,  4.8,  -64.0], target: [  1.0,  9.5, -108.0], fov: 50 },
  // 8. Dramatic reveal of the colossal 14m overgrown Inner Angkor Sanctuary
  { t: 51.0, eye: [ -9.5,  9.2,  -78.0], target: [  0.0, 11.4, -108.0], fov: 46 },
  // 9. Sweep past perched bronze-verdigris cliff Panther overlooking the inner temple
  { t: 59.0, eye: [  9.5, 11.5,  -88.0], target: [  0.0,  9.5, -108.0], fov: 44 },
  // 10. High misty rainforest canopy panorama over the entire sunken cloister valley
  { t: 67.5, eye: [ 25.0, 28.0,  -22.0], target: [  0.0,  6.0,  -64.0], fov: 50 },
  // 11. Swoop down through ancient mossy banyan trunks back toward Mirror Pool
  { t: 75.5, eye: [-13.5, 11.5,    2.0], target: [  0.0,  5.5,  -23.5], fov: 48 },
  // 12. Smooth closed-loop return to Mirror Cloister hero framing
  { t: 82.0, eye: [  1.6,  3.2,   13.8], target: [  0.0,  5.6,  -23.5], fov: 48 },
];

/**
 * World 3 — "Emerald Canopy Cloister":
 *   ~90M+ effective virtualized triangles built 100% from real Poly Haven CC0 moss-blanketed jungle
 *   boulders, natural overhanging rainforest cliffs, gnarled tree stumps & fallen giant trunks +
 *   real ThreeDScans multi-million-triangle Khmer / Angkor temple laser scans
 *   (Ta Prohm Pediment 2.10M tris, Lolei Gatekeeper 1.98M tris, Prasat Krahom Vishnu Lintel 990K tris,
 *    Prowling Panther 2.00M tris)!
 *   Framed by misty emerald-gold canopy god-rays and a dark flooded jade mirror-pool.
 */
export function buildEmeraldCloisterScene(): VirtualMeshSceneDefinition {
  const assets: VirtualMeshAssetSpec[] = [
    // --- Real Poly Haven CC0 Mossy Rainforest Boulders, Gnarled Trunks, Cliffs & Temple Vessels ---
    {
      id: 'ec_moss_rock_01',
      diffUrl: '/assets/ec_moss_rock_01_diff.jpg',
      norUrl: '/assets/ec_moss_rock_01_nor.jpg',
      armUrl: '/assets/ec_moss_rock_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.76, 0.92, 0.72],
      roughnessScale: 0.86,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_moss_rock_02',
      diffUrl: '/assets/ec_moss_rock_02_diff.jpg',
      norUrl: '/assets/ec_moss_rock_02_nor.jpg',
      armUrl: '/assets/ec_moss_rock_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.74, 0.90, 0.70],
      roughnessScale: 0.86,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      // Real proportional 1.54M-tri geological cliff face shaded as wet mossy jungle gorge walls!
      id: 'rf_cliff_04',
      diffUrl: '/assets/rf_cliff_04_diff.jpg',
      norUrl: '/assets/rf_cliff_04_nor.jpg',
      armUrl: '/assets/rf_cliff_04_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 5,
      albedoTint: [0.46, 0.62, 0.44],
      roughnessScale: 0.84,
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
      albedoTint: [0.44, 0.60, 0.42],
      roughnessScale: 0.84,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      // Solid 360-degree natural boulder for grounded temple piers & mossy monoliths (zero flat boxes!)
      id: 'rf_erratic_01',
      diffUrl: '/assets/rf_erratic_01_diff.jpg',
      norUrl: '/assets/rf_erratic_01_nor.jpg',
      armUrl: '/assets/rf_erratic_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.48, 0.64, 0.46],
      roughnessScale: 0.85,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_stump_01',
      diffUrl: '/assets/ec_stump_01_diff.jpg',
      norUrl: '/assets/ec_stump_01_nor.jpg',
      armUrl: '/assets/ec_stump_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.74, 0.82, 0.64],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_stump_02',
      diffUrl: '/assets/ec_stump_02_diff.jpg',
      norUrl: '/assets/ec_stump_02_nor.jpg',
      armUrl: '/assets/ec_stump_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.72, 0.80, 0.62],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_trunk_01',
      diffUrl: '/assets/ec_trunk_01_diff.jpg',
      norUrl: '/assets/ec_trunk_01_nor.jpg',
      armUrl: '/assets/ec_trunk_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.76, 0.84, 0.66],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_trunk_02',
      diffUrl: '/assets/ec_trunk_02_diff.jpg',
      norUrl: '/assets/ec_trunk_02_nor.jpg',
      armUrl: '/assets/ec_trunk_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.72, 0.82, 0.64],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'ec_vase_01',
      diffUrl: '/assets/ec_vase_01_diff.jpg',
      norUrl: '/assets/ec_vase_01_nor.jpg',
      armUrl: '/assets/ec_vase_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 1,
      albedoTint: [0.85, 0.90, 0.76],
      roughnessScale: 0.70,
      triScale: 0.1,
      materialClass: 2,
    },
    // --- Real ThreeDScans Multi-Million-Triangle Khmer / Angkor & Jungle Museum Laser Scans ---
    // Uses organic weathered mossy limestone grain (ec_moss_detail) — ZERO artificial brick lines!
    {
      id: 'ec_ta_prohm',
      diffUrl: '/assets/ec_moss_detail_diff.jpg',
      norUrl: '/assets/ec_moss_detail_nor.jpg',
      armUrl: '/assets/ec_moss_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 10,
      albedoTint: [0.96, 0.92, 0.74], // Warm golden-ochre Angkor sandstone veiled with emerald moss!
      roughnessScale: 0.72,
      triScale: 0.36,
      materialClass: 1,
    },
    {
      id: 'ec_lolei_guardian',
      diffUrl: '/assets/ec_moss_detail_diff.jpg',
      norUrl: '/assets/ec_moss_detail_nor.jpg',
      armUrl: '/assets/ec_moss_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 8,
      albedoTint: [0.90, 0.88, 0.72], // Ancient carved Khmer sandstone temple gatekeepers!
      roughnessScale: 0.70,
      triScale: 0.42,
      materialClass: 1,
    },
    {
      id: 'ec_vishnu_lintel',
      diffUrl: '/assets/ec_moss_detail_diff.jpg',
      norUrl: '/assets/ec_moss_detail_nor.jpg',
      armUrl: '/assets/ec_moss_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 6,
      albedoTint: [0.98, 0.94, 0.76], // Intricate golden-sandstone Prasat Krahom relief!
      roughnessScale: 0.68,
      triScale: 0.48,
      materialClass: 1,
    },
    {
      id: 'ec_panther',
      diffUrl: '/assets/ec_moss_detail_diff.jpg',
      norUrl: '/assets/ec_moss_detail_nor.jpg',
      armUrl: '/assets/ec_moss_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 8,
      albedoTint: [0.46, 0.68, 0.56], // Oxidized emerald-verdigris bronze & dark jungle stone!
      roughnessScale: 0.46,
      triScale: 0.45,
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
  // 1. FOREGROUND FLOODED MIRROR POOL COURTYARD (z = +16 .. -24)
  // =========================================================================
  // Natural proportional mossy boulders & root masses framing the dark jade reflecting pool
  add('ec_moss_rock_01', [-10.5, -0.3, 5.5], [0.0, 0.4, 0.0], [1.45, 1.55, 1.45]);
  add('ec_moss_rock_02', [11.0, -0.3, 4.8], [0.0, -0.5, 0.0], [1.50, 1.60, 1.50]);
  add('ec_stump_01', [-11.8, 0.2, 8.8], [0.04, 1.1, -0.04], [3.6, 4.2, 3.6]);
  add('ec_stump_02', [12.0, 0.2, 8.4], [-0.03, -0.9, 0.05], [3.8, 4.4, 3.8]);

  // Foreground Guardian Panther #1 crouched on wet mossy boulder right beside the mirror pool!
  add('rf_erratic_01', [-5.8, -0.6, 4.2], [0.0, 0.3, 0.0], [4.2, 2.1, 3.2]);
  add('ec_panther', [-5.6, 1.35, 4.2], [0.0, 0.42, 0.0], [0.72, 0.72, 0.72]);

  // Guardian Panther #2 poised across the pool on the right mossy terrace!
  add('rf_erratic_01', [6.6, -0.6, -12.5], [0.0, -0.6, 0.0], [4.2, 2.2, 3.2]);
  add('ec_panther', [6.4, 1.45, -12.5], [0.0, -2.55, 0.0], [0.74, 0.74, 0.74]);

  // Twin Ceremonial Temple Urns flanking the mossy pool steps
  add('ec_vase_01', [-4.6, 0.05, -14.2], [0.0, 0.2, 0.0], [3.6, 3.8, 3.6]);
  add('ec_vase_01', [4.6, 0.05, -14.2], [0.0, -0.4, 0.0], [3.6, 3.8, 3.6]);

  // First Pair of 1.98M-tri LOLEI TEMPLE GATEKEEPERS — ROTATED Math.PI TO SHOW CARVED FRONT FACES!
  add('ec_moss_rock_01', [-8.4, -0.3, -10.5], [0.0, 0.2, 0.0], [0.95, 1.1, 0.95]);
  add('ec_lolei_guardian', [-8.2, 1.1, -10.5], [0.0, Math.PI + 0.36, 0.0], [0.92, 0.92, 0.92]);
  add('ec_moss_rock_01', [8.4, -0.3, -10.5], [0.0, -0.2, 0.0], [0.95, 1.1, 0.95]);
  add('ec_lolei_guardian', [8.2, 1.1, -10.5], [0.0, Math.PI - 0.36, 0.0], [0.92, 0.92, 0.92]);

  // =========================================================================
  // 2. HERO CENTERPIECE SHRINE (z = -23.5): FRONT-FACING TA PROHM ANGKOR PEDIMENT!
  // =========================================================================
  // Natural stepped mossy terrace plinth + backing boulders tucked cleanly BEHIND the carved pediment!
  add('ec_moss_rock_01', [0.0, -0.25, -23.8], [0.0, 0.05, 0.0], [2.2, 1.5, 1.5]);
  add('rf_erratic_01', [-7.2, -0.8, -26.8], [0.0, 0.3, 0.0], [5.8, 7.2, 4.2]);
  add('rf_erratic_01', [7.2, -0.8, -26.8], [0.0, -0.4, 0.0], [5.8, 7.2, 4.2]);
  add('rf_erratic_01', [0.0, -0.8, -29.4], [0.0, 0.1, 0.0], [8.5, 9.8, 4.6]);

  // HERO CENTERPIECE: 2.10M-tri Real Angkor TA PROHM Carved Pediment ROTATED Math.PI (100% unobstructed carved front!)
  add('ec_ta_prohm', [0.0, 2.0, -23.5], [0.0, Math.PI, 0.0], [1.05, 1.05, 1.05]);

  // Giant Photogrammetry Strangler-Fig Stumps & Soaring Curved Banyan Trunks rooted solidly into flanking boulders!
  add('ec_stump_01', [-7.2, 0.6, -22.8], [0.08, 0.6, -0.15], [4.6, 5.8, 4.6]);
  add('ec_stump_02', [7.4, 0.6, -23.0], [-0.06, -0.8, 0.14], [4.8, 6.0, 4.8]);
  add('ec_trunk_02', [-8.4, 0.2, -23.4], [0.16, 0.35, -1.25], [5.2, 4.4, 4.6]);
  add('ec_trunk_02', [8.6, 0.2, -23.6], [0.14, -0.35, 1.28], [5.4, 4.6, 4.6]);

  // Flanking Prasat Krahom Vishnu Narasimha Carved Shrine Steles (rotY = Math.PI faces carved front!)
  add('ec_moss_rock_02', [-13.4, -0.25, -19.5], [0.0, 0.45, 0.0], [1.2, 1.6, 1.2]);
  add('ec_vishnu_lintel', [-13.2, 1.6, -19.5], [0.0, Math.PI + 0.45, 0.0], [1.08, 1.08, 1.08]);
  add('ec_moss_rock_02', [13.4, -0.25, -19.5], [0.0, -0.45, 0.0], [1.2, 1.6, 1.2]);
  add('ec_vishnu_lintel', [13.2, 1.6, -19.5], [0.0, Math.PI - 0.45, 0.0], [1.08, 1.08, 1.08]);

  // =========================================================================
  // 3. STRANGLER GATE & FLOODED KHMER COLONNADE (z = -40 .. -84)
  // =========================================================================
  // Overgrown Temple Gateway at z = -56 built from massive mossy boulder piers + solid stone arch lintel + carved Vishnu relief!
  add('rf_erratic_01', [-7.2, -1.0, -56.0], [0.04, 0.3, -0.05], [6.4, 11.2, 5.2]);
  add('rf_erratic_01', [7.2, -1.0, -56.0], [-0.04, -0.3, 0.05], [6.4, 11.2, 5.2]);
  // Solid mossy boulder arch piers + dramatic fallen mossy rainforest trunk bridging cleanly across BOTH piers!
  add('ec_trunk_01', [0.0, 9.6, -55.4], [0.0, 0.04, 0.02], [6.2, 5.8, 5.8]);
  add('ec_stump_01', [-8.4, 0.2, -54.0], [0.05, 1.2, -0.10], [4.4, 5.4, 4.4]);
  add('ec_stump_02', [8.4, 0.2, -54.0], [-0.05, -1.0, 0.10], [4.5, 5.6, 4.5]);
  // Twin carved Vishnu Narasimha shrine reliefs flanking the archway piers (angled to catch raking canopy light!)
  add('ec_vishnu_lintel', [-6.4, 1.2, -51.6], [0.0, Math.PI + 0.42, 0.0], [1.18, 1.18, 1.18]);
  add('ec_vishnu_lintel', [6.4, 1.2, -51.6], [0.0, Math.PI - 0.42, 0.0], [1.18, 1.18, 1.18]);

  // Twin Front-Facing Lolei Guardians lining the flooded colonnade before & beyond Strangler Gate!
  add('ec_moss_rock_01', [-10.2, -0.3, -44.0], [0.0, 0.3, 0.0], [1.0, 1.2, 1.0]);
  add('ec_lolei_guardian', [-9.8, 1.2, -44.0], [0.0, Math.PI + 0.50, 0.0], [1.02, 1.02, 1.02]);
  add('ec_moss_rock_01', [10.2, -0.3, -44.0], [0.0, -0.3, 0.0], [1.0, 1.2, 1.0]);
  add('ec_lolei_guardian', [9.8, 1.2, -44.0], [0.0, Math.PI - 0.50, 0.0], [1.02, 1.02, 1.02]);

  add('ec_moss_rock_01', [-11.5, -0.3, -74.0], [0.0, 0.25, 0.0], [1.1, 1.3, 1.1]);
  add('ec_lolei_guardian', [-11.2, 1.4, -74.0], [0.0, Math.PI + 0.45, 0.0], [1.12, 1.12, 1.12]);
  add('ec_moss_rock_01', [11.5, -0.3, -74.0], [0.0, -0.25, 0.0], [1.1, 1.3, 1.1]);
  add('ec_lolei_guardian', [11.2, 1.4, -74.0], [0.0, Math.PI - 0.45, 0.0], [1.12, 1.12, 1.12]);

  // Elevated Cliff Panther perched on solid mossy boulder outcrop above the misty colonnade!
  add('rf_erratic_01', [-11.2, -0.8, -62.0], [0.0, 0.8, 0.0], [5.8, 6.8, 4.8]);
  add('ec_panther', [-10.8, 5.7, -61.5], [0.0, 0.65, 0.0], [0.95, 0.95, 0.95]);

  // =========================================================================
  // 4. COLOSSAL INNER ANGKOR SANCTUARY (z = -108) + REAL PROPORTIONAL RAINFOREST CLIFFS!
  // =========================================================================
  add('ec_moss_rock_01', [0.0, -0.3, -108.0], [0.0, 0.0, 0.0], [3.6, 2.8, 2.8]);
  add('rf_erratic_01', [0.0, -1.0, -118.0], [0.0, 0.05, 0.0], [14.5, 16.5, 7.2]);
  // Colossal 14.5m Inner Ta Prohm Shrine Pediment (ROTATED Math.PI facing front!)
  add('ec_ta_prohm', [0.0, 4.8, -108.0], [0.0, Math.PI, 0.0], [1.68, 1.68, 1.68]);
  add('ec_vishnu_lintel', [-14.2, 3.8, -102.0], [0.0, Math.PI + 0.35, 0.0], [1.45, 1.45, 1.45]);
  add('ec_vishnu_lintel', [14.2, 3.8, -102.0], [0.0, Math.PI - 0.35, 0.0], [1.45, 1.45, 1.45]);
  add('ec_trunk_02', [-14.5, 2.5, -106.0], [0.15, 0.5, -1.25], [8.0, 7.2, 7.2]);
  add('ec_trunk_02', [14.8, 2.5, -106.0], [0.15, -0.5, 1.25], [8.0, 7.2, 7.2]);
  add('ec_stump_01', [-12.0, 1.2, -104.0], [0.05, 0.8, -0.10], [7.2, 8.5, 7.2]);
  add('ec_stump_02', [12.0, 1.2, -104.0], [-0.05, -0.8, 0.10], [7.2, 8.5, 7.2]);

  // REAL PROPORTIONAL RAINFOREST GORGE CLIFFS (zero stretched cones!) enclosing the sunken valley!
  add('rf_cliff_02', [-25.0, -1.5, -6.0], [0.0, 1.42, 0.04], [1.05, 2.15, 1.65]);
  add('rf_cliff_04', [-30.0, -1.8, -56.0], [0.0, 1.48, 0.04], [1.10, 2.45, 1.45]);
  add('rf_cliff_02', [-32.0, -1.8, -110.0], [0.0, 1.32, 0.03], [1.15, 2.60, 1.75]);

  add('rf_cliff_02', [26.0, -1.5, -8.0], [0.0, -1.44, -0.04], [1.05, 2.20, 1.65]);
  add('rf_cliff_04', [31.0, -1.8, -58.0], [0.0, -1.48, -0.04], [1.10, 2.50, 1.45]);
  add('rf_cliff_02', [33.0, -1.8, -112.0], [0.0, -1.30, -0.03], [1.15, 2.65, 1.75]);

  // Towering mossy jungle canyon backdrop cliffs behind the Inner Sanctuary!
  add('rf_cliff_04', [-28.0, -2.0, -142.0], [0.0, 0.35, 0.0], [1.18, 3.1, 1.6]);
  add('rf_cliff_04', [28.0, -2.0, -142.0], [0.0, -0.35, 0.0], [1.18, 3.2, 1.6]);
  add('rf_cliff_02', [0.0, -2.0, -154.0], [0.0, 0.05, 0.0], [1.35, 3.4, 1.9]);

  // Natural mossy boulder banks, soaring jungle trunks & ceremonial temple urns lining the flooded valley
  const rng = makeRng(20260719);
  for (let i = 0; i < 16; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const z = 16.0 - Math.floor(i / 2) * 18.0;
    const x = side * (16.0 + rng() * 6.5);
    add(
      i % 2 === 0 ? 'ec_moss_rock_01' : 'ec_moss_rock_02',
      [x, -0.4, z],
      [0.0, rng() * Math.PI * 2, 0.0],
      [1.3 + rng() * 0.6, 1.4 + rng() * 0.7, 1.3 + rng() * 0.6]
    );
    add(
      i % 2 === 0 ? 'ec_trunk_02' : 'ec_stump_01',
      [x - side * 2.0, 0.1, z + (rng() - 0.5) * 5.0],
      i % 2 === 0 ? [0.14, rng() * Math.PI, side * 1.28] : [0.05, rng() * Math.PI * 2, -side * 0.08],
      i % 2 === 0 ? [5.0 + rng() * 2.0, 4.4 + rng() * 1.6, 4.6] : [3.8 + rng() * 1.5, 4.8 + rng() * 2.0, 3.8 + rng() * 1.5]
    );
  }

  for (let i = 0; i < 16; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (10.2 + rng() * 8.5);
    const z = 10.0 - rng() * 105.0;
    add(
      i % 3 === 0 ? 'rf_erratic_01' : i % 3 === 1 ? 'ec_trunk_01' : 'ec_vase_01',
      [x, -0.25, z],
      [0.0, rng() * Math.PI * 2, 0.0],
      i % 3 === 0
        ? [2.4 + rng() * 1.6, 1.6 + rng() * 1.2, 2.2 + rng() * 1.4]
        : i % 3 === 1
        ? [2.4 + rng() * 1.2, 2.8, 2.8]
        : [3.2 + rng() * 1.0, 3.4 + rng() * 1.0, 3.2 + rng() * 1.0]
    );
  }

  const bookmarks: SceneCameraBookmark[] = [
    {
      id: 'cloister_pool',
      label: '1 · Mirror Cloister',
      eye: [1.6, 3.2, 13.8],
      target: [0.0, 5.6, -23.5],
      fovYDeg: 48,
    },
    {
      id: 'ta_prohm_macro',
      label: '2 · Ta Prohm Macro',
      eye: [2.4, 6.5, -13.2],
      target: [-0.2, 6.2, -23.5],
      fovYDeg: 38,
    },
    {
      id: 'panther_lair',
      label: '3 · Panther Lair',
      eye: [-0.4, 2.8, 9.8],
      target: [-5.6, 2.8, 4.2],
      fovYDeg: 42,
    },
    {
      id: 'root_archway',
      label: '4 · Strangler Gate',
      eye: [0.0, 5.0, -41.5],
      target: [0.0, 7.2, -56.0],
      fovYDeg: 48,
    },
    {
      id: 'inner_sanctum',
      label: '5 · Inner Sanctum',
      eye: [-9.5, 9.2, -78.0],
      target: [0.0, 11.4, -108.0],
      fovYDeg: 46,
    },
    {
      id: 'canopy_aerial',
      label: '6 · Canopy Vista',
      eye: [25.0, 28.0, -22.0],
      target: [0.0, 6.0, -64.0],
      fovYDeg: 50,
    },
  ];

  return {
    id: 'emerald_cloister',
    title: 'Emerald Canopy Cloister (90M+ Tris Overgrown Angkor Rainforest)',
    badgeTitle: 'EMERALD CANOPY CLOISTER',
    vis0Label: '1 · Jade Cloister',
    subtitle:
      '100% real CC0 moss-draped jungle cliffs & giant trunks + real Khmer Angkor laser scans (Ta Prohm, Lolei, Prasat Krahom, Panther) · Flooded Jade Pool · Canopy God-Rays',
    floorY: 0.0,
    floorDiffUrl: '/assets/ec_moss_floor_diff.jpg',
    floorNorUrl: '/assets/ec_moss_floor_nor.jpg',
    sunDir: CLOISTER_SUN_DIR,
    volumetric: {
      beamColor: [1.12, 1.38, 0.62],
      strength: 0.015,
      maxRayDist: 88.0,
    },
    computeShadowBounds: (eye, target) => ({
      halfExtent: 68.0,
      depthRange: 320.0,
      focus: [
        target[0] * 0.55 + eye[0] * 0.45,
        6.0,
        target[2] * 0.55 + eye[2] * 0.45,
      ],
    }),
    shaderHooks: {
      materialAndEnvWgsl: cloisterHooksWgsl,
      volumetricDensityWgsl: CLOISTER_VOL_DENSITY_WGSL,
    },
    assets,
    instances,
    bookmarks,
    tourKeyframes: CLOISTER_TOUR_KEYFRAMES,
  };
}
