import type {
  SceneCameraBookmark,
  SceneTourKeyframe,
  Vec3,
  VirtualMeshAssetSpec,
  VirtualMeshInstanceSpec,
  VirtualMeshSceneDefinition,
} from '../engine/index.ts';
import amberwoodHooksWgsl from './shaders/amberwood_hooks.wgsl?raw';

const AMBERWOOD_VOL_DENSITY_WGSL = `
fn evalVolumetricZoneDensity(wp: vec3<f32>) -> f32 {
  let hDens = exp(-max(wp.y - 1.2, 0.0) * 0.042);
  return hDens * (0.58 + 0.65 * smoothstep(-105.0, -35.0, wp.z) * smoothstep(26.0, -2.0, wp.z));
}
`;

// Crisp golden autumn alpine sun (~34 deg elevation) raking diagonally from front-left across the
// Gothic Retable carvings, Townley Greyhounds, abbey portal & 3D conifers under deep cerulean alpine sky!
export const AMBERWOOD_SUN_DIR: Vec3 = (() => {
  const x = -0.72;
  const y = 0.56;
  const z = 0.41;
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

const AMBERWOOD_TOUR_KEYFRAMES: SceneTourKeyframe[] = [
  // 1. Hero Alpine Clearing looking down the autumn conifer nave toward the St. Anna Retable Altar
  { t: 0.0,  eye: [  1.8,  3.4,   15.2], target: [  0.0,  5.6,  -20.0], fov: 48 },
  // 2. Close pass by the 2.53M-tri Townley Greyhounds beside gnarled autumn root buttresses
  { t: 7.0,  eye: [ -1.0,  2.6,    8.8], target: [ -6.6,  2.4,    2.2], fov: 42 },
  // 3. Macro portrait of the ultra-intricate 2.25M-tri Gothic St. Anna Retable Altar
  { t: 14.0, eye: [  2.8,  6.2,  -10.4], target: [  0.0,  5.8,  -20.0], fov: 38 },
  // 4. Sweep past the 2.19M-tri Pan & Bacchus woodland colonnade & 3D-needle alpine firs
  { t: 21.5, eye: [ -2.5,  4.4,   -5.5], target: [ -9.4,  4.8,  -13.5], fov: 44 },
  // 5. Glide past the Altar toward the monumental Timber & Iron Abbey Cathedral Portal
  { t: 29.0, eye: [  4.4,  4.8,  -28.5], target: [  0.0,  5.4,  -56.0], fov: 50 },
  // 6. Close framing of the carved Abbey Portal flanked by towering Centaur forest guardians
  { t: 37.0, eye: [  0.0,  4.6,  -41.5], target: [  0.0,  5.6,  -56.0], fov: 46 },
  // 7. Ascent through the towering alpine spruce canopy toward the High Mountain Sanctuary
  { t: 45.5, eye: [ -7.5,  8.8,  -68.0], target: [  0.0, 10.2, -104.0], fov: 48 },
  // 8. Dramatic reveal of the colossal High Alpine Sanctuary set into lichen-granite cliffs
  { t: 54.0, eye: [  8.8, 11.4,  -82.0], target: [  0.0, 10.6, -104.0], fov: 46 },
  // 9. Soaring autumn alpine panorama over the entire fir forest & granite mountain amphitheater
  { t: 63.0, eye: [ 28.0, 32.0,  -20.0], target: [  0.0,  8.0,  -58.0], fov: 50 },
  // 10. Swoop down along sunlit spruce crowns back toward the golden leaf-litter clearing
  { t: 73.0, eye: [-15.0, 13.5,    3.0], target: [  0.0,  5.5,  -20.0], fov: 48 },
  // 11. Smooth closed-loop return to Amberwood Cathedral hero framing
  { t: 82.0, eye: [  1.8,  3.4,   15.2], target: [  0.0,  5.6,  -20.0], fov: 48 },
];

/**
 * World 5 — "Amberwood Alpine Cathedral":
 *   ~112M+ effective virtualized triangles built 100% from real Poly Haven CC0 solid 3D-needle alpine
 *   firs, soaring lichen-granite cliffs, massive gnarled forest root buttresses, bleached timber snags
 *   & arched abbey portal + ThreeDScans multi-million-triangle museum laser scans
 *   (St. Anna Retable 2.25M tris, Townley Greyhounds 2.53M tris, Pan & Bacchus 2.19M tris, Centaur 522K tris)!
 *   Framed by crisp cerulean autumn sky, sunlit golden leaf-litter forest floor & canopy sunbeams.
 */
export function buildAmberwoodScene(): VirtualMeshSceneDefinition {
  const assets: VirtualMeshAssetSpec[] = [
    // --- Real Poly Haven CC0 Lichen-Granite Cliffs, Solid 3D-Needle Firs, Giant Roots & Abbey Portal ---
    {
      id: 'af_mountainside',
      diffUrl: '/assets/af_mountainside_diff.jpg',
      norUrl: '/assets/af_mountainside_nor.jpg',
      armUrl: '/assets/af_mountainside_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [0.84, 0.86, 0.88], // Crisp alpine silver-grey lichen granite!
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_fir_tree_a',
      diffUrl: '/assets/af_fir_tree_a_diff.jpg',
      norUrl: '/assets/af_fir_tree_a_nor.jpg',
      armUrl: '/assets/af_fir_tree_a_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [0.82, 0.94, 0.72], // Rich 100%-opaque 3D-needle alpine spruce-fir!
      roughnessScale: 0.82,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_fir_tree_b',
      diffUrl: '/assets/af_fir_tree_b_diff.jpg',
      norUrl: '/assets/af_fir_tree_b_nor.jpg',
      armUrl: '/assets/af_fir_tree_b_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [0.86, 0.92, 0.68], // Slightly warmer sunlit autumn-edge alpine fir!
      roughnessScale: 0.82,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_root_cluster_01',
      diffUrl: '/assets/af_root_cluster_01_diff.jpg',
      norUrl: '/assets/af_root_cluster_01_nor.jpg',
      armUrl: '/assets/af_root_cluster_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [0.90, 0.82, 0.72],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_root_cluster_02',
      diffUrl: '/assets/af_root_cluster_02_diff.jpg',
      norUrl: '/assets/af_root_cluster_02_nor.jpg',
      armUrl: '/assets/af_root_cluster_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [0.88, 0.80, 0.70],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_granite_rock_01',
      diffUrl: '/assets/af_granite_rock_01_diff.jpg',
      norUrl: '/assets/af_granite_rock_01_nor.jpg',
      armUrl: '/assets/af_granite_rock_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.86, 0.86, 0.84],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_granite_rock_02',
      diffUrl: '/assets/af_granite_rock_02_diff.jpg',
      norUrl: '/assets/af_granite_rock_02_nor.jpg',
      armUrl: '/assets/af_granite_rock_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.82, 0.84, 0.80],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_granite_rock_03',
      diffUrl: '/assets/af_granite_rock_03_diff.jpg',
      norUrl: '/assets/af_granite_rock_03_nor.jpg',
      armUrl: '/assets/af_granite_rock_03_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.84, 0.84, 0.80],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_weathered_trunk',
      diffUrl: '/assets/af_weathered_trunk_diff.jpg',
      norUrl: '/assets/af_weathered_trunk_nor.jpg',
      armUrl: '/assets/af_weathered_trunk_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.92, 0.86, 0.78],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'af_abbey_portal',
      diffUrl: '/assets/af_abbey_portal_diff.jpg',
      norUrl: '/assets/af_abbey_portal_nor.jpg',
      armUrl: '/assets/af_abbey_portal_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.96, 0.86, 0.74], // Aged oak & dark forged iron cathedral abbey door!
      roughnessScale: 0.82,
      triScale: 0.1,
      materialClass: 2,
    },
    {
      id: 'af_hearth_ring',
      diffUrl: '/assets/af_hearth_ring_diff.jpg',
      norUrl: '/assets/af_hearth_ring_nor.jpg',
      armUrl: '/assets/af_hearth_ring_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 1,
      albedoTint: [0.90, 0.86, 0.80],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 2,
    },
    // --- Real ThreeDScans Multi-Million-Triangle Museum Laser Scans (Abbey Sandstone & Alpine Stone!) ---
    {
      id: 'af_statue_retable',
      diffUrl: '/assets/af_granite_detail_diff.jpg',
      norUrl: '/assets/af_granite_detail_nor.jpg',
      armUrl: '/assets/af_granite_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 10,
      albedoTint: [1.06, 0.94, 0.74], // Warm carved golden-oak & Gothic abbey limestone!
      roughnessScale: 0.62,
      triScale: 0.42,
      materialClass: 1,
    },
    {
      id: 'af_statue_centaur',
      diffUrl: '/assets/af_granite_detail_diff.jpg',
      norUrl: '/assets/af_granite_detail_nor.jpg',
      armUrl: '/assets/af_granite_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 5,
      albedoTint: [0.92, 0.88, 0.80], // Pale weathered alpine marble-granite!
      roughnessScale: 0.56,
      triScale: 0.44,
      materialClass: 1,
    },
    {
      id: 'af_statue_pan',
      diffUrl: '/assets/af_granite_detail_diff.jpg',
      norUrl: '/assets/af_granite_detail_nor.jpg',
      armUrl: '/assets/af_granite_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 9,
      albedoTint: [0.98, 0.90, 0.78], // Classical woodland limestone!
      roughnessScale: 0.58,
      triScale: 0.42,
      materialClass: 1,
    },
    {
      id: 'af_statue_greyhounds',
      diffUrl: '/assets/af_granite_detail_diff.jpg',
      norUrl: '/assets/af_granite_detail_nor.jpg',
      armUrl: '/assets/af_granite_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 8,
      albedoTint: [1.02, 0.96, 0.86], // Crisp honed alpine marble!
      roughnessScale: 0.52,
      triScale: 0.48,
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
  // 1. FOREGROUND AUTUMN CATHEDRAL CLEARING (z = +18 .. -16)
  // =========================================================================
  // Ceremonial stone hearth ring centered in the sunlit autumn clearing ahead of the Gothic Altar
  add('af_hearth_ring', [0.0, 0.0, -9.5], [0.0, 0.35, 0.0], [2.4, 2.5, 2.4]);

  // Twin 2.53M-tri TOWNLEY GREYHOUNDS standing cleanly upright on mossy granite plinth boulders!
  add('af_granite_rock_03', [-6.6, -0.1, 2.2], [0.0, 0.3, 0.0], [58.0, 40.0, 56.0]);
  add('af_statue_greyhounds', [-6.6, 0.92, 2.2], [0.0, 0.55, 0.0], [0.68, 0.68, 0.68]);

  add('af_granite_rock_03', [6.8, -0.1, 2.0], [0.0, -0.4, 0.0], [58.0, 40.0, 56.0]);
  add('af_statue_greyhounds', [6.8, 0.92, 2.0], [0.0, -0.55, 0.0], [0.68, 0.68, 0.68]);

  // Massive gnarled forest root clusters anchoring foreground ancient spruce-firs
  add('af_root_cluster_01', [-10.8, -0.15, 6.2], [0.0, 0.55, 0.0], [2.2, 2.4, 2.2]);
  add('af_root_cluster_01', [11.2, -0.15, 5.8], [0.0, -0.85, 0.0], [2.3, 2.4, 2.3]);
  add('af_root_cluster_02', [-5.8, -0.05, -6.2], [0.0, 0.8, 0.0], [3.4, 4.2, 3.4]);
  add('af_root_cluster_02', [6.0, -0.05, -6.4], [0.0, -0.7, 0.0], [3.4, 4.2, 3.4]);

  // First pair of 2.19M-tri PAN & BACCHUS forest deity statues lining the cathedral clearing
  add('af_granite_rock_01', [-9.4, -0.3, -12.5], [0.0, 0.4, 0.0], [38.0, 26.0, 36.0]);
  add('af_statue_pan', [-9.4, 1.15, -12.5], [0.0, 0.45, 0.0], [0.95, 0.95, 0.95]);

  add('af_granite_rock_01', [9.4, -0.3, -12.5], [0.0, -0.4, 0.0], [38.0, 26.0, 36.0]);
  add('af_statue_pan', [9.4, 1.15, -12.5], [0.0, -0.45, 0.0], [0.95, 0.95, 0.95]);

  // =========================================================================
  // 2. HERO CENTERPIECE SHRINE (z = -20): 2.25M-TRI GOTHIC ST. ANNA RETABLE ALTAR
  // =========================================================================
  // Stepped alpine granite altar plinth + solid backing granite crags + gnarled roots
  add('af_granite_rock_03', [0.0, -0.1, -20.0], [0.0, 0.05, 0.0], [105.0, 52.0, 62.0]);
  add('af_granite_rock_01', [-6.4, -0.4, -22.2], [0.0, 0.4, 0.0], [56.0, 72.0, 48.0]);
  add('af_granite_rock_01', [6.4, -0.4, -22.2], [0.0, -0.5, 0.0], [56.0, 72.0, 48.0]);
  add('af_root_cluster_01', [-7.2, -0.1, -18.5], [0.0, 0.9, 0.0], [2.4, 2.8, 2.4]);
  add('af_root_cluster_01', [7.4, -0.1, -18.5], [0.0, -1.1, 0.0], [2.4, 2.8, 2.4]);

  // HERO CENTERPIECE: 2.25M-tri Carved Gothic St. Anna Retable Altar embedded cleanly onto granite plinth!
  add('af_statue_retable', [0.0, 1.15, -20.0], [0.0, 0.0, 0.0], [1.06, 1.06, 1.06]);

  // Soaring cathedral conifers framing the Retable Altar left & right (leaving clear golden sun-shaft!)
  add('af_fir_tree_a', [-11.5, 0.0, -19.5], [0.0, 0.4, 0.0], [12.5, 13.8, 12.5]);
  add('af_fir_tree_a', [11.8, 0.0, -19.2], [0.0, 1.9, 0.0], [13.0, 14.2, 13.0]);
  add('af_fir_tree_b', [-14.2, 0.0, -15.0], [0.0, 2.6, 0.0], [12.0, 13.0, 12.0]);
  add('af_fir_tree_b', [14.5, 0.0, -14.8], [0.0, 0.9, 0.0], [12.4, 13.4, 12.4]);

  // =========================================================================
  // 3. ABBEY CATHEDRAL PORTAL & CENTAUR NAVE (z = -38 .. -78)
  // =========================================================================
  // Monumental Ruined Granite Abbey Portal at z = -56 with real arched oak & wrought-iron Castle Door!
  add('af_granite_rock_01', [-6.4, -0.5, -56.0], [0.03, 0.25, -0.04], [58.0, 132.0, 50.0]);
  add('af_granite_rock_01', [6.4, -0.5, -56.0], [-0.03, -0.30, 0.04], [58.0, 132.0, 50.0]);
  add('af_granite_rock_01', [-3.6, 6.8, -56.0], [0.04, 0.3, -0.14], [54.0, 42.0, 44.0]);
  add('af_granite_rock_01', [3.6, 6.8, -56.0], [-0.04, -0.4, 0.14], [54.0, 42.0, 44.0]);
  add('af_granite_rock_01', [0.0, 7.6, -56.2], [0.02, 0.15, 0.02], [58.0, 38.0, 42.0]);
  add('af_abbey_portal', [0.0, 0.0, -55.2], [0.0, 0.0, 0.0], [2.55, 2.65, 2.6]);
  add('af_root_cluster_01', [-7.6, -0.1, -53.8], [0.0, 0.65, 0.0], [2.5, 2.8, 2.5]);
  add('af_root_cluster_01', [7.8, -0.1, -53.8], [0.0, -0.75, 0.0], [2.5, 2.8, 2.5]);

  // Twin Mythic CENTAUR woodland guardians flanking the approach to the Abbey Portal!
  add('af_granite_rock_01', [-8.8, -0.3, -46.5], [0.0, 0.4, 0.0], [44.0, 28.0, 40.0]);
  add('af_statue_centaur', [-8.8, 1.18, -46.5], [0.0, 0.52, 0.0], [1.05, 1.05, 1.05]);

  add('af_granite_rock_01', [8.8, -0.3, -46.5], [0.0, -0.4, 0.0], [44.0, 28.0, 40.0]);
  add('af_statue_centaur', [8.8, 1.18, -46.5], [0.0, -0.52, 0.0], [1.05, 1.05, 1.05]);

  // Second Pan & Bacchus pair lining the deeper alpine avenue beyond the Abbey Portal
  add('af_granite_rock_01', [-10.6, -0.3, -72.0], [0.0, 0.3, 0.0], [46.0, 32.0, 44.0]);
  add('af_statue_pan', [-10.6, 1.50, -72.0], [0.0, 0.48, 0.0], [1.12, 1.12, 1.12]);

  add('af_granite_rock_01', [10.6, -0.3, -72.0], [0.0, -0.3, 0.0], [46.0, 32.0, 44.0]);
  add('af_statue_pan', [10.6, 1.50, -72.0], [0.0, -0.48, 0.0], [1.12, 1.12, 1.12]);

  // =========================================================================
  // 4. HIGH ALPINE SANCTUARY (z = -104) & SOARING LICHEN-GRANITE CLIFFS
  // =========================================================================
  add('af_granite_rock_01', [0.0, -0.6, -104.0], [0.0, 0.1, 0.0], [120.0, 72.0, 88.0]);
  add('af_statue_retable', [0.0, 3.8, -104.0], [0.0, 0.0, 0.0], [1.62, 1.62, 1.62]);
  add('af_statue_centaur', [-11.5, 1.75, -98.0], [0.0, 0.42, 0.0], [1.28, 1.28, 1.28]);
  add('af_statue_centaur', [11.5, 1.75, -98.0], [0.0, -0.42, 0.0], [1.28, 1.28, 1.28]);
  add('af_granite_rock_01', [-11.5, -0.4, -98.0], [0.0, 0.5, 0.0], [50.0, 38.0, 46.0]);
  add('af_granite_rock_01', [11.5, -0.4, -98.0], [0.0, -0.5, 0.0], [50.0, 38.0, 46.0]);

  // Soaring Lichen-Granite Alpine Mountainside Amphitheater Walls enclosing the conifer valley!
  add('af_mountainside', [-30.0, -1.5, -10.0], [0.0, 1.38, 0.03], [3.2, 3.0, 3.2]);
  add('af_mountainside', [-35.0, -1.8, -56.0], [0.0, 1.46, 0.03], [3.6, 3.5, 3.4]);
  add('af_mountainside', [-38.0, -2.0, -106.0], [0.0, 1.32, 0.02], [3.8, 3.8, 3.6]);

  add('af_mountainside', [31.0, -1.5, -12.0], [0.0, -1.40, -0.03], [3.2, 3.1, 3.2]);
  add('af_mountainside', [36.0, -1.8, -58.0], [0.0, -1.48, -0.03], [3.6, 3.6, 3.4]);
  add('af_mountainside', [39.0, -2.0, -108.0], [0.0, -1.30, -0.02], [3.8, 3.9, 3.6]);

  // Towering Alpine Summit Backdrop Wall behind the High Sanctuary!
  add('af_mountainside', [-26.0, -2.2, -138.0], [0.0, 0.34, 0.0], [3.8, 4.2, 3.6]);
  add('af_mountainside', [26.0, -2.2, -138.0], [0.0, -0.34, 0.0], [3.8, 4.3, 3.6]);
  add('af_mountainside', [0.0, -2.5, -150.0], [0.0, 0.04, 0.0], [4.4, 4.6, 3.8]);

  // =========================================================================
  // 5. CATHEDRAL GROVE OF 100+ SOLID 3D-NEEDLE ALPINE FIRS, SNAGS & TRAIL BOULDERS!
  // =========================================================================
  const rng = makeRng(20261119);
  // Inner Nave & Outer Mountain Slope Conifer Rows (keeping the central processional corridor |x| > 10.5m open!)
  for (let i = 0; i < 48; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const row = Math.floor(i / 2);
    const z = 22.0 - row * 5.8 + (rng() - 0.5) * 3.4;
    const x = side * (11.8 + rng() * 14.5);
    const sc = 9.5 + rng() * 6.5;
    const yaw = rng() * Math.PI * 2;
    const leanX = (rng() - 0.5) * 0.06;
    const leanZ = (rng() - 0.5) * 0.06;
    add('af_fir_tree_a', [x, -0.15, z], [leanX, yaw, leanZ], [sc * (0.9 + rng() * 0.2), sc * (1.0 + rng() * 0.2), sc * (0.9 + rng() * 0.2)]);
  }
  for (let i = 0; i < 48; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const row = Math.floor(i / 2);
    const z = 19.0 - row * 5.6 + (rng() - 0.5) * 3.6;
    const x = side * (13.0 + rng() * 18.0);
    const sc = 10.0 + rng() * 6.5;
    const yaw = rng() * Math.PI * 2;
    const leanX = (rng() - 0.5) * 0.06;
    const leanZ = (rng() - 0.5) * 0.06;
    add('af_fir_tree_b', [x, -0.15, z], [leanX, yaw, leanZ], [sc * (0.95 + rng() * 0.22), sc * (1.0 + rng() * 0.22), sc * (0.95 + rng() * 0.22)]);
  }

  // Scattered bleached alpine snags, woodland granite boulders & sprawling roots lining the autumn forest floor
  for (let i = 0; i < 18; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (10.5 + rng() * 14.0);
    const z = 14.0 - rng() * 116.0;
    const kind = i % 3;
    if (kind === 0) {
      const sc = 5.0 + rng() * 2.8;
      add('af_weathered_trunk', [x, -0.1, z], [(rng() - 0.5) * 0.14, rng() * Math.PI * 2, (rng() - 0.5) * 0.14], [sc, sc * 1.08, sc]);
    } else if (kind === 1) {
      const sc = 20.0 + rng() * 18.0;
      add('af_granite_rock_02', [x, -0.2, z], [(rng() - 0.5) * 0.2, rng() * Math.PI * 2, (rng() - 0.5) * 0.2], [sc, sc * 0.85, sc]);
    } else {
      const sc = 2.6 + rng() * 1.6;
      add('af_root_cluster_02', [x, -0.05, z], [0.0, rng() * Math.PI * 2, 0.0], [sc, sc * 1.4, sc]);
    }
  }

  const bookmarks: SceneCameraBookmark[] = [
    {
      id: 'amberwood_nave',
      label: '1 · Cathedral Nave',
      eye: [1.8, 3.4, 15.2],
      target: [0.0, 5.6, -20.0],
      fovYDeg: 48,
    },
    {
      id: 'retable_macro',
      label: '2 · Retable Macro',
      eye: [2.8, 6.2, -10.4],
      target: [0.0, 5.8, -20.0],
      fovYDeg: 38,
    },
    {
      id: 'greyhounds_glade',
      label: '3 · Hounds Glade',
      eye: [-0.8, 2.7, 9.0],
      target: [-6.6, 2.4, 2.2],
      fovYDeg: 42,
    },
    {
      id: 'abbey_portal',
      label: '4 · Abbey Portal',
      eye: [0.0, 4.6, -40.5],
      target: [0.0, 5.4, -56.0],
      fovYDeg: 48,
    },
    {
      id: 'high_sanctuary',
      label: '5 · High Sanctuary',
      eye: [3.2, 7.6, -78.0],
      target: [0.0, 9.6, -104.0],
      fovYDeg: 46,
    },
    {
      id: 'alpine_aerial',
      label: '6 · Alpine Vista',
      eye: [28.0, 32.0, -20.0],
      target: [0.0, 8.0, -58.0],
      fovYDeg: 50,
    },
  ];

  return {
    id: 'amberwood_forest',
    title: 'Amberwood Alpine Cathedral (112M+ Tris 3D-Needle Conifers & Granite Abbey)',
    badgeTitle: 'AMBERWOOD ALPINE CATHEDRAL',
    vis0Label: '1 · Alpine Woods',
    subtitle:
      '100% real CC0 solid 3D-needle alpine firs, lichen-granite cliffs & abbey portal + museum laser scans (St. Anna Retable, Pan, Centaur, Townley Greyhounds) · Autumn Leaf Floor · Alpine Sky',
    floorY: 0.0,
    floorDiffUrl: '/assets/af_forest_floor_diff.jpg',
    floorNorUrl: '/assets/af_forest_floor_nor.jpg',
    sunDir: AMBERWOOD_SUN_DIR,
    volumetric: {
      beamColor: [1.38, 1.18, 0.74],
      strength: 0.012,
      maxRayDist: 88.0,
    },
    computeShadowBounds: (eye, target) => ({
      halfExtent: 74.0,
      depthRange: 320.0,
      focus: [
        target[0] * 0.55 + eye[0] * 0.45,
        6.0,
        target[2] * 0.55 + eye[2] * 0.45,
      ],
    }),
    shaderHooks: {
      materialAndEnvWgsl: amberwoodHooksWgsl,
      volumetricDensityWgsl: AMBERWOOD_VOL_DENSITY_WGSL,
    },
    assets,
    instances,
    bookmarks,
    tourKeyframes: AMBERWOOD_TOUR_KEYFRAMES,
  };
}
