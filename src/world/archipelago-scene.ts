import type {
  SceneCameraBookmark,
  SceneTourKeyframe,
  Vec3,
  VirtualMeshAssetSpec,
  VirtualMeshInstanceSpec,
  VirtualMeshSceneDefinition,
} from '../engine/index.ts';
import archipelagoHooksWgsl from './shaders/archipelago_hooks.wgsl?raw';

const ARCHIPELAGO_VOL_DENSITY_WGSL = `
fn evalVolumetricZoneDensity(wp: vec3<f32>) -> f32 {
  let hDens = exp(-max(wp.y - 0.8, 0.0) * 0.044);
  return hDens * (0.52 + 0.58 * exp(-max(wp.y, 0.0) * 0.075));
}
`;

// Warm golden-coral Aegean late-afternoon sun (~20 deg elevation) from right-side-ahead, sculpting
// Athena, Griffin-Sphinxes & limestone sea-spires without washing out the turquoise sea!
export const ARCHIPELAGO_SUN_DIR: Vec3 = (() => {
  const x = 0.76;
  const y = 0.34;
  const z = -0.554;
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

const ARCHIPELAGO_TOUR_KEYFRAMES: SceneTourKeyframe[] = [
  // 1. Hero Aurelian Bay vista over timber harbor pier & glowing turquoise reef
  { t: 0.0,  eye: [ -2.4,  4.2,   16.5], target: [  0.0,  6.8,  -20.0], fov: 48 },
  // 2. Intimate skim along weathered wooden jetty past Griffin-Sphinx guardian
  { t: 7.0,  eye: [ -6.2,  3.8,    8.5], target: [ -9.2,  3.8,   -4.5], fov: 44 },
  // 3. Dramatic rise up to 2.61M-tri Athena Acropolis portrait in coral sunset light
  { t: 14.0, eye: [  4.8,  9.6,  -10.2], target: [  0.0,  8.8,  -20.0], fov: 38 },
  // 4. Glide past Athena's island into the turquoise Triton Strait
  { t: 21.5, eye: [ -2.2,  6.8,  -29.0], target: [  0.0,  8.4,  -78.0], fov: 50 },
  // 5. Close sweep beside the 2.00M-tri Triton Sea-Herald rising from reef rocks
  { t: 29.0, eye: [ -7.4,  6.2,  -34.0], target: [-15.2,  6.6,  -44.0], fov: 44 },
  // 6. Dive beneath the towering sunlit limestone Natural Sea-Arch
  { t: 37.0, eye: [  5.5,  8.6,  -58.0], target: [  0.0, 10.5, -138.0], fov: 52 },
  // 7. Emerge into the outer sunset lagoon facing the colossal Mercury Beacon Spire
  { t: 45.5, eye: [-14.0, 12.8,  -98.0], target: [  0.0, 15.5, -142.0], fov: 48 },
  // 8. Close arc around the 1.47M-tri outer Mercury sentinel & cliff coastal trees
  { t: 54.0, eye: [ 12.5, 19.0, -116.0], target: [  0.0, 17.2, -142.0], fov: 44 },
  // 9. Soaring Aegean Archipelago panorama over all limestone headlands & turquoise bays
  { t: 63.0, eye: [ 36.0, 36.0,  -54.0], target: [ -2.0,  8.0,  -52.0], fov: 50 },
  // 10. Swoop along eastern golden limestone cliffs back toward the harbor jetty
  { t: 73.0, eye: [ 20.0, 16.0,    2.0], target: [  0.0,  6.5,  -20.0], fov: 48 },
  // 11. Smooth closed-loop settle back to Aurelian Bay hero vista
  { t: 82.0, eye: [ -2.4,  4.2,   16.5], target: [  0.0,  6.8,  -20.0], fov: 48 },
];

/**
 * World 4 — "Aurelian Spire Archipelago":
 *   ~118M+ effective virtualized triangles built 100% from real Poly Haven CC0 coastal limestone
 *   headlands, rock plateaus, monolithic spires, weathered timber harbor pier & windswept coastal trees
 *   + ThreeDScans multi-million-triangle museum laser scans
 *   (Athena 2.61M tris, Triton 2.00M tris, Mercury 1.47M tris, Seated Griffin-Sphinx 500K tris)!
 *   Framed by a coral-gold Aegean sunset sky and translucent aquamarine reef water.
 */
export function buildArchipelagoScene(): VirtualMeshSceneDefinition {
  const assets: VirtualMeshAssetSpec[] = [
    // --- Real Poly Haven CC0 Coastal Limestone Headlands, Reefs, Harbor Pier & Cliff Trees ---
    {
      id: 'sa_coast_line_01',
      diffUrl: '/assets/sa_coast_line_01_diff.jpg',
      norUrl: '/assets/sa_coast_line_01_nor.jpg',
      armUrl: '/assets/sa_coast_line_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [1.04, 0.94, 0.80], // Sun-warmed Aegean cream-ochre limestone!
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_coast_line_02',
      diffUrl: '/assets/sa_coast_line_02_diff.jpg',
      norUrl: '/assets/sa_coast_line_02_nor.jpg',
      armUrl: '/assets/sa_coast_line_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 6,
      albedoTint: [1.02, 0.92, 0.78],
      roughnessScale: 0.90,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_island_plateau',
      diffUrl: '/assets/sa_island_plateau_diff.jpg',
      norUrl: '/assets/sa_island_plateau_nor.jpg',
      armUrl: '/assets/sa_island_plateau_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 7,
      albedoTint: [1.06, 0.96, 0.82],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_spire_rock_01',
      diffUrl: '/assets/sa_spire_rock_01_diff.jpg',
      norUrl: '/assets/sa_spire_rock_01_nor.jpg',
      armUrl: '/assets/sa_spire_rock_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 4,
      albedoTint: [1.02, 0.90, 0.76],
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_reef_rock_01',
      diffUrl: '/assets/sa_reef_rock_01_diff.jpg',
      norUrl: '/assets/sa_reef_rock_01_nor.jpg',
      armUrl: '/assets/sa_reef_rock_01_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.92, 0.84, 0.72],
      roughnessScale: 0.84,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_reef_rock_02',
      diffUrl: '/assets/sa_reef_rock_02_diff.jpg',
      norUrl: '/assets/sa_reef_rock_02_nor.jpg',
      armUrl: '/assets/sa_reef_rock_02_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.90, 0.82, 0.72],
      roughnessScale: 0.84,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_coastal_tree',
      diffUrl: '/assets/sa_coastal_tree_diff.jpg',
      norUrl: '/assets/sa_coastal_tree_nor.jpg',
      armUrl: '/assets/sa_coastal_tree_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 3,
      albedoTint: [0.94, 0.96, 0.82], // Sun-baked olive-sage sculptural cliff trees!
      roughnessScale: 0.88,
      triScale: 0.1,
      materialClass: 0,
    },
    {
      id: 'sa_wood_pier',
      diffUrl: '/assets/sa_wood_pier_diff.jpg',
      norUrl: '/assets/sa_wood_pier_nor.jpg',
      armUrl: '/assets/sa_wood_pier_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 2,
      albedoTint: [0.98, 0.88, 0.76], // Salt-weathered Mediterranean harbor timber!
      roughnessScale: 0.86,
      triScale: 0.1,
      materialClass: 2,
    },
    {
      id: 'sa_beacon_brazier',
      diffUrl: '/assets/sa_beacon_brazier_diff.jpg',
      norUrl: '/assets/sa_beacon_brazier_nor.jpg',
      armUrl: '/assets/sa_beacon_brazier_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 1,
      albedoTint: [1.02, 0.92, 0.80],
      roughnessScale: 0.86,
      triScale: 0.1,
      materialClass: 2,
    },
    {
      id: 'sa_reef_shell',
      diffUrl: '/assets/sa_reef_shell_diff.jpg',
      norUrl: '/assets/sa_reef_shell_nor.jpg',
      armUrl: '/assets/sa_reef_shell_arm.jpg',
      hasUvs: true,
      poolBudgetMB: 1,
      albedoTint: [1.08, 0.98, 0.88], // Nacreous pearl-coral reef shell!
      roughnessScale: 0.42,
      triScale: 0.1,
      materialClass: 2,
    },
    // --- Real ThreeDScans Multi-Million-Triangle Museum Laser Scans (Pentelic Marble & Sea-Bronze!) ---
    {
      id: 'sa_statue_athena',
      diffUrl: '/assets/sa_limestone_diff.jpg',
      norUrl: '/assets/sa_limestone_nor.jpg',
      armUrl: '/assets/sa_spire_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 10,
      albedoTint: [1.08, 1.00, 0.88], // Sun-warmed Pentelic ivory marble!
      roughnessScale: 0.50,
      triScale: 0.42,
      materialClass: 1,
    },
    {
      id: 'sa_statue_triton',
      diffUrl: '/assets/sa_limestone_diff.jpg',
      norUrl: '/assets/sa_limestone_nor.jpg',
      armUrl: '/assets/sa_spire_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 8,
      albedoTint: [0.84, 0.94, 0.88], // Sea-sprayed Aegean patina marble-verdigris!
      roughnessScale: 0.54,
      triScale: 0.40,
      materialClass: 1,
    },
    {
      id: 'sa_statue_sphinx',
      diffUrl: '/assets/sa_limestone_diff.jpg',
      norUrl: '/assets/sa_limestone_nor.jpg',
      armUrl: '/assets/sa_spire_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 5,
      albedoTint: [1.04, 0.90, 0.72], // Warm golden Cycladic travertine limestone!
      roughnessScale: 0.58,
      triScale: 0.46,
      materialClass: 1,
    },
    {
      id: 'sa_statue_mercury',
      diffUrl: '/assets/sa_limestone_diff.jpg',
      norUrl: '/assets/sa_limestone_nor.jpg',
      armUrl: '/assets/sa_spire_rock_01_arm.jpg',
      hasUvs: false,
      poolBudgetMB: 7,
      albedoTint: [0.96, 0.86, 0.70], // Sun-gilded antique harbor bronze-marble!
      roughnessScale: 0.42,
      triScale: 0.44,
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
  // 1. FOREGROUND TIMBER HARBOR JETTY & GRIFFIN-SPHINX SEA-GATE (z = +18 .. -6)
  // =========================================================================
  // Multi-section weathered wooden pier extending into the turquoise cove (pilings submerged cleanly to y=-2.65!)
  add('sa_wood_pier', [0.0, -2.65, 11.2], [0.0, 0.0, 0.0], [1.15, 1.0, 1.0]);
  add('sa_wood_pier', [0.0, -2.65,  7.7], [0.0, 0.0, 0.0], [1.15, 1.0, 1.0]);
  add('sa_wood_pier', [0.0, -2.65,  4.2], [0.0, 0.0, 0.0], [1.15, 1.0, 1.0]);
  add('sa_wood_pier', [0.0, -2.65,  0.7], [0.0, 0.0, 0.0], [1.15, 1.0, 1.0]);
  // Pier end mooring stone reef & ceremonial harbor brazier at the tip of the wooden jetty!
  add('sa_spire_rock_01', [0.0, -1.6, -2.8], [0.0, 0.35, 0.0], [2.4, 1.65, 2.2]);
  add('sa_beacon_brazier', [0.0, 1.25, -2.8], [0.0, 0.4, 0.0], [1.75, 2.0, 1.75]);

  // Twin Seated Griffin-Sphinx Harbor Guardians perched solidly on 360-deg coastal limestone crags!
  add('sa_spire_rock_01', [-9.4, -1.5, -4.5], [0.04, 0.55, -0.04], [3.8, 2.4, 3.6]);
  add('sa_statue_sphinx', [-9.2, 2.00, -4.5], [0.0, 0.52, 0.0], [0.85, 0.85, 0.85]);
  add('sa_coastal_tree', [-12.0, 1.25, -3.2], [0.04, 0.8, -0.08], [3.6, 3.8, 3.6]);

  add('sa_spire_rock_01', [9.6, -1.5, -4.5], [-0.04, -0.65, 0.04], [3.8, 2.4, 3.6]);
  add('sa_statue_sphinx', [9.4, 2.00, -4.5], [0.0, -0.52, 0.0], [0.85, 0.85, 0.85]);
  add('sa_coastal_tree', [12.2, 1.25, -3.4], [-0.04, -1.2, 0.08], [3.8, 4.0, 3.8]);

  // Foreground sculptural reef islets & giant pearl shells framing the harbor corners
  add('sa_spire_rock_01', [-10.8, -1.2, 8.8], [0.05, 1.1, -0.04], [2.8, 1.8, 2.6]);
  add('sa_reef_shell', [-8.8, 1.7, 7.6], [0.08, 0.65, -0.05], [22.0, 22.0, 22.0]);
  add('sa_spire_rock_01', [11.2, -1.2, 8.2], [-0.05, -0.9, 0.04], [3.0, 1.9, 2.8]);
  add('sa_reef_shell', [9.2, 1.8, 7.2], [0.05, -0.85, 0.06], [24.0, 24.0, 24.0]);

  // =========================================================================
  // 2. CENTRAL ACROPOLIS ISLAND (z = -20): 2.61M-TRI ATHENA + 1.09M-TRI ROCK PLATEAU
  // =========================================================================
  // Solid 360-deg submerged rock core + real 1.09M-tri Photogrammetry coastal limestone plateau cap!
  add('sa_spire_rock_01', [0.0, -2.4, -20.2], [0.02, 0.25, -0.02], [8.2, 3.2, 7.2]);
  add('sa_spire_rock_01', [-5.8, -1.6, -16.8], [0.04, 0.75, -0.04], [4.4, 2.2, 4.0]);
  add('sa_spire_rock_01', [5.8, -1.6, -17.0], [-0.04, -0.65, 0.04], [4.4, 2.2, 4.0]);
  add('sa_island_plateau', [0.0, 1.2, -20.0], [0.0, 0.3, 0.0], [2.05, 2.3, 1.95]);
  add('sa_beacon_brazier', [0.0, 2.65, -15.4], [0.0, 0.2, 0.0], [2.0, 2.2, 2.0]);

  // HERO CENTERPIECE: 2.61M-tri Laser-Scanned ATHENA facing straight toward Aurelian Bay!
  add('sa_statue_athena', [0.0, 2.85, -20.0], [0.0, Math.PI, 0.0], [1.08, 1.08, 1.08]);

  // Windswept Mediterranean cliff trees crowning the flanks of Athena's Acropolis Island
  add('sa_coastal_tree', [-6.4, 2.0, -18.5], [0.05, 0.6, -0.08], [4.2, 4.4, 4.2]);
  add('sa_coastal_tree', [6.8, 1.9, -21.2], [-0.04, -1.4, 0.07], [4.5, 4.8, 4.5]);
  add('sa_coastal_tree', [-4.8, 2.3, -24.5], [0.06, 2.2, -0.05], [3.6, 3.8, 3.6]);

  // =========================================================================
  // 3. TRITON STRAIT (z = -40 .. -78): TWIN 2.0M-TRI SEA-HERALDS + NATURAL SEA-ARCH
  // =========================================================================
  // Twin solid coastal sea-stack pedestals holding the 2.00M-tri TRITON Sea-Heralds flanking the channel!
  add('sa_spire_rock_01', [-11.8, -1.6, -42.5], [0.02, 0.6, -0.03], [4.8, 2.6, 4.4]);
  add('sa_island_plateau', [-11.8, 1.3, -42.5], [0.0, 1.1, 0.0], [1.15, 1.5, 1.15]);
  add('sa_statue_triton', [-11.8, 2.35, -42.5], [0.0, 0.55, 0.0], [1.12, 1.12, 1.12]);
  add('sa_coastal_tree', [-15.8, 1.8, -41.0], [0.05, 1.3, -0.06], [4.0, 4.2, 4.0]);

  add('sa_spire_rock_01', [11.8, -1.6, -43.0], [-0.02, -0.7, 0.03], [4.8, 2.6, 4.4]);
  add('sa_island_plateau', [11.8, 1.3, -43.0], [0.0, -0.9, 0.0], [1.15, 1.5, 1.15]);
  add('sa_statue_triton', [11.8, 2.35, -43.0], [0.0, -0.55, 0.0], [1.12, 1.12, 1.12]);
  add('sa_coastal_tree', [15.8, 1.8, -41.5], [-0.05, -1.5, 0.06], [4.0, 4.2, 4.0]);

  // Soaring Natural Limestone Sea-Arch at z = -76 (100% solid 360-deg closed rock monoliths!)
  add('sa_spire_rock_01', [-15.6, -2.0, -76.0], [0.04, 0.25, -0.10], [6.4, 11.2, 5.4]);
  add('sa_spire_rock_01', [15.6, -2.0, -76.0], [-0.04, -0.28, 0.10], [6.4, 11.2, 5.4]);
  add('sa_spire_rock_01', [-9.4, 15.2, -76.0], [0.06, 0.35, -0.22], [7.2, 3.2, 4.8]);
  add('sa_spire_rock_01', [9.4, 15.2, -76.0], [-0.05, -0.40, 0.22], [7.2, 3.2, 4.8]);
  add('sa_spire_rock_01', [0.0, 17.2, -76.0], [0.03, 0.12, 0.02], [8.8, 3.0, 4.6]);
  // Windswept coastal cliff tree & winged Griffin-Sphinx crowning the sunlit limestone sea-arch!
  add('sa_coastal_tree', [-11.5, 19.3, -75.5], [0.04, 0.9, -0.10], [4.8, 5.2, 4.8]);
  add('sa_coastal_tree', [11.8, 19.1, -75.8], [-0.04, -1.1, 0.10], [4.6, 5.0, 4.6]);
  add('sa_statue_sphinx', [0.0, 21.8, -76.0], [0.0, 0.0, 0.0], [1.18, 1.18, 1.18]);

  // =========================================================================
  // 4. OUTER AEGEAN LAGOON & COLOSSAL MERCURY BEACON SPIRE (z = -100 .. -210)
  // =========================================================================
  add('sa_spire_rock_01', [0.0, -2.2, -142.0], [0.0, 0.15, 0.0], [9.2, 6.2, 8.2]);
  add('sa_island_plateau', [0.0, 7.6, -142.0], [0.0, 0.45, 0.0], [2.4, 2.8, 2.2]);
  add('sa_statue_mercury', [0.0, 9.6, -142.0], [0.0, 0.0, 0.0], [1.95, 1.95, 1.95]);
  add('sa_coastal_tree', [-8.8, 8.6, -140.0], [0.05, 0.4, -0.08], [5.4, 5.6, 5.4]);
  add('sa_coastal_tree', [9.0, 8.4, -141.0], [-0.05, -0.9, 0.08], [5.2, 5.5, 5.2]);

  // Flanking outer lagoon sentinel statues (Athena & Mercury silhouettes framing the sunset horizon!)
  add('sa_spire_rock_01', [-28.5, -1.8, -108.0], [0.02, 0.7, 0.0], [6.4, 3.8, 5.8]);
  add('sa_statue_mercury', [-28.5, 5.0, -108.0], [0.0, 0.65, 0.0], [1.35, 1.35, 1.35]);
  add('sa_spire_rock_01', [29.0, -1.8, -110.0], [-0.02, -0.8, 0.0], [6.4, 3.8, 5.8]);
  add('sa_statue_triton', [29.0, 5.0, -110.0], [0.0, -0.65, 0.0], [1.45, 1.45, 1.45]);

  // =========================================================================
  // 5. SWEEPING AEGEAN LIMESTONE HEADLANDS & SEA-SPIRES (z = +20 .. -215)
  // =========================================================================
  // Natural proportional rocky coastal shore capes (ZERO vertical stretching -> zero spiky pebbles!)
  add('sa_coast_line_02', [-36.0, -0.9, -12.0], [0.0, 1.38, 0.02], [1.25, 2.2, 1.40]);
  add('sa_coast_line_01', [-48.0, -1.0, -68.0], [0.0, 1.48, 0.02], [1.22, 2.4, 1.30]);
  add('sa_coast_line_02', [-60.0, -1.0, -135.0], [0.0, 1.28, 0.02], [1.35, 2.5, 1.50]);

  add('sa_coast_line_02', [38.0, -0.9, -14.0], [0.0, -1.42, -0.02], [1.25, 2.2, 1.40]);
  add('sa_coast_line_01', [50.0, -1.0, -72.0], [0.0, -1.48, -0.02], [1.24, 2.4, 1.30]);
  add('sa_coast_line_02', [62.0, -1.0, -138.0], [0.0, -1.26, -0.02], [1.35, 2.5, 1.50]);

  // Soaring sculptural Aegean limestone sea-cliff headlands built from proportionally-scaled closed monoliths!
  add('sa_spire_rock_01', [-42.0, -2.5, -16.0], [0.03, 0.6, -0.04], [14.5, 12.0, 16.0]);
  add('sa_spire_rock_01', [-54.0, -2.5, -66.0], [0.02, 1.2, -0.03], [17.0, 14.5, 18.0]);
  add('sa_spire_rock_01', [-66.0, -2.5, -130.0], [0.02, 0.4, -0.02], [20.0, 16.5, 21.0]);

  add('sa_spire_rock_01', [44.0, -2.5, -18.0], [-0.03, -0.7, 0.04], [14.5, 12.5, 16.0]);
  add('sa_spire_rock_01', [56.0, -2.5, -70.0], [-0.02, -1.3, 0.03], [17.5, 15.0, 18.5]);
  add('sa_spire_rock_01', [68.0, -2.5, -134.0], [-0.02, -0.5, 0.02], [20.5, 17.0, 21.5]);

  // Distant sunlit Aegean island mountain chain on the coral-sunset horizon
  add('sa_spire_rock_01', [-52.0, -3.0, -196.0], [0.02, 0.36, 0.0], [26.0, 17.5, 22.0]);
  add('sa_spire_rock_01', [54.0, -3.0, -198.0], [-0.02, -0.40, 0.0], [26.0, 18.0, 22.0]);
  add('sa_spire_rock_01', [0.0, -3.2, -224.0], [0.01, 0.06, 0.0], [30.0, 16.0, 24.0]);

  // Dramatic limestone sea-spires & reef islets scattered across the bay (with coastal cliff trees!)
  const rng = makeRng(20261204);
  const spireSpecs: Array<[number, number, number]> = [
    [-23, -58, 7.2], [24, -60, 7.6], [-34, -90, 8.8], [35, -88, 8.5],
    [-20, -124, 8.2], [22, -126, 8.8], [-44, -150, 10.4], [46, -152, 10.8],
    [-24, 4, 6.2], [26, 6, 6.5], [-34, -34, 7.8], [36, -36, 7.5],
  ];
  for (let i = 0; i < spireSpecs.length; i++) {
    const [sx, sz, sy] = spireSpecs[i];
    const yaw = rng() * Math.PI * 2;
    const tx = (rng() - 0.5) * 0.09;
    const tz = (rng() - 0.5) * 0.09;
    const rx = sy * (0.48 + rng() * 0.16);
    const rz = sy * (0.44 + rng() * 0.16);
    add('sa_spire_rock_01', [sx, -1.4, sz], [tx, yaw, tz], [rx, sy, rz]);
    if (i % 2 === 0) {
      add(
        'sa_coastal_tree',
        [sx + (rng() - 0.5) * 1.4, sy * 1.82 - 1.5, sz + (rng() - 0.5) * 1.4],
        [0.04, rng() * Math.PI * 2, (rng() - 0.5) * 0.14],
        [3.6 + rng() * 1.4, 3.8 + rng() * 1.6, 3.6 + rng() * 1.4]
      );
    }
  }

  // Scattered turquoise reef skerries kissing the waterline
  for (let i = 0; i < 28; i++) {
    const side = i % 2 === 0 ? -1 : 1;
    const x = side * (11.5 + rng() * 26.0);
    const z = 14.0 - rng() * 160.0;
    const isTall = i % 3 === 0;
    if (isTall) {
      const sc = 14.0 + rng() * 14.0;
      add('sa_reef_rock_01', [x, -0.6, z], [(rng() - 0.5) * 0.25, rng() * Math.PI * 2, (rng() - 0.5) * 0.25], [sc, sc * 0.9, sc]);
    } else {
      const sc = 24.0 + rng() * 22.0;
      add('sa_reef_rock_02', [x, -0.35, z], [(rng() - 0.5) * 0.18, rng() * Math.PI * 2, (rng() - 0.5) * 0.18], [sc, sc * 0.85, sc]);
    }
  }

  const bookmarks: SceneCameraBookmark[] = [
    {
      id: 'archipelago_harbor',
      label: '1 · Aurelian Bay',
      eye: [-2.4, 4.2, 16.5],
      target: [0.0, 6.8, -20.0],
      fovYDeg: 48,
    },
    {
      id: 'athena_macro',
      label: '2 · Athena Macro',
      eye: [4.0, 10.2, -9.2],
      target: [0.0, 9.6, -20.0],
      fovYDeg: 38,
    },
    {
      id: 'triton_strait',
      label: '3 · Triton Strait',
      eye: [0.0, 6.4, -26.5],
      target: [0.0, 7.8, -76.0],
      fovYDeg: 50,
    },
    {
      id: 'sphinx_pier',
      label: '4 · Sphinx Jetty',
      eye: [-1.8, 4.2, 7.6],
      target: [-9.2, 4.0, -4.5],
      fovYDeg: 44,
    },
    {
      id: 'mercury_arch',
      label: '5 · Mercury Arch',
      eye: [2.4, 5.6, -54.5],
      target: [0.0, 14.5, -142.0],
      fovYDeg: 48,
    },
    {
      id: 'aegean_aerial',
      label: '6 · Aegean Vista',
      eye: [36.0, 36.0, -54.0],
      target: [0.0, 8.0, -64.0],
      fovYDeg: 50,
    },
  ];

  return {
    id: 'spire_archipelago',
    title: 'Aurelian Spire Archipelago (118M+ Tris Aegean Sea-Spires & Sunset)',
    badgeTitle: 'AURELIAN SPIRE ARCHIPELAGO',
    vis0Label: '1 · Aegean Bay',
    subtitle:
      '100% real CC0 coastal limestone headlands, timber pier & cliff trees + museum laser scans (Athena, Triton, Griffin-Sphinx, Mercury) · Coral Sunset · Turquoise Reef Ocean',
    floorY: 0.0,
    floorDiffUrl: '/assets/sa_shore_diff.jpg',
    floorNorUrl: '/assets/sa_shore_nor.jpg',
    sunDir: ARCHIPELAGO_SUN_DIR,
    volumetric: {
      beamColor: [1.45, 0.92, 0.56],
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
      materialAndEnvWgsl: archipelagoHooksWgsl,
      volumetricDensityWgsl: ARCHIPELAGO_VOL_DENSITY_WGSL,
      proceduralFloor: true,
    },
    assets,
    instances,
    bookmarks,
    tourKeyframes: ARCHIPELAGO_TOUR_KEYFRAMES,
  };
}
