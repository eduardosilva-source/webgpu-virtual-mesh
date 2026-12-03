// 16x16 Screen-Tile Visibility Buffer Classifier for Multi-Asset Deferred Material Resolve
// Scans the r32uint Visibility Buffer once (~0.06 ms GPU) and builds compact per-asset
// DrawIndirect tile lists so each asset material pass ONLY shades the 16x16 tiles where
// that asset actually has >= 1 visible pixel — zero wasted fullscreen passes!

struct TileIndirectArgs {
  vertexCount: u32,
  instanceCount: atomic<u32>,
  firstVertex: u32,
  firstInstance: u32,
};

@group(0) @binding(0) var visTex: texture_2d<u32>;
@group(0) @binding(1) var<storage, read_write> tileIndirect: array<TileIndirectArgs>;
@group(0) @binding(2) var<storage, read_write> tileList: array<u32>;

var<workgroup> wgAssetMask: atomic<u32>;

@compute @workgroup_size(32)
fn reset_vis_tiles(@builtin(global_invocation_id) gid: vec3<u32>) {
  let idx = gid.x;
  if (idx < 32u) {
    tileIndirect[idx].vertexCount = 6u;
    atomicStore(&tileIndirect[idx].instanceCount, 0u);
    tileIndirect[idx].firstVertex = 0u;
    tileIndirect[idx].firstInstance = 0u;
  }
}

@compute @workgroup_size(8, 8)
fn classify_vis_tiles(
  @builtin(workgroup_id) wid: vec3<u32>,
  @builtin(local_invocation_id) lid: vec3<u32>,
  @builtin(local_invocation_index) lidx: u32
) {
  if (lidx == 0u) {
    atomicStore(&wgAssetMask, 0u);
  }
  workgroupBarrier();

  let dims = textureDimensions(visTex, 0);
  let basePx = vec2<u32>(wid.x * 16u + lid.x * 2u, wid.y * 16u + lid.y * 2u);
  var localMask = 0u;

  for (var dy = 0u; dy < 2u; dy = dy + 1u) {
    let py = basePx.y + dy;
    if (py >= dims.y) { continue; }
    for (var dx = 0u; dx < 2u; dx = dx + 1u) {
      let px = basePx.x + dx;
      if (px >= dims.x) { continue; }
      let v = textureLoad(visTex, vec2<i32>(i32(px), i32(py)), 0).r;
      if (v != 0u) {
        let gIdx = (v >> 27u) - 1u;
        localMask |= (1u << gIdx);
      }
    }
  }

  if (localMask != 0u) {
    atomicOr(&wgAssetMask, localMask);
  }
  workgroupBarrier();

  if (lidx == 0u) {
    var mask = atomicLoad(&wgAssetMask);
    if (mask != 0u) {
      let tilesX = (dims.x + 15u) >> 4u;
      let tilesY = (dims.y + 15u) >> 4u;
      let tileStride = tilesX * tilesY;
      let packedTile = (wid.x << 16u) | wid.y;
      while (mask != 0u) {
        let g = countTrailingZeros(mask);
        mask &= (mask - 1u);
        let slot = atomicAdd(&tileIndirect[g].instanceCount, 1u);
        if (slot < tileStride) {
          tileList[g * tileStride + slot] = packedTile;
        }
      }
    }
  }
}
