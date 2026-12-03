// Exact Power-of-Two Conservative Max-Depth Hierarchical-Z Pyramid Builder (WebGPU [0, 1] depth)
// Mip 0 conservatively covers the exact full-res depth footprint of each PoT texel;
// all subsequent mips are exact 2x2 power-of-two reductions with zero UV drift.

struct HizParams {
  srcWidth: u32,
  srcHeight: u32,
  dstWidth: u32,
  dstHeight: u32,
};

@group(0) @binding(0) var<uniform> params: HizParams;
@group(0) @binding(1) var srcDepthTex: texture_depth_2d;
@group(0) @binding(2) var dstMipTex: texture_storage_2d<r32float, write>;
@group(0) @binding(3) var srcMipTex: texture_2d<f32>;

@compute @workgroup_size(8, 8)
fn build_mip0(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  // Exact inclusive source pixel footprint covering UV [x/dstW, (x+1)/dstW] x [y/dstH, (y+1)/dstH]
  let sx0 = (gid.x * params.srcWidth) / params.dstWidth;
  let sy0 = (gid.y * params.srcHeight) / params.dstHeight;
  let sx1 = min(params.srcWidth - 1u, ((gid.x + 1u) * params.srcWidth + params.dstWidth - 1u) / params.dstWidth - 1u);
  let sy1 = min(params.srcHeight - 1u, ((gid.y + 1u) * params.srcHeight + params.dstHeight - 1u) / params.dstHeight - 1u);

  var d = 0.0;
  for (var sy = sy0; sy <= sy1; sy = sy + 1u) {
    for (var sx = sx0; sx <= sx1; sx = sx + 1u) {
      d = max(d, textureLoad(srcDepthTex, vec2<i32>(i32(sx), i32(sy)), 0));
    }
  }

  textureStore(dstMipTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 0.0));
}

@compute @workgroup_size(8, 8)
fn reduce_mip(@builtin(global_invocation_id) gid: vec3<u32>) {
  if (gid.x >= params.dstWidth || gid.y >= params.dstHeight) {
    return;
  }

  let sx0 = min(gid.x * 2u, params.srcWidth - 1u);
  let sy0 = min(gid.y * 2u, params.srcHeight - 1u);
  let sx1 = min(sx0 + 1u, params.srcWidth - 1u);
  let sy1 = min(sy0 + 1u, params.srcHeight - 1u);

  var d = textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy0)), 0).r;
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx1), i32(sy0)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx0), i32(sy1)), 0).r);
  d = max(d, textureLoad(srcMipTex, vec2<i32>(i32(sx1), i32(sy1)), 0).r);

  textureStore(dstMipTex, vec2<i32>(i32(gid.x), i32(gid.y)), vec4<f32>(d, 0.0, 0.0, 0.0));
}
