import type { Mat4, Vec3 } from './math.ts';

export const SHADOW_MAP_SIZE = 2048;
export const WORLD_LIGHT_UNIFORM_BYTES = 112; // mat4(64) + 3*vec4(48)

// Exact Golden-Hour California Pacific Sunset sun direction (matches baked 1m LiDAR big_sur_shadow_ao.png!)
export const BIG_SUR_SUN_DIR: Vec3 = (() => {
  const x = -0.78, y = 0.30, z = -0.55;
  const l = Math.hypot(x, y, z);
  return [x / l, y / l, z / l] as Vec3;
})();

// Crisp late-afternoon Mediterranean sun direction for Solaris Alpine Island
export const SOLARIS_SUN_DIR: Vec3 = (() => {
  const x = 0.66, y = 0.34, z = -0.67;
  const l = Math.hypot(x, y, z);
  return [x / l, y / l, z / l] as Vec3;
})();

/**
 * Compute a texel-snapped orthographic directional shadow view-projection matrix (WebGPU Z in [0, 1])
 * centered around `focusPos` so live shadows stay razor-sharp & shimmer-free even at 250 km/h!
 */
export function computeSunShadowViewProj(
  focusPos: Vec3,
  sunDir: Vec3,
  halfExtent = 210.0,
  depthRange = 640.0
): Mat4 {
  const lx = sunDir[0], ly = sunDir[1], lz = sunDir[2];
  // Light forward vector points FROM light toward scene (-sunDir)
  const fx = -lx, fy = -ly, fz = -lz;
  // Choose stable world up
  const upX = 0, upY = 1, upZ = 0;
  // Right = normalize(cross(up, -f)) = normalize(cross(up, sunDir))
  let rx = upY * lz - upZ * ly;
  let ry = upZ * lx - upX * lz;
  let rz = upX * ly - upY * lx;
  const rl = Math.hypot(rx, ry, rz) || 1;
  rx /= rl; ry /= rl; rz /= rl;
  // Orthogonal light up = cross(sunDir, right)
  const ux = ly * rz - lz * ry;
  const uy = lz * rx - lx * rz;
  const uz = lx * ry - ly * rx;

  // Snap focus center to exact shadow-map texel grid in light space to eliminate shadow swimming!
  const worldUnitsPerTexel = (halfExtent * 2.0) / SHADOW_MAP_SIZE;
  const cxLS = Math.floor((focusPos[0] * rx + focusPos[1] * ry + focusPos[2] * rz) / worldUnitsPerTexel) * worldUnitsPerTexel;
  const cyLS = Math.floor((focusPos[0] * ux + focusPos[1] * uy + focusPos[2] * uz) / worldUnitsPerTexel) * worldUnitsPerTexel;
  const czLS = focusPos[0] * lx + focusPos[1] * ly + focusPos[2] * lz;

  // Reconstruct snapped world center
  const scx = rx * cxLS + ux * cyLS + lx * czLS;
  const scy = ry * cxLS + uy * cyLS + ly * czLS;
  const scz = rz * cxLS + uz * cyLS + lz * czLS;

  // Place ortho light eye behind focus along +sunDir
  const eyeX = scx + lx * (depthRange * 0.5);
  const eyeY = scy + ly * (depthRange * 0.5);
  const eyeZ = scz + lz * (depthRange * 0.5);

  // View matrix mapping world -> light space (+X=right, +Y=up, +Z=-forward=sunDir)
  const tx = -(rx * eyeX + ry * eyeY + rz * eyeZ);
  const ty = -(ux * eyeX + uy * eyeY + uz * eyeZ);
  const tz = -(lx * eyeX + ly * eyeY + lz * eyeZ);

  // WebGPU ortho projection mapping x in [-h,h] -> [-1,1], y in [-h,h] -> [-1,1], z_view in [-depthRange, 0] -> [0, 1]
  // Since z_view = dot(p - eye, sunDir) is in [-depthRange, 0] (eye is at +depthRange/2 along sunDir):
  //   z_ndc = -z_view / depthRange -> 0 at eye (+depthRange/2), 1 at far (-depthRange/2)!
  const invH = 1.0 / halfExtent;
  const invD = 1.0 / depthRange;

  // Combined M = P * V (column-major)
  const out = new Float32Array(16);
  out[0] = rx * invH;
  out[1] = ux * invH;
  out[2] = -lx * invD;
  out[3] = 0;

  out[4] = ry * invH;
  out[5] = uy * invH;
  out[6] = -ly * invD;
  out[7] = 0;

  out[8] = rz * invH;
  out[9] = uz * invH;
  out[10] = -lz * invD;
  out[11] = 0;

  out[12] = tx * invH;
  out[13] = ty * invH;
  out[14] = -tz * invD;
  out[15] = 1;

  // Keep f unused warning away
  void fx; void fy; void fz;
  return out;
}

async function fetchImageBitmap(url: string): Promise<ImageBitmap> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch texture ${url}: HTTP ${resp.status}`);
  const blob = await resp.blob();
  return createImageBitmap(blob, { colorSpaceConversion: 'none' });
}

/**
 * Create a 4-layer 512x512 RGBA8 2D texture array with a complete crisp mipmap chain (10 levels)
 * using 2D canvas downsampling (fast ~8 ms load, zero shader overhead, 8x anisotropic filtering!).
 */
async function createMipmappedTextureArray(
  device: GPUDevice,
  urls: string[],
  label: string,
  size = 512
): Promise<GPUTexture> {
  const layers = urls.length;
  const mipCount = Math.floor(Math.log2(size)) + 1;
  const tex = device.createTexture({
    label,
    size: { width: size, height: size, depthOrArrayLayers: layers },
    mipLevelCount: mipCount,
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });

  const bitmaps = await Promise.all(urls.map(fetchImageBitmap));
  const canvas = document.createElement('canvas');
  const ctx = canvas.getContext('2d')!;

  for (let layer = 0; layer < layers; layer++) {
    const bmp = bitmaps[layer];
    let w = size;
    let h = size;
    for (let mip = 0; mip < mipCount; mip++) {
      canvas.width = w;
      canvas.height = h;
      ctx.imageSmoothingEnabled = true;
      ctx.imageSmoothingQuality = 'high';
      ctx.clearRect(0, 0, w, h);
      ctx.drawImage(bmp, 0, 0, w, h);
      device.queue.copyExternalImageToTexture(
        { source: canvas },
        { texture: tex, mipLevel: mip, origin: { x: 0, y: 0, z: layer } },
        [w, h, 1]
      );
      w = Math.max(1, w >> 1);
      h = Math.max(1, h >> 1);
    }
    bmp.close();
  }
  return tex;
}

/**
 * Shared Open-World AAA Lighting, Shadows, and Poly Haven PBR Detail Texture System:
 *   - 2048x2048 live PCF directional sun shadow map (Bixby Bridge, Supercar, 4,200 Cypress trees!)
 *   - 1024x1024 ray-marched 1m USGS LiDAR sunset shadow + horizon sky AO + shoreline surf mask
 *   - 4-layer mipmapped Poly Haven CC0 Albedo + Normal texture arrays (asphalt, cliff, chaparral, concrete)
 *   - Shared BindGroupLayout bound identically on terrain, photogrammetry, bridge/car/trees, & ocean!
 */
export class WorldLightingResources {
  readonly device: GPUDevice;
  readonly bindGroupLayout: GPUBindGroupLayout;
  readonly uniformBuf: GPUBuffer;
  private readonly uniformF32 = new Float32Array(WORLD_LIGHT_UNIFORM_BYTES / 4);

  readonly shadowMapTex: GPUTexture;
  readonly shadowMapView: GPUTextureView;
  readonly shadowCmpSampler: GPUSampler;
  readonly clampSampler: GPUSampler;
  readonly detailSampler: GPUSampler;

  private dummyShadowAoTex: GPUTexture;
  private dummyDetailDiffArray: GPUTexture;
  private dummyDetailNorArray: GPUTexture;

  private bigSurShadowAoTex: GPUTexture | null = null;
  private detailDiffArray: GPUTexture | null = null;
  private detailNorArray: GPUTexture | null = null;

  private loadedDetailPack = false;
  private loadedBigSurShadow = false;

  bindGroup!: GPUBindGroup;

  constructor(device: GPUDevice) {
    this.device = device;

    this.uniformBuf = device.createBuffer({
      label: 'vgm-world-light-u',
      size: WORLD_LIGHT_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.shadowMapTex = device.createTexture({
      label: 'vgm-sun-shadow-2k',
      size: { width: SHADOW_MAP_SIZE, height: SHADOW_MAP_SIZE },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    this.shadowMapView = this.shadowMapTex.createView();

    this.shadowCmpSampler = device.createSampler({
      label: 'vgm-shadow-pcf-sampler',
      compare: 'less-equal',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.clampSampler = device.createSampler({
      label: 'vgm-shadow-ao-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.detailSampler = device.createSampler({
      label: 'vgm-pbr-detail-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      mipmapFilter: 'linear',
      maxAnisotropy: 8,
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    // Safe 1x1 fallback textures so bindGroup is valid immediately on startup (even for Studio assets!)
    this.dummyShadowAoTex = device.createTexture({
      label: 'vgm-dummy-shadow-ao',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    device.queue.writeTexture(
      { texture: this.dummyShadowAoTex },
      new Uint8Array([255, 255, 0, 255]),
      { bytesPerRow: 4 },
      { width: 1, height: 1 }
    );

    const makeDummyArray = (label: string, rgba: [number, number, number, number]) => {
      const t = device.createTexture({
        label,
        size: { width: 1, height: 1, depthOrArrayLayers: 4 },
        format: 'rgba8unorm',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      const px = new Uint8Array([
        ...rgba, ...rgba, ...rgba, ...rgba,
      ]);
      for (let z = 0; z < 4; z++) {
        device.queue.writeTexture(
          { texture: t, origin: { x: 0, y: 0, z } },
          px.subarray(z * 4, z * 4 + 4),
          { bytesPerRow: 4 },
          { width: 1, height: 1, depthOrArrayLayers: 1 }
        );
      }
      return t;
    };
    this.dummyDetailDiffArray = makeDummyArray('vgm-dummy-detail-diff', [140, 140, 140, 255]);
    this.dummyDetailNorArray = makeDummyArray('vgm-dummy-detail-nor', [128, 128, 255, 255]);

    this.bindGroupLayout = device.createBindGroupLayout({
      label: 'vgm-world-light-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        {
          binding: 1,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'comparison' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 4,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d-array' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d-array' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });

    this.rebuildBindGroup(false);
    // Clear shadow map once to 1.0 so unrendered shadow reads never fail validation/sampling
    const enc = device.createCommandEncoder();
    const p = enc.beginRenderPass({
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.shadowMapView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });
    p.end();
    device.queue.submit([enc.finish()]);
  }

  async ensureOpenWorldTextures(isBigSur: boolean): Promise<void> {
    const tasks: Promise<void>[] = [];

    if (!this.loadedDetailPack) {
      this.loadedDetailPack = true;
      tasks.push(
        Promise.all([
          createMipmappedTextureArray(
            this.device,
            [
              '/assets/tex_asphalt_diff.jpg',
              '/assets/tex_cliff_diff.jpg',
              '/assets/tex_chaparral_diff.jpg',
              '/assets/tex_concrete_diff.jpg',
            ],
            'vgm-pbr-detail-diff-arr',
            512
          ),
          createMipmappedTextureArray(
            this.device,
            [
              '/assets/tex_asphalt_nor.jpg',
              '/assets/tex_cliff_nor.jpg',
              '/assets/tex_chaparral_nor.jpg',
              '/assets/tex_concrete_nor.jpg',
            ],
            'vgm-pbr-detail-nor-arr',
            512
          ),
        ]).then(([diff, nor]) => {
          this.detailDiffArray = diff;
          this.detailNorArray = nor;
        })
      );
    }

    if (isBigSur && !this.loadedBigSurShadow) {
      this.loadedBigSurShadow = true;
      tasks.push(
        fetchImageBitmap('/assets/big_sur_shadow_ao.png').then((bmp) => {
          this.bigSurShadowAoTex = this.device.createTexture({
            label: 'vgm-big-sur-shadow-ao',
            size: { width: bmp.width, height: bmp.height },
            format: 'rgba8unorm',
            usage:
              GPUTextureUsage.TEXTURE_BINDING |
              GPUTextureUsage.COPY_DST |
              GPUTextureUsage.RENDER_ATTACHMENT,
          });
          this.device.queue.copyExternalImageToTexture(
            { source: bmp },
            { texture: this.bigSurShadowAoTex },
            [bmp.width, bmp.height]
          );
          bmp.close();
        })
      );
    }

    if (tasks.length > 0) {
      await Promise.all(tasks);
    }
    this.rebuildBindGroup(isBigSur);
  }

  rebuildBindGroup(isBigSur: boolean): void {
    const shadowAoTex =
      isBigSur && this.bigSurShadowAoTex ? this.bigSurShadowAoTex : this.dummyShadowAoTex;
    const diffArr = this.detailDiffArray ?? this.dummyDetailDiffArray;
    const norArr = this.detailNorArray ?? this.dummyDetailNorArray;

    this.bindGroup = this.device.createBindGroup({
      label: 'vgm-world-light-bg',
      layout: this.bindGroupLayout,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuf } },
        { binding: 1, resource: this.shadowMapView },
        { binding: 2, resource: this.shadowCmpSampler },
        { binding: 3, resource: shadowAoTex.createView() },
        { binding: 4, resource: this.clampSampler },
        { binding: 5, resource: diffArr.createView({ dimension: '2d-array' }) },
        { binding: 6, resource: norArr.createView({ dimension: '2d-array' }) },
        { binding: 7, resource: this.detailSampler },
      ],
    });
  }

  updateUniforms(
    shadowViewProj: Mat4,
    sunDir: Vec3,
    isBigSur: boolean,
    hdrOutput: boolean,
    hasLiveShadow: boolean,
    timeSec: number,
    shadowHalfExtent = 210.0
  ): void {
    const f = this.uniformF32;
    f.set(shadowViewProj, 0);
    f[16] = sunDir[0];
    f[17] = sunDir[1];
    f[18] = sunDir[2];
    f[19] = isBigSur ? 1.0 : 0.0;
    f[20] = 1.0 / SHADOW_MAP_SIZE;
    f[21] = shadowHalfExtent;
    f[22] = hdrOutput ? 1.0 : 0.0;
    f[23] = hasLiveShadow ? 1.0 : 0.0;
    f[24] = timeSec;
    f[25] = isBigSur ? 1.12 : 1.02;
    f[26] = 0.0;
    f[27] = 0.0;
    this.device.queue.writeBuffer(this.uniformBuf, 0, f);
  }

  destroy(): void {
    this.uniformBuf.destroy();
    this.shadowMapTex.destroy();
    this.dummyShadowAoTex.destroy();
    this.dummyDetailDiffArray.destroy();
    this.dummyDetailNorArray.destroy();
    this.bigSurShadowAoTex?.destroy();
    this.detailDiffArray?.destroy();
    this.detailNorArray?.destroy();
  }
}
