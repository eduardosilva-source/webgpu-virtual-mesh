import postprocessWgsl from './shaders/postprocess.wgsl?raw';

interface PostTargets {
  width: number;
  height: number;
  halfW: number;
  halfH: number;
  qtrW: number;
  qtrH: number;
  hdrTex: GPUTexture;
  hdrView: GPUTextureView;
  bloomHalfTex: GPUTexture;
  bloomHalfView: GPUTextureView;
  bloomQtrATex: GPUTexture;
  bloomQtrAView: GPUTextureView;
  bloomQtrBTex: GPUTexture;
  bloomQtrBView: GPUTextureView;
  extractBG: GPUBindGroup;
  blurHBG: GPUBindGroup;
  blurVBG: GPUBindGroup;
  compositeBG: GPUBindGroup;
}

/**
 * Lightweight 4-pass HDR Bloom & Cinematic Filmic ACES Post-Process Renderer (~0.15 ms GPU).
 */
export class HdrPostProcessor {
  private readonly device: GPUDevice;
  private readonly bgl: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;
  private readonly extractPipe: GPURenderPipeline;
  private readonly blurPipe: GPURenderPipeline;
  private readonly compositePipe: GPURenderPipeline;

  private readonly extractU: GPUBuffer;
  private readonly blurHU: GPUBuffer;
  private readonly blurVU: GPUBuffer;
  private readonly compositeU: GPUBuffer;
  private readonly paramF32 = new Float32Array(8);

  private targets: PostTargets | null = null;

  constructor(device: GPUDevice, canvasFormat: GPUTextureFormat) {
    this.device = device;
    const module = device.createShaderModule({
      label: 'vgm-postprocess-shader',
      code: postprocessWgsl,
    });

    this.sampler = device.createSampler({
      label: 'vgm-post-lin-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });

    this.bgl = device.createBindGroupLayout({
      label: 'vgm-post-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 2, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 3, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const layout = device.createPipelineLayout({ bindGroupLayouts: [this.bgl] });

    this.extractPipe = device.createRenderPipeline({
      label: 'vgm-bloom-extract',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_bloom_extract', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.blurPipe = device.createRenderPipeline({
      label: 'vgm-bloom-blur',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_bloom_blur', targets: [{ format: 'rgba16float' }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });
    this.compositePipe = device.createRenderPipeline({
      label: 'vgm-tonemap-composite',
      layout,
      vertex: { module, entryPoint: 'vs_full' },
      fragment: { module, entryPoint: 'fs_tonemap_composite', targets: [{ format: canvasFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
    });

    const mkU = (label: string) =>
      device.createBuffer({ label, size: 32, usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST });
    this.extractU = mkU('vgm-post-extract-u');
    this.blurHU = mkU('vgm-post-blurh-u');
    this.blurVU = mkU('vgm-post-blurv-u');
    this.compositeU = mkU('vgm-post-comp-u');
  }

  ensureHdrTarget(width: number, height: number): GPUTextureView {
    if (this.targets && this.targets.width === width && this.targets.height === height) {
      return this.targets.hdrView;
    }
    this.destroyTargets();

    const halfW = Math.max(1, Math.ceil(width / 2));
    const halfH = Math.max(1, Math.ceil(height / 2));
    const qtrW = Math.max(1, Math.ceil(width / 4));
    const qtrH = Math.max(1, Math.ceil(height / 4));

    const mkTex = (label: string, w: number, h: number) =>
      this.device.createTexture({
        label,
        size: { width: w, height: h },
        format: 'rgba16float',
        usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
      });

    const hdrTex = mkTex('vgm-hdr-color', width, height);
    const bloomHalfTex = mkTex('vgm-bloom-half', halfW, halfH);
    const bloomQtrATex = mkTex('vgm-bloom-qtr-a', qtrW, qtrH);
    const bloomQtrBTex = mkTex('vgm-bloom-qtr-b', qtrW, qtrH);

    const hdrView = hdrTex.createView();
    const bloomHalfView = bloomHalfTex.createView();
    const bloomQtrAView = bloomQtrATex.createView();
    const bloomQtrBView = bloomQtrBTex.createView();

    const mkBG = (label: string, uBuf: GPUBuffer, texA: GPUTextureView, texB: GPUTextureView) =>
      this.device.createBindGroup({
        label,
        layout: this.bgl,
        entries: [
          { binding: 0, resource: { buffer: uBuf } },
          { binding: 1, resource: texA },
          { binding: 2, resource: texB },
          { binding: 3, resource: this.sampler },
        ],
      });

    this.targets = {
      width,
      height,
      halfW,
      halfH,
      qtrW,
      qtrH,
      hdrTex,
      hdrView,
      bloomHalfTex,
      bloomHalfView,
      bloomQtrATex,
      bloomQtrAView,
      bloomQtrBTex,
      bloomQtrBView,
      extractBG: mkBG('vgm-post-ext-bg', this.extractU, hdrView, hdrView),
      blurHBG: mkBG('vgm-post-bh-bg', this.blurHU, bloomHalfView, bloomHalfView),
      blurVBG: mkBG('vgm-post-bv-bg', this.blurVU, bloomQtrAView, bloomQtrAView),
      compositeBG: mkBG('vgm-post-comp-bg', this.compositeU, hdrView, bloomQtrBView),
    };

    return hdrView;
  }

  encodePostProcess(
    encoder: GPUCommandEncoder,
    outputCanvasView: GPUTextureView,
    visMode: number,
    exposure = 1.08,
    bloomIntensity = 0.24,
    querySet: GPUQuerySet | null = null,
    tsBeginIdx = -1,
    tsEndIdx = -1
  ): void {
    const t = this.targets;
    if (!t) return;
    const recordTs = querySet !== null && tsBeginIdx >= 0 && tsEndIdx >= 0;

    const writeU = (buf: GPUBuffer, ix: number, iy: number, thresh: number, inten: number, exp: number, vis: number, dx: number, dy: number) => {
      this.paramF32[0] = ix;
      this.paramF32[1] = iy;
      this.paramF32[2] = thresh;
      this.paramF32[3] = inten;
      this.paramF32[4] = exp;
      this.paramF32[5] = vis;
      this.paramF32[6] = dx;
      this.paramF32[7] = dy;
      this.device.queue.writeBuffer(buf, 0, this.paramF32);
    };

    if (visMode === 0) {
      writeU(this.extractU, 1 / t.width, 1 / t.height, 1.05, bloomIntensity, exposure, 0, 0, 0);
      writeU(this.blurHU, 1 / t.halfW, 1 / t.halfH, 1.05, bloomIntensity, exposure, 0, 1.0, 0.0);
      writeU(this.blurVU, 1 / t.qtrW, 1 / t.qtrH, 1.05, bloomIntensity, exposure, 0, 0.0, 1.0);

      // Pass 1: HDR bright-pass extract -> half-res
      const p1 = encoder.beginRenderPass({
        label: 'vgm-bloom-extract-pass',
        colorAttachments: [{ view: t.bloomHalfView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
        ...(recordTs
          ? { timestampWrites: { querySet: querySet!, beginningOfPassWriteIndex: tsBeginIdx } }
          : {}),
      });
      p1.setPipeline(this.extractPipe);
      p1.setBindGroup(0, t.extractBG);
      p1.draw(3);
      p1.end();

      // Pass 2: Horizontal wide Gaussian blur -> quarter-res A
      const p2 = encoder.beginRenderPass({
        label: 'vgm-bloom-blurh-pass',
        colorAttachments: [{ view: t.bloomQtrAView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      p2.setPipeline(this.blurPipe);
      p2.setBindGroup(0, t.blurHBG);
      p2.draw(3);
      p2.end();

      // Pass 3: Vertical wide Gaussian blur -> quarter-res B
      const p3 = encoder.beginRenderPass({
        label: 'vgm-bloom-blurv-pass',
        colorAttachments: [{ view: t.bloomQtrBView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      });
      p3.setPipeline(this.blurPipe);
      p3.setBindGroup(0, t.blurVBG);
      p3.draw(3);
      p3.end();
    }

    writeU(this.compositeU, 1 / t.width, 1 / t.height, 1.05, bloomIntensity, exposure, visMode > 0 ? 1.0 : 0.0, 0, 0);

    // Pass 4: Composite + Filmic ACES Tone Map -> Canvas!
    const p4 = encoder.beginRenderPass({
      label: 'vgm-tonemap-composite-pass',
      colorAttachments: [{ view: outputCanvasView, loadOp: 'clear', storeOp: 'store', clearValue: { r: 0, g: 0, b: 0, a: 1 } }],
      ...(recordTs
        ? {
            timestampWrites:
              visMode === 0
                ? { querySet: querySet!, endOfPassWriteIndex: tsEndIdx }
                : {
                    querySet: querySet!,
                    beginningOfPassWriteIndex: tsBeginIdx,
                    endOfPassWriteIndex: tsEndIdx,
                  },
          }
        : {}),
    });
    p4.setPipeline(this.compositePipe);
    p4.setBindGroup(0, t.compositeBG);
    p4.draw(3);
    p4.end();
  }

  private destroyTargets(): void {
    if (!this.targets) return;
    this.targets.hdrTex.destroy();
    this.targets.bloomHalfTex.destroy();
    this.targets.bloomQtrATex.destroy();
    this.targets.bloomQtrBTex.destroy();
    this.targets = null;
  }

  destroy(): void {
    this.destroyTargets();
    this.extractU.destroy();
    this.blurHU.destroy();
    this.blurVU.destroy();
    this.compositeU.destroy();
  }
}
