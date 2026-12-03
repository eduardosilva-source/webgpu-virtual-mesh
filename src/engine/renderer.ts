import cullSelectWgsl from './shaders/cull_select.wgsl?raw';
import hizBuildWgsl from './shaders/hiz_build.wgsl?raw';
import renderMeshWgsl from './shaders/render_mesh.wgsl?raw';

import { GpuFeedbackRing, type GpuFrameStats } from './feedback.ts';
import { GpuPagePool } from './gpu-pool.ts';
import { OrbitCamera, type CameraPose } from './math.ts';
import {
  StreamingManager,
  type NetworkSimulationConfig,
  type StreamingStats,
  type TransportMode,
} from './streaming-manager.ts';
import {
  parseVgmMetaPrefix,
  VGM_FLAG_BIG_SUR_WORLD,
  VGM_FLAG_SOLARIS_WORLD,
  type VgmMetadata,
} from './vgm-format.ts';
import { VirtualizedPropLayer } from './instanced-vgm.ts';
import { CanyonSanctumRenderer, type FreeFlyInputs } from './canyon-renderer.ts';
import { HdrPostProcessor } from './postprocess.ts';
import {
  BIG_SUR_SUN_DIR,
  computeSunShadowViewProj,
  SOLARIS_SUN_DIR,
  WorldLightingResources,
} from './world-lighting.ts';
import {
  HypercarController,
  type DriveInputs,
  type WorldCameraMode,
} from '../world/car.ts';
import { getSolarisTrack, loadBigSurTrack, type SolarisTrack } from '../world/track.ts';
import { WorldCompanionsRenderer } from '../world/world-companions.ts';

export type VisMode =
  | 0 // Lit Studio PBR
  | 1 // Micro-LOD Clusters
  | 2 // LOD Depth Heatmap
  | 3 // Analytical Wireframe & Density
  | 4 // Streaming & Residency Pulse
  | 5; // World Normals

export interface EngineSettings {
  errorThresholdPx: number;
  memoryBudgetMB: number;
  visMode: VisMode;
  enableFrustumCulling: boolean;
  enableBackfaceCulling: boolean;
  enableOcclusionCulling: boolean;
  enablePrefetchFrustum: boolean;
  freezeLodCamera: boolean;
  transportMode: TransportMode;
  netSim: NetworkSimulationConfig;
}

export interface GpuTimingStats {
  supported: boolean;
  cullMs: number;
  hizMs: number;
  renderMs: number;
  totalGpuMs: number;
}

export interface TelemetrySnapshot {
  assetId: string;
  sourceTriangles: number;
  totalDagClusters: number;
  totalPages: number;
  maxLodLevel: number;
  frameIndex: number;
  fps: number;
  frameTimeMs: number;
  cpuEncodeMs: number;
  cpuToGpuBytesThisFrame: number;
  steadyStateBytesPerFrame: number;
  drawCalls: number;
  computeDispatches: number;
  gpuStats: GpuFrameStats;
  gpuTiming: GpuTimingStats;
  pool: ReturnType<GpuPagePool['getStats']>;
  streaming: StreamingStats;
  validationErrorCount: number;
  adapterVendor: string;
  adapterArch: string;
}

const UNIFORM_BUFFER_SIZE = 656; // 164 floats (exact 16-byte multiple; includes invViewProj for 3D sky)

interface HizPyramidResources {
  width: number; // full-res depth width
  height: number; // full-res depth height
  hizW0: number;
  hizH0: number;
  mipCount: number;
  depthTex: GPUTexture;
  depthView: GPUTextureView;
  hizTex: GPUTexture;
  hizFullView: GPUTextureView;
  mipParamBuffers: GPUBuffer[];
  mip0BindGroup: GPUBindGroup;
  reduceBindGroups: GPUBindGroup[];
  mipSizes: Array<{ w: number; h: number }>;
}

export class VirtualMeshRenderer {
  readonly canvas: HTMLCanvasElement;
  readonly camera = new OrbitCamera();

  device!: GPUDevice;
  context!: GPUCanvasContext;
  canvasFormat!: GPUTextureFormat;
  hasTimestampQuery = false;
  adapterVendor = 'unknown';
  adapterArch = 'unknown';

  settings: EngineSettings = {
    errorThresholdPx: 1.0,
    memoryBudgetMB: 24,
    visMode: 0,
    enableFrustumCulling: true,
    enableBackfaceCulling: true,
    enableOcclusionCulling: true,
    enablePrefetchFrustum: true,
    freezeLodCamera: false,
    transportMode: 'coalesced',
    netSim: { delayMs: 0, kbps: 0 },
  };

  meta: VgmMetadata | null = null;
  pool: GpuPagePool | null = null;
  streaming: StreamingManager | null = null;
  feedback: GpuFeedbackRing | null = null;

  // Core persistent GPU resources
  private uniformBuffer!: GPUBuffer;
  private uniformArrayBuf = new ArrayBuffer(UNIFORM_BUFFER_SIZE);
  private uniformF32 = new Float32Array(this.uniformArrayBuf);
  private uniformU32 = new Uint32Array(this.uniformArrayBuf);

  private clusterMetaBuffer: GPUBuffer | null = null;
  private visibleClustersBuffer: GPUBuffer | null = null;
  private occludedCandidatesBuffer: GPUBuffer | null = null;

  // Single 96-byte packed ControlBlock buffer:
  //   0..15:  Phase 1 DrawIndirectArgs
  //  16..31:  Phase 2 DrawIndirectArgs
  //  32..47:  Phase 2 DispatchIndirectArgs + occludedCount
  //  48..79:  FrameStats (32 bytes)
  private controlBuffer!: GPUBuffer;
  private phase2DispatchBuffer!: GPUBuffer; // 16-byte INDIRECT|COPY_DST mirror (avoids same-scope Indirect+Storage hazard)
  private pageRequestBuffer: GPUBuffer | null = null;
  private pageLastUsedBuffer: GPUBuffer | null = null;

  // Compute & Render Pipelines
  private resetPipeline!: GPUComputePipeline;
  private cullPhase1Pipeline!: GPUComputePipeline;
  private preparePhase2Pipeline!: GPUComputePipeline;
  private cullPhase2Pipeline!: GPUComputePipeline;
  private hizMip0Pipeline!: GPUComputePipeline;
  private hizReducePipeline!: GPUComputePipeline;

  private renderPipelineCanvas!: GPURenderPipeline;
  private skyPipelineCanvas!: GPURenderPipeline;
  private renderPipelineHdr!: GPURenderPipeline;
  private skyPipelineHdr!: GPURenderPipeline;
  private renderPipelineRgba8!: GPURenderPipeline;
  private skyPipelineRgba8!: GPURenderPipeline;

  private worldLighting!: WorldLightingResources;
  private postProcessor!: HdrPostProcessor;

  private computeBGL0!: GPUBindGroupLayout;
  private computeBGL1!: GPUBindGroupLayout;
  private hizMip0BGL!: GPUBindGroupLayout;
  private hizReduceBGL!: GPUBindGroupLayout;
  private renderBGL!: GPUBindGroupLayout;

  private computeBG0: GPUBindGroup | null = null;
  private computeBG1: GPUBindGroup | null = null;
  private renderBG: GPUBindGroup | null = null;

  // Depth + Hi-Z pyramid (recreated only on viewport resize)
  private hizRes: HizPyramidResources | null = null;
  private prevHizValid = false;
  private prevCullView = new Float32Array(16);
  private prevCullProj = new Float32Array(16);

  // Optional GPU timestamp query ring (8 timestamps: 0-1 p1 cull, 2-3 p1 draw, 4-5 hiz+p2 cull, 6-7 p2 draw+hiz)
  private querySet: GPUQuerySet | null = null;
  private queryResolveBuf: GPUBuffer | null = null;
  private queryReadSlots: Array<{ buf: GPUBuffer; busy: boolean }> = [];
  private nextQuerySlot = 0;
  private gpuTiming: GpuTimingStats = { supported: false, cullMs: 0, hizMs: 0, renderMs: 0, totalGpuMs: 0 };

  // Frozen LOD camera state (for Inspect Frustum / Freeze LOD mode)
  private frozenCullViewProj = new Float32Array(16);
  private frozenCullView = new Float32Array(16);
  private frozenCullProj = new Float32Array(16);
  private frozenFrustumPlanes = new Float32Array(24);
  private frozenCullEye: [number, number, number] = [0, 0, 8];
  private frozenProjScale = 800;

  // Timing & telemetry counters
  private frameIndex = 0;
  private startTimeSec = performance.now() * 0.001;
  private lastFrameTimestamp = performance.now();
  private smoothFps = 60;
  private smoothFrameMs = 16.6;
  private smoothCpuMs = 0.2;
  private lastCpuToGpuBytes = UNIFORM_BUFFER_SIZE;
  private steadyStateBytesWindow: number[] = [];
  private cameraMovingFrames = 10;
  readonly validationErrors: string[] = [];

  // Dedicated full-fidelity reference pool (allocated ONLY when explicitly requested!)
  private referencePool: GpuPagePool | null = null;
  private referenceComputeBG0: GPUBindGroup | null = null;
  private referenceRenderBG: GPUBindGroup | null = null;

  // Open-World resources (Big Sur 1m LiDAR + 4K ortho + CC0 Photogrammetry OR Solaris Hydraulic Erosion)
  isOpenWorld = false;
  isBigSur = false;
  isCanyonSanctum = false;
  canyon: CanyonSanctumRenderer | null = null;
  worldCameraMode: WorldCameraMode = 'chase';
  car: HypercarController | null = null;
  private freeFlyInputs: FreeFlyInputs = {
    fwd: false,
    back: false,
    left: false,
    right: false,
    up: false,
    down: false,
    fast: false,
  };
  private activeTrack: SolarisTrack | null = null;
  private activeTrackKind: 'none' | 'solaris' | 'bigsur' = 'none';
  private worldCompanions: WorldCompanionsRenderer | null = null;
  private propLayer: VirtualizedPropLayer | null = null;
  private roadSdfSampler!: GPUSampler;
  private orthoSampler!: GPUSampler;
  private dummySdfTex!: GPUTexture;
  private dummySdfView!: GPUTextureView;
  private dummyOrthoTex!: GPUTexture;
  private dummyOrthoView!: GPUTextureView;
  private activeSdfTex: GPUTexture | null = null;
  private activeSdfView: GPUTextureView | null = null;
  private bigSurOrthoTex: GPUTexture | null = null;
  private bigSurOrthoView: GPUTextureView | null = null;
  private driveInputs: DriveInputs = {
    throttle: false,
    brake: false,
    left: false,
    right: false,
    boost: false,
    drift: false,
  };

  constructor(canvas: HTMLCanvasElement) {
    this.canvas = canvas;
  }

  async init(): Promise<void> {
    if (!navigator.gpu) {
      throw new Error('WebGPU is not available in this browser.');
    }
    const adapter = await navigator.gpu.requestAdapter({ powerPreference: 'high-performance' });
    if (!adapter) {
      throw new Error('Failed to acquire a WebGPU adapter.');
    }

    if (adapter.info) {
      this.adapterVendor = adapter.info.vendor || 'unknown';
      this.adapterArch = adapter.info.architecture || 'unknown';
    }

    const requiredFeatures: GPUFeatureName[] = [];
    if (adapter.features.has('timestamp-query')) {
      requiredFeatures.push('timestamp-query');
      this.hasTimestampQuery = true;
    }

    const requiredLimits: Record<string, number> = {
      maxStorageBufferBindingSize: Math.min(
        adapter.limits.maxStorageBufferBindingSize,
        512 * 1024 * 1024
      ),
      maxBufferSize: Math.min(adapter.limits.maxBufferSize, 512 * 1024 * 1024),
    };

    this.device = await adapter.requestDevice({
      requiredFeatures,
      requiredLimits,
    });

    this.device.addEventListener('uncapturederror', (ev) => {
      const msg = (ev as GPUUncapturedErrorEvent).error?.message ?? 'Unknown WebGPU error';
      this.validationErrors.push(msg);
      console.error('[WebGPU Validation Error]', msg);
    });

    const ctx = this.canvas.getContext('webgpu');
    if (!ctx) {
      throw new Error('Failed to acquire WebGPU canvas context.');
    }
    this.context = ctx;
    this.canvasFormat = navigator.gpu.getPreferredCanvasFormat();
    this.context.configure({
      device: this.device,
      format: this.canvasFormat,
      alphaMode: 'opaque',
    });

    this.createSharedBuffersAndPipelines();
  }

  private createSharedBuffersAndPipelines(): void {
    this.uniformBuffer = this.device.createBuffer({
      label: 'vgm-uniforms',
      size: UNIFORM_BUFFER_SIZE,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    this.controlBuffer = this.device.createBuffer({
      label: 'vgm-control-block',
      size: 96,
      usage:
        GPUBufferUsage.STORAGE |
        GPUBufferUsage.INDIRECT |
        GPUBufferUsage.COPY_SRC |
        GPUBufferUsage.COPY_DST,
    });
    this.phase2DispatchBuffer = this.device.createBuffer({
      label: 'vgm-p2-dispatch-indirect',
      size: 16,
      usage: GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_DST,
    });

    const cullModule = this.device.createShaderModule({
      label: 'vgm-cull-select-shader',
      code: cullSelectWgsl,
    });
    const hizModule = this.device.createShaderModule({
      label: 'vgm-hiz-build-shader',
      code: hizBuildWgsl,
    });
    const renderModule = this.device.createShaderModule({
      label: 'vgm-render-mesh-shader',
      code: renderMeshWgsl,
    });

    // Compute BGL 0 (7 storage buffers total -> 100% portable within universal limit of 8!) & BGL 1 (Hi-Z tex)
    this.computeBGL0 = this.device.createBindGroupLayout({
      label: 'vgm-compute-bgl0',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    this.computeBGL1 = this.device.createBindGroupLayout({
      label: 'vgm-compute-bgl1',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    const computeLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.computeBGL0, this.computeBGL1],
    });

    this.resetPipeline = this.device.createComputePipeline({
      label: 'vgm-reset-indirect',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'reset_indirect' },
    });
    this.cullPhase1Pipeline = this.device.createComputePipeline({
      label: 'vgm-cull-phase1',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'cull_phase1' },
    });
    this.preparePhase2Pipeline = this.device.createComputePipeline({
      label: 'vgm-prepare-phase2',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'prepare_phase2_dispatch' },
    });
    this.cullPhase2Pipeline = this.device.createComputePipeline({
      label: 'vgm-cull-phase2',
      layout: computeLayout,
      compute: { module: cullModule, entryPoint: 'cull_phase2' },
    });

    // Hi-Z Build Pipelines
    this.hizMip0BGL = this.device.createBindGroupLayout({
      label: 'vgm-hiz-mip0-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 1,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'depth', viewDimension: '2d' },
        },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
      ],
    });
    this.hizReduceBGL = this.device.createBindGroupLayout({
      label: 'vgm-hiz-reduce-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        {
          binding: 2,
          visibility: GPUShaderStage.COMPUTE,
          storageTexture: { access: 'write-only', format: 'r32float', viewDimension: '2d' },
        },
        {
          binding: 3,
          visibility: GPUShaderStage.COMPUTE,
          texture: { sampleType: 'unfilterable-float', viewDimension: '2d' },
        },
      ],
    });

    this.hizMip0Pipeline = this.device.createComputePipeline({
      label: 'vgm-hiz-mip0',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.hizMip0BGL] }),
      compute: { module: hizModule, entryPoint: 'build_mip0' },
    });
    this.hizReducePipeline = this.device.createComputePipeline({
      label: 'vgm-hiz-reduce',
      layout: this.device.createPipelineLayout({ bindGroupLayouts: [this.hizReduceBGL] }),
      compute: { module: hizModule, entryPoint: 'reduce_mip' },
    });

    // Render Pipelines (includes road SDF lookup texture & sampler for Open-World racing circuit)
    this.roadSdfSampler = this.device.createSampler({
      label: 'vgm-road-sdf-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.orthoSampler = this.device.createSampler({
      label: 'vgm-ortho-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'clamp-to-edge',
      addressModeV: 'clamp-to-edge',
    });
    this.dummySdfTex = this.device.createTexture({
      label: 'vgm-dummy-sdf',
      size: { width: 1, height: 1 },
      format: 'rgba16float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.dummySdfTex },
      new Uint16Array([0x5400, 0x3c00, 0x0000, 0x0000]),
      { bytesPerRow: 8 },
      { width: 1, height: 1 }
    );
    this.dummySdfView = this.dummySdfTex.createView();

    this.dummyOrthoTex = this.device.createTexture({
      label: 'vgm-dummy-ortho',
      size: { width: 1, height: 1 },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
    });
    this.device.queue.writeTexture(
      { texture: this.dummyOrthoTex },
      new Uint8Array([128, 128, 128, 255]),
      { bytesPerRow: 4 },
      { width: 1, height: 1 }
    );
    this.dummyOrthoView = this.dummyOrthoTex.createView();

    this.renderBGL = this.device.createBindGroupLayout({
      label: 'vgm-render-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        {
          binding: 5,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 6,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
        {
          binding: 7,
          visibility: GPUShaderStage.FRAGMENT,
          texture: { sampleType: 'float', viewDimension: '2d' },
        },
        {
          binding: 8,
          visibility: GPUShaderStage.FRAGMENT,
          sampler: { type: 'filtering' },
        },
      ],
    });
    this.worldLighting = new WorldLightingResources(this.device);
    this.postProcessor = new HdrPostProcessor(this.device, this.canvasFormat);

    const renderLayout = this.device.createPipelineLayout({
      bindGroupLayouts: [this.renderBGL, this.worldLighting.bindGroupLayout],
    });

    const makeRenderPipelines = (colorFormat: GPUTextureFormat) => {
      const meshPipe = this.device.createRenderPipeline({
        label: `vgm-mesh-${colorFormat}`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_main' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_main',
          targets: [{ format: colorFormat }],
        },
        primitive: {
          topology: 'triangle-list',
          cullMode: 'back',
          frontFace: 'ccw',
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: true,
          depthCompare: 'less',
        },
      });

      const skyPipe = this.device.createRenderPipeline({
        label: `vgm-sky-${colorFormat}`,
        layout: renderLayout,
        vertex: { module: renderModule, entryPoint: 'vs_sky' },
        fragment: {
          module: renderModule,
          entryPoint: 'fs_sky',
          targets: [{ format: colorFormat }],
        },
        primitive: {
          topology: 'triangle-list',
          cullMode: 'none',
        },
        depthStencil: {
          format: 'depth32float',
          depthWriteEnabled: false,
          depthCompare: 'less-equal',
        },
      });
      return { meshPipe, skyPipe };
    };

    const canvasPipes = makeRenderPipelines(this.canvasFormat);
    this.renderPipelineCanvas = canvasPipes.meshPipe;
    this.skyPipelineCanvas = canvasPipes.skyPipe;

    const hdrPipes = makeRenderPipelines('rgba16float');
    this.renderPipelineHdr = hdrPipes.meshPipe;
    this.skyPipelineHdr = hdrPipes.skyPipe;

    if (this.canvasFormat === 'rgba8unorm') {
      this.renderPipelineRgba8 = this.renderPipelineCanvas;
      this.skyPipelineRgba8 = this.skyPipelineCanvas;
    } else {
      const offPipes = makeRenderPipelines('rgba8unorm');
      this.renderPipelineRgba8 = offPipes.meshPipe;
      this.skyPipelineRgba8 = offPipes.skyPipe;
    }

    if (this.hasTimestampQuery) {
      this.querySet = this.device.createQuerySet({
        label: 'vgm-timestamps',
        type: 'timestamp',
        count: 8,
      });
      this.queryResolveBuf = this.device.createBuffer({
        label: 'vgm-timestamp-resolve',
        size: 64,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      this.queryReadSlots = [0, 1].map((i) => ({
        buf: this.device.createBuffer({
          label: `vgm-timestamp-read-${i}`,
          size: 64,
          usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
        }),
        busy: false,
      }));
      this.gpuTiming.supported = true;
    }
  }

  private ensureDepthAndHiZ(width: number, height: number): HizPyramidResources {
    if (this.hizRes && this.hizRes.width === width && this.hizRes.height === height) {
      return this.hizRes;
    }
    this.destroyHizResources();

    const prevPow2 = (v: number) => {
      let p = 1;
      while ((p << 1) <= v) p <<= 1;
      return p;
    };
    // Exact power-of-two Hi-Z dimensions guarantee zero odd-mip UV drift across all mip levels!
    const hizW0 = Math.max(1, prevPow2(Math.max(1, Math.min(width, 1024))));
    const hizH0 = Math.max(1, prevPow2(Math.max(1, Math.min(height, 1024))));
    const mipCount = Math.floor(Math.log2(Math.max(hizW0, hizH0))) + 1;

    const depthTex = this.device.createTexture({
      label: 'vgm-depth',
      size: { width, height },
      format: 'depth32float',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.TEXTURE_BINDING,
    });
    const depthView = depthTex.createView();

    const hizTex = this.device.createTexture({
      label: 'vgm-hiz-pyramid',
      size: { width: hizW0, height: hizH0 },
      mipLevelCount: mipCount,
      format: 'r32float',
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.STORAGE_BINDING,
    });
    const hizFullView = hizTex.createView({ baseMipLevel: 0, mipLevelCount: mipCount });

    const mipViews: GPUTextureView[] = [];
    const mipSizes: Array<{ w: number; h: number }> = [];
    for (let m = 0; m < mipCount; m++) {
      mipViews.push(hizTex.createView({ baseMipLevel: m, mipLevelCount: 1 }));
      mipSizes.push({
        w: Math.max(1, hizW0 >>> m),
        h: Math.max(1, hizH0 >>> m),
      });
    }

    const mipParamBuffers: GPUBuffer[] = [];
    const makeParamBuf = (srcW: number, srcH: number, dstW: number, dstH: number) => {
      const b = this.device.createBuffer({
        size: 16,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(b, 0, new Uint32Array([srcW, srcH, dstW, dstH]));
      mipParamBuffers.push(b);
      return b;
    };

    const p0 = makeParamBuf(width, height, hizW0, hizH0);
    const mip0BindGroup = this.device.createBindGroup({
      label: 'vgm-hiz-mip0-bg',
      layout: this.hizMip0BGL,
      entries: [
        { binding: 0, resource: { buffer: p0 } },
        { binding: 1, resource: depthView },
        { binding: 2, resource: mipViews[0] },
      ],
    });

    const reduceBindGroups: GPUBindGroup[] = [];
    for (let m = 1; m < mipCount; m++) {
      const pm = makeParamBuf(
        mipSizes[m - 1].w,
        mipSizes[m - 1].h,
        mipSizes[m].w,
        mipSizes[m].h
      );
      reduceBindGroups.push(
        this.device.createBindGroup({
          label: `vgm-hiz-reduce-${m}`,
          layout: this.hizReduceBGL,
          entries: [
            { binding: 0, resource: { buffer: pm } },
            { binding: 2, resource: mipViews[m] },
            { binding: 3, resource: mipViews[m - 1] },
          ],
        })
      );
    }

    this.hizRes = {
      width,
      height,
      hizW0,
      hizH0,
      mipCount,
      depthTex,
      depthView,
      hizTex,
      hizFullView,
      mipParamBuffers,
      mip0BindGroup,
      reduceBindGroups,
      mipSizes,
    };
    this.prevHizValid = false;
    this.rebindComputeGroup1();
    return this.hizRes;
  }

  private destroyHizResources(): void {
    if (!this.hizRes) return;
    this.hizRes.depthTex.destroy();
    this.hizRes.hizTex.destroy();
    for (const b of this.hizRes.mipParamBuffers) b.destroy();
    this.hizRes = null;
    this.prevHizValid = false;
  }

  private encodeBuildHiZ(pass: GPUComputePassEncoder, hiz: HizPyramidResources): void {
    pass.setPipeline(this.hizMip0Pipeline);
    pass.setBindGroup(0, hiz.mip0BindGroup);
    pass.dispatchWorkgroups(Math.ceil(hiz.hizW0 / 8), Math.ceil(hiz.hizH0 / 8));

    pass.setPipeline(this.hizReducePipeline);
    for (let m = 1; m < hiz.mipCount; m++) {
      pass.setBindGroup(0, hiz.reduceBindGroups[m - 1]);
      pass.dispatchWorkgroups(
        Math.ceil(hiz.mipSizes[m].w / 8),
        Math.ceil(hiz.mipSizes[m].h / 8)
      );
    }
  }

  private async ensureOpenWorldResources(kind: 'bigsur' | 'solaris'): Promise<void> {
    if (kind === 'bigsur' && !this.bigSurOrthoTex) {
      const resp = await fetch('/assets/big_sur_ortho.jpg');
      if (resp.ok) {
        const blob = await resp.blob();
        const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
        this.bigSurOrthoTex = this.device.createTexture({
          label: 'vgm-big-sur-ortho-4k',
          size: { width: bmp.width, height: bmp.height },
          format: 'rgba8unorm',
          usage:
            GPUTextureUsage.TEXTURE_BINDING |
            GPUTextureUsage.COPY_DST |
            GPUTextureUsage.RENDER_ATTACHMENT,
        });
        this.device.queue.copyExternalImageToTexture(
          { source: bmp },
          { texture: this.bigSurOrthoTex },
          [bmp.width, bmp.height]
        );
        bmp.close();
        this.bigSurOrthoView = this.bigSurOrthoTex.createView();
      }
    }

    if (this.activeTrackKind !== kind || !this.activeTrack) {
      const track = kind === 'bigsur' ? await loadBigSurTrack() : getSolarisTrack();
      this.activeTrack = track;
      this.activeTrackKind = kind;

      // Rebuild 2048x2048 road SDF lookup texture (1.17m/texel!) for razor-smooth Highway 1 curves!
      this.activeSdfTex?.destroy();
      const size = 2048;
      const halfData = track.buildRoadSdfHalfFloat(size);
      this.activeSdfTex = this.device.createTexture({
        label: `vgm-road-sdf-${kind}`,
        size: { width: size, height: size },
        format: 'rgba16float',
        usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
      });
      this.device.queue.writeTexture(
        { texture: this.activeSdfTex },
        halfData.buffer as ArrayBuffer,
        { bytesPerRow: size * 8 },
        { width: size, height: size }
      );
      this.activeSdfView = this.activeSdfTex.createView();

      this.worldCompanions?.destroy();
      this.worldCompanions = new WorldCompanionsRenderer(
        this.device,
        'rgba16float',
        this.worldLighting,
        track
      );
      this.car = new HypercarController(track);

      // Load real Poly Haven CC0 Multi-Instance Virtualized Photogrammetry + PBR Textures + 203K Supercar + 4,200 Trees!
      if (!this.propLayer) {
        this.propLayer = new VirtualizedPropLayer(
          this.device,
          'rgba16float',
          this.worldLighting.bindGroupLayout
        );
      }
      await Promise.all([
        this.worldLighting.ensureOpenWorldTextures(kind === 'bigsur'),
        this.worldCompanions.loadRichAssets(this.car),
        kind === 'bigsur' && track.photoInstances.length > 0
          ? this.propLayer.loadPlacements(track.photoInstances)
          : Promise.resolve(this.propLayer.clear()),
      ]);
    } else {
      await this.worldLighting.ensureOpenWorldTextures(kind === 'bigsur');
    }
  }

  setDriveInputs(inputs: Partial<DriveInputs>): void {
    Object.assign(this.driveInputs, inputs);
  }

  setFreeFlyInputs(inputs: Partial<FreeFlyInputs>): void {
    Object.assign(this.freeFlyInputs, inputs);
  }

  setWorldCameraMode(mode: WorldCameraMode): void {
    this.worldCameraMode = mode;
    if (mode === 'orbit') {
      this.camera.clearDirectLookAt();
    }
  }

  /**
   * Signature layperson "AHA!" action:
   * Freezes GPU LOD selection & culling from the current camera view, renders the glowing
   * electric-cyan 3D camera frustum pyramid, and smoothly pulls back into an overview
   * so visitors literally SEE that ~98-99% of the world was culled live on the GPU!
   */
  triggerFreezeAndFlyUp(enable: boolean): void {
    if (this.isCanyonSanctum && this.canyon) {
      if (enable) {
        this.setFreezeLodCamera(true);
        this.canyon.flyUpForFreezeInspect(this.camera);
      } else {
        this.setFreezeLodCamera(false);
        this.canyon.restorePreFreezeCamera(this.camera);
      }
      return;
    }
    if (!this.isOpenWorld || !this.car) {
      this.setFreezeLodCamera(enable);
      return;
    }
    if (enable) {
      this.setFreezeLodCamera(true);
      this.worldCameraMode = 'orbit';
      const carPos = this.car.worldPos;
      const fwd = this.car.forwardDir;
      const right = this.car.rightDir;
      // Place aerial bird's-eye camera looking down across the car & its entire forward frustum cone!
      const focusTarget: [number, number, number] = [
        carPos[0] + fwd[0] * 115.0,
        carPos[1] + 24.0,
        carPos[2] + fwd[2] * 115.0,
      ];
      const az = Math.atan2(-fwd[0] * 0.72 + right[0] * 0.68, -fwd[2] * 0.72 + right[2] * 0.68);
      this.camera.clearDirectLookAt();
      this.camera.animateToPose({
        distance: 365.0,
        azimuth: az,
        elevation: 0.74,
        target: focusTarget,
        fovYDeg: 52.0,
      });
    } else {
      this.setFreezeLodCamera(false);
      this.worldCameraMode = 'chase';
      this.invalidateHiZ();
    }
  }

  async loadAsset(assetId: string, initialCamera?: CameraPose): Promise<VgmMetadata | null> {
    this.unloadAsset();

    if (assetId === 'sanctum_canyon') {
      this.isCanyonSanctum = true;
      this.isOpenWorld = false;
      this.isBigSur = false;
      this.canyon = new CanyonSanctumRenderer(this.device);
      await this.canyon.load(this.settings.memoryBudgetMB);
      this.camera.near = 0.25;
      this.camera.far = 950.0;
      this.camera.minDistance = 0.85;
      this.camera.maxDistance = 380.0;
      this.camera.fovYDeg = 46.0;
      this.camera.clearDirectLookAt();
      if (initialCamera) {
        this.camera.setPoseImmediate(initialCamera);
      } else {
        this.canyon.applyBookmark('sanctum', this.camera, true);
      }
      this.settings.freezeLodCamera = false;
      this.frameIndex = 0;
      return null;
    }

    const resp = await fetch(`/api/assets/${encodeURIComponent(assetId)}/meta`);
    if (!resp.ok) {
      throw new Error(`Failed to fetch asset metadata for ${assetId}: HTTP ${resp.status}`);
    }
    const buf = await resp.arrayBuffer();
    const meta = parseVgmMetaPrefix(assetId, buf);
    this.meta = meta;
    this.isBigSur = (meta.header.flags & VGM_FLAG_BIG_SUR_WORLD) !== 0;
    this.isOpenWorld = this.isBigSur || (meta.header.flags & VGM_FLAG_SOLARIS_WORLD) !== 0;

    if (this.isOpenWorld) {
      await this.ensureOpenWorldResources(this.isBigSur ? 'bigsur' : 'solaris');
      this.camera.near = 0.35;
      this.camera.far = this.isBigSur ? 6500.0 : 4500.0;
      this.camera.minDistance = 4.0;
      this.camera.maxDistance = this.isBigSur ? 2400.0 : 1500.0;
      this.camera.fovYDeg = 58.0;
      this.car!.resetToStart(true);
    } else {
      this.propLayer?.clear();
      this.camera.near = 0.05;
      this.camera.far = 160.0;
      this.camera.minDistance = 0.55;
      this.camera.maxDistance = 35.0;
      this.camera.fovYDeg = 48.0;
      this.camera.clearDirectLookAt();
    }

    this.clusterMetaBuffer = this.device.createBuffer({
      label: 'vgm-cluster-meta',
      size: meta.clusterMetaBytes.byteLength,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      this.clusterMetaBuffer,
      0,
      meta.clusterMetaBytes.buffer,
      meta.clusterMetaBytes.byteOffset,
      meta.clusterMetaBytes.byteLength
    );

    const maxVis = Math.max(1024, meta.header.totalClusters);
    this.visibleClustersBuffer = this.device.createBuffer({
      label: 'vgm-visible-clusters',
      size: maxVis * 8,
      usage: GPUBufferUsage.STORAGE,
    });
    this.occludedCandidatesBuffer = this.device.createBuffer({
      label: 'vgm-occluded-candidates',
      size: maxVis * 16,
      usage: GPUBufferUsage.STORAGE,
    });

    const groupReqBufBytes = Math.max(4, meta.header.totalGroups * 4);
    const pageUseBufBytes = Math.max(4, meta.header.totalPages * 4);
    this.pageRequestBuffer = this.device.createBuffer({
      label: 'vgm-group-requests',
      size: groupReqBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.pageLastUsedBuffer = this.device.createBuffer({
      label: 'vgm-page-last-used',
      size: pageUseBufBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    this.rebuildPool(this.settings.memoryBudgetMB);
    this.feedback = new GpuFeedbackRing(this.device, meta.header.totalPages, meta.header.totalGroups);

    if (initialCamera) {
      this.worldCameraMode = 'orbit';
      this.camera.setPoseImmediate(initialCamera);
    } else if (this.isOpenWorld && this.car) {
      this.worldCameraMode = 'chase';
      const cam = this.car.computeCamera('chase', 0.016);
      this.camera.setDirectLookAt(cam.eye, cam.target, cam.up, cam.fovYDeg);
    }
    this.settings.freezeLodCamera = false;
    this.frameIndex = 0;
    this.prevHizValid = false;
    this.steadyStateBytesWindow = [];
    this.cameraMovingFrames = 20;
    return meta;
  }

  rebuildPool(memoryBudgetMB: number): void {
    this.settings.memoryBudgetMB = memoryBudgetMB;
    if (this.isCanyonSanctum && this.canyon) {
      this.canyon.rebuildPools(memoryBudgetMB);
      return;
    }
    if (!this.meta) return;

    this.streaming?.destroy();
    this.pool?.destroy();

    const budgetBytes = Math.max(2, memoryBudgetMB) * 1024 * 1024;
    this.pool = new GpuPagePool(this.device, this.meta, budgetBytes);
    this.streaming = new StreamingManager(this.meta, this.pool);
    this.streaming.transportMode = this.settings.transportMode;
    this.streaming.netSim = { ...this.settings.netSim };

    this.prevHizValid = false;
    this.rebindMainPool();
  }

  private rebindComputeGroup1(): void {
    if (!this.hizRes) {
      this.computeBG1 = null;
      return;
    }
    this.computeBG1 = this.device.createBindGroup({
      label: 'vgm-compute-bg1',
      layout: this.computeBGL1,
      entries: [{ binding: 0, resource: this.hizRes.hizFullView }],
    });
  }

  private rebindMainPool(): void {
    if (
      !this.pool ||
      !this.clusterMetaBuffer ||
      !this.visibleClustersBuffer ||
      !this.occludedCandidatesBuffer ||
      !this.pageRequestBuffer ||
      !this.pageLastUsedBuffer
    ) {
      return;
    }

    this.computeBG0 = this.device.createBindGroup({
      label: 'vgm-compute-bg0',
      layout: this.computeBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer } },
        { binding: 2, resource: { buffer: this.pool.pageTableBuffer } },
        { binding: 3, resource: { buffer: this.visibleClustersBuffer } },
        { binding: 4, resource: { buffer: this.controlBuffer } },
        { binding: 5, resource: { buffer: this.pageRequestBuffer } },
        { binding: 6, resource: { buffer: this.pageLastUsedBuffer } },
        { binding: 7, resource: { buffer: this.occludedCandidatesBuffer } },
      ],
    });

    const activeSdfView = this.isOpenWorld && this.activeSdfView ? this.activeSdfView : this.dummySdfView;
    const activeOrthoView = this.isBigSur && this.bigSurOrthoView ? this.bigSurOrthoView : this.dummyOrthoView;
    this.renderBG = this.device.createBindGroup({
      label: 'vgm-render-bg',
      layout: this.renderBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer } },
        { binding: 2, resource: { buffer: this.visibleClustersBuffer } },
        { binding: 3, resource: { buffer: this.pool.pagePoolBuffer } },
        { binding: 4, resource: { buffer: this.pool.pageLoadFramesBuffer } },
        { binding: 5, resource: activeSdfView },
        { binding: 6, resource: this.roadSdfSampler },
        { binding: 7, resource: activeOrthoView },
        { binding: 8, resource: this.orthoSampler },
      ],
    });

    this.rebindComputeGroup1();
  }

  setFreezeLodCamera(freeze: boolean): void {
    if (this.isCanyonSanctum && this.canyon) {
      if (freeze && !this.settings.freezeLodCamera) {
        const w = Math.max(1, this.canvas.width);
        const h = Math.max(1, this.canvas.height);
        this.canyon.captureFrozenSnapshot(this.camera, w, h);
      }
      this.settings.freezeLodCamera = freeze;
      return;
    }
    if (freeze && !this.settings.freezeLodCamera) {
      const w = Math.max(1, this.canvas.width);
      const h = Math.max(1, this.canvas.height);
      this.camera.update(0, w / h, true);
      this.frozenCullViewProj.set(this.camera.viewProjMatrix);
      this.frozenCullView.set(this.camera.viewMatrix);
      this.frozenCullProj.set(this.camera.projMatrix);
      this.frozenFrustumPlanes.set(this.camera.frustumPlanes);
      this.frozenCullEye = [this.camera.eyePos[0], this.camera.eyePos[1], this.camera.eyePos[2]];
      this.frozenProjScale = this.camera.getProjScale(h);
      if (this.isOpenWorld && this.worldCompanions) {
        this.worldCompanions.updateFrustumGeometry(this.frozenCullViewProj);
      }
    }
    this.settings.freezeLodCamera = freeze;
  }

  invalidateHiZ(): void {
    this.prevHizValid = false;
    this.cameraMovingFrames = 24;
    this.pool?.notifyCameraOrLodChanged();
  }

  private writeUniforms(
    width: number,
    height: number,
    referenceMode: boolean,
    pool: GpuPagePool,
    hiz: HizPyramidResources,
    usePrevHiZ: boolean
  ): void {
    const meta = this.meta!;
    const f32 = this.uniformF32;
    const u32 = this.uniformU32;

    const useFrozen = this.settings.freezeLodCamera && !referenceMode;
    const activeCullView = useFrozen ? this.frozenCullView : this.camera.viewMatrix;
    const activeCullProj = useFrozen ? this.frozenCullProj : this.camera.projMatrix;
    const activeCullVP = useFrozen ? this.frozenCullViewProj : this.camera.viewProjMatrix;
    const activePlanes = useFrozen ? this.frozenFrustumPlanes : this.camera.frustumPlanes;

    f32.set(this.camera.viewProjMatrix, 0);                        //   0..15:  viewProj
    f32.set(this.camera.invViewProjMatrix, 16);                    //  16..31:  invViewProj
    f32.set(activeCullVP, 32);                                     //  32..47:  cullViewProj
    f32.set(activeCullView, 48);                                   //  48..63:  cullView
    f32.set(activeCullProj, 64);                                   //  64..79:  cullProj
    f32.set(usePrevHiZ ? this.prevCullView : activeCullView, 80);  //  80..95:  prevCullView
    f32.set(usePrevHiZ ? this.prevCullProj : activeCullProj, 96);  //  96..111: prevCullProj
    f32.set(activePlanes, 112);                                    // 112..135: frustumPlanes[6]

    // 136..139: camPosAndProjScale
    const projScale = useFrozen ? this.frozenProjScale : this.camera.getProjScale(height);
    f32[136] = this.camera.eyePos[0];
    f32[137] = this.camera.eyePos[1];
    f32[138] = this.camera.eyePos[2];
    f32[139] = projScale;

    // 140..143: cullCamPosAndThresh
    const cullEye = useFrozen ? this.frozenCullEye : this.camera.eyePos;
    f32[140] = cullEye[0];
    f32[141] = cullEye[1];
    f32[142] = cullEye[2];
    f32[143] = this.settings.errorThresholdPx;

    // 144..147: aabbMinAndPageStride
    f32[144] = meta.header.aabbMin[0];
    f32[145] = meta.header.aabbMin[1];
    f32[146] = meta.header.aabbMin[2];
    u32[147] = pool.pageStrideWords;

    // 148..151: aabbExtentAndTotalClusters
    f32[148] = meta.header.aabbExtent[0];
    f32[149] = meta.header.aabbExtent[1];
    f32[150] = meta.header.aabbExtent[2];
    u32[151] = meta.header.totalClusters;

    // 152..155: params0
    let flags = 0;
    if (this.settings.enableFrustumCulling) flags |= 1;
    if (this.settings.enableBackfaceCulling) flags |= 2;
    if (referenceMode) flags |= 4;
    if (this.settings.enablePrefetchFrustum) flags |= 8;
    if (this.settings.enableOcclusionCulling && !referenceMode && !useFrozen) flags |= 16;
    if (usePrevHiZ && (flags & 16) !== 0) flags |= 32;
    if (this.isOpenWorld) flags |= 64;
    if (this.isBigSur) flags |= 128;

    u32[152] = this.frameIndex;
    u32[153] = this.settings.visMode;
    u32[154] = flags;
    u32[155] = meta.header.totalClusters;

    // 156..159: params1
    f32[156] = performance.now() * 0.001 - this.startTimeSec;
    f32[157] = this.camera.near;
    f32[158] = width;
    f32[159] = height;

    // 160..163: hizInfo (w = groupBitsWordOffset inside pageTableBuffer!)
    u32[160] = hiz.hizW0;
    u32[161] = hiz.hizH0;
    u32[162] = Math.max(0, hiz.mipCount - 1);
    u32[163] = pool.groupBitsWordOffset;

    this.device.queue.writeBuffer(this.uniformBuffer, 0, this.uniformArrayBuf);
  }

  renderFrame(snapCamera = false): void {
    if (this.isCanyonSanctum && this.canyon) {
      const now = performance.now();
      const dtSec = Math.max(0.0001, (now - this.lastFrameTimestamp) * 0.001);
      this.lastFrameTimestamp = now;
      const cpuStart = performance.now();

      const width = Math.max(1, this.canvas.width);
      const height = Math.max(1, this.canvas.height);
      if (!snapCamera && !this.settings.freezeLodCamera) {
        this.canyon.stepFreeFly(this.camera, dtSec, this.freeFlyInputs);
      }

      const canvasView = this.context.getCurrentTexture().createView();
      const timeSec = performance.now() * 0.001 - this.startTimeSec;
      const useTimestamps = this.hasTimestampQuery && this.querySet !== null;
      const querySlotIdx = useTimestamps ? this.acquireTimestampSlot() : -1;
      const recordTs = querySlotIdx >= 0;

      const encoder = this.device.createCommandEncoder({ label: 'canyon-frame' });
      const res = this.canyon.renderFrame(
        encoder,
        this.camera,
        width,
        height,
        dtSec,
        snapCamera,
        this.settings,
        this.postProcessor,
        canvasView,
        timeSec,
        this.querySet,
        recordTs
      );

      if (recordTs) {
        encoder.resolveQuerySet(this.querySet!, 0, 6, this.queryResolveBuf!, 0);
        encoder.copyBufferToBuffer(
          this.queryResolveBuf!,
          0,
          this.queryReadSlots[querySlotIdx].buf,
          0,
          6 * 8
        );
      }

      this.device.queue.submit([encoder.finish()]);
      this.frameIndex = res.frameIndex;

      if (res.pendingFeedback.length > 0) {
        this.canyon.beginFeedbackReadbacks(res.pendingFeedback, res.frameIndex);
      }
      if (recordTs) {
        this.readTimestampSlotAsync(querySlotIdx, false, true);
      }

      const cpuMs = performance.now() - cpuStart;
      this.smoothCpuMs = this.smoothCpuMs * 0.9 + cpuMs * 0.1;
      this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtSec * 1000 * 0.1;
      this.smoothFps = 1000 / Math.max(this.smoothFrameMs, 0.01);
      return;
    }

    if (!this.meta || !this.pool || !this.streaming || !this.feedback) return;
    if (!this.computeBG0 || !this.renderBG) return;

    const now = performance.now();
    const dtSec = Math.max(0.0001, (now - this.lastFrameTimestamp) * 0.001);
    this.lastFrameTimestamp = now;
    const cpuStart = performance.now();

    const width = Math.max(1, this.canvas.width);
    const height = Math.max(1, this.canvas.height);
    const hiz = this.ensureDepthAndHiZ(width, height);
    if (!this.computeBG1) return;

    // Advance open-world hypercar physics & follow camera (paused cleanly while Freeze & Fly Up is active!)
    if (this.isOpenWorld && this.car && !snapCamera) {
      if (!this.settings.freezeLodCamera) {
        this.car.step(dtSec, this.driveInputs);
      }
      if (this.worldCameraMode !== 'orbit') {
        const cam = this.car.computeCamera(this.worldCameraMode, dtSec);
        this.camera.setDirectLookAt(cam.eye, cam.target, cam.up, cam.fovYDeg);
      }
    }

    const moved = this.camera.update(dtSec, width / height, snapCamera);
    if (moved) {
      this.cameraMovingFrames = 20;
      this.pool.notifyCameraOrLodChanged();
      this.propLayer?.notifyCameraChanged();
    } else if (this.cameraMovingFrames > 0) {
      this.cameraMovingFrames--;
    }

    this.streaming.transportMode = this.settings.transportMode;
    this.streaming.netSim = this.settings.netSim;

    this.frameIndex++;

    const uploadStats = this.streaming.flushReadyInstalls(this.frameIndex);
    this.lastCpuToGpuBytes = UNIFORM_BUFFER_SIZE + uploadStats.bytesUploaded;
    this.steadyStateBytesWindow.push(this.lastCpuToGpuBytes);
    if (this.steadyStateBytesWindow.length > 12) this.steadyStateBytesWindow.shift();

    const doTwoPhaseHiZ =
      this.settings.enableOcclusionCulling && !this.settings.freezeLodCamera;
    const usePrevHiZ = doTwoPhaseHiZ && this.prevHizValid;

    this.writeUniforms(width, height, false, this.pool, hiz, usePrevHiZ);

    const canvasView = this.context.getCurrentTexture().createView();
    const useHdr = this.isOpenWorld;
    const colorView = useHdr ? this.postProcessor.ensureHdrTarget(width, height) : canvasView;
    const activeRenderPipe = useHdr ? this.renderPipelineHdr : this.renderPipelineCanvas;
    const activeSkyPipe = useHdr ? this.skyPipelineHdr : this.skyPipelineCanvas;
    const timeSec = performance.now() * 0.001 - this.startTimeSec;
    const drawCompanions = this.isOpenWorld && this.worldCompanions !== null && this.car !== null;
    const hideCarInHood = this.worldCameraMode === 'hood' && !this.settings.freezeLodCamera;

    const sunDir = this.isBigSur ? BIG_SUR_SUN_DIR : SOLARIS_SUN_DIR;
    const shadowHalfExt = this.isBigSur ? 235.0 : 210.0;
    const shadowFocus: [number, number, number] = drawCompanions
      ? this.worldCameraMode === 'orbit'
        ? [this.camera.target[0], this.camera.target[1], this.camera.target[2]]
        : [
            this.car!.worldPos[0] + this.car!.forwardDir[0] * 55.0,
            this.car!.worldPos[1],
            this.car!.worldPos[2] + this.car!.forwardDir[2] * 55.0,
          ]
      : [0, 0, 0];
    const shadowVP = computeSunShadowViewProj(shadowFocus, sunDir, shadowHalfExt, 680.0);
    this.worldLighting.updateUniforms(
      shadowVP,
      sunDir,
      this.isBigSur,
      useHdr,
      drawCompanions,
      timeSec,
      shadowHalfExt
    );

    const encoder = this.device.createCommandEncoder({ label: 'vgm-frame' });

    // 0. Live 2048x2048 Directional Sun Shadow Pass (Bixby Bridge + 203K Supercar + 4,200 Cypress Trees!)
    if (drawCompanions) {
      this.worldCompanions!.encodeShadowPass(encoder, shadowVP, this.car!, hideCarInHood);
    }

    const useTimestamps = this.hasTimestampQuery && this.querySet !== null;
    const querySlotIdx = useTimestamps ? this.acquireTimestampSlot() : -1;
    const recordTs = querySlotIdx >= 0;
    const totalWg = Math.ceil(this.meta.header.totalClusters / 64);

    // 1. Phase 1 Compute: Reset + Cull/Select + Prepare Phase 2 Indirect Dispatch
    const p1Compute = encoder.beginComputePass({
      label: 'vgm-p1-cull',
      ...(recordTs
        ? {
            timestampWrites: {
              querySet: this.querySet!,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : {}),
    });
    p1Compute.setBindGroup(0, this.computeBG0);
    p1Compute.setBindGroup(1, this.computeBG1);
    p1Compute.setPipeline(this.resetPipeline);
    p1Compute.dispatchWorkgroups(1);
    p1Compute.setPipeline(this.cullPhase1Pipeline);
    p1Compute.dispatchWorkgroups(totalWg);
    p1Compute.setPipeline(this.preparePhase2Pipeline);
    p1Compute.dispatchWorkgroups(1);
    p1Compute.end();

    // 1b. Multi-Instance Virtualized CC0 Photogrammetry GPU Compute Culling (when Big Sur is active!)
    const drawPropsVgm = this.isBigSur && this.propLayer !== null && this.propLayer.hasAssets();
    if (drawPropsVgm) {
      const useFrozen = this.settings.freezeLodCamera;
      const instFlags =
        (this.settings.enableFrustumCulling ? 1 : 0) |
        (this.settings.enableBackfaceCulling ? 2 : 0);
      this.propLayer!.prepareAndCull(
        encoder,
        this.frameIndex,
        this.camera.viewProjMatrix,
        useFrozen ? this.frozenFrustumPlanes : this.camera.frustumPlanes,
        this.camera.eyePos,
        useFrozen ? this.frozenCullEye : this.camera.eyePos,
        useFrozen ? this.frozenProjScale : this.camera.getProjScale(height),
        this.settings.errorThresholdPx,
        this.settings.visMode,
        instFlags,
        this.settings.transportMode,
        this.settings.netSim
      );
    }

    // 2. Phase 1 Render: Draw visible clusters (1 indirect draw)
    const p1Render = encoder.beginRenderPass({
      label: 'vgm-p1-render',
      colorAttachments: [
        {
          view: colorView,
          clearValue: { r: 0.02, g: 0.025, b: 0.038, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: hiz.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
      ...(recordTs
        ? {
            timestampWrites: {
              querySet: this.querySet!,
              beginningOfPassWriteIndex: 2,
              endOfPassWriteIndex: 3,
            },
          }
        : {}),
    });
    const worldMinXZ: [number, number] = [
      this.meta.header.aabbMin[0],
      this.meta.header.aabbMin[2],
    ];
    const worldExtXZ: [number, number] = [
      this.meta.header.aabbExtent[0],
      this.meta.header.aabbExtent[2],
    ];

    p1Render.setBindGroup(0, this.renderBG);
    p1Render.setBindGroup(1, this.worldLighting.bindGroup);
    p1Render.setPipeline(activeRenderPipe);
    p1Render.drawIndirect(this.controlBuffer, 0);
    if (drawPropsVgm) {
      this.propLayer!.encodeRenderPass(p1Render, this.worldLighting.bindGroup);
      p1Render.setBindGroup(0, this.renderBG);
      p1Render.setBindGroup(1, this.worldLighting.bindGroup);
    }
    if (!doTwoPhaseHiZ) {
      if (drawCompanions) {
        this.worldCompanions!.encodePass(
          p1Render,
          this.camera.viewProjMatrix,
          this.camera.eyePos,
          sunDir,
          worldMinXZ,
          worldExtXZ,
          timeSec,
          this.settings.visMode,
          this.car!,
          this.settings.freezeLodCamera,
          hideCarInHood
        );
        p1Render.setBindGroup(0, this.renderBG);
        p1Render.setBindGroup(1, this.worldLighting.bindGroup);
      }
      p1Render.setPipeline(activeSkyPipe);
      p1Render.draw(3);
    }
    p1Render.end();

    if (doTwoPhaseHiZ) {
      if (usePrevHiZ) {
        encoder.copyBufferToBuffer(this.controlBuffer, 32, this.phase2DispatchBuffer, 0, 12);
      }

      // 3. Build current-frame Hi-Z pyramid from Phase 1 depth + run Phase 2 indirect re-test
      const p2Compute = encoder.beginComputePass({
        label: 'vgm-hiz-and-p2-cull',
        ...(recordTs
          ? {
              timestampWrites: {
                querySet: this.querySet!,
                beginningOfPassWriteIndex: 4,
                endOfPassWriteIndex: 5,
              },
            }
          : {}),
      });
      this.encodeBuildHiZ(p2Compute, hiz);
      if (usePrevHiZ) {
        p2Compute.setBindGroup(0, this.computeBG0);
        p2Compute.setBindGroup(1, this.computeBG1);
        p2Compute.setPipeline(this.cullPhase2Pipeline);
        p2Compute.dispatchWorkgroupsIndirect(this.phase2DispatchBuffer, 0);
      }
      p2Compute.end();

      // 4. Phase 2 Render (rescues any disoccluded clusters with ZERO holes) + Sky backdrop
      const p2Render = encoder.beginRenderPass({
        label: 'vgm-p2-render',
        colorAttachments: [
          {
            view: colorView,
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: hiz.depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
        ...(recordTs
          ? {
              timestampWrites: {
                querySet: this.querySet!,
                beginningOfPassWriteIndex: 6,
                endOfPassWriteIndex: 7,
              },
            }
          : {}),
      });
      p2Render.setBindGroup(0, this.renderBG);
      p2Render.setBindGroup(1, this.worldLighting.bindGroup);
      if (usePrevHiZ) {
        p2Render.setPipeline(activeRenderPipe);
        p2Render.drawIndirect(this.controlBuffer, 16);
      }
      if (drawCompanions) {
        this.worldCompanions!.encodePass(
          p2Render,
          this.camera.viewProjMatrix,
          this.camera.eyePos,
          sunDir,
          worldMinXZ,
          worldExtXZ,
          timeSec,
          this.settings.visMode,
          this.car!,
          this.settings.freezeLodCamera,
          hideCarInHood
        );
        p2Render.setBindGroup(0, this.renderBG);
        p2Render.setBindGroup(1, this.worldLighting.bindGroup);
      }
      p2Render.setPipeline(activeSkyPipe);
      p2Render.draw(3);
      p2Render.end();

      // 5. Refresh Hi-Z with complete depth (including any rescued Phase-2 disocclusions)
      if (usePrevHiZ) {
        const hizRefresh = encoder.beginComputePass({ label: 'vgm-hiz-refresh' });
        this.encodeBuildHiZ(hizRefresh, hiz);
        hizRefresh.end();
      }

      this.prevCullView.set(this.camera.viewMatrix);
      this.prevCullProj.set(this.camera.projMatrix);
      this.prevHizValid = true;
    } else {
      this.prevHizValid = false;
    }

    // 5b. HDR Bloom + Filmic ACES Post-Processing Composite onto Swapchain Canvas!
    if (useHdr) {
      this.postProcessor.encodePostProcess(
        encoder,
        canvasView,
        this.settings.visMode,
        this.isBigSur ? 1.12 : 1.04,
        this.isBigSur ? 0.24 : 0.16
      );
    }

    // 6. Throttled non-blocking GPU->CPU residency feedback copy
    //    Poll every frame during active streaming/motion for minimal convergence latency,
    //    then throttle to every 16 frames once converged & stationary!
    const latestFb = this.feedback.getLatest();
    const hasFallbacks = latestFb !== null && latestFb.stats.fallbackClusters > 0 && !this.streaming.isConverged();
    const activeStreaming =
      this.cameraMovingFrames > 0 ||
      !this.streaming.isConverged() ||
      uploadStats.pagesInstalled > 0 ||
      hasFallbacks;
    const feedbackInterval = activeStreaming ? 1 : 16;
    const fbSlot = this.feedback.encodeIfReady(
      encoder,
      this.controlBuffer,
      48,
      this.pageRequestBuffer!,
      this.pageLastUsedBuffer!,
      this.frameIndex,
      feedbackInterval
    );

    const instFeedbackPending = drawPropsVgm
      ? this.propLayer!.encodeFeedbackAndCollect(encoder, this.frameIndex)
      : [];

    if (recordTs) {
      const qCount = doTwoPhaseHiZ ? 8 : 4;
      encoder.resolveQuerySet(this.querySet!, 0, qCount, this.queryResolveBuf!, 0);
      encoder.copyBufferToBuffer(
        this.queryResolveBuf!,
        0,
        this.queryReadSlots[querySlotIdx].buf,
        0,
        qCount * 8
      );
    }

    this.device.queue.submit([encoder.finish()]);

    if (fbSlot >= 0) {
      const submittedFrame = this.frameIndex;
      this.feedback.beginAsyncReadback(fbSlot, (snap) => {
        this.streaming?.onGpuFeedback(snap.groupRequests, snap.pageLastUsed, submittedFrame);
      });
    }
    if (instFeedbackPending.length > 0) {
      this.propLayer!.beginFeedbackReadbacks(instFeedbackPending, this.frameIndex);
    }
    if (recordTs) {
      this.readTimestampSlotAsync(querySlotIdx, doTwoPhaseHiZ);
    }

    const cpuEnd = performance.now();
    const cpuMs = cpuEnd - cpuStart;
    this.smoothCpuMs = this.smoothCpuMs * 0.9 + cpuMs * 0.1;
    this.smoothFrameMs = this.smoothFrameMs * 0.9 + dtSec * 1000 * 0.1;
    this.smoothFps = 1000 / Math.max(this.smoothFrameMs, 0.01);
  }

  private acquireTimestampSlot(): number {
    for (let k = 0; k < this.queryReadSlots.length; k++) {
      const idx = (this.nextQuerySlot + k) % this.queryReadSlots.length;
      if (!this.queryReadSlots[idx].busy) {
        this.nextQuerySlot = (idx + 1) % this.queryReadSlots.length;
        return idx;
      }
    }
    return -1;
  }

  private readTimestampSlotAsync(slotIdx: number, twoPhase: boolean, hasGtaoSlot = false): void {
    const slot = this.queryReadSlots[slotIdx];
    slot.busy = true;
    slot.buf
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        const ts = new BigUint64Array(slot.buf.getMappedRange());
        const cullMs = ts[1] > ts[0] ? Number(ts[1] - ts[0]) * 1e-6 : 0;
        const p1RenderMs = ts[3] > ts[2] ? Number(ts[3] - ts[2]) * 1e-6 : 0;
        const hizMs = (twoPhase || hasGtaoSlot) && ts[5] > ts[4] ? Number(ts[5] - ts[4]) * 1e-6 : 0;
        const p2RenderMs = twoPhase && ts[7] > ts[6] ? Number(ts[7] - ts[6]) * 1e-6 : 0;
        slot.buf.unmap();
        slot.busy = false;

        const renderMs = p1RenderMs + p2RenderMs;
        if (cullMs < 500 && renderMs < 500 && hizMs < 500) {
          this.gpuTiming.cullMs =
            this.gpuTiming.cullMs === 0 ? cullMs : this.gpuTiming.cullMs * 0.8 + cullMs * 0.2;
          this.gpuTiming.hizMs =
            this.gpuTiming.hizMs === 0 ? hizMs : this.gpuTiming.hizMs * 0.8 + hizMs * 0.2;
          this.gpuTiming.renderMs =
            this.gpuTiming.renderMs === 0 ? renderMs : this.gpuTiming.renderMs * 0.8 + renderMs * 0.2;
          this.gpuTiming.totalGpuMs =
            this.gpuTiming.cullMs + this.gpuTiming.hizMs + this.gpuTiming.renderMs;
        }
      })
      .catch(() => {
        slot.busy = false;
      });
  }

  async prepareGroundTruthReference(): Promise<void> {
    if (!this.meta) throw new Error('No asset loaded');
    if (this.referencePool) return;

    const lod0Pages = this.meta.lod0PageIds;
    const neededBytes = lod0Pages.length * this.meta.header.maxPageBytes + 64 * 1024;
    const refPool = new GpuPagePool(this.device, this.meta, neededBytes);

    for (let i = 0; i < lod0Pages.length; i += 128) {
      const slice = lod0Pages.slice(i, i + 128);
      const url = `/api/assets/${encodeURIComponent(this.meta.assetId)}/pages?ids=${slice.join(',')}&compress=0`;
      const resp = await fetch(url);
      if (!resp.ok) throw new Error(`Reference fetch failed: HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      const dv = new DataView(buf);
      const count = dv.getUint32(0, true);
      let off = 4;
      const items: Array<{ pageId: number; payload: Uint8Array }> = [];
      for (let k = 0; k < count; k++) {
        const pid = dv.getUint32(off, true);
        const size = dv.getUint32(off + 4, true);
        off += 8;
        items.push({ pageId: pid, payload: new Uint8Array(buf, off, size) });
        off += size;
      }
      refPool.installPagesBatch(items, 0, true);
    }

    this.referencePool = refPool;
    this.referenceComputeBG0 = this.device.createBindGroup({
      label: 'vgm-ref-compute-bg0',
      layout: this.computeBGL0,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer! } },
        { binding: 2, resource: { buffer: refPool.pageTableBuffer } },
        { binding: 3, resource: { buffer: this.visibleClustersBuffer! } },
        { binding: 4, resource: { buffer: this.controlBuffer } },
        { binding: 5, resource: { buffer: this.pageRequestBuffer! } },
        { binding: 6, resource: { buffer: this.pageLastUsedBuffer! } },
        { binding: 7, resource: { buffer: this.occludedCandidatesBuffer! } },
      ],
    });
    const activeSdfView = this.isOpenWorld && this.activeSdfView ? this.activeSdfView : this.dummySdfView;
    const activeOrthoView = this.isBigSur && this.bigSurOrthoView ? this.bigSurOrthoView : this.dummyOrthoView;
    this.referenceRenderBG = this.device.createBindGroup({
      label: 'vgm-ref-render-bg',
      layout: this.renderBGL,
      entries: [
        { binding: 0, resource: { buffer: this.uniformBuffer } },
        { binding: 1, resource: { buffer: this.clusterMetaBuffer! } },
        { binding: 2, resource: { buffer: this.visibleClustersBuffer! } },
        { binding: 3, resource: { buffer: refPool.pagePoolBuffer } },
        { binding: 4, resource: { buffer: refPool.pageLoadFramesBuffer } },
        { binding: 5, resource: activeSdfView },
        { binding: 6, resource: this.roadSdfSampler },
        { binding: 7, resource: activeOrthoView },
        { binding: 8, resource: this.orthoSampler },
      ],
    });
  }

  releaseGroundTruthReference(): void {
    this.referencePool?.destroy();
    this.referencePool = null;
    this.referenceComputeBG0 = null;
    this.referenceRenderBG = null;
  }

  async captureOffscreenFrame(
    width: number,
    height: number,
    referenceMode = false
  ): Promise<{
    rgba: Uint8Array;
    gpuStats: GpuFrameStats;
    cullMs: number;
    hizMs: number;
    renderMs: number;
  }> {
    if (!this.meta || !this.pool) throw new Error('No asset loaded');
    if (referenceMode && !this.referencePool) {
      await this.prepareGroundTruthReference();
    }

    const hiz = this.ensureDepthAndHiZ(width, height);
    if (!this.computeBG1) throw new Error('Compute BG1 unavailable');

    const activePool = referenceMode ? this.referencePool! : this.pool;
    const computeBG0 = referenceMode ? this.referenceComputeBG0! : this.computeBG0!;
    const renderBG = referenceMode ? this.referenceRenderBG! : this.renderBG!;
    const doTwoPhaseHiZ =
      !referenceMode && this.settings.enableOcclusionCulling && !this.settings.freezeLodCamera;
    const usePrevHiZ = doTwoPhaseHiZ && this.prevHizValid;

    this.camera.update(0, width / height, true);
    this.writeUniforms(width, height, referenceMode, activePool, hiz, usePrevHiZ);
    const sunDir = this.isBigSur ? BIG_SUR_SUN_DIR : SOLARIS_SUN_DIR;
    const capShadowVP = computeSunShadowViewProj([0, 0, 0], sunDir, 220, 640);
    this.worldLighting.updateUniforms(capShadowVP, sunDir, this.isBigSur, false, false, 0, 220);

    const colorTex = this.device.createTexture({
      label: 'vgm-capture-color',
      size: { width, height },
      format: 'rgba8unorm',
      usage: GPUTextureUsage.RENDER_ATTACHMENT | GPUTextureUsage.COPY_SRC,
    });

    const bytesPerRow = Math.ceil((width * 4) / 256) * 256;
    const readPixelsBuf = this.device.createBuffer({
      label: 'vgm-capture-readback',
      size: bytesPerRow * height,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });
    const readStatsBuf = this.device.createBuffer({
      label: 'vgm-capture-stats',
      size: 32,
      usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
    });

    let capQuerySet: GPUQuerySet | null = null;
    let capQueryResolve: GPUBuffer | null = null;
    let capQueryRead: GPUBuffer | null = null;
    const qCount = doTwoPhaseHiZ ? 8 : 4;
    if (this.hasTimestampQuery) {
      capQuerySet = this.device.createQuerySet({ type: 'timestamp', count: qCount });
      capQueryResolve = this.device.createBuffer({
        size: qCount * 8,
        usage: GPUBufferUsage.QUERY_RESOLVE | GPUBufferUsage.COPY_SRC,
      });
      capQueryRead = this.device.createBuffer({
        size: qCount * 8,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      });
    }

    const encoder = this.device.createCommandEncoder({ label: 'vgm-capture' });
    const totalWg = Math.ceil(this.meta.header.totalClusters / 64);

    // Phase 1 Compute
    const p1Compute = encoder.beginComputePass({
      ...(capQuerySet
        ? {
            timestampWrites: {
              querySet: capQuerySet,
              beginningOfPassWriteIndex: 0,
              endOfPassWriteIndex: 1,
            },
          }
        : {}),
    });
    p1Compute.setBindGroup(0, computeBG0);
    p1Compute.setBindGroup(1, this.computeBG1);
    p1Compute.setPipeline(this.resetPipeline);
    p1Compute.dispatchWorkgroups(1);
    p1Compute.setPipeline(this.cullPhase1Pipeline);
    p1Compute.dispatchWorkgroups(totalWg);
    p1Compute.setPipeline(this.preparePhase2Pipeline);
    p1Compute.dispatchWorkgroups(1);
    p1Compute.end();

    // 1b. Multi-Instance Virtualized CC0 Photogrammetry GPU Compute Culling (when Big Sur is active!)
    const drawPropsVgm = this.isBigSur && this.propLayer !== null && this.propLayer.hasAssets();
    if (drawPropsVgm) {
      const useFrozen = this.settings.freezeLodCamera;
      const instFlags =
        (this.settings.enableFrustumCulling ? 1 : 0) |
        (this.settings.enableBackfaceCulling ? 2 : 0);
      this.propLayer!.prepareAndCull(
        encoder,
        this.frameIndex,
        this.camera.viewProjMatrix,
        useFrozen ? this.frozenFrustumPlanes : this.camera.frustumPlanes,
        this.camera.eyePos,
        useFrozen ? this.frozenCullEye : this.camera.eyePos,
        useFrozen ? this.frozenProjScale : this.camera.getProjScale(height),
        this.settings.errorThresholdPx,
        this.settings.visMode,
        instFlags,
        this.settings.transportMode,
        this.settings.netSim
      );
    }

    // Phase 1 Render
    const p1Render = encoder.beginRenderPass({
      colorAttachments: [
        {
          view: colorTex.createView(),
          clearValue: { r: 0.02, g: 0.025, b: 0.038, a: 0.0 },
          loadOp: 'clear',
          storeOp: 'store',
        },
      ],
      depthStencilAttachment: {
        view: hiz.depthView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
      ...(capQuerySet
        ? {
            timestampWrites: {
              querySet: capQuerySet,
              beginningOfPassWriteIndex: 2,
              endOfPassWriteIndex: 3,
            },
          }
        : {}),
    });
    p1Render.setBindGroup(0, renderBG);
    p1Render.setBindGroup(1, this.worldLighting.bindGroup);
    p1Render.setPipeline(this.renderPipelineRgba8);
    p1Render.drawIndirect(this.controlBuffer, 0);
    if (!doTwoPhaseHiZ) {
      p1Render.setPipeline(this.skyPipelineRgba8);
      p1Render.draw(3);
    }
    p1Render.end();

    if (doTwoPhaseHiZ) {
      if (usePrevHiZ) {
        encoder.copyBufferToBuffer(this.controlBuffer, 32, this.phase2DispatchBuffer, 0, 12);
      }
      const p2Compute = encoder.beginComputePass({
        ...(capQuerySet
          ? {
              timestampWrites: {
                querySet: capQuerySet,
                beginningOfPassWriteIndex: 4,
                endOfPassWriteIndex: 5,
              },
            }
          : {}),
      });
      this.encodeBuildHiZ(p2Compute, hiz);
      if (usePrevHiZ) {
        p2Compute.setBindGroup(0, computeBG0);
        p2Compute.setBindGroup(1, this.computeBG1);
        p2Compute.setPipeline(this.cullPhase2Pipeline);
        p2Compute.dispatchWorkgroupsIndirect(this.phase2DispatchBuffer, 0);
      }
      p2Compute.end();

      const p2Render = encoder.beginRenderPass({
        colorAttachments: [
          {
            view: colorTex.createView(),
            loadOp: 'load',
            storeOp: 'store',
          },
        ],
        depthStencilAttachment: {
          view: hiz.depthView,
          depthLoadOp: 'load',
          depthStoreOp: 'store',
        },
        ...(capQuerySet
          ? {
              timestampWrites: {
                querySet: capQuerySet,
                beginningOfPassWriteIndex: 6,
                endOfPassWriteIndex: 7,
              },
            }
          : {}),
      });
      p2Render.setBindGroup(0, renderBG);
      p2Render.setBindGroup(1, this.worldLighting.bindGroup);
      if (usePrevHiZ) {
        p2Render.setPipeline(this.renderPipelineRgba8);
        p2Render.drawIndirect(this.controlBuffer, 16);
      }
      p2Render.setPipeline(this.skyPipelineRgba8);
      p2Render.draw(3);
      p2Render.end();

      this.prevCullView.set(this.camera.viewMatrix);
      this.prevCullProj.set(this.camera.projMatrix);
      this.prevHizValid = true;
    }

    encoder.copyTextureToBuffer(
      { texture: colorTex },
      { buffer: readPixelsBuf, bytesPerRow },
      { width, height }
    );
    encoder.copyBufferToBuffer(this.controlBuffer, 48, readStatsBuf, 0, 32);
    if (capQuerySet && capQueryResolve && capQueryRead) {
      encoder.resolveQuerySet(capQuerySet, 0, qCount, capQueryResolve, 0);
      encoder.copyBufferToBuffer(capQueryResolve, 0, capQueryRead, 0, qCount * 8);
    }

    this.device.queue.submit([encoder.finish()]);

    await Promise.all([
      readPixelsBuf.mapAsync(GPUMapMode.READ),
      readStatsBuf.mapAsync(GPUMapMode.READ),
      ...(capQueryRead ? [capQueryRead.mapAsync(GPUMapMode.READ)] : []),
    ]);

    const padded = new Uint8Array(readPixelsBuf.getMappedRange());
    const rgba = new Uint8Array(width * height * 4);
    for (let y = 0; y < height; y++) {
      rgba.set(padded.subarray(y * bytesPerRow, y * bytesPerRow + width * 4), y * width * 4);
    }
    readPixelsBuf.unmap();

    const s = new Uint32Array(readStatsBuf.getMappedRange());
    const gpuStats: GpuFrameStats = {
      visibleClusters: s[0],
      visibleTriangles: s[1],
      frustumCulled: s[2],
      backfaceCulled: s[3],
      fallbackClusters: s[4],
      requestedPages: s[5],
      occludedCulled: s[6],
    };
    readStatsBuf.unmap();

    let cullMs = 0;
    let hizMs = 0;
    let renderMs = 0;
    if (capQueryRead) {
      const ts = new BigUint64Array(capQueryRead.getMappedRange());
      cullMs = ts[1] > ts[0] ? Number(ts[1] - ts[0]) * 1e-6 : 0;
      const p1R = ts[3] > ts[2] ? Number(ts[3] - ts[2]) * 1e-6 : 0;
      hizMs = doTwoPhaseHiZ && ts[5] > ts[4] ? Number(ts[5] - ts[4]) * 1e-6 : 0;
      const p2R = doTwoPhaseHiZ && ts[7] > ts[6] ? Number(ts[7] - ts[6]) * 1e-6 : 0;
      renderMs = p1R + p2R;
      capQueryRead.unmap();
    }

    colorTex.destroy();
    readPixelsBuf.destroy();
    readStatsBuf.destroy();
    capQuerySet?.destroy();
    capQueryResolve?.destroy();
    capQueryRead?.destroy();

    return { rgba, gpuStats, cullMs, hizMs, renderMs };
  }

  getTelemetry(): TelemetrySnapshot | null {
    if (this.isCanyonSanctum && this.canyon) {
      return this.canyon.getTelemetrySnapshot(
        this.smoothFps,
        this.smoothFrameMs,
        this.smoothCpuMs,
        this.gpuTiming,
        this.validationErrors.length,
        this.adapterVendor,
        this.adapterArch
      );
    }
    if (!this.meta || !this.pool || !this.streaming) return null;
    const latestFb = this.feedback?.getLatest();
    const avgBytes =
      this.steadyStateBytesWindow.length > 0
        ? this.steadyStateBytesWindow.reduce((a, b) => a + b, 0) /
          this.steadyStateBytesWindow.length
        : this.lastCpuToGpuBytes;

    const instStats =
      this.isBigSur && this.propLayer && this.propLayer.hasAssets()
        ? this.propLayer.getAggregateStats()
        : null;
    const basePool = this.pool.getStats();
    const baseStream = this.streaming.getStats();
    const baseGpu = latestFb?.stats ?? {
      visibleClusters: 0,
      visibleTriangles: 0,
      frustumCulled: 0,
      backfaceCulled: 0,
      fallbackClusters: 0,
      requestedPages: 0,
      occludedCulled: 0,
    };

    return {
      assetId: this.meta.assetId,
      sourceTriangles: this.meta.header.sourceTriangleCount + (instStats?.effectiveSourceTriangles ?? 0),
      totalDagClusters: this.meta.header.totalClusters,
      totalPages: this.meta.header.totalPages,
      maxLodLevel: this.meta.header.maxLodLevel,
      frameIndex: this.frameIndex,
      fps: this.smoothFps,
      frameTimeMs: this.smoothFrameMs,
      cpuEncodeMs: this.smoothCpuMs,
      cpuToGpuBytesThisFrame: this.lastCpuToGpuBytes,
      steadyStateBytesPerFrame: avgBytes,
      drawCalls: (this.settings.enableOcclusionCulling ? 2 : 1) + (instStats ? 3 : 0),
      computeDispatches: (this.settings.enableOcclusionCulling ? 4 : 2) + (instStats ? 6 : 0),
      gpuStats: {
        ...baseGpu,
        visibleClusters: baseGpu.visibleClusters + (instStats?.visibleClusters ?? 0),
        visibleTriangles: baseGpu.visibleTriangles + (instStats?.visibleTriangles ?? 0),
      },
      gpuTiming: { ...this.gpuTiming },
      pool: {
        ...basePool,
        residentGeometryBytes: basePool.residentGeometryBytes + (instStats?.residentBytes ?? 0),
        poolAllocatedBytes: basePool.poolAllocatedBytes + (instStats?.poolBudgetBytes ?? 0),
      },
      streaming: {
        ...baseStream,
        totalWireBytes: baseStream.totalWireBytes + (instStats?.wireBytes ?? 0),
        inFlightPages: baseStream.inFlightPages + (instStats?.inFlightPages ?? 0),
      },
      validationErrorCount: this.validationErrors.length,
      adapterVendor: this.adapterVendor,
      adapterArch: this.adapterArch,
    };
  }

  private unloadAsset(): void {
    this.canyon?.destroy();
    this.canyon = null;
    this.isCanyonSanctum = false;
    this.releaseGroundTruthReference();
    this.streaming?.destroy();
    this.pool?.destroy();
    this.feedback?.destroy();
    this.clusterMetaBuffer?.destroy();
    this.visibleClustersBuffer?.destroy();
    this.occludedCandidatesBuffer?.destroy();
    this.pageRequestBuffer?.destroy();
    this.pageLastUsedBuffer?.destroy();

    this.streaming = null;
    this.pool = null;
    this.feedback = null;
    this.clusterMetaBuffer = null;
    this.visibleClustersBuffer = null;
    this.occludedCandidatesBuffer = null;
    this.pageRequestBuffer = null;
    this.pageLastUsedBuffer = null;
    this.computeBG0 = null;
    this.computeBG1 = null;
    this.renderBG = null;
    this.prevHizValid = false;
    this.meta = null;
  }

  destroy(): void {
    this.unloadAsset();
    this.destroyHizResources();
    this.uniformBuffer?.destroy();
    this.controlBuffer?.destroy();
    this.phase2DispatchBuffer?.destroy();
    this.querySet?.destroy();
    this.queryResolveBuf?.destroy();
    this.dummySdfTex?.destroy();
    this.dummyOrthoTex?.destroy();
    this.activeSdfTex?.destroy();
    this.bigSurOrthoTex?.destroy();
    this.worldCompanions?.destroy();
    this.propLayer?.destroy();
    this.worldLighting?.destroy();
    this.postProcessor?.destroy();
    for (const s of this.queryReadSlots) s.buf.destroy();
  }
}
