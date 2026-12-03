import instancedVgmWgsl from './shaders/instanced_vgm.wgsl?raw';
import { GpuFeedbackRing } from './feedback.ts';
import { GpuPagePool } from './gpu-pool.ts';
import type { Mat4, Vec3 } from './math.ts';
import {
  StreamingManager,
  type NetworkSimulationConfig,
  type TransportMode,
} from './streaming-manager.ts';
import { parseVgmMetaPrefix, type VgmMetadata } from './vgm-format.ts';
import type { PhotoInstancePlacement } from '../world/track.ts';

const INST_UNIFORM_BYTES = 256; // mat4(64) + 6*vec4(96) + 6*vec4(96) = 256 B exact!

export interface InstancedVgmStats {
  effectiveSourceTriangles: number;
  visibleTriangles: number;
  visibleClusters: number;
  residentBytes: number;
  poolBudgetBytes: number;
  wireBytes: number;
  inFlightPages: number;
}

interface AssetGroupState {
  assetId: string;
  meta: VgmMetadata;
  pool: GpuPagePool;
  streaming: StreamingManager;
  feedback: GpuFeedbackRing;
  instanceCount: number;
  maxVisible: number;
  uniformBuf: GPUBuffer;
  uniformArr: ArrayBuffer;
  uniformF32: Float32Array;
  uniformU32: Uint32Array;
  clusterMetaBuf: GPUBuffer;
  instancesBuf: GPUBuffer;
  visibleBuf: GPUBuffer;
  ctrlBuf: GPUBuffer;
  groupReqBuf: GPUBuffer;
  pageUseBuf: GPUBuffer;
  diffTex: GPUTexture;
  computeBG: GPUBindGroup;
  renderBG: GPUBindGroup;
}

async function loadImageTexture(
  device: GPUDevice,
  url: string,
  label: string
): Promise<GPUTexture> {
  const resp = await fetch(url);
  if (!resp.ok) throw new Error(`Failed to fetch texture ${url}: HTTP ${resp.status}`);
  const blob = await resp.blob();
  const bmp = await createImageBitmap(blob, { colorSpaceConversion: 'none' });
  const tex = device.createTexture({
    label,
    size: { width: bmp.width, height: bmp.height },
    format: 'rgba8unorm',
    usage:
      GPUTextureUsage.TEXTURE_BINDING |
      GPUTextureUsage.COPY_DST |
      GPUTextureUsage.RENDER_ATTACHMENT,
  });
  device.queue.copyExternalImageToTexture({ source: bmp }, { texture: tex }, [bmp.width, bmp.height]);
  bmp.close();
  return tex;
}

/**
 * Multi-Asset GPU-Instanced Virtualized Photogrammetry Layer:
 * Streams real CC0 Poly Haven photogrammetry coastal cliffs & sea rocks into shared bounded
 * GPU page pools, runs GPU compute micro-LOD selection per (instance, cluster), and draws all
 * visible clusters per asset in 1 single drawIndirect call!
 */
export class VirtualizedPropLayer {
  private readonly device: GPUDevice;
  private readonly resetPipeline: GPUComputePipeline;
  private readonly cullPipeline: GPUComputePipeline;
  private readonly renderPipeline: GPURenderPipeline;
  private readonly computeBGL: GPUBindGroupLayout;
  private readonly renderBGL: GPUBindGroupLayout;
  private readonly sampler: GPUSampler;

  private groups: AssetGroupState[] = [];
  private destroyed = false;

  constructor(device: GPUDevice, colorFormat: GPUTextureFormat, worldLightBGL: GPUBindGroupLayout) {
    this.device = device;

    const module = device.createShaderModule({
      label: 'vgm-instanced-shader',
      code: instancedVgmWgsl,
    });

    this.sampler = device.createSampler({
      label: 'vgm-inst-diff-sampler',
      magFilter: 'linear',
      minFilter: 'linear',
      addressModeU: 'repeat',
      addressModeV: 'repeat',
    });

    this.computeBGL = device.createBindGroupLayout({
      label: 'vgm-inst-compute-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'uniform' } },
        { binding: 1, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 5, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 6, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
        { binding: 7, visibility: GPUShaderStage.COMPUTE, buffer: { type: 'storage' } },
      ],
    });
    const compLayout = device.createPipelineLayout({ bindGroupLayouts: [this.computeBGL] });

    this.resetPipeline = device.createComputePipeline({
      label: 'vgm-inst-reset',
      layout: compLayout,
      compute: { module, entryPoint: 'reset_inst_indirect' },
    });
    this.cullPipeline = device.createComputePipeline({
      label: 'vgm-inst-cull',
      layout: compLayout,
      compute: { module, entryPoint: 'cull_instanced' },
    });

    this.renderBGL = device.createBindGroupLayout({
      label: 'vgm-inst-render-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 2, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 3, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 4, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
        { binding: 5, visibility: GPUShaderStage.FRAGMENT, buffer: { type: 'read-only-storage' } },
        { binding: 6, visibility: GPUShaderStage.FRAGMENT, texture: { sampleType: 'float' } },
        { binding: 7, visibility: GPUShaderStage.FRAGMENT, sampler: { type: 'filtering' } },
      ],
    });
    const rendLayout = device.createPipelineLayout({ bindGroupLayouts: [this.renderBGL, worldLightBGL] });

    this.renderPipeline = device.createRenderPipeline({
      label: 'vgm-inst-render',
      layout: rendLayout,
      vertex: { module, entryPoint: 'vs_inst_main' },
      fragment: {
        module,
        entryPoint: 'fs_inst_main',
        targets: [{ format: colorFormat }],
      },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
      },
    });
  }

  async loadPlacements(placements: PhotoInstancePlacement[]): Promise<void> {
    this.clear();
    if (placements.length === 0) return;

    const byAsset = new Map<string, PhotoInstancePlacement[]>();
    for (const p of placements) {
      if (!byAsset.has(p.asset)) byAsset.set(p.asset, []);
      byAsset.get(p.asset)!.push(p);
    }

    const texScaleByAsset: Record<string, number> = {
      ph_coastal_cliff: 0.028,
      ph_coast_rocks: 0.024,
      ph_boulder: 0.22,
    };

    const loadTasks = Array.from(byAsset.entries()).map(async ([assetId, list]) => {
      const [metaResp, diffTex] = await Promise.all([
        fetch(`/api/assets/${encodeURIComponent(assetId)}/meta`),
        loadImageTexture(this.device, `/assets/${assetId}_diff.jpg`, `vgm-diff-${assetId}`),
      ]);
      if (!metaResp.ok) throw new Error(`Failed to fetch ${assetId} meta: HTTP ${metaResp.status}`);
      const metaBuf = await metaResp.arrayBuffer();
      if (this.destroyed) {
        diffTex.destroy();
        return null;
      }

      const meta = parseVgmMetaPrefix(assetId, metaBuf);
      // Compact 3 MB shared VRAM pool per photogrammetry formation (all instances share ONE pool!)
      const pool = new GpuPagePool(this.device, meta, 3 * 1024 * 1024);
      const streaming = new StreamingManager(meta, pool);
      const feedback = new GpuFeedbackRing(this.device, meta.header.totalPages, meta.header.totalGroups);

      const uniformArr = new ArrayBuffer(INST_UNIFORM_BYTES);
      const uniformF32 = new Float32Array(uniformArr);
      const uniformU32 = new Uint32Array(uniformArr);
      const uniformBuf = this.device.createBuffer({
        label: `vgm-inst-u-${assetId}`,
        size: INST_UNIFORM_BYTES,
        usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
      });

      const clusterMetaBuf = this.device.createBuffer({
        label: `vgm-inst-cm-${assetId}`,
        size: meta.clusterMetaBytes.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(
        clusterMetaBuf,
        0,
        meta.clusterMetaBytes.buffer,
        meta.clusterMetaBytes.byteOffset,
        meta.clusterMetaBytes.byteLength
      );

      const instF32 = new Float32Array(list.length * 8);
      const ts = texScaleByAsset[assetId] ?? 0.1;
      for (let i = 0; i < list.length; i++) {
        const it = list[i];
        instF32[i * 8 + 0] = it.pos[0];
        instF32[i * 8 + 1] = it.pos[1];
        instF32[i * 8 + 2] = it.pos[2];
        instF32[i * 8 + 3] = it.scale;
        instF32[i * 8 + 4] = Math.cos(it.rotY);
        instF32[i * 8 + 5] = Math.sin(it.rotY);
        instF32[i * 8 + 6] = ts;
        instF32[i * 8 + 7] = assetId === 'ph_coast_rocks' ? 2.15 : 1.0; // Tall dramatic Pacific sea stacks!
      }
      const instancesBuf = this.device.createBuffer({
        label: `vgm-inst-xform-${assetId}`,
        size: instF32.byteLength,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
      });
      this.device.queue.writeBuffer(instancesBuf, 0, instF32);

      const maxVisible = Math.min(65536, Math.max(1024, meta.header.totalClusters * list.length));
      const visibleBuf = this.device.createBuffer({
        label: `vgm-inst-vis-${assetId}`,
        size: maxVisible * 16,
        usage: GPUBufferUsage.STORAGE,
      });
      const ctrlBuf = this.device.createBuffer({
        label: `vgm-inst-ctrl-${assetId}`,
        size: 48,
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.INDIRECT | GPUBufferUsage.COPY_SRC,
      });
      const groupReqBuf = this.device.createBuffer({
        label: `vgm-inst-req-${assetId}`,
        size: Math.max(4, meta.header.totalGroups * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });
      const pageUseBuf = this.device.createBuffer({
        label: `vgm-inst-use-${assetId}`,
        size: Math.max(4, meta.header.totalPages * 4),
        usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
      });

      const computeBG = this.device.createBindGroup({
        layout: this.computeBGL,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: clusterMetaBuf } },
          { binding: 2, resource: { buffer: pool.pageTableBuffer } },
          { binding: 3, resource: { buffer: instancesBuf } },
          { binding: 4, resource: { buffer: visibleBuf } },
          { binding: 5, resource: { buffer: ctrlBuf } },
          { binding: 6, resource: { buffer: groupReqBuf } },
          { binding: 7, resource: { buffer: pageUseBuf } },
        ],
      });

      const renderBG = this.device.createBindGroup({
        layout: this.renderBGL,
        entries: [
          { binding: 0, resource: { buffer: uniformBuf } },
          { binding: 1, resource: { buffer: clusterMetaBuf } },
          { binding: 2, resource: { buffer: visibleBuf } },
          { binding: 3, resource: { buffer: pool.pagePoolBuffer } },
          { binding: 4, resource: { buffer: instancesBuf } },
          { binding: 5, resource: { buffer: pool.pageLoadFramesBuffer } },
          { binding: 6, resource: diffTex.createView() },
          { binding: 7, resource: this.sampler },
        ],
      });

      return {
        assetId,
        meta,
        pool,
        streaming,
        feedback,
        instanceCount: list.length,
        maxVisible,
        uniformBuf,
        uniformArr,
        uniformF32,
        uniformU32,
        clusterMetaBuf,
        instancesBuf,
        visibleBuf,
        ctrlBuf,
        groupReqBuf,
        pageUseBuf,
        diffTex,
        computeBG,
        renderBG,
      } as AssetGroupState;
    });

    const loaded = await Promise.all(loadTasks);
    this.groups = loaded.filter((g): g is AssetGroupState => g !== null);
  }

  hasAssets(): boolean {
    return this.groups.length > 0;
  }

  prepareAndCull(
    encoder: GPUCommandEncoder,
    frameIndex: number,
    viewProj: Mat4,
    frustumPlanes: Float32Array,
    renderEye: Vec3,
    cullEye: Vec3,
    projScale: number,
    errorThresholdPx: number,
    visMode: number,
    flags: number,
    transportMode: TransportMode,
    netSim: NetworkSimulationConfig
  ): number {
    let uploadedBytes = 0;
    if (this.groups.length === 0) return 0;

    const cPass = encoder.beginComputePass({ label: 'vgm-inst-cull-pass' });
    for (const g of this.groups) {
      g.streaming.transportMode = transportMode;
      g.streaming.netSim = netSim;
      const up = g.streaming.flushReadyInstalls(frameIndex);
      uploadedBytes += up.bytesUploaded + INST_UNIFORM_BYTES;

      const f = g.uniformF32;
      const u32 = g.uniformU32;
      f.set(viewProj, 0);
      f.set(frustumPlanes, 16);
      f[40] = renderEye[0]; f[41] = renderEye[1]; f[42] = renderEye[2]; f[43] = projScale;
      f[44] = cullEye[0];   f[45] = cullEye[1];   f[46] = cullEye[2];   f[47] = errorThresholdPx;
      f[48] = g.meta.header.aabbMin[0];
      f[49] = g.meta.header.aabbMin[1];
      f[50] = g.meta.header.aabbMin[2];
      u32[51] = g.pool.pageStrideWords;
      f[52] = g.meta.header.aabbExtent[0];
      f[53] = g.meta.header.aabbExtent[1];
      f[54] = g.meta.header.aabbExtent[2];
      u32[55] = g.meta.header.totalClusters;
      u32[56] = frameIndex;
      u32[57] = visMode;
      u32[58] = flags;
      u32[59] = g.maxVisible;
      u32[60] = g.instanceCount;
      u32[61] = g.pool.groupBitsWordOffset;
      u32[62] = g.meta.header.totalClusters;
      u32[63] = 0;

      this.device.queue.writeBuffer(g.uniformBuf, 0, g.uniformArr);

      cPass.setBindGroup(0, g.computeBG);
      cPass.setPipeline(this.resetPipeline);
      cPass.dispatchWorkgroups(1);
      cPass.setPipeline(this.cullPipeline);
      const totalWork = g.meta.header.totalClusters * g.instanceCount;
      cPass.dispatchWorkgroups(Math.ceil(totalWork / 64));
    }
    cPass.end();
    return uploadedBytes;
  }

  encodeRenderPass(pass: GPURenderPassEncoder, worldLightBG: GPUBindGroup): void {
    if (this.groups.length === 0) return;
    pass.setPipeline(this.renderPipeline);
    pass.setBindGroup(1, worldLightBG);
    for (const g of this.groups) {
      pass.setBindGroup(0, g.renderBG);
      pass.drawIndirect(g.ctrlBuf, 0);
    }
  }

  encodeFeedbackAndCollect(encoder: GPUCommandEncoder, frameIndex: number): Array<{ g: AssetGroupState; slot: number }> {
    const slots: Array<{ g: AssetGroupState; slot: number }> = [];
    for (const g of this.groups) {
      const active = !g.streaming.isConverged() || frameIndex < 30;
      const interval = active ? 2 : 16;
      const slot = g.feedback.encodeIfReady(
        encoder,
        g.ctrlBuf,
        16,
        g.groupReqBuf,
        g.pageUseBuf,
        frameIndex,
        interval
      );
      if (slot >= 0) slots.push({ g, slot });
    }
    return slots;
  }

  beginFeedbackReadbacks(pending: Array<{ g: AssetGroupState; slot: number }>, submittedFrame: number): void {
    for (const { g, slot } of pending) {
      g.feedback.beginAsyncReadback(slot, (snap) => {
        g.streaming.onGpuFeedback(snap.groupRequests, snap.pageLastUsed, submittedFrame);
      });
    }
  }

  resetAllPoolsToRoot(): void {
    for (const g of this.groups) {
      g.streaming.resetCountersAndAbort();
      g.pool.resetToRootOnly();
      g.feedback.clearLatest();
    }
  }

  notifyCameraChanged(): void {
    for (const g of this.groups) {
      g.pool.notifyCameraOrLodChanged();
    }
  }

  getAggregateStats(): InstancedVgmStats {
    let effectiveSourceTriangles = 0;
    let visibleTriangles = 0;
    let visibleClusters = 0;
    let residentBytes = 0;
    let poolBudgetBytes = 0;
    let wireBytes = 0;
    let inFlightPages = 0;
    for (const g of this.groups) {
      effectiveSourceTriangles += g.meta.header.sourceTriangleCount * g.instanceCount;
      const fb = g.feedback.getLatest();
      if (fb) {
        visibleTriangles += fb.stats.visibleTriangles;
        visibleClusters += fb.stats.visibleClusters;
      }
      const ps = g.pool.getStats();
      residentBytes += ps.residentGeometryBytes;
      poolBudgetBytes += ps.poolAllocatedBytes;
      const ss = g.streaming.getStats();
      wireBytes += ss.totalWireBytes;
      inFlightPages += ss.inFlightPages;
    }
    return {
      effectiveSourceTriangles,
      visibleTriangles,
      visibleClusters,
      residentBytes,
      poolBudgetBytes,
      wireBytes,
      inFlightPages,
    };
  }

  clear(): void {
    for (const g of this.groups) {
      g.streaming.destroy();
      g.pool.destroy();
      g.feedback.destroy();
      g.uniformBuf.destroy();
      g.clusterMetaBuf.destroy();
      g.instancesBuf.destroy();
      g.visibleBuf.destroy();
      g.ctrlBuf.destroy();
      g.groupReqBuf.destroy();
      g.pageUseBuf.destroy();
      g.diffTex.destroy();
    }
    this.groups = [];
  }

  destroy(): void {
    this.destroyed = true;
    this.clear();
  }
}
