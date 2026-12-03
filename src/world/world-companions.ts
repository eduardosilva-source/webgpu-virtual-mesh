import type { Mat4, Vec3 } from '../engine/math.ts';
import worldSceneWgsl from '../engine/shaders/world_scene.wgsl?raw';
import type { WorldLightingResources } from '../engine/world-lighting.ts';
import {
  type HypercarController,
  type MeshGeometry,
} from './car.ts';
import { buildBigSurBridgesAndProps } from './bixby-bridge.ts';
import { loadConceptCarAsset, type IndexedMeshGeometry } from './concept-car-loader.ts';
import { buildStudioHypercarGeometry } from './hypercar-mesh.ts';
import { buildFrustumWireframeVertices, buildSolarisTrackProps } from './props.ts';
import type { SolarisTrack } from './track.ts';
import { buildMontereyCypressGeometry, loadBigSurTreeInstances } from './trees.ts';

const SCENE_UNIFORM_BYTES = 112; // mat4x4(64) + vec4(16) + vec4(16) + vec4(16)
const OBJ_STRIDE_BYTES = 256; // universal WebGPU minUniformBufferOffsetAlignment
const MAX_OBJECTS = 8; // 0:props, 1:carBody, 2:brakeLights, 3:boostFlames, 4..7:wheels
const FRUSTUM_VERT_COUNT = 32; // 16 line segments

const IDENTITY_MAT4 = new Float32Array([
  1, 0, 0, 0,
  0, 1, 0, 0,
  0, 0, 1, 0,
  0, 0, 0, 1,
]);

// Dedicated minimal depth-only shadow caster shader (zero bind-group overlap with main pass!)
const SHADOW_CASTER_WGSL = /* wgsl */ `
struct ShadowU {
  viewProj: mat4x4<f32>,
};
struct ObjU {
  model: mat4x4<f32>,
  emissiveBoost: vec4<f32>,
};
struct TreeInst {
  posAndScale: vec4<f32>,
  rotAndTint: vec4<f32>,
};

@group(0) @binding(0) var<uniform> sh: ShadowU;
@group(1) @binding(0) var<uniform> obj: ObjU;
@group(1) @binding(1) var<storage, read> trees: array<TreeInst>;

@vertex
fn vs_shadow_mesh(@location(0) pos: vec3<f32>) -> @builtin(position) vec4<f32> {
  return sh.viewProj * (obj.model * vec4<f32>(pos, 1.0));
}

@vertex
fn vs_shadow_tree(
  @location(0) pos: vec3<f32>,
  @builtin(instance_index) instIdx: u32
) -> @builtin(position) vec4<f32> {
  let tr = trees[instIdx];
  let sc = tr.posAndScale.w;
  let c = tr.rotAndTint.x;
  let s = tr.rotAndTint.y;
  let tint = tr.rotAndTint.z;
  let scXZ = sc * (0.86 + 0.34 * fract(tint * 3.7));
  let scY  = sc * (0.88 + 0.30 * fract(tint * 2.3 + 0.4));
  let rx = (pos.x * c + pos.z * s) * scXZ;
  let ry = pos.y * scY;
  let rz = (-pos.x * s + pos.z * c) * scXZ;
  return sh.viewProj * vec4<f32>(tr.posAndScale.xyz + vec3<f32>(rx, ry, rz), 1.0);
}
`;

interface GpuMeshDraw {
  vb: GPUBuffer;
  ib: GPUBuffer | null;
  count: number; // indexCount if ib !== null, else vertexCount
}

export class WorldCompanionsRenderer {
  private readonly device: GPUDevice;
  private readonly track: SolarisTrack;
  private readonly worldLighting: WorldLightingResources;

  private readonly sceneUniformBuf: GPUBuffer;
  private readonly sceneF32 = new Float32Array(SCENE_UNIFORM_BYTES / 4);
  private readonly objUniformBuf: GPUBuffer;
  private readonly objF32 = new Float32Array((OBJ_STRIDE_BYTES * MAX_OBJECTS) / 4);
  private readonly shadowUniformBuf: GPUBuffer;

  private readonly sceneBG: GPUBindGroup;
  private readonly objBG: GPUBindGroup;
  private readonly shadowProjBG: GPUBindGroup;
  private readonly shadowObjBG: GPUBindGroup;
  private readonly treeBGL: GPUBindGroupLayout;
  private readonly shadowTreeBGL: GPUBindGroupLayout;

  private readonly oceanPipeline: GPURenderPipeline;
  private readonly meshPipeline: GPURenderPipeline;
  private readonly treePipeline: GPURenderPipeline;
  private readonly frustumPipeline: GPURenderPipeline;
  private readonly shadowMeshPipeline: GPURenderPipeline;
  private readonly shadowTreePipeline: GPURenderPipeline;

  private propsMesh: GpuMeshDraw;
  private carBodyMesh: GpuMeshDraw;
  private carWheelMeshes: [GpuMeshDraw, GpuMeshDraw, GpuMeshDraw, GpuMeshDraw];
  private carBrakeMesh: GpuMeshDraw;
  private carBoostMesh: GpuMeshDraw;
  private carShadowQuadMesh: GpuMeshDraw;
  private sharedProceduralWheel = true;

  // 4,200 instanced California Monterey Cypress & Coastal Pine trees!
  private treeMesh: GpuMeshDraw;
  private treeInstBuf: GPUBuffer | null = null;
  private treeBG: GPUBindGroup | null = null;
  private shadowTreeBG: GPUBindGroup | null = null;
  private treeInstanceCount = 0;

  private readonly frustumBuf: GPUBuffer;
  private destroyed = false;

  constructor(
    device: GPUDevice,
    colorFormat: GPUTextureFormat,
    worldLighting: WorldLightingResources,
    track: SolarisTrack
  ) {
    this.device = device;
    this.track = track;
    this.worldLighting = worldLighting;

    const module = device.createShaderModule({
      label: 'vgm-world-scene-shader',
      code: worldSceneWgsl,
    });
    const shadowModule = device.createShaderModule({
      label: 'vgm-shadow-caster-shader',
      code: SHADOW_CASTER_WGSL,
    });

    this.sceneUniformBuf = device.createBuffer({
      label: 'vgm-world-scene-u',
      size: SCENE_UNIFORM_BYTES,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.objUniformBuf = device.createBuffer({
      label: 'vgm-world-obj-u',
      size: OBJ_STRIDE_BYTES * MAX_OBJECTS,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });
    this.shadowUniformBuf = device.createBuffer({
      label: 'vgm-shadow-proj-u',
      size: 64,
      usage: GPUBufferUsage.UNIFORM | GPUBufferUsage.COPY_DST,
    });

    const sceneBGL = device.createBindGroupLayout({
      label: 'vgm-world-scene-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform' },
        },
      ],
    });
    const objBGL = device.createBindGroupLayout({
      label: 'vgm-world-obj-bgl',
      entries: [
        {
          binding: 0,
          visibility: GPUShaderStage.VERTEX | GPUShaderStage.FRAGMENT,
          buffer: { type: 'uniform', hasDynamicOffset: true },
        },
      ],
    });
    this.treeBGL = device.createBindGroupLayout({
      label: 'vgm-world-tree-bgl',
      entries: [
        {
          binding: 1,
          visibility: GPUShaderStage.VERTEX,
          buffer: { type: 'read-only-storage' },
        },
      ],
    });
    const shadowProjBGL = device.createBindGroupLayout({
      label: 'vgm-shadow-proj-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform' } },
      ],
    });
    const shadowObjBGL = device.createBindGroupLayout({
      label: 'vgm-shadow-obj-bgl',
      entries: [
        { binding: 0, visibility: GPUShaderStage.VERTEX, buffer: { type: 'uniform', hasDynamicOffset: true } },
      ],
    });
    this.shadowTreeBGL = device.createBindGroupLayout({
      label: 'vgm-shadow-tree-bgl',
      entries: [
        { binding: 1, visibility: GPUShaderStage.VERTEX, buffer: { type: 'read-only-storage' } },
      ],
    });

    this.sceneBG = device.createBindGroup({
      layout: sceneBGL,
      entries: [{ binding: 0, resource: { buffer: this.sceneUniformBuf } }],
    });
    this.objBG = device.createBindGroup({
      layout: objBGL,
      entries: [{ binding: 0, resource: { buffer: this.objUniformBuf, offset: 0, size: 80 } }],
    });
    this.shadowProjBG = device.createBindGroup({
      layout: shadowProjBGL,
      entries: [{ binding: 0, resource: { buffer: this.shadowUniformBuf } }],
    });
    this.shadowObjBG = device.createBindGroup({
      layout: shadowObjBGL,
      entries: [{ binding: 0, resource: { buffer: this.objUniformBuf, offset: 0, size: 80 } }],
    });

    const wlBGL = worldLighting.bindGroupLayout;
    const oceanLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneBGL, wlBGL] });
    const meshLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneBGL, wlBGL, objBGL] });
    const treeLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneBGL, wlBGL, this.treeBGL] });
    const frustumLayout = device.createPipelineLayout({ bindGroupLayouts: [sceneBGL] });

    const vertexLayout48: GPUVertexBufferLayout = {
      arrayStride: 48,
      attributes: [
        { shaderLocation: 0, offset: 0, format: 'float32x3' },
        { shaderLocation: 1, offset: 12, format: 'float32x3' },
        { shaderLocation: 2, offset: 24, format: 'float32x3' },
        { shaderLocation: 3, offset: 36, format: 'float32x3' },
      ],
    };
    const shadowVertexLayout48: GPUVertexBufferLayout = {
      arrayStride: 48,
      attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }],
    };

    this.oceanPipeline = device.createRenderPipeline({
      label: 'vgm-world-ocean',
      layout: oceanLayout,
      vertex: { module, entryPoint: 'vs_ocean' },
      fragment: { module, entryPoint: 'fs_ocean', targets: [{ format: colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.meshPipeline = device.createRenderPipeline({
      label: 'vgm-world-mesh',
      layout: meshLayout,
      vertex: { module, entryPoint: 'vs_mesh', buffers: [vertexLayout48] },
      fragment: { module, entryPoint: 'fs_mesh', targets: [{ format: colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.treePipeline = device.createRenderPipeline({
      label: 'vgm-world-trees',
      layout: treeLayout,
      vertex: { module, entryPoint: 'vs_tree', buffers: [vertexLayout48] },
      fragment: { module, entryPoint: 'fs_mesh', targets: [{ format: colorFormat }] },
      primitive: { topology: 'triangle-list', cullMode: 'back', frontFace: 'ccw' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: true, depthCompare: 'less' },
    });

    this.shadowMeshPipeline = device.createRenderPipeline({
      label: 'vgm-shadow-mesh',
      layout: device.createPipelineLayout({ bindGroupLayouts: [shadowProjBGL, shadowObjBGL] }),
      vertex: { module: shadowModule, entryPoint: 'vs_shadow_mesh', buffers: [shadowVertexLayout48] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.0,
      },
    });

    this.shadowTreePipeline = device.createRenderPipeline({
      label: 'vgm-shadow-trees',
      layout: device.createPipelineLayout({ bindGroupLayouts: [shadowProjBGL, this.shadowTreeBGL] }),
      vertex: { module: shadowModule, entryPoint: 'vs_shadow_tree', buffers: [shadowVertexLayout48] },
      primitive: { topology: 'triangle-list', cullMode: 'none' },
      depthStencil: {
        format: 'depth32float',
        depthWriteEnabled: true,
        depthCompare: 'less',
        depthBias: 2,
        depthBiasSlopeScale: 2.2,
      },
    });

    this.frustumPipeline = device.createRenderPipeline({
      label: 'vgm-world-frustum',
      layout: frustumLayout,
      vertex: {
        module,
        entryPoint: 'vs_frustum',
        buffers: [{ arrayStride: 12, attributes: [{ shaderLocation: 0, offset: 0, format: 'float32x3' }] }],
      },
      fragment: {
        module,
        entryPoint: 'fs_frustum',
        targets: [
          {
            format: colorFormat,
            blend: {
              color: { srcFactor: 'src-alpha', dstFactor: 'one-minus-src-alpha', operation: 'add' },
              alpha: { srcFactor: 'one', dstFactor: 'one-minus-src-alpha', operation: 'add' },
            },
          },
        ],
      },
      primitive: { topology: 'line-list' },
      depthStencil: { format: 'depth32float', depthWriteEnabled: false, depthCompare: 'less-equal' },
    });

    const propsGeo =
      track.kind === 'bigsur' ? buildBigSurBridgesAndProps(track) : buildSolarisTrackProps(track);
    this.propsMesh = this.uploadUnindexed('vgm-world-props-vb', propsGeo);

    // Start immediately with procedural hypercar; upgraded to real 203K-tri Khronos CarConcept in loadRichAssets()!
    const carGeos = buildStudioHypercarGeometry();
    this.carBodyMesh = this.uploadUnindexed('vgm-car-body-vb', carGeos.body);
    const procWheel = this.uploadUnindexed('vgm-car-wheel-vb', carGeos.wheel);
    this.carWheelMeshes = [procWheel, procWheel, procWheel, procWheel];
    this.carBrakeMesh = this.uploadUnindexed('vgm-car-brake-vb', carGeos.brakeLights);
    this.carBoostMesh = this.uploadUnindexed('vgm-car-boost-vb', carGeos.boostFlames);

    // Subtle dark grounded ambient-occlusion pad under car chassis (y=0.035m, upward CCW)
    const sqVerts = new Float32Array([
      -1.15, 0.035, -2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
      -1.15, 0.035,  2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
       1.15, 0.035,  2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
      -1.15, 0.035, -2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
       1.15, 0.035,  2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
       1.15, 0.035, -2.35,  0, 1, 0,  0.008, 0.009, 0.012,  0.0, 0.96, 0.0,
    ]);
    this.carShadowQuadMesh = this.uploadUnindexed('vgm-car-ao-quad', { vertices: sqVerts, vertexCount: 6 });

    // Sculpted Monterey Cypress / Coastal Pine tree mesh
    this.treeMesh = this.uploadUnindexed('vgm-cypress-tree-vb', buildMontereyCypressGeometry());

    this.frustumBuf = device.createBuffer({
      label: 'vgm-frustum-lines-vb',
      size: FRUSTUM_VERT_COUNT * 12,
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
  }

  private uploadUnindexed(label: string, geo: MeshGeometry): GpuMeshDraw {
    const vb = this.device.createBuffer({
      label,
      size: Math.max(48, geo.vertices.byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      vb,
      0,
      geo.vertices.buffer as ArrayBuffer,
      geo.vertices.byteOffset,
      geo.vertices.byteLength
    );
    return { vb, ib: null, count: geo.vertexCount };
  }

  private uploadIndexed(label: string, geo: IndexedMeshGeometry): GpuMeshDraw {
    const vb = this.device.createBuffer({
      label: `${label}-vb`,
      size: Math.max(48, geo.vertices.byteLength),
      usage: GPUBufferUsage.VERTEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      vb,
      0,
      geo.vertices.buffer as ArrayBuffer,
      geo.vertices.byteOffset,
      geo.vertices.byteLength
    );
    const ib = this.device.createBuffer({
      label: `${label}-ib`,
      size: Math.max(4, geo.indices.byteLength),
      usage: GPUBufferUsage.INDEX | GPUBufferUsage.COPY_DST,
    });
    this.device.queue.writeBuffer(
      ib,
      0,
      geo.indices.buffer as ArrayBuffer,
      geo.indices.byteOffset,
      geo.indices.byteLength
    );
    return { vb, ib, count: geo.indexCount };
  }

  private destroyMesh(m: GpuMeshDraw): void {
    m.vb.destroy();
    m.ib?.destroy();
  }

  private drawMesh(pass: GPURenderPassEncoder, m: GpuMeshDraw): void {
    if (m.count === 0) return;
    pass.setVertexBuffer(0, m.vb);
    if (m.ib) {
      pass.setIndexBuffer(m.ib, 'uint32');
      pass.drawIndexed(m.count);
    } else {
      pass.draw(m.count);
    }
  }

  /**
   * Load the real 203,661-tri Khronos Studio Concept Supercar (`assets/concept_car.bin`) AND
   * 4,200 real-location Big Sur Monterey Cypress & Coastal Pine trees (`assets/big_sur_trees.bin`)!
   */
  async loadRichAssets(car: HypercarController): Promise<void> {
    const tasks: Promise<void>[] = [];

    tasks.push(
      loadConceptCarAsset('/assets/concept_car.bin')
        .then((asset) => {
          if (this.destroyed) return;
          this.destroyMesh(this.carBodyMesh);
          if (this.sharedProceduralWheel) {
            this.destroyMesh(this.carWheelMeshes[0]);
          } else {
            for (const w of this.carWheelMeshes) this.destroyMesh(w);
          }
          this.destroyMesh(this.carBrakeMesh);

          this.carBodyMesh = this.uploadIndexed('vgm-khronos-body', asset.body);
          this.carWheelMeshes = [
            this.uploadIndexed('vgm-khronos-wfl', asset.wheels[0]),
            this.uploadIndexed('vgm-khronos-wfr', asset.wheels[1]),
            this.uploadIndexed('vgm-khronos-wrl', asset.wheels[2]),
            this.uploadIndexed('vgm-khronos-wrr', asset.wheels[3]),
          ];
          this.carBrakeMesh = this.uploadIndexed('vgm-khronos-brakes', asset.brakeLights);
          this.sharedProceduralWheel = false;
          car.setWheelPivots(asset.wheelPivots);
        })
        .catch((err) => {
          console.warn('[WorldCompanions] Using procedural supercar fallback:', err);
        })
    );

    if (this.track.kind === 'bigsur') {
      tasks.push(
        loadBigSurTreeInstances('/assets/big_sur_trees.bin')
          .then((trees) => {
            if (this.destroyed || trees.count === 0) return;
            this.treeInstBuf?.destroy();
            this.treeInstBuf = this.device.createBuffer({
              label: 'vgm-bigsur-trees-inst',
              size: trees.data.byteLength,
              usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
            });
            this.device.queue.writeBuffer(
              this.treeInstBuf,
              0,
              trees.data.buffer as ArrayBuffer,
              trees.data.byteOffset,
              trees.data.byteLength
            );
            this.treeBG = this.device.createBindGroup({
              label: 'vgm-trees-bg',
              layout: this.treeBGL,
              entries: [{ binding: 1, resource: { buffer: this.treeInstBuf } }],
            });
            this.shadowTreeBG = this.device.createBindGroup({
              label: 'vgm-shadow-trees-bg',
              layout: this.shadowTreeBGL,
              entries: [{ binding: 1, resource: { buffer: this.treeInstBuf } }],
            });
            this.treeInstanceCount = trees.count;
          })
          .catch((err) => {
            console.warn('[WorldCompanions] Failed to load Big Sur forest trees:', err);
          })
      );
    }

    await Promise.all(tasks);
  }

  private setObjSlot(slotIdx: number, mat: Mat4, emissiveScale: number): void {
    const base = (slotIdx * OBJ_STRIDE_BYTES) / 4;
    this.objF32.set(mat, base);
    this.objF32[base + 16] = emissiveScale;
    this.objF32[base + 17] = 1.0;
    this.objF32[base + 18] = 1.0;
    this.objF32[base + 19] = 1.0;
  }

  private uploadObjectUniforms(car: HypercarController): void {
    this.setObjSlot(0, IDENTITY_MAT4, 1.0);
    this.setObjSlot(1, car.bodyMatrix, 1.0);
    this.setObjSlot(2, car.bodyMatrix, car.braking ? 4.8 : 1.95);
    this.setObjSlot(3, car.bodyMatrix, car.boosting ? 3.2 : 0.0);
    for (let i = 0; i < 4; i++) {
      this.setObjSlot(4 + i, car.wheelMatrices[i], 1.0);
    }
    this.device.queue.writeBuffer(this.objUniformBuf, 0, this.objF32);
  }

  updateFrustumGeometry(cullViewProj: Mat4): void {
    const verts = buildFrustumWireframeVertices(cullViewProj);
    this.device.queue.writeBuffer(this.frustumBuf, 0, verts.buffer as ArrayBuffer, 0, verts.byteLength);
  }

  /**
   * Depth-only 2048x2048 directional sun shadow pass (~0.25ms GPU):
   * Renders Bixby Creek Bridge + Guardrails + 203K-tri Khronos Supercar + 4,200 Monterey Cypress trees!
   */
  encodeShadowPass(
    encoder: GPUCommandEncoder,
    shadowViewProj: Mat4,
    car: HypercarController,
    hideCar = false
  ): void {
    this.device.queue.writeBuffer(
      this.shadowUniformBuf,
      0,
      shadowViewProj.buffer as ArrayBuffer,
      shadowViewProj.byteOffset,
      64
    );
    this.uploadObjectUniforms(car);

    const pass = encoder.beginRenderPass({
      label: 'vgm-sun-shadow-pass',
      colorAttachments: [],
      depthStencilAttachment: {
        view: this.worldLighting.shadowMapView,
        depthClearValue: 1.0,
        depthLoadOp: 'clear',
        depthStoreOp: 'store',
      },
    });

    pass.setPipeline(this.shadowMeshPipeline);
    pass.setBindGroup(0, this.shadowProjBG);

    // 1. Bixby Creek Arch Bridge + Highway 1 guardrails
    pass.setBindGroup(1, this.shadowObjBG, [0]);
    this.drawMesh(pass, this.propsMesh);

    // 2. 203K-tri Khronos Concept Supercar (body + 4 wheels)
    if (!hideCar) {
      pass.setBindGroup(1, this.shadowObjBG, [1 * OBJ_STRIDE_BYTES]);
      this.drawMesh(pass, this.carBodyMesh);
      for (let i = 0; i < 4; i++) {
        pass.setBindGroup(1, this.shadowObjBG, [(4 + i) * OBJ_STRIDE_BYTES]);
        this.drawMesh(pass, this.carWheelMeshes[i]);
      }
    }

    // 3. 4,200 Instanced Big Sur Monterey Cypress & Coastal Pine Trees (1 single draw call!)
    if (this.treeInstanceCount > 0 && this.shadowTreeBG) {
      pass.setPipeline(this.shadowTreePipeline);
      pass.setBindGroup(0, this.shadowProjBG);
      pass.setBindGroup(1, this.shadowTreeBG);
      pass.setVertexBuffer(0, this.treeMesh.vb);
      pass.draw(this.treeMesh.count, this.treeInstanceCount);
    }

    pass.end();
  }

  encodePass(
    pass: GPURenderPassEncoder,
    viewProj: Mat4,
    camPos: Vec3,
    sunDir: Vec3,
    worldAabbMinXZ: [number, number],
    worldAabbExtXZ: [number, number],
    timeSec: number,
    visMode: number,
    car: HypercarController,
    drawFrustum: boolean,
    hideCar = false
  ): void {
    // 1. Upload compact scene uniforms (112 B)
    this.sceneF32.set(viewProj, 0);
    this.sceneF32[16] = camPos[0];
    this.sceneF32[17] = camPos[1];
    this.sceneF32[18] = camPos[2];
    this.sceneF32[19] = timeSec;
    this.sceneF32[20] = sunDir[0];
    this.sceneF32[21] = sunDir[1];
    this.sceneF32[22] = sunDir[2];
    this.sceneF32[23] = visMode;
    this.sceneF32[24] = worldAabbMinXZ[0];
    this.sceneF32[25] = worldAabbMinXZ[1];
    this.sceneF32[26] = worldAabbExtXZ[0];
    this.sceneF32[27] = worldAabbExtXZ[1];
    this.device.queue.writeBuffer(this.sceneUniformBuf, 0, this.sceneF32);

    this.uploadObjectUniforms(car);

    const wlBG = this.worldLighting.bindGroup;

    // 2. Animated Golden-Hour Pacific Ocean + Breaking White Coastal Surf!
    pass.setPipeline(this.oceanPipeline);
    pass.setBindGroup(0, this.sceneBG);
    pass.setBindGroup(1, wlBG);
    pass.draw(6);

    // 3. Textured Bixby Creek Concrete Arch Bridge & Coastal Highway 1 Guardrails!
    pass.setPipeline(this.meshPipeline);
    pass.setBindGroup(0, this.sceneBG);
    pass.setBindGroup(1, wlBG);
    pass.setBindGroup(2, this.objBG, [0]);
    this.drawMesh(pass, this.propsMesh);

    // 4. 203K-tri Khronos Concept Supercar (skip chassis in Hood Cam so interior doesn't clip!)
    if (!hideCar) {
      pass.setBindGroup(2, this.objBG, [1 * OBJ_STRIDE_BYTES]);
      this.drawMesh(pass, this.carShadowQuadMesh);
      this.drawMesh(pass, this.carBodyMesh);

      pass.setBindGroup(2, this.objBG, [2 * OBJ_STRIDE_BYTES]);
      this.drawMesh(pass, this.carBrakeMesh);

      if (car.boosting) {
        pass.setBindGroup(2, this.objBG, [3 * OBJ_STRIDE_BYTES]);
        this.drawMesh(pass, this.carBoostMesh);
      }

      for (let i = 0; i < 4; i++) {
        pass.setBindGroup(2, this.objBG, [(4 + i) * OBJ_STRIDE_BYTES]);
        this.drawMesh(pass, this.carWheelMeshes[i]);
      }
    }

    // 5. 4,200 Real-Location Big Sur Monterey Cypress & Coastal Pine Trees (1 single instanced draw call!)
    if (this.treeInstanceCount > 0 && this.treeBG) {
      pass.setPipeline(this.treePipeline);
      pass.setBindGroup(0, this.sceneBG);
      pass.setBindGroup(1, wlBG);
      pass.setBindGroup(2, this.treeBG);
      pass.setVertexBuffer(0, this.treeMesh.vb);
      pass.draw(this.treeMesh.count, this.treeInstanceCount);
    }

    // 6. Glowing Electric-Cyan 3D Frozen Camera Frustum Wireframe (when Freeze & Fly Up is active!)
    if (drawFrustum) {
      pass.setPipeline(this.frustumPipeline);
      pass.setBindGroup(0, this.sceneBG);
      pass.setVertexBuffer(0, this.frustumBuf);
      pass.draw(FRUSTUM_VERT_COUNT);
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.sceneUniformBuf.destroy();
    this.objUniformBuf.destroy();
    this.shadowUniformBuf.destroy();
    this.destroyMesh(this.propsMesh);
    this.destroyMesh(this.carBodyMesh);
    if (this.sharedProceduralWheel) {
      this.destroyMesh(this.carWheelMeshes[0]);
    } else {
      for (const w of this.carWheelMeshes) this.destroyMesh(w);
    }
    this.destroyMesh(this.carBrakeMesh);
    this.destroyMesh(this.carBoostMesh);
    this.destroyMesh(this.carShadowQuadMesh);
    this.destroyMesh(this.treeMesh);
    this.treeInstBuf?.destroy();
    this.frustumBuf.destroy();
  }
}
