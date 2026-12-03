export interface IndexedMeshGeometry {
  vertices: Float32Array; // 12 floats/vertex (48 B)
  indices: Uint32Array;
  vertexCount: number;
  indexCount: number;
}

export interface ConceptCarAsset {
  body: IndexedMeshGeometry;
  wheels: [
    IndexedMeshGeometry,
    IndexedMeshGeometry,
    IndexedMeshGeometry,
    IndexedMeshGeometry,
  ];
  brakeLights: IndexedMeshGeometry;
  wheelPivots: [
    [number, number, number],
    [number, number, number],
    [number, number, number],
    [number, number, number],
  ];
}

/**
 * Load compact indexed CAR2 binary extracted from Khronos Studio `CarConcept.glb` (~203,661 studio tris!).
 * Layout:
 *   0..3:   "CAR2" magic
 *   4..51:  6 x (u32 vertCount, u32 indexCount) for [body, FL, FR, RL, RR, brakeLights]
 *   52..99: 4 x 3 f32 exact wheel pivots (+X=Left, +Y=Up, +Z=Forward)
 *   100..:  for each bucket: float32[vertCount * 12], uint32[indexCount]
 */
export async function loadConceptCarAsset(url = '/assets/concept_car.bin'): Promise<ConceptCarAsset> {
  const resp = await fetch(url);
  if (!resp.ok) {
    throw new Error(`Failed to fetch concept car ${url}: HTTP ${resp.status}`);
  }
  const buf = await resp.arrayBuffer();
  const dv = new DataView(buf);
  const magic = String.fromCharCode(dv.getUint8(0), dv.getUint8(1), dv.getUint8(2), dv.getUint8(3));
  if (magic !== 'CAR2') {
    throw new Error(`Unexpected concept_car.bin magic: ${magic}`);
  }

  let off = 4;
  const counts: Array<{ vc: number; ic: number }> = [];
  for (let i = 0; i < 6; i++) {
    const vc = dv.getUint32(off, true);
    const ic = dv.getUint32(off + 4, true);
    counts.push({ vc, ic });
    off += 8;
  }

  const pivots: Array<[number, number, number]> = [];
  for (let i = 0; i < 4; i++) {
    pivots.push([
      dv.getFloat32(off, true),
      dv.getFloat32(off + 4, true),
      dv.getFloat32(off + 8, true),
    ]);
    off += 12;
  }

  const buckets: IndexedMeshGeometry[] = [];
  for (let i = 0; i < 6; i++) {
    const { vc, ic } = counts[i];
    const vBytes = vc * 12 * 4;
    const iBytes = ic * 4;
    const vertices = new Float32Array(buf, off, vc * 12);
    off += vBytes;
    const indices = new Uint32Array(buf, off, ic);
    off += iBytes;
    buckets.push({ vertices, indices, vertexCount: vc, indexCount: ic });
  }

  return {
    body: buckets[0],
    wheels: [buckets[1], buckets[2], buckets[3], buckets[4]],
    brakeLights: buckets[5],
    wheelPivots: [pivots[0], pivots[1], pivots[2], pivots[3]],
  };
}
