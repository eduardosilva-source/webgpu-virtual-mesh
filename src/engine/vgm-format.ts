import type { CameraPose, Vec3 } from './math.ts';

export const VGM_MAGIC = 0x314d4756; // "VGM1"
export const INVALID_PAGE = 0xffffffff;
export const CLUSTER_META_BYTES = 80;
export const MAX_CLUSTER_TRIS = 128;

export interface VgmCatalogEntry {
  id: string;
  title: string;
  subtitle: string;
  defaultCamera: CameraPose;
  fileSizeBytes: number;
  sourceTriangleCount: number;
  sourceVertexCount: number;
  totalDagTriangles: number;
  totalClusters: number;
  totalPages: number;
  maxLodLevel: number;
  maxPageBytes: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
  metaPrefixBytes: number;
}

export interface VgmHeader {
  version: number;
  flags: number;
  totalClusters: number;
  totalPages: number;
  rootPageCount: number;
  maxLodLevel: number;
  sourceTriangleCount: number;
  sourceVertexCount: number;
  totalDagTriangles: number;
  maxPageBytes: number;
  totalPageDeps: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
  aabbExtent: Vec3;
  clusterMetaOffset: number;
  pageTableOffset: number;
  pageDepsOffset: number;
  pageDataOffset: number;
}

export interface PageDirEntry {
  pageId: number;
  byteOffset: number;
  byteSize: number;
  clusterStart: number;
  clusterCount: number;
  depOffset: number;
  depCount: number;
  lodLevel: number;
  deps: number[];
}

export interface VgmMetadata {
  assetId: string;
  header: VgmHeader;
  clusterMetaBytes: Uint8Array; // Exact 80-byte-stride GPU-ready buffer
  pages: PageDirEntry[];
  rootPagesData: Map<number, Uint8Array>;
  lod0PageIds: number[];
  initialBytesDownloaded: number;
}

export function parseVgmMetaPrefix(assetId: string, buffer: ArrayBuffer): VgmMetadata {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== VGM_MAGIC) {
    throw new Error(`Invalid .vgm magic: 0x${magic.toString(16)}`);
  }

  const aabbMin: Vec3 = [
    dv.getFloat32(48, true),
    dv.getFloat32(52, true),
    dv.getFloat32(56, true),
  ];
  const aabbMax: Vec3 = [
    dv.getFloat32(64, true),
    dv.getFloat32(68, true),
    dv.getFloat32(72, true),
  ];

  const header: VgmHeader = {
    version: dv.getUint32(4, true),
    flags: dv.getUint32(8, true),
    totalClusters: dv.getUint32(12, true),
    totalPages: dv.getUint32(16, true),
    rootPageCount: dv.getUint32(20, true),
    maxLodLevel: dv.getUint32(24, true),
    sourceTriangleCount: dv.getUint32(28, true),
    sourceVertexCount: dv.getUint32(32, true),
    totalDagTriangles: dv.getUint32(36, true),
    maxPageBytes: dv.getUint32(40, true),
    totalPageDeps: dv.getUint32(44, true),
    aabbMin,
    aabbMax,
    aabbExtent: [
      Math.max(aabbMax[0] - aabbMin[0], 1e-5),
      Math.max(aabbMax[1] - aabbMin[1], 1e-5),
      Math.max(aabbMax[2] - aabbMin[2], 1e-5),
    ],
    clusterMetaOffset: Number(dv.getBigUint64(80, true)),
    pageTableOffset: Number(dv.getBigUint64(88, true)),
    pageDepsOffset: Number(dv.getBigUint64(96, true)),
    pageDataOffset: Number(dv.getBigUint64(104, true)),
  };

  // Slice GPU-ready ClusterMeta table directly without CPU unpacking
  const clusterMetaByteLen = header.totalClusters * CLUSTER_META_BYTES;
  const clusterMetaBytes = new Uint8Array(buffer, header.clusterMetaOffset, clusterMetaByteLen);

  // Read flat PageDeps u32 array
  const flatDeps = new Uint32Array(
    buffer,
    header.pageDepsOffset,
    header.totalPageDeps
  );

  // Parse PageDirectory entries
  const pages: PageDirEntry[] = new Array(header.totalPages);
  const lod0PageIds: number[] = [];

  for (let i = 0; i < header.totalPages; i++) {
    const off = header.pageTableOffset + i * 32;
    const depOffset = dv.getUint32(off + 20, true);
    const depCount = dv.getUint32(off + 24, true);
    const lodLevel = dv.getUint32(off + 28, true);
    const deps: number[] = new Array(depCount);
    for (let d = 0; d < depCount; d++) {
      deps[d] = flatDeps[depOffset + d];
    }
    pages[i] = {
      pageId: i,
      byteOffset: Number(dv.getBigUint64(off, true)),
      byteSize: dv.getUint32(off + 8, true),
      clusterStart: dv.getUint32(off + 12, true),
      clusterCount: dv.getUint32(off + 16, true),
      depOffset,
      depCount,
      lodLevel,
      deps,
    };
    if (lodLevel === 0) {
      lod0PageIds.push(i);
    }
  }

  // Extract root page(s) included in the prefix
  const rootPagesData = new Map<number, Uint8Array>();
  for (let r = 0; r < header.rootPageCount; r++) {
    const p = pages[r];
    if (p.byteOffset + p.byteSize <= buffer.byteLength) {
      // Copy into standalone 4-byte-aligned buffer so the prefix buffer can be GC'd after GPU upload
      const copy = new Uint8Array(p.byteSize);
      copy.set(new Uint8Array(buffer, p.byteOffset, p.byteSize));
      rootPagesData.set(r, copy);
    }
  }

  return {
    assetId,
    header,
    clusterMetaBytes,
    pages,
    rootPagesData,
    lod0PageIds,
    initialBytesDownloaded: buffer.byteLength,
  };
}
