import type { CameraPose, Vec3 } from './math.ts';

export const VGM_MAGIC = 0x324d4756; // "VGM2"
export const VGM_FLAG_SOLARIS_WORLD = 1;
export const VGM_FLAG_BIG_SUR_WORLD = 2;
export const VGM_FLAG_PHOTOGRAMMETRY = 3;
export const VGM_FLAG_HAS_UVS = 8;
export const INVALID_PAGE = 0xffff;
export const INVALID_GROUP = 0xffffffff;
export const PAGE_NOT_RESIDENT = 0xffffffff;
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
  totalGroups: number;
  aabbMin: Vec3;
  aabbMax: Vec3;
  aabbExtent: Vec3;
  clusterMetaOffset: number;
  pageTableOffset: number;
  groupDirOffset: number;
  groupDepsOffset: number;
  pageDataOffset: number;
  totalGroupDeps: number;
  rootGroupId: number;
}

export interface PageDirEntry {
  pageId: number;
  byteOffset: number;
  byteSize: number;
  clusterStart: number;
  clusterCount: number;
  lodLevel: number;
  groups: number[]; // groups whose clusters live in this page
}

export interface GroupDirEntry {
  groupId: number;
  pageId: number;
  parentGroups: number[]; // typically 1-2 parent groups!
  childGroups: number[]; // reverse adjacency for instant O(1) activation propagation
  lodLevel: number;
}

export interface VgmMetadata {
  assetId: string;
  header: VgmHeader;
  clusterMetaBytes: Uint8Array;
  pages: PageDirEntry[];
  groups: GroupDirEntry[];
  rootPagesData: Map<number, Uint8Array>;
  lod0PageIds: number[];
  initialBytesDownloaded: number;
}

export function parseVgmMetaPrefix(assetId: string, buffer: ArrayBuffer): VgmMetadata {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic !== VGM_MAGIC) {
    throw new Error(`Invalid .vgm v2 magic: 0x${magic.toString(16)}`);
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
    totalGroups: dv.getUint32(44, true),
    aabbMin,
    aabbMax,
    aabbExtent: [
      Math.max(aabbMax[0] - aabbMin[0], 1e-5),
      Math.max(aabbMax[1] - aabbMin[1], 1e-5),
      Math.max(aabbMax[2] - aabbMin[2], 1e-5),
    ],
    clusterMetaOffset: Number(dv.getBigUint64(80, true)),
    pageTableOffset: Number(dv.getBigUint64(88, true)),
    groupDirOffset: Number(dv.getBigUint64(96, true)),
    groupDepsOffset: Number(dv.getBigUint64(104, true)),
    pageDataOffset: Number(dv.getBigUint64(112, true)),
    totalGroupDeps: dv.getUint32(120, true),
    rootGroupId: dv.getUint32(124, true),
  };

  const clusterMetaByteLen = header.totalClusters * CLUSTER_META_BYTES;
  const clusterMetaBytes = new Uint8Array(buffer, header.clusterMetaOffset, clusterMetaByteLen);

  // Parse PageDirectory
  const pages: PageDirEntry[] = new Array(header.totalPages);
  const lod0PageIds: number[] = [];
  for (let i = 0; i < header.totalPages; i++) {
    const off = header.pageTableOffset + i * 32;
    const lodLevel = dv.getUint32(off + 28, true);
    pages[i] = {
      pageId: i,
      byteOffset: Number(dv.getBigUint64(off, true)),
      byteSize: dv.getUint32(off + 8, true),
      clusterStart: dv.getUint32(off + 12, true),
      clusterCount: dv.getUint32(off + 16, true),
      lodLevel,
      groups: [],
    };
    if (lodLevel === 0) lod0PageIds.push(i);
  }

  // Parse Per-Group Dependency DAG
  const flatGroupDeps = new Uint32Array(buffer, header.groupDepsOffset, header.totalGroupDeps);
  const groups: GroupDirEntry[] = new Array(header.totalGroups);
  for (let g = 0; g < header.totalGroups; g++) {
    const off = header.groupDirOffset + g * 16;
    const pageId = dv.getUint32(off, true);
    const depOff = dv.getUint32(off + 4, true);
    const depCnt = dv.getUint32(off + 8, true);
    const lodLevel = dv.getUint32(off + 12, true);
    const parentGroups: number[] = new Array(depCnt);
    for (let k = 0; k < depCnt; k++) {
      parentGroups[k] = flatGroupDeps[depOff + k];
    }
    groups[g] = {
      groupId: g,
      pageId,
      parentGroups,
      childGroups: [],
      lodLevel,
    };
    if (pageId < header.totalPages) {
      pages[pageId].groups.push(g);
    }
  }
  // Populate reverse parent -> child group links
  for (let g = 0; g < header.totalGroups; g++) {
    for (const pg of groups[g].parentGroups) {
      groups[pg].childGroups.push(g);
    }
  }

  // Extract root page(s) included in metadata prefix
  const rootPagesData = new Map<number, Uint8Array>();
  for (let r = 0; r < header.rootPageCount; r++) {
    const p = pages[r];
    if (p.byteOffset + p.byteSize <= buffer.byteLength) {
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
    groups,
    rootPagesData,
    lod0PageIds,
    initialBytesDownloaded: buffer.byteLength,
  };
}
