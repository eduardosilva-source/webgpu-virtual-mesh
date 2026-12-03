import type { CameraPose, Vec3 } from './math.ts';
import { decodeVmz5SinglePage } from './meshlet-decoder.ts';

export const VGM_MAGIC = 0x334d4756; // "VGM3"
export const VMT2_MAGIC = 0x32544d56; // "VMT2" group-deduplicated compact /meta wire format
export const VGM_FLAG_SOLARIS_WORLD = 1;
export const VGM_FLAG_BIG_SUR_WORLD = 2;
export const VGM_FLAG_PHOTOGRAMMETRY = 3;
export const VGM_FLAG_HAS_UVS = 8;
export const VGM_FLAG_BITPACKED = 16;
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
  byteSize: number;        // on-disk VMZ3 compressed wire blob size
  decodedByteSize: number; // exact O(1) GPU bit-packed payload size in pagePoolBuffer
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
  initialWireBytes: number;
}

function parseHeaderAt(dv: DataView, base: number): VgmHeader {
  const aabbMin: Vec3 = [
    dv.getFloat32(base + 48, true),
    dv.getFloat32(base + 52, true),
    dv.getFloat32(base + 56, true),
  ];
  const aabbMax: Vec3 = [
    dv.getFloat32(base + 64, true),
    dv.getFloat32(base + 68, true),
    dv.getFloat32(base + 72, true),
  ];
  return {
    version: dv.getUint32(base + 4, true),
    flags: dv.getUint32(base + 8, true),
    totalClusters: dv.getUint32(base + 12, true),
    totalPages: dv.getUint32(base + 16, true),
    rootPageCount: dv.getUint32(base + 20, true),
    maxLodLevel: dv.getUint32(base + 24, true),
    sourceTriangleCount: dv.getUint32(base + 28, true),
    sourceVertexCount: dv.getUint32(base + 32, true),
    totalDagTriangles: dv.getUint32(base + 36, true),
    maxPageBytes: dv.getUint32(base + 40, true),
    totalGroups: dv.getUint32(base + 44, true),
    aabbMin,
    aabbMax,
    aabbExtent: [
      Math.max(Math.fround(aabbMax[0] - aabbMin[0]), Math.fround(1e-5)),
      Math.max(Math.fround(aabbMax[1] - aabbMin[1]), Math.fround(1e-5)),
      Math.max(Math.fround(aabbMax[2] - aabbMin[2]), Math.fround(1e-5)),
    ],
    clusterMetaOffset: Number(dv.getBigUint64(base + 80, true)),
    pageTableOffset: Number(dv.getBigUint64(base + 88, true)),
    groupDirOffset: Number(dv.getBigUint64(base + 96, true)),
    groupDepsOffset: Number(dv.getBigUint64(base + 104, true)),
    pageDataOffset: Number(dv.getBigUint64(base + 112, true)),
    totalGroupDeps: dv.getUint32(base + 120, true),
    rootGroupId: dv.getUint32(base + 124, true),
  };
}

function parseVmt2MetaPrefix(
  assetId: string,
  buffer: ArrayBuffer,
  wireByteLength?: number
): VgmMetadata {
  const dv = new DataView(buffer);
  const rootTotalBytes = dv.getUint32(4, true);
  const header = parseHeaderAt(dv, 16);

  const N = header.totalClusters;
  const P = header.totalPages;
  const G = header.totalGroups;
  const D = header.totalGroupDeps;
  const rootGroupId = header.rootGroupId;

  let off = 144; // 16B VMT2 header + 128B VGM3 FileHeader (strictly 4B aligned)
  const pageWireBytes = new Uint32Array(buffer, off, P); off += P * 4;
  const grpPageDelta = new Int32Array(buffer, off, G); off += G * 4;
  const flatDepsDelta = new Int32Array(buffer, off, D); off += D * 4;
  const gx = new Float32Array(buffer, off, G); off += G * 4;
  const gy = new Float32Array(buffer, off, G); off += G * 4;
  const gz = new Float32Array(buffer, off, G); off += G * 4;
  const gr = new Float32Array(buffer, off, G); off += G * 4;
  const ge = new Float32Array(buffer, off, G); off += G * 4;
  const ownGDelta = new Int32Array(buffer, off, N); off += N * 4;
  const chGDelta = new Int32Array(buffer, off, N); off += N * 4;

  // 2-byte aligned sections
  const pageDecWords = new Uint16Array(buffer, off, P); off += P * 2;
  const pageClCount = new Uint16Array(buffer, off, P); off += P * 2;
  const cullDx = new Int16Array(buffer, off, N); off += N * 2;
  const cullDy = new Int16Array(buffer, off, N); off += N * 2;
  const cullDz = new Int16Array(buffer, off, N); off += N * 2;
  const cullR = new Uint16Array(buffer, off, N); off += N * 2;
  const offDelta = new Uint16Array(buffer, off, N); off += N * 2;

  // 1-byte sections
  const pageLod = new Uint8Array(buffer, off, P); off += P;
  const grpDepCount = new Uint8Array(buffer, off, G); off += G;
  const grpLod = new Uint8Array(buffer, off, G); off += G;
  const coneX = new Uint8Array(buffer, off, N); off += N;
  const coneY = new Uint8Array(buffer, off, N); off += N;
  const coneZ = new Uint8Array(buffer, off, N); off += N;
  const coneC = new Uint8Array(buffer, off, N); off += N;
  const nvArr = new Uint8Array(buffer, off, N); off += N;
  const ntArr = new Uint8Array(buffer, off, N); off += N;
  const rootBaseOff = off;

  // 1. Reconstruct PageDirectory + per-cluster pageId lookup
  const pages: PageDirEntry[] = new Array(P);
  const lod0PageIds: number[] = [];
  const clusterPageId = new Uint16Array(N);
  let curByteOff = header.pageDataOffset;
  let curClStart = 0;
  for (let p = 0; p < P; p++) {
    const bSz = pageWireBytes[p];
    const cCnt = pageClCount[p];
    const lodLevel = pageLod[p];
    pages[p] = {
      pageId: p,
      byteOffset: curByteOff,
      byteSize: bSz,
      decodedByteSize: pageDecWords[p] * 4,
      clusterStart: curClStart,
      clusterCount: cCnt,
      lodLevel,
      groups: [],
    };
    if (lodLevel === 0) lod0PageIds.push(p);
    for (let k = 0; k < cCnt; k++) {
      clusterPageId[curClStart + k] = p;
    }
    curByteOff += bSz;
    curClStart += cCnt;
  }

  // 2. Reconstruct GroupDirectory + reverse adjacency
  const groups: GroupDirEntry[] = new Array(G);
  const groupPageId = new Uint32Array(G);
  let curGrpPage = 0;
  let curDep = 0;
  let depIdx = 0;
  for (let g = 0; g < G; g++) {
    curGrpPage += grpPageDelta[g];
    groupPageId[g] = curGrpPage;
    const depCnt = grpDepCount[g];
    const parentGroups: number[] = new Array(depCnt);
    for (let k = 0; k < depCnt; k++) {
      curDep += flatDepsDelta[depIdx++];
      parentGroups[k] = curDep;
    }
    groups[g] = {
      groupId: g,
      pageId: curGrpPage,
      parentGroups,
      childGroups: [],
      lodLevel: grpLod[g],
    };
    if (curGrpPage < P) {
      pages[curGrpPage].groups.push(g);
    }
  }
  for (let g = 0; g < G; g++) {
    for (const pg of groups[g].parentGroups) {
      groups[pg].childGroups.push(g);
    }
  }

  // 3. Reconstruct exact GPU ClusterMeta buffer (80 bytes / cluster)
  const clusterMetaBuf = new ArrayBuffer(N * CLUSTER_META_BYTES);
  const cmF32 = new Float32Array(clusterMetaBuf);
  const cmU32 = new Uint32Array(clusterMetaBuf);
  const aabbCtrX = (header.aabbMin[0] + header.aabbMax[0]) * 0.5;
  const aabbCtrY = (header.aabbMin[1] + header.aabbMax[1]) * 0.5;
  const aabbCtrZ = (header.aabbMin[2] + header.aabbMax[2]) * 0.5;
  const maxExt = Math.max(
    header.aabbMax[0] - header.aabbMin[0],
    header.aabbMax[1] - header.aabbMin[1],
    header.aabbMax[2] - header.aabbMin[2],
    1e-5
  );
  const qScale = maxExt / 32767.0;
  // Conservative radius padding strictly encloses exact cullSphere despite 15-bit center rounding!
  const rPad = 1.75 * qScale;

  let curOwnG = 0;
  let curChG = 0;
  let curOff = 0;
  let prevPage = 0xffff;
  const INT32_MIN = -2147483648;
  for (let c = 0; c < N; c++) {
    curOwnG += ownGDelta[c];
    const ownG = curOwnG;
    const chDelta = chGDelta[c];
    let chG = INVALID_GROUP;
    if (chDelta !== INT32_MIN) {
      curChG += chDelta;
      chG = curChG >>> 0;
    }
    const pageId = clusterPageId[c];
    if (pageId !== prevPage) {
      curOff = 0;
      prevPage = pageId;
    }
    curOff += offDelta[c];

    const isRoot = ownG === rootGroupId;
    const refX = isRoot ? aabbCtrX : gx[ownG];
    const refY = isRoot ? aabbCtrY : gy[ownG];
    const refZ = isRoot ? aabbCtrZ : gz[ownG];
    const cx = refX + cullDx[c] * qScale;
    const cy = refY + cullDy[c] * qScale;
    const cz = refZ + cullDz[c] * qScale;
    const cr = cullR[c] * qScale + rPad;

    const w = c * 20;
    // cullSphere
    cmF32[w + 0] = cx;
    cmF32[w + 1] = cy;
    cmF32[w + 2] = cz;
    cmF32[w + 3] = cr;
    // ownSphere & ownError (100% bit-exact f32 for all non-leaf clusters!)
    if (chG !== INVALID_GROUP) {
      cmF32[w + 4] = gx[chG];
      cmF32[w + 5] = gy[chG];
      cmF32[w + 6] = gz[chG];
      cmF32[w + 7] = gr[chG];
      cmF32[w + 12] = ge[chG];
    } else {
      cmF32[w + 4] = cx;
      cmF32[w + 5] = cy;
      cmF32[w + 6] = cz;
      cmF32[w + 7] = cr;
      cmF32[w + 12] = -1.0;
    }
    // parentSphere & parentError (100% bit-exact f32 for all non-root clusters!)
    if (!isRoot) {
      cmF32[w + 8] = gx[ownG];
      cmF32[w + 9] = gy[ownG];
      cmF32[w + 10] = gz[ownG];
      cmF32[w + 11] = gr[ownG];
      cmF32[w + 13] = ge[ownG];
    } else {
      cmF32[w + 8] = cx;
      cmF32[w + 9] = cy;
      cmF32[w + 10] = cz;
      cmF32[w + 11] = cr;
      cmF32[w + 13] = 1e30;
    }

    const childPageId = chG !== INVALID_GROUP ? groupPageId[chG] : INVALID_PAGE;
    cmU32[w + 14] = (coneX[c] | (coneY[c] << 8) | (coneZ[c] << 16) | (coneC[c] << 24)) >>> 0;
    cmU32[w + 15] = ((pageId & 0xffff) | ((childPageId & 0xffff) << 16)) >>> 0;
    cmU32[w + 16] = chG;
    cmU32[w + 17] = curOff;
    cmU32[w + 18] = ((nvArr[c] & 0xffff) | ((ntArr[c] & 0xffff) << 16)) >>> 0;
    cmU32[w + 19] = ((grpLod[ownG] & 0xff) | ((ownG & 0xffffff) << 8)) >>> 0;
  }

  // 4. Decode embedded VMZ5 root page(s)
  const rootPagesData = new Map<number, Uint8Array>();
  let rOff = rootBaseOff;
  if (rootBaseOff + rootTotalBytes <= buffer.byteLength) {
    for (let r = 0; r < header.rootPageCount; r++) {
      const sz = pageWireBytes[r];
      const vmz5Slice = new Uint8Array(buffer, rOff, sz);
      rootPagesData.set(r, decodeVmz5SinglePage(vmz5Slice, header.aabbExtent));
      rOff += sz;
    }
  }

  return {
    assetId,
    header,
    clusterMetaBytes: new Uint8Array(clusterMetaBuf),
    pages,
    groups,
    rootPagesData,
    lod0PageIds,
    initialBytesDownloaded: buffer.byteLength,
    initialWireBytes:
      wireByteLength !== undefined && Number.isFinite(wireByteLength) && wireByteLength > 0
        ? wireByteLength
        : buffer.byteLength,
  };
}

export function parseVgmMetaPrefix(
  assetId: string,
  buffer: ArrayBuffer,
  wireByteLength?: number
): VgmMetadata {
  const dv = new DataView(buffer);
  const magic = dv.getUint32(0, true);
  if (magic === VMT2_MAGIC) {
    return parseVmt2MetaPrefix(assetId, buffer, wireByteLength);
  }
  if (magic !== VGM_MAGIC) {
    throw new Error(`Invalid .vgm v3 magic: 0x${magic.toString(16)}`);
  }

  const header = parseHeaderAt(dv, 0);

  const clusterMetaByteLen = header.totalClusters * CLUSTER_META_BYTES;
  const clusterMetaBytes = new Uint8Array(buffer, header.clusterMetaOffset, clusterMetaByteLen);

  // Parse PageDirectory (.vgm v3: 32 bytes/page including decodedByteSize)
  const pages: PageDirEntry[] = new Array(header.totalPages);
  const lod0PageIds: number[] = [];
  for (let i = 0; i < header.totalPages; i++) {
    const off = header.pageTableOffset + i * 32;
    const lodLevel = dv.getUint32(off + 28, true);
    pages[i] = {
      pageId: i,
      byteOffset: Number(dv.getBigUint64(off, true)),
      byteSize: dv.getUint32(off + 8, true),
      decodedByteSize: dv.getUint32(off + 12, true),
      clusterStart: dv.getUint32(off + 16, true),
      clusterCount: dv.getUint32(off + 20, true),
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

  // Extract & decode root page(s) included in metadata prefix (VMZ4 -> O(1) GPU bit-packed payload)
  const rootPagesData = new Map<number, Uint8Array>();
  for (let r = 0; r < header.rootPageCount; r++) {
    const p = pages[r];
    if (p.byteOffset + p.byteSize <= buffer.byteLength) {
      const vmz5Slice = new Uint8Array(buffer, p.byteOffset, p.byteSize);
      rootPagesData.set(r, decodeVmz5SinglePage(vmz5Slice, header.aabbExtent));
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
    initialWireBytes:
      wireByteLength !== undefined && Number.isFinite(wireByteLength) && wireByteLength > 0
        ? wireByteLength
        : buffer.byteLength,
  };
}
