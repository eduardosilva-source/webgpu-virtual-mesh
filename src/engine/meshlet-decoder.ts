import type { Vec3 } from './math.ts';

export const VMZ5_MAGIC = 0x355a4d56; // "VMZ5" adaptive-precision Exp+RawBits predictive meshlet page
export const VZB5_MAGIC = 0x35425a56; // "VZB5" multi-page SoA coalesced batch

export interface DecodedVgmPage {
  pageId: number;
  payload: Uint8Array;
}

// Bit-exact double-precision octahedral quantization matching C++ packOctDeterministic()!
function packOct(
  x: number,
  y: number,
  z: number,
  scale: number,
  bias: number,
  mask: number,
  out: Int32Array
): void {
  const len = Math.sqrt(x * x + y * y + z * z);
  if (len > 1e-12) {
    x /= len;
    y /= len;
    z /= len;
  } else {
    x = 0;
    y = 1;
    z = 0;
  }
  const l1 = Math.abs(x) + Math.abs(y) + Math.abs(z);
  let ox = l1 > 1e-12 ? x / l1 : 0;
  let oy = l1 > 1e-12 ? y / l1 : 0;
  if (z < 0) {
    const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
    const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
    ox = tx;
    oy = ty;
  }
  const ix = Math.max(-scale, Math.min(scale, Math.floor(ox * scale + 0.5)));
  const iy = Math.max(-scale, Math.min(scale, Math.floor(oy * scale + 0.5)));
  out[0] = (ix + bias) & mask;
  out[1] = (iy + bias) & mask;
}

function ceilLog2(n: number): number {
  if (n <= 1) return 0;
  return 32 - Math.clz32(n - 1);
}

// Per-thread reusable zero-GC scratch arrays (thread-local in each Web Worker too!)
const scGx = new Int32Array(256);
const scGy = new Int32Array(256);
const scGz = new Int32Array(256);
const scCav = new Int32Array(256);
const scU16 = new Int32Array(256);
const scV16 = new Int32Array(256);
const scIdx = new Uint8Array(384);
const scGnx = new Float64Array(256);
const scGny = new Float64Array(256);
const scGnz = new Float64Array(256);
const scPredA = new Int16Array(256);
const scPredB = new Int16Array(256);
const scPredC = new Int16Array(256);
const scFifoA = new Int16Array(16);
const scFifoB = new Int16Array(16);
const scFifoOpp = new Int16Array(16);
const scOctOut = new Int32Array(2);

interface StreamCursor {
  bytes: Uint8Array;
  pos: number;
}

interface RawBitReader {
  bytes: Uint8Array;
  pos: number;
  bitAcc: number;
  bitCnt: number;
}

// O(1) loop-free Exp+RawBits (sub=2) signed residual decoder!
function readExpSigned(c: StreamCursor, rb: RawBitReader): number {
  const sym = c.bytes[c.pos++];
  let u: number;
  if (sym < 16) {
    u = sym;
  } else {
    const adj = sym - 16;
    const bl = (adj >>> 2) + 4;
    const extra = bl - 2; // 2..14
    const top = 4 | (adj & 3);
    while (rb.bitCnt < extra) {
      rb.bitAcc |= rb.bytes[rb.pos++] << rb.bitCnt;
      rb.bitCnt += 8;
    }
    const low = rb.bitAcc & ((1 << extra) - 1);
    rb.bitAcc >>>= extra;
    rb.bitCnt -= extra;
    u = (top << extra) | low;
  }
  return (u >>> 1) ^ -(u & 1);
}

// Zero-GC inline bit writer (bitCnt <= 16 guaranteed) into zero-initialized Uint32Array
function writePoolBits(
  outU32: Uint32Array,
  baseWord: number,
  bitPos: number,
  val: number,
  bitCnt: number
): number {
  if (bitCnt === 0) return bitPos;
  const wIdx = baseWord + (bitPos >>> 5);
  const bitOff = bitPos & 31;
  const v = val & ((1 << bitCnt) - 1);
  outU32[wIdx] = (outU32[wIdx] | (v << bitOff)) >>> 0;
  if (bitOff + bitCnt > 32) {
    outU32[wIdx + 1] = (outU32[wIdx + 1] | (v >>> (32 - bitOff))) >>> 0;
  }
  return bitPos + bitCnt;
}

/**
 * Decode `clCount` clusters from 11 SoA streams straight into an O(1) GPU bit-packed page payload!
 * Reconstructs dataOff, h0..h2 (and h3..h4 for UV meshes) deterministically from 2B/cluster headers!
 */
function decodeClustersIntoGpuBitPack(
  bytes: Uint8Array,
  clHdrBase: number,
  clStartIdx: number,
  clCount: number,
  decodedByteSize: number,
  hasUvs: boolean,
  isPos15: boolean,
  sx: number,
  sy: number,
  sz: number,
  cTriCode: StreamCursor,
  cTriExtra: StreamCursor,
  cDx: StreamCursor,
  cDy: StreamCursor,
  cDz: StreamCursor,
  cNx: StreamCursor,
  cNy: StreamCursor,
  cCav: StreamCursor,
  cUvU: StreamCursor,
  cUvV: StreamCursor,
  rb: RawBitReader
): Uint8Array {
  const payload = new Uint8Array(decodedByteSize);
  const outU32 = new Uint32Array(payload.buffer, payload.byteOffset, decodedByteSize >>> 2);

  const norBits = 8;
  const cavBits = hasUvs ? 0 : 6;
  const hdrWords = hasUvs ? 5 : 3;
  const pos15Flag = isPos15 ? 0x80000000 : 0;
  const posMax = isPos15 ? 32767 : 16383;

  let wordCursor = 0;
  let prevClX0 = 0;
  let prevClY0 = 0;
  let prevClZ0 = 0;
  let prevClU0 = 32768;
  let prevClV0 = 32768;

  for (let c = 0; c < clCount; c++) {
    const hOff = clHdrBase + (clStartIdx + c) * 2;
    const nv = bytes[hOff + 0];
    const nt = bytes[hOff + 1];

    // 1. Decode Edge-FIFO triangles & build parallelogram vertex predictors + track maxTriDelta
    scPredA.fill(-1, 0, nv);
    scPredB.fill(-1, 0, nv);
    scPredC.fill(-1, 0, nv);
    scFifoA.fill(-1);
    scFifoB.fill(-1);
    scFifoOpp.fill(-1);
    let fifoHead = 0;
    let hwm = 0;
    let maxTriDelta = 1;

    const tcBytes = cTriCode.bytes;
    const teBytes = cTriExtra.bytes;
    let tcPos = cTriCode.pos;
    let tePos = cTriExtra.pos;

    for (let ti = 0; ti < nt; ti++) {
      const code = tcBytes[tcPos++];
      let n0: number;
      let n1: number;
      let n2: number;
      let isRestart = false;

      if (code < 16) {
        const idxSlot = (fifoHead - 1 - code + 16) & 15;
        n0 = scFifoB[idxSlot];
        n1 = scFifoA[idxSlot];
        n2 = hwm++;
        scPredA[n2] = n0;
        scPredB[n2] = n1;
        scPredC[n2] = scFifoOpp[idxSlot];
      } else if (code < 32) {
        const slot = code - 16;
        const idxSlot = (fifoHead - 1 - slot + 16) & 15;
        n0 = scFifoB[idxSlot];
        n1 = scFifoA[idxSlot];
        n2 = hwm - teBytes[tePos++];
      } else {
        isRestart = true;
        const d0 = teBytes[tePos++];
        n0 = d0 === 0 ? hwm++ : hwm - d0;
        const d1 = teBytes[tePos++];
        n1 = d1 === 0 ? hwm++ : hwm - d1;
        const d2 = teBytes[tePos++];
        n2 = d2 === 0 ? hwm++ : hwm - d2;
      }

      scIdx[ti * 3 + 0] = n0;
      scIdx[ti * 3 + 1] = n1;
      scIdx[ti * 3 + 2] = n2;

      let v0 = n0;
      let v1 = n1;
      let v2 = n2;
      if (n1 < v0 && n1 <= n2) {
        v0 = n1; v1 = n2; v2 = n0;
      } else if (n2 < v0 && n2 < n1) {
        v0 = n2; v1 = n0; v2 = n1;
      }
      const d1 = v1 - v0;
      const d2 = v2 - v0;
      if (d1 > maxTriDelta) maxTriDelta = d1;
      if (d2 > maxTriDelta) maxTriDelta = d2;

      scFifoA[fifoHead] = n1;
      scFifoB[fifoHead] = n2;
      scFifoOpp[fifoHead] = n0;
      fifoHead = (fifoHead + 1) & 15;

      scFifoA[fifoHead] = n2;
      scFifoB[fifoHead] = n0;
      scFifoOpp[fifoHead] = n1;
      fifoHead = (fifoHead + 1) & 15;

      if (isRestart) {
        scFifoA[fifoHead] = n0;
        scFifoB[fifoHead] = n1;
        scFifoOpp[fifoHead] = n2;
        fifoHead = (fifoHead + 1) & 15;
      }
    }
    cTriCode.pos = tcPos;
    cTriExtra.pos = tePos;

    // 2. Pass 1: Decode parallelogram-predicted lattice positions, 6-bit cavity & linear cluster-delta UVs
    let minX = posMax;
    let minY = posMax;
    let minZ = posMax;
    let maxX = 0;
    let maxY = 0;
    let maxZ = 0;
    let minU = 65535;
    let maxU = 0;
    let minV = 65535;
    let maxV = 0;

    for (let i = 0; i < nv; i++) {
      let px = prevClX0;
      let py = prevClY0;
      let pz = prevClZ0;
      let pcav = 32;
      let pu = prevClU0;
      let pv = prevClV0;
      const pc = scPredC[i];
      if (pc >= 0) {
        const pa = scPredA[i];
        const pb = scPredB[i];
        px = scGx[pa] + scGx[pb] - scGx[pc];
        py = scGy[pa] + scGy[pb] - scGy[pc];
        pz = scGz[pa] + scGz[pb] - scGz[pc];
        pcav = (scCav[pa] + scCav[pb]) >> 1;
        pu = scU16[pa] + scU16[pb] - scU16[pc];
        pv = scV16[pa] + scV16[pb] - scV16[pc];
      } else if (i > 0) {
        const pa = i - 1;
        px = scGx[pa];
        py = scGy[pa];
        pz = scGz[pa];
        pcav = scCav[pa];
        pu = scU16[pa];
        pv = scV16[pa];
      }

      const gx = px + readExpSigned(cDx, rb);
      const gy = py + readExpSigned(cDy, rb);
      const gz = pz + readExpSigned(cDz, rb);
      scGx[i] = gx;
      scGy[i] = gy;
      scGz[i] = gz;

      if (gx < minX) minX = gx;
      if (gx > maxX) maxX = gx;
      if (gy < minY) minY = gy;
      if (gy > maxY) maxY = gy;
      if (gz < minZ) minZ = gz;
      if (gz > maxZ) maxZ = gz;

      if (!hasUvs) {
        scCav[i] = (pcav + readExpSigned(cCav, rb)) & 0x3f;
      } else {
        scCav[i] = 63;
        const qu = (pu + readExpSigned(cUvU, rb)) & 0xffff;
        const qv = (pv + readExpSigned(cUvV, rb)) & 0xffff;
        scU16[i] = qu;
        scV16[i] = qv;
        if (qu < minU) minU = qu;
        if (qu > maxU) maxU = qu;
        if (qv < minV) minV = qv;
        if (qv > maxV) maxV = qv;
      }
    }
    if (nv > 0) {
      prevClX0 = scGx[0];
      prevClY0 = scGy[0];
      prevClZ0 = scGz[0];
      if (hasUvs) {
        prevClU0 = scU16[0];
        prevClV0 = scV16[0];
      }
    }

    // 3. Reconstruct exact world-space area-weighted smooth geometric normals
    scGnx.fill(0, 0, nv);
    scGny.fill(0, 0, nv);
    scGnz.fill(0, 0, nv);
    for (let ti = 0; ti < nt; ti++) {
      const n0 = scIdx[ti * 3 + 0];
      const n1 = scIdx[ti * 3 + 1];
      const n2 = scIdx[ti * 3 + 2];
      const e1x = (scGx[n1] - scGx[n0]) * sx;
      const e1y = (scGy[n1] - scGy[n0]) * sy;
      const e1z = (scGz[n1] - scGz[n0]) * sz;
      const e2x = (scGx[n2] - scGx[n0]) * sx;
      const e2y = (scGy[n2] - scGy[n0]) * sy;
      const e2z = (scGz[n2] - scGz[n0]) * sz;
      const cx = e1y * e2z - e1z * e2y;
      const cy = e1z * e2x - e1x * e2z;
      const cz = e1x * e2y - e1y * e2x;
      scGnx[n0] += cx; scGny[n0] += cy; scGnz[n0] += cz;
      scGnx[n1] += cx; scGny[n1] += cy; scGnz[n1] += cz;
      scGnx[n2] += cx; scGny[n2] += cy; scGnz[n2] += cz;
    }

    // 4. Deterministically reconstruct O(1) GPU bit-pack headers & dataOff!
    const bx = ceilLog2(maxX - minX + 1);
    const by = ceilLog2(maxY - minY + 1);
    const bz = ceilLog2(maxZ - minZ + 1);
    const bu = hasUvs ? ceilLog2(maxU - minU + 1) : 0;
    const bv = hasUvs ? ceilLog2(maxV - minV + 1) : 0;
    const idxBits = Math.max(1, ceilLog2(nv));
    const triDeltaBits = Math.max(1, ceilLog2(maxTriDelta + 1));
    const vertBits = bx + by + bz + 2 * norBits + cavBits + bu + bv;
    const triBitOff = nv * vertBits;
    const triBits = idxBits + 2 * triDeltaBits;
    const dataWords = (triBitOff + nt * triBits + 31) >>> 5;

    const h0 = ((minX & 0xffff) | ((minY & 0xffff) << 16)) >>> 0;
    const h1 =
      ((minZ & 0xffff) | ((bx & 31) << 16) | ((by & 31) << 21) | ((bz & 31) << 26) | pos15Flag) >>> 0;
    const h2 =
      ((idxBits & 15) |
        ((triDeltaBits & 15) << 4) |
        ((norBits & 15) << 8) |
        ((cavBits & 15) << 12) |
        ((triBitOff & 0xffff) << 16)) >>>
      0;

    const dataOff = wordCursor;
    wordCursor += hdrWords + dataWords;

    outU32[dataOff + 0] = h0;
    outU32[dataOff + 1] = h1;
    outU32[dataOff + 2] = h2;
    if (hasUvs) {
      outU32[dataOff + 3] = ((minU & 0xffff) | ((minV & 0xffff) << 16)) >>> 0;
      outU32[dataOff + 4] = ((bu & 31) | ((bv & 31) << 5)) >>> 0;
    }
    const dataBaseWord = dataOff + hdrWords;

    // 5. Pass 2: Decode 8-bit normal residuals & write bit-packed vertex array
    let bitPos = 0;
    for (let i = 0; i < nv; i++) {
      packOct(scGnx[i], scGny[i], scGnz[i], 127, 128, 0xff, scOctOut);
      const nx = (scOctOut[0] + readExpSigned(cNx, rb)) & 0xff;
      const ny = (scOctOut[1] + readExpSigned(cNy, rb)) & 0xff;

      bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scGx[i] - minX, bx);
      bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scGy[i] - minY, by);
      bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scGz[i] - minZ, bz);
      bitPos = writePoolBits(outU32, dataBaseWord, bitPos, nx, norBits);
      bitPos = writePoolBits(outU32, dataBaseWord, bitPos, ny, norBits);
      if (cavBits > 0) {
        bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scCav[i], cavBits);
      }
      if (hasUvs) {
        bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scU16[i] - minU, bu);
        bitPos = writePoolBits(outU32, dataBaseWord, bitPos, scV16[i] - minV, bv);
      }
    }

    // 6. Write bit-packed min-rotated CCW delta triangles at exact `triBitOff`!
    let tBitPos = triBitOff;
    for (let ti = 0; ti < nt; ti++) {
      const n0 = scIdx[ti * 3 + 0];
      const n1 = scIdx[ti * 3 + 1];
      const n2 = scIdx[ti * 3 + 2];
      let v0 = n0;
      let v1 = n1;
      let v2 = n2;
      if (n1 < v0 && n1 <= n2) {
        v0 = n1; v1 = n2; v2 = n0;
      } else if (n2 < v0 && n2 < n1) {
        v0 = n2; v1 = n0; v2 = n1;
      }
      tBitPos = writePoolBits(outU32, dataBaseWord, tBitPos, v0, idxBits);
      tBitPos = writePoolBits(outU32, dataBaseWord, tBitPos, v1 - v0, triDeltaBits);
      tBitPos = writePoolBits(outU32, dataBaseWord, tBitPos, v2 - v0, triDeltaBits);
    }
  }

  // Align RawBitReader to byte boundary at end of page (matches C++ sRawBits.flush()!)
  rb.bitAcc = 0;
  rb.bitCnt = 0;

  return payload;
}

/**
 * Decode a single self-contained `VMZ5` page blob (Root Page 0 in `/meta` and HTTP Range mode!)
 */
export function decodeVmz5SinglePage(bytes: Uint8Array, aabbExtent: Vec3): Uint8Array {
  const dv = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VMZ5_MAGIC) {
    throw new Error(`Invalid VMZ5 magic: 0x${magic.toString(16)}`);
  }
  const decodedByteSize = dv.getUint32(4, true);
  const clCount = dv.getUint32(8, true);
  const flags = dv.getUint32(12, true);
  const hasUvs = (flags & 1) !== 0;
  const isPos15 = (flags & 2) !== 0;
  const posMax = isPos15 ? 32767.0 : 16383.0;

  const sx = Math.fround(aabbExtent[0]) / posMax;
  const sy = Math.fround(aabbExtent[1]) / posMax;
  const sz = Math.fround(aabbExtent[2]) / posMax;

  const clHdrBase = 60;
  let streamOff = clHdrBase + clCount * 2;
  const cursors: StreamCursor[] = new Array(10);
  for (let s = 0; s < 10; s++) {
    const len = dv.getUint32(16 + s * 4, true);
    cursors[s] = { bytes, pos: streamOff };
    streamOff += len;
  }
  const rb: RawBitReader = { bytes, pos: streamOff, bitAcc: 0, bitCnt: 0 };

  return decodeClustersIntoGpuBitPack(
    bytes,
    clHdrBase,
    0,
    clCount,
    decodedByteSize,
    hasUvs,
    isPos15,
    sx,
    sy,
    sz,
    cursors[0],
    cursors[1],
    cursors[2],
    cursors[3],
    cursors[4],
    cursors[5],
    cursors[6],
    cursors[7],
    cursors[8],
    cursors[9],
    rb
  );
}

/**
 * Decode a `VZB5` multi-page SoA coalesced batch directly into O(1) GPU bit-packed page payloads!
 */
export function decodeVzb5Batch(
  buf: ArrayBuffer,
  aabbExtent: Vec3,
  byteOffset = 0,
  byteLength = buf.byteLength - byteOffset
): DecodedVgmPage[] {
  const bytes = new Uint8Array(buf, byteOffset, byteLength);
  const dv = new DataView(buf, byteOffset, byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VZB5_MAGIC) {
    throw new Error(`Invalid VZB5 magic: 0x${magic.toString(16)}`);
  }

  const flags = dv.getUint32(4, true);
  const hasUvs = (flags & 1) !== 0;
  const isPos15 = (flags & 2) !== 0;
  const pageCount = dv.getUint32(8, true);
  const posMax = isPos15 ? 32767.0 : 16383.0;

  const sx = Math.fround(aabbExtent[0]) / posMax;
  const sy = Math.fround(aabbExtent[1]) / posMax;
  const sz = Math.fround(aabbExtent[2]) / posMax;

  const pageIds = new Uint32Array(pageCount);
  const pageDecodedSizes = new Uint32Array(pageCount);
  const pageClusterCounts = new Uint32Array(pageCount);
  let totalClusters = 0;

  for (let i = 0; i < pageCount; i++) {
    const po = 12 + i * 12;
    pageIds[i] = dv.getUint32(po + 0, true);
    pageDecodedSizes[i] = dv.getUint32(po + 4, true);
    const cc = dv.getUint32(po + 8, true);
    pageClusterCounts[i] = cc;
    totalClusters += cc;
  }

  const lenOff = 12 + pageCount * 12;
  const clHdrBase = lenOff + 44;
  let streamOff = clHdrBase + totalClusters * 2;
  const cursors: StreamCursor[] = new Array(10);
  for (let s = 0; s < 10; s++) {
    const len = dv.getUint32(lenOff + s * 4, true);
    cursors[s] = { bytes, pos: streamOff };
    streamOff += len;
  }
  const rb: RawBitReader = { bytes, pos: streamOff, bitAcc: 0, bitCnt: 0 };

  const results: DecodedVgmPage[] = new Array(pageCount);
  let clStartIdx = 0;
  for (let p = 0; p < pageCount; p++) {
    const clCount = pageClusterCounts[p];
    const payload = decodeClustersIntoGpuBitPack(
      bytes,
      clHdrBase,
      clStartIdx,
      clCount,
      pageDecodedSizes[p],
      hasUvs,
      isPos15,
      sx,
      sy,
      sz,
      cursors[0],
      cursors[1],
      cursors[2],
      cursors[3],
      cursors[4],
      cursors[5],
      cursors[6],
      cursors[7],
      cursors[8],
      cursors[9],
      rb
    );
    clStartIdx += clCount;
    results[p] = { pageId: pageIds[p], payload };
  }

  return results;
}
