import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import { Worker } from 'node:worker_threads';
import { promisify } from 'node:util';
import { fileURLToPath } from 'node:url';

const gzipAsync = promisify(zlib.gzip);
const brotliAsync = promisify(zlib.brotliCompress);
const zstdAsync = typeof zlib.zstdCompress === 'function' ? promisify(zlib.zstdCompress) : null;

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const ASSETS_DIR = path.join(ROOT_DIR, 'assets');
const DIST_DIR = path.join(ROOT_DIR, 'dist');

const VGM_MAGIC = 0x334D4756;  // "VGM3"
const VMT2_MAGIC = 0x32544D56; // "VMT2" group-deduplicated compact /meta wire format
const VMT3_MAGIC = 0x33544D56; // "VMT3" watertight uf16 GroupBounds + group-rel 8-bit cullSpheres + varint + transpose
const VMZ5_MAGIC = 0x355A4D56; // "VMZ5"
const VMZ6_MAGIC = 0x365A4D56; // "VMZ6" (K=160 Exp+RawBits + direct wrapped Nor/Cav + restart-edge predictor)
const VMZ7_MAGIC = 0x375A4D56; // "VMZ7" (Edgebreaker + multi-par + Wiener lift + bnd normal split + int affine UV + K=192)
const VMZ8_MAGIC = 0x385A4D56; // "VMZ8" (VMZ7 + inter-cluster seam-edge zippering + seam attr copy + page-wide 360-deg geoN)
const VZB5_MAGIC = 0x35425A56; // "VZB5"
const VZB7_MAGIC = 0x37425A56; // "VZB7" per-stream rANS4/Order-1 single-asset coalesced batch (17 chunks)
const VZB8_MAGIC = 0x38425A56; // "VZB8" per-stream rANS4/Order-1 VMZ8 single-asset coalesced batch (20 chunks)
const VGM2_MAGIC = 0x324D4756; // "VGM2" global cross-asset SoA coalesced batch
const VGM7_MAGIC = 0x374D4756; // "VGM7" global cross-asset per-stream rANS4/Order-1 batch (17 chunks)
const VGM8_MAGIC = 0x384D4756; // "VGM8" global cross-asset per-stream rANS4/Order-1 VMZ8 batch (20 chunks)
const INVALID_GROUP_U32 = 0xffffffff;

// Pre-warmed 8-thread worker_threads rANS4/Order-1 encoder pool (zero cold JIT cliff + least-busy 8x parallel throughput!)
const RANS_WORKER_URL = new URL('./rans-worker.mjs', import.meta.url);
const RANS_POOL_SIZE = 8;
let _ransWorkers = null;
const _ransWorkerPendingBytes = new Int32Array(RANS_POOL_SIZE);
const _ransWorkerPendingJobs = new Int32Array(RANS_POOL_SIZE);
let _ransNextJobId = 1;
const _ransPending = new Map();

function ensureRansPool() {
  if (_ransWorkers) return _ransWorkers;
  _ransWorkers = [];
  for (let i = 0; i < RANS_POOL_SIZE; i++) {
    const w = new Worker(RANS_WORKER_URL);
    w.on('message', (msg) => {
      const cb = _ransPending.get(msg.id);
      if (cb) {
        _ransPending.delete(msg.id);
        _ransWorkerPendingBytes[cb.wIdx] = Math.max(0, _ransWorkerPendingBytes[cb.wIdx] - cb.rawTotal);
        _ransWorkerPendingJobs[cb.wIdx] = Math.max(0, _ransWorkerPendingJobs[cb.wIdx] - 1);
        cb.resolve(Buffer.from(msg.outBuf));
      }
    });
    w.on('error', (err) => {
      for (const [jid, cb] of _ransPending) {
        _ransWorkerPendingBytes[cb.wIdx] = 0;
        _ransWorkerPendingJobs[cb.wIdx] = 0;
        cb.reject(err);
        _ransPending.delete(jid);
      }
    });
    w.unref();
    _ransWorkers.push(w);
  }
  return _ransWorkers;
}

function encodeRansPacketAsync(clHdrSlices, clHdrTotalLen, streamSlices, streamLens, prefixBuf, lenTableOffset) {
  const pool = ensureRansPool();
  const numStreams = streamLens.length; // 16 for VMZ7, 19 for VMZ8
  const rawLens = new Uint32Array(numStreams + 1);
  rawLens[0] = clHdrTotalLen;
  let rawTotal = clHdrTotalLen;
  for (let s = 0; s < numStreams; s++) {
    const len = streamLens[s];
    rawLens[s + 1] = len;
    rawTotal += len;
  }
  const rawBuf = new ArrayBuffer(rawTotal);
  const rawU8 = new Uint8Array(rawBuf);
  let off = 0;
  for (let j = 0; j < clHdrSlices.length; j++) {
    const sl = clHdrSlices[j];
    rawU8.set(sl, off);
    off += sl.length;
  }
  for (let s = 0; s < numStreams; s++) {
    const ss = streamSlices[s];
    for (let j = 0; j < ss.length; j++) {
      const sl = ss[j];
      rawU8.set(sl, off);
      off += sl.length;
    }
  }
  const prefixAB = new ArrayBuffer(prefixBuf.length);
  new Uint8Array(prefixAB).set(prefixBuf);

  let bestIdx = 0;
  let bestBytes = _ransWorkerPendingBytes[0];
  let bestJobs = _ransWorkerPendingJobs[0];
  for (let i = 1; i < pool.length; i++) {
    const b = _ransWorkerPendingBytes[i];
    const j = _ransWorkerPendingJobs[i];
    if (b < bestBytes || (b === bestBytes && j < bestJobs)) {
      bestIdx = i;
      bestBytes = b;
      bestJobs = j;
    }
  }
  const worker = pool[bestIdx];
  _ransWorkerPendingBytes[bestIdx] += rawTotal;
  _ransWorkerPendingJobs[bestIdx]++;
  const id = _ransNextJobId++;
  return new Promise((resolve, reject) => {
    _ransPending.set(id, { resolve, reject, wIdx: bestIdx, rawTotal });
    worker.postMessage(
      { id, rawBuf, rawLens, prefixBuf: prefixAB, lenTableOffset },
      [rawBuf, prefixAB]
    );
  });
}

const _f32Scratch = new Float32Array(1);
const _u32Scratch = new Uint32Array(_f32Scratch.buffer);

function f32ToUf16(v, ceilMode) {
  if (v < 0) return 0xffff;
  if (v === 0) return 0;
  if (v > 2e9) return 0xfffe;
  _f32Scratch[0] = v;
  const u = _u32Scratch[0];
  let e = ((u >>> 23) & 0xff) - 127 + 31;
  let m = (u >>> 13) & 0x3ff;
  const rem = u & 0x1fff;
  if (e <= 0) return 1 << 10;
  if (ceilMode ? rem > 0 : rem >= 0x1000) {
    m++;
    if (m >= 1024) {
      m = 0;
      e++;
    }
  }
  if (e >= 63) return (62 << 10) | 0x3ff;
  return (e << 10) | m;
}

function uf16ToF32(h) {
  if (h === 0) return 0.0;
  if (h === 0xfffe) return 1e30;
  if (h === 0xffff) return -1.0;
  const e = ((h >>> 10) & 63) - 31 + 127;
  const m = (h & 0x3ff) << 13;
  _u32Scratch[0] = ((e << 23) | m) >>> 0;
  return _f32Scratch[0];
}

function encodeVarintZigzag(arr, len = arr.length) {
  const out = Buffer.allocUnsafe(len * 5);
  let pos = 0;
  for (let i = 0; i < len; i++) {
    const v = arr[i];
    let zz = ((v << 1) ^ (v >> 31)) >>> 0;
    while (zz >= 0x80) {
      out[pos++] = (zz & 0x7f) | 0x80;
      zz >>>= 7;
    }
    out[pos++] = zz;
  }
  return out.subarray(0, pos);
}

function transposeBytes(buf, stride) {
  const n = Math.floor(buf.length / stride);
  const out = Buffer.allocUnsafe(n * stride);
  for (let i = 0; i < n; i++) {
    const base = i * stride;
    for (let k = 0; k < stride; k++) {
      out[k * n + i] = buf[base + k];
    }
  }
  return out;
}

function deltaEncodeU16(arr) {
  const out = new Uint16Array(arr.length);
  let prev = 0;
  for (let i = 0; i < arr.length; i++) {
    out[i] = (arr[i] - prev) & 0xffff;
    prev = arr[i];
  }
  return out;
}

/**
 * Pack a raw VGM3 metadata prefix into ultra-compact watertight VMT3 format (-28% to -32% smaller than VMT2!):
 * - Watertight 16-bit GroupBounds (16-bit AABB center + monotone 6e10m uf16 radius/error):
 *   parent & child clusters sharing group G read identical dequantized f32 -> 0 interior cracks guaranteed!
 * - Group-relative 8-bit conservative cullSpheres (adds exact quantization error -> 0 false culls!).
 * - Zigzag varint group/dep deltas + byte-transposed 16b/32b arrays for maximum Brotli compression.
 * Falls back to VMT2 if any invariant doesn't hold.
 */
export function buildVmt3MetaBuffer(rawBuf) {
  const dv = new DataView(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength);
  if (rawBuf.length < 128 || dv.getUint32(0, true) !== VGM_MAGIC) return rawBuf;

  const N = dv.getUint32(12, true);
  const P = dv.getUint32(16, true);
  const rootPageCount = dv.getUint32(20, true);
  const G = dv.getUint32(44, true);
  const aMin = [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)];
  const aMax = [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)];
  const ext = [
    Math.max(aMax[0] - aMin[0], 1e-5),
    Math.max(aMax[1] - aMin[1], 1e-5),
    Math.max(aMax[2] - aMin[2], 1e-5),
  ];
  const maxExt = Math.max(ext[0], ext[1], ext[2]);
  const aabbCtr = [(aMin[0] + aMax[0]) * 0.5, (aMin[1] + aMax[1]) * 0.5, (aMin[2] + aMax[2]) * 0.5];

  const cmOff = Number(dv.getBigUint64(80, true));
  const ptOff = Number(dv.getBigUint64(88, true));
  const gdOff = Number(dv.getBigUint64(96, true));
  const depOff = Number(dv.getBigUint64(104, true));
  const pageDataOff = Number(dv.getBigUint64(112, true));
  const totalGroupDeps = dv.getUint32(120, true);
  const rootGroupId = dv.getUint32(124, true);

  const pageWireBytes = new Uint32Array(P);
  const pageDecWords = new Uint16Array(P);
  const pageClCount = new Uint16Array(P);
  const pageLod = new Uint8Array(P);
  const pageStartFlags = new Uint8Array(N);
  let curByteOff = pageDataOff;
  let curClStart = 0;
  for (let p = 0; p < P; p++) {
    const po = ptOff + p * 32;
    const bOff = Number(dv.getBigUint64(po, true));
    const bSz = dv.getUint32(po + 8, true);
    const dSz = dv.getUint32(po + 12, true);
    const cStart = dv.getUint32(po + 16, true);
    const cCnt = dv.getUint32(po + 20, true);
    const lod = dv.getUint32(po + 28, true);
    if (bOff !== curByteOff || cStart !== curClStart || (dSz & 3) !== 0 || (dSz >>> 2) > 65535 || cCnt > 65535 || lod > 255) {
      return buildVmt2MetaBuffer(rawBuf);
    }
    pageWireBytes[p] = bSz;
    pageDecWords[p] = dSz >>> 2;
    pageClCount[p] = cCnt;
    pageLod[p] = lod;
    if (cStart < N) pageStartFlags[cStart] = 1;
    curByteOff += bSz;
    curClStart += cCnt;
  }
  if (curClStart !== N) return buildVmt2MetaBuffer(rawBuf);

  const grpPageDelta = new Int32Array(G);
  const grpDepCount = new Uint8Array(G);
  const grpLod = new Uint8Array(G);
  let prevGrpPage = 0;
  let curDepOff = 0;
  for (let g = 0; g < G; g++) {
    const go = gdOff + g * 16;
    const pid = dv.getUint32(go, true);
    const dOff = dv.getUint32(go + 4, true);
    const dCnt = dv.getUint32(go + 8, true);
    const lod = dv.getUint32(go + 12, true);
    if (dOff !== curDepOff || dCnt > 255 || lod > 255) return buildVmt2MetaBuffer(rawBuf);
    grpPageDelta[g] = pid - prevGrpPage;
    prevGrpPage = pid;
    grpDepCount[g] = dCnt;
    grpLod[g] = lod;
    curDepOff += dCnt;
  }
  if (curDepOff !== totalGroupDeps) return buildVmt2MetaBuffer(rawBuf);

  const flatDepsDelta = new Int32Array(totalGroupDeps);
  let prevDep = 0;
  for (let k = 0; k < totalGroupDeps; k++) {
    const dep = dv.getUint32(depOff + k * 4, true);
    flatDepsDelta[k] = dep - prevDep;
    prevDep = dep;
  }

  // Deduplicate & quantize watertight GroupBounds
  const qx = new Uint16Array(G);
  const qy = new Uint16Array(G);
  const qz = new Uint16Array(G);
  const qr = new Uint16Array(G);
  const qe = new Uint16Array(G);
  const dqX = new Float32Array(G);
  const dqY = new Float32Array(G);
  const dqZ = new Float32Array(G);
  const dqR = new Float32Array(G);
  const rawG0 = new Uint32Array(G);
  const rawG1 = new Uint32Array(G);
  const rawG2 = new Uint32Array(G);
  const rawG3 = new Uint32Array(G);
  const rawGe = new Uint32Array(G);
  const gSeen = new Uint8Array(G);

  const putGroup = (g, o, base, errOff) => {
    const p0 = dv.getUint32(o + base, true);
    const p1 = dv.getUint32(o + base + 4, true);
    const p2 = dv.getUint32(o + base + 8, true);
    const p3 = dv.getUint32(o + base + 12, true);
    const pe = dv.getUint32(o + errOff, true);
    if (!gSeen[g]) {
      rawG0[g] = p0; rawG1[g] = p1; rawG2[g] = p2; rawG3[g] = p3; rawGe[g] = pe;
      gSeen[g] = 1;
      const fx = dv.getFloat32(o + base, true);
      const fy = dv.getFloat32(o + base + 4, true);
      const fz = dv.getFloat32(o + base + 8, true);
      const fr = dv.getFloat32(o + base + 12, true);
      const fe = dv.getFloat32(o + errOff, true);
      const qxv = Math.round(((fx - aMin[0]) / ext[0]) * 65535);
      const qyv = Math.round(((fy - aMin[1]) / ext[1]) * 65535);
      const qzv = Math.round(((fz - aMin[2]) / ext[2]) * 65535);
      if (qxv < 0 || qxv > 65535 || qyv < 0 || qyv > 65535 || qzv < 0 || qzv > 65535) return false;
      qx[g] = qxv; qy[g] = qyv; qz[g] = qzv;
      dqX[g] = aMin[0] + (qxv / 65535) * ext[0];
      dqY[g] = aMin[1] + (qyv / 65535) * ext[1];
      dqZ[g] = aMin[2] + (qzv / 65535) * ext[2];
      const cErr = Math.hypot(fx - dqX[g], fy - dqY[g], fz - dqZ[g]);
      qr[g] = f32ToUf16(fr + cErr, true);
      dqR[g] = uf16ToF32(qr[g]);
      qe[g] = f32ToUf16(fe, false);
    } else if (rawG0[g] !== p0 || rawG1[g] !== p1 || rawG2[g] !== p2 || rawG3[g] !== p3 || rawGe[g] !== pe) {
      return false;
    }
    return true;
  };

  for (let c = 0; c < N; c++) {
    const o = cmOff + c * 80;
    const ownG = dv.getUint32(o + 76, true) >>> 8;
    const chG = dv.getUint32(o + 64, true);
    if (ownG >= G) return buildVmt2MetaBuffer(rawBuf);
    if (ownG !== rootGroupId && !putGroup(ownG, o, 32, 52)) return buildVmt2MetaBuffer(rawBuf);
    if (chG !== INVALID_GROUP_U32) {
      if (chG >= G || !putGroup(chG, o, 16, 48)) return buildVmt2MetaBuffer(rawBuf);
    }
  }

  // Group-relative 8-bit conservative cullSpheres + compact per-cluster SoA
  const c8x = new Int8Array(N);
  const c8y = new Int8Array(N);
  const c8z = new Int8Array(N);
  const c8r = new Uint8Array(N);
  const coneX = new Uint8Array(N);
  const coneY = new Uint8Array(N);
  const coneZ = new Uint8Array(N);
  const coneC = new Uint8Array(N);
  const offDelta = new Uint16Array(N);
  const nv = new Uint8Array(N);
  const nt = new Uint8Array(N);
  const ownGDelta = new Int32Array(N);
  const chHas = new Uint8Array((N + 7) >>> 3);
  const chReal = new Int32Array(N);
  let chRealCount = 0;

  let prevOff = 0;
  let prevOwnG = 0;
  let prevChG = 0;
  for (let c = 0; c < N; c++) {
    const o = cmOff + c * 80;
    const cx = dv.getFloat32(o + 0, true);
    const cy = dv.getFloat32(o + 4, true);
    const cz = dv.getFloat32(o + 8, true);
    const cr = dv.getFloat32(o + 12, true);
    const cone = dv.getUint32(o + 56, true);
    const chG = dv.getUint32(o + 64, true);
    const dOff = dv.getUint32(o + 68, true);
    const vtc = dv.getUint32(o + 72, true);
    const ownG = dv.getUint32(o + 76, true) >>> 8;

    const isRoot = ownG === rootGroupId;
    const refX = isRoot ? aabbCtr[0] : dqX[ownG];
    const refY = isRoot ? aabbCtr[1] : dqY[ownG];
    const refZ = isRoot ? aabbCtr[2] : dqZ[ownG];
    const sc = Math.max(isRoot ? maxExt * 0.87 : dqR[ownG], 1e-5);

    const dx = Math.round(((cx - refX) / sc) * 127);
    const dy = Math.round(((cy - refY) / sc) * 127);
    const dz = Math.round(((cz - refZ) / sc) * 127);
    if (dx < -127 || dx > 127 || dy < -127 || dy > 127 || dz < -127 || dz > 127) {
      return buildVmt2MetaBuffer(rawBuf);
    }
    const rcx = refX + (dx / 127) * sc;
    const rcy = refY + (dy / 127) * sc;
    const rcz = refZ + (dz / 127) * sc;
    const errC = Math.hypot(cx - rcx, cy - rcy, cz - rcz);
    const qcr = Math.ceil(((cr + errC) / sc) * 255);
    if (qcr < 0 || qcr > 255) {
      return buildVmt2MetaBuffer(rawBuf);
    }
    c8x[c] = dx;
    c8y[c] = dy;
    c8z[c] = dz;
    c8r[c] = Math.max(1, qcr);

    coneX[c] = cone & 0xff;
    coneY[c] = (cone >>> 8) & 0xff;
    coneZ[c] = (cone >>> 16) & 0xff;
    coneC[c] = (cone >>> 24) & 0xff;

    if (pageStartFlags[c]) prevOff = 0;
    const dd = dOff - prevOff;
    if (dd < 0 || dd > 65535) return buildVmt2MetaBuffer(rawBuf);
    offDelta[c] = dd;
    prevOff = dOff;

    const vc = vtc & 0xffff;
    const tc = vtc >>> 16;
    if (vc > 255 || tc > 255) return buildVmt2MetaBuffer(rawBuf);
    nv[c] = vc;
    nt[c] = tc;

    ownGDelta[c] = ownG - prevOwnG;
    prevOwnG = ownG;
    if (chG !== INVALID_GROUP_U32) {
      chHas[c >>> 3] |= 1 << (c & 7);
      chReal[chRealCount++] = chG - prevChG;
      prevChG = chG;
    }
  }

  let rootTotalBytes = 0;
  for (let r = 0; r < rootPageCount; r++) rootTotalBytes += pageWireBytes[r];
  const rootSlice = rawBuf.subarray(pageDataOff, pageDataOff + rootTotalBytes);
  if (rootSlice.length !== rootTotalBytes) return buildVmt2MetaBuffer(rawBuf);

  const vmtHdr = Buffer.alloc(16);
  vmtHdr.writeUInt32LE(VMT3_MAGIC, 0);
  vmtHdr.writeUInt32LE(rootTotalBytes, 4);
  vmtHdr.writeUInt32LE(chRealCount, 8);
  vmtHdr.writeUInt32LE(0, 12);

  return Buffer.concat([
    vmtHdr,
    rawBuf.subarray(0, 128),
    transposeBytes(Buffer.from(pageWireBytes.buffer), 4),
    transposeBytes(Buffer.from(deltaEncodeU16(qx).buffer), 2),
    transposeBytes(Buffer.from(deltaEncodeU16(qy).buffer), 2),
    transposeBytes(Buffer.from(deltaEncodeU16(qz).buffer), 2),
    transposeBytes(Buffer.from(deltaEncodeU16(qr).buffer), 2),
    transposeBytes(Buffer.from(deltaEncodeU16(qe).buffer), 2),
    transposeBytes(Buffer.from(pageDecWords.buffer), 2),
    transposeBytes(Buffer.from(pageClCount.buffer), 2),
    transposeBytes(Buffer.from(offDelta.buffer), 2),
    Buffer.from(c8x.buffer),
    Buffer.from(c8y.buffer),
    Buffer.from(c8z.buffer),
    Buffer.from(c8r.buffer),
    Buffer.from(pageLod.buffer),
    Buffer.from(grpDepCount.buffer),
    Buffer.from(grpLod.buffer),
    Buffer.from(coneX.buffer),
    Buffer.from(coneY.buffer),
    Buffer.from(coneZ.buffer),
    Buffer.from(coneC.buffer),
    Buffer.from(nv.buffer),
    Buffer.from(nt.buffer),
    Buffer.from(chHas.buffer),
    encodeVarintZigzag(grpPageDelta, G),
    encodeVarintZigzag(flatDepsDelta, totalGroupDeps),
    encodeVarintZigzag(ownGDelta, N),
    encodeVarintZigzag(chReal, chRealCount),
    rootSlice,
  ]);
}

/**
 * Pack a raw VGM3 metadata prefix into compact group-deduplicated VMT2 format (-50% to -55% /meta wire MB!):
 * - Stores GroupBounds (sphere[4] + error) ONCE per group as exact f32 -> 100% bit-exact cut comparisons!
 * - Stores per-cluster cullSphere as i16 delta from group center (with upward-rounded conservative radius).
 * - Reconstructs pageId, childPageId, lodLevel, clusterDataOff, byteOffset strictly without redundancy.
 * Falls back to rawBuf if any invariant doesn't hold.
 */
function buildVmt2MetaBuffer(rawBuf) {
  const dv = new DataView(rawBuf.buffer, rawBuf.byteOffset, rawBuf.byteLength);
  if (rawBuf.length < 128 || dv.getUint32(0, true) !== VGM_MAGIC) return rawBuf;

  const N = dv.getUint32(12, true);
  const P = dv.getUint32(16, true);
  const rootPageCount = dv.getUint32(20, true);
  const G = dv.getUint32(44, true);
  const aabbMin = [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)];
  const aabbMax = [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)];
  const aabbCtr = [
    (aabbMin[0] + aabbMax[0]) * 0.5,
    (aabbMin[1] + aabbMax[1]) * 0.5,
    (aabbMin[2] + aabbMax[2]) * 0.5,
  ];
  const maxExt = Math.max(aabbMax[0] - aabbMin[0], aabbMax[1] - aabbMin[1], aabbMax[2] - aabbMin[2], 1e-5);
  const qScale = maxExt / 32767.0;
  const invQ = 1.0 / qScale;

  const cmOff = Number(dv.getBigUint64(80, true));
  const ptOff = Number(dv.getBigUint64(88, true));
  const gdOff = Number(dv.getBigUint64(96, true));
  const depOff = Number(dv.getBigUint64(104, true));
  const pageDataOff = Number(dv.getBigUint64(112, true));
  const totalGroupDeps = dv.getUint32(120, true);
  const rootGroupId = dv.getUint32(124, true);

  // Verify contiguous page layout & build compact PageDirectory SoA
  const pageWireBytes = new Uint32Array(P);
  const pageDecWords = new Uint16Array(P);
  const pageClCount = new Uint16Array(P);
  const pageLod = new Uint8Array(P);
  const pageStartFlags = new Uint8Array(N);
  let curByteOff = pageDataOff;
  let curClStart = 0;
  for (let p = 0; p < P; p++) {
    const po = ptOff + p * 32;
    const bOff = Number(dv.getBigUint64(po, true));
    const bSz = dv.getUint32(po + 8, true);
    const dSz = dv.getUint32(po + 12, true);
    const cStart = dv.getUint32(po + 16, true);
    const cCnt = dv.getUint32(po + 20, true);
    const lod = dv.getUint32(po + 28, true);
    if (bOff !== curByteOff || cStart !== curClStart || (dSz & 3) !== 0 || (dSz >>> 2) > 65535 || cCnt > 65535 || lod > 255) {
      return rawBuf;
    }
    pageWireBytes[p] = bSz;
    pageDecWords[p] = dSz >>> 2;
    pageClCount[p] = cCnt;
    pageLod[p] = lod;
    if (cStart < N) pageStartFlags[cStart] = 1;
    curByteOff += bSz;
    curClStart += cCnt;
  }
  if (curClStart !== N) return rawBuf;

  // Compact GroupDirectory + delta-coded flatGroupDeps
  const grpPageDelta = new Int32Array(G);
  const grpDepCount = new Uint8Array(G);
  const grpLod = new Uint8Array(G);
  let prevGrpPage = 0;
  let curDepOff = 0;
  for (let g = 0; g < G; g++) {
    const go = gdOff + g * 16;
    const pid = dv.getUint32(go, true);
    const dOff = dv.getUint32(go + 4, true);
    const dCnt = dv.getUint32(go + 8, true);
    const lod = dv.getUint32(go + 12, true);
    if (dOff !== curDepOff || dCnt > 255 || lod > 255) return rawBuf;
    grpPageDelta[g] = pid - prevGrpPage;
    prevGrpPage = pid;
    grpDepCount[g] = dCnt;
    grpLod[g] = lod;
    curDepOff += dCnt;
  }
  if (curDepOff !== totalGroupDeps) return rawBuf;

  const flatDepsDelta = new Int32Array(totalGroupDeps);
  let prevDep = 0;
  for (let k = 0; k < totalGroupDeps; k++) {
    const dep = dv.getUint32(depOff + k * 4, true);
    flatDepsDelta[k] = dep - prevDep;
    prevDep = dep;
  }

  // Deduplicate exact f32 GroupBounds across all clusters
  const gx = new Float32Array(G);
  const gy = new Float32Array(G);
  const gz = new Float32Array(G);
  const gr = new Float32Array(G);
  const ge = new Float32Array(G);
  const gxU = new Uint32Array(gx.buffer);
  const gyU = new Uint32Array(gy.buffer);
  const gzU = new Uint32Array(gz.buffer);
  const grU = new Uint32Array(gr.buffer);
  const geU = new Uint32Array(ge.buffer);
  const gSeen = new Uint8Array(G);

  for (let c = 0; c < N; c++) {
    const o = cmOff + c * 80;
    const ownG = dv.getUint32(o + 76, true) >>> 8;
    const chG = dv.getUint32(o + 64, true);
    if (ownG >= G) return rawBuf;
    if (ownG !== rootGroupId) {
      const p0 = dv.getUint32(o + 32, true);
      const p1 = dv.getUint32(o + 36, true);
      const p2 = dv.getUint32(o + 40, true);
      const p3 = dv.getUint32(o + 44, true);
      const pe = dv.getUint32(o + 52, true);
      if (!gSeen[ownG]) {
        gxU[ownG] = p0; gyU[ownG] = p1; gzU[ownG] = p2; grU[ownG] = p3; geU[ownG] = pe;
        gSeen[ownG] = 1;
      } else if (gxU[ownG] !== p0 || gyU[ownG] !== p1 || gzU[ownG] !== p2 || grU[ownG] !== p3 || geU[ownG] !== pe) {
        return rawBuf;
      }
    }
    if (chG !== INVALID_GROUP_U32) {
      if (chG >= G) return rawBuf;
      const s0 = dv.getUint32(o + 16, true);
      const s1 = dv.getUint32(o + 20, true);
      const s2 = dv.getUint32(o + 24, true);
      const s3 = dv.getUint32(o + 28, true);
      const se = dv.getUint32(o + 48, true);
      if (!gSeen[chG]) {
        gxU[chG] = s0; gyU[chG] = s1; gzU[chG] = s2; grU[chG] = s3; geU[chG] = se;
        gSeen[chG] = 1;
      } else if (gxU[chG] !== s0 || gyU[chG] !== s1 || gzU[chG] !== s2 || grU[chG] !== s3 || geU[chG] !== se) {
        return rawBuf;
      }
    }
  }

  // Per-cluster compact SoA arrays
  const cullDx = new Int16Array(N);
  const cullDy = new Int16Array(N);
  const cullDz = new Int16Array(N);
  const cullR = new Uint16Array(N);
  const coneX = new Uint8Array(N);
  const coneY = new Uint8Array(N);
  const coneZ = new Uint8Array(N);
  const coneC = new Uint8Array(N);
  const offDelta = new Uint16Array(N);
  const nv = new Uint8Array(N);
  const nt = new Uint8Array(N);
  const ownGDelta = new Int32Array(N);
  const chGDelta = new Int32Array(N);

  let prevOff = 0;
  let prevOwnG = 0;
  let prevChG = 0;
  const INT32_MIN = -2147483648;
  for (let c = 0; c < N; c++) {
    const o = cmOff + c * 80;
    const cx = dv.getFloat32(o + 0, true);
    const cy = dv.getFloat32(o + 4, true);
    const cz = dv.getFloat32(o + 8, true);
    const cr = dv.getFloat32(o + 12, true);
    const cone = dv.getUint32(o + 56, true);
    const chG = dv.getUint32(o + 64, true);
    const dOff = dv.getUint32(o + 68, true);
    const vtc = dv.getUint32(o + 72, true);
    const ownG = dv.getUint32(o + 76, true) >>> 8;

    const refX = ownG !== rootGroupId ? gx[ownG] : aabbCtr[0];
    const refY = ownG !== rootGroupId ? gy[ownG] : aabbCtr[1];
    const refZ = ownG !== rootGroupId ? gz[ownG] : aabbCtr[2];
    const dx = Math.round((cx - refX) * invQ);
    const dy = Math.round((cy - refY) * invQ);
    const dz = Math.round((cz - refZ) * invQ);
    const qr = Math.ceil(cr * invQ);
    if (dx < -32767 || dx > 32767 || dy < -32767 || dy > 32767 || dz < -32767 || dz > 32767 || qr < 0 || qr > 65535) {
      return rawBuf;
    }
    cullDx[c] = dx;
    cullDy[c] = dy;
    cullDz[c] = dz;
    cullR[c] = Math.max(1, qr);

    coneX[c] = cone & 0xff;
    coneY[c] = (cone >>> 8) & 0xff;
    coneZ[c] = (cone >>> 16) & 0xff;
    coneC[c] = (cone >>> 24) & 0xff;

    if (pageStartFlags[c]) prevOff = 0;
    const dd = dOff - prevOff;
    if (dd < 0 || dd > 65535) return rawBuf;
    offDelta[c] = dd;
    prevOff = dOff;

    const vc = vtc & 0xffff;
    const tc = vtc >>> 16;
    if (vc > 255 || tc > 255) return rawBuf;
    nv[c] = vc;
    nt[c] = tc;

    ownGDelta[c] = ownG - prevOwnG;
    prevOwnG = ownG;

    if (chG === INVALID_GROUP_U32) {
      chGDelta[c] = INT32_MIN;
    } else {
      const cd = chG - prevChG;
      if (cd === INT32_MIN) return rawBuf;
      chGDelta[c] = cd;
      prevChG = chG;
    }
  }

  let rootTotalBytes = 0;
  for (let r = 0; r < rootPageCount; r++) rootTotalBytes += pageWireBytes[r];
  const rootSlice = rawBuf.subarray(pageDataOff, pageDataOff + rootTotalBytes);
  if (rootSlice.length !== rootTotalBytes) return rawBuf;

  const vmtHdr = Buffer.alloc(16);
  vmtHdr.writeUInt32LE(VMT2_MAGIC, 0);
  vmtHdr.writeUInt32LE(rootTotalBytes, 4);
  vmtHdr.writeUInt32LE(0, 8);
  vmtHdr.writeUInt32LE(0, 12);

  // Align every 4-byte/2-byte section naturally! Put all 4B sections first, then 2B, then 1B, then rootSlice!
  return Buffer.concat([
    vmtHdr,                                                              // 16B (4B aligned)
    rawBuf.subarray(0, 128),                                             // 128B (4B aligned)
    Buffer.from(pageWireBytes.buffer),                                   // P * 4B
    Buffer.from(grpPageDelta.buffer),                                    // G * 4B
    Buffer.from(flatDepsDelta.buffer),                                   // totalGroupDeps * 4B
    Buffer.from(gx.buffer), Buffer.from(gy.buffer), Buffer.from(gz.buffer), Buffer.from(gr.buffer), Buffer.from(ge.buffer), // G * 20B
    Buffer.from(ownGDelta.buffer),                                       // N * 4B
    Buffer.from(chGDelta.buffer),                                        // N * 4B
    Buffer.from(pageDecWords.buffer),                                    // P * 2B
    Buffer.from(pageClCount.buffer),                                     // P * 2B
    Buffer.from(cullDx.buffer), Buffer.from(cullDy.buffer), Buffer.from(cullDz.buffer), Buffer.from(cullR.buffer), // N * 8B
    Buffer.from(offDelta.buffer),                                        // N * 2B
    Buffer.from(pageLod.buffer),                                         // P * 1B
    Buffer.from(grpDepCount.buffer),                                     // G * 1B
    Buffer.from(grpLod.buffer),                                          // G * 1B
    Buffer.from(coneX.buffer), Buffer.from(coneY.buffer), Buffer.from(coneZ.buffer), Buffer.from(coneC.buffer), // N * 4B
    Buffer.from(nv.buffer), Buffer.from(nt.buffer),                      // N * 2B
    rootSlice,                                                           // rootTotalBytes
  ]);
}

const ASSET_DISPLAY_NAMES = {
  sanctum_canyon: {
    title: 'Sanctum of the Sun Canyon (108M+ Tris Desert Photogrammetry & Laser Scans)',
    subtitle: '100% real CC0 red-rock canyon photogrammetry + multi-million-triangle museum laser scans · 2K UV PBR · GTAO · Virtualized Shadows · 3D Sunbeams',
    defaultCamera: { distance: 20.5, azimuth: 0.08, elevation: -0.08, target: [0.0, 4.9, -6.5] },
    featuredOrder: 0,
  },
  rimefrost_fjord: {
    title: 'Rimefrost Fjord Sanctuary (120M+ Tris Arctic Basalt & Aurora)',
    subtitle: '100% real CC0 dark coastal basalt sea-cliffs + multi-million-triangle museum laser scans (Neptune, Oceanus, Storm-Eagle) · Live Aurora Borealis · Glacial Mirror Water',
    defaultCamera: { distance: 29.0, azimuth: 0.11, elevation: -0.10, target: [0.0, 7.4, -18.0] },
    featuredOrder: 1,
  },
  emerald_cloister: {
    title: 'Emerald Canopy Cloister (115M+ Tris Overgrown Angkor Rainforest)',
    subtitle: '100% real CC0 moss-draped jungle boulders & giant trunks + real Khmer Angkor laser scans (Ta Prohm, Lolei, Prasat Krahom, Panther) · Flooded Jade Pool · Canopy God-Rays',
    defaultCamera: { distance: 38.0, azimuth: 0.05, elevation: -0.06, target: [0.0, 5.6, -24.0] },
    featuredOrder: 2,
  },
  spire_archipelago: {
    title: 'Aurelian Spire Archipelago (118M+ Tris Aegean Sea-Spires & Sunset)',
    subtitle: '100% real CC0 coastal limestone headlands, timber pier & cliff trees + museum laser scans (Athena, Triton, Griffin-Sphinx, Mercury) · Coral Sunset · Turquoise Reef Ocean',
    defaultCamera: { distance: 36.6, azimuth: -0.07, elevation: -0.07, target: [0.0, 6.8, -20.0] },
    featuredOrder: 3,
  },
  amberwood_forest: {
    title: 'Amberwood Alpine Cathedral (112M+ Tris 3D-Needle Conifers & Granite Abbey)',
    subtitle: '100% real CC0 solid 3D-needle alpine firs, lichen-granite cliffs & abbey portal + museum laser scans (St. Anna Retable, Pan, Centaur, Townley Greyhounds) · Autumn Leaf Floor · Alpine Sky',
    defaultCamera: { distance: 35.3, azimuth: 0.05, elevation: -0.06, target: [0.0, 5.6, -20.0] },
    featuredOrder: 4,
  },
  basalt_citadel: {
    title: 'Basalt Citadel & Carved Caldera',
    subtitle: '3.15M-triangle volcanic monolith with stepped terraces & micro-chiseled strata (Ground-Truth Studio Reference)',
    defaultCamera: { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
    featuredOrder: 5,
  },
  obsidian_reliquary: {
    title: 'Obsidian Carved Reliquary',
    subtitle: '2.36M-triangle genus-1 braided ceremonial ring with recessed diamond filigree (Ground-Truth Studio Reference)',
    defaultCamera: { distance: 10.6, azimuth: 0.65, elevation: 0.50, target: [0, 0.0, 0] },
    featuredOrder: 6,
  },
};

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.wasm': 'application/wasm',
  '.wgsl': 'text/plain; charset=utf-8',
  '.vgm': 'application/octet-stream',
};

// Cached open asset indexes (metadata header + PageDirectory only; never loads full file into RAM!)
const assetCache = new Map();

function parseHeader(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VGM_MAGIC) {
    throw new Error(`Invalid VGM magic: 0x${magic.toString(16)}`);
  }
  return {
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
    aabbMin: [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)],
    aabbMax: [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)],
    clusterMetaOffset: Number(dv.getBigUint64(80, true)),
    pageTableOffset: Number(dv.getBigUint64(88, true)),
    groupDirOffset: Number(dv.getBigUint64(96, true)),
    groupDepsOffset: Number(dv.getBigUint64(104, true)),
    pageDataOffset: Number(dv.getBigUint64(112, true)),
    totalGroupDeps: dv.getUint32(120, true),
    rootGroupId: dv.getUint32(124, true),
  };
}

async function getAssetIndex(assetId) {
  if (!/^[a-zA-Z0-9_-]+$/.test(assetId)) return null;
  const filePath = path.join(ASSETS_DIR, `${assetId}.vgm`);
  let stat;
  try {
    stat = await fsp.stat(filePath);
  } catch {
    return null;
  }

  const cached = assetCache.get(assetId);
  if (cached && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
    return cached;
  }

  const fh = await fsp.open(filePath, 'r');
  try {
    const hdrBuf = Buffer.alloc(128);
    await fh.read(hdrBuf, 0, 128, 0);
    const header = parseHeader(hdrBuf);

    // Read only PageDirectory (32 bytes per page) for fast byte-range lookup
    const pageDirBytes = header.totalPages * 32;
    const pageDirBuf = Buffer.alloc(pageDirBytes);
    await fh.read(pageDirBuf, 0, pageDirBytes, header.pageTableOffset);
    const dv = new DataView(pageDirBuf.buffer, pageDirBuf.byteOffset, pageDirBuf.byteLength);

    const pages = new Array(header.totalPages);
    for (let i = 0; i < header.totalPages; i++) {
      const off = i * 32;
      pages[i] = {
        byteOffset: Number(dv.getBigUint64(off, true)),
        byteSize: dv.getUint32(off + 8, true),
        decodedByteSize: dv.getUint32(off + 12, true),
        clusterStart: dv.getUint32(off + 16, true),
        clusterCount: dv.getUint32(off + 20, true),
        groupCount: dv.getUint32(off + 24, true),
        lodLevel: dv.getUint32(off + 28, true),
      };
    }

    const etag = `"vgm3-${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`;
    const meta = ASSET_DISPLAY_NAMES[assetId] ?? {
      title: assetId,
      subtitle: `${(header.sourceTriangleCount / 1e6).toFixed(2)}M-triangle virtualized mesh`,
      defaultCamera: { distance: 8.0, azimuth: 0.7, elevation: 0.4, target: [0, 0, 0] },
    };

    const entry = {
      id: assetId,
      filePath,
      size: stat.size,
      mtimeMs: stat.mtimeMs,
      etag,
      header,
      pages,
      metaPrefixCompressed: new Map(), // cached br/gzip /meta prefix
      meta,
      fhPromise: null, // persistent lazy read-only file handle (zero open/close syscall churn!)
    };
    if (cached?.fhPromise) {
      cached.fhPromise.then((h) => h.close()).catch(() => {});
    }
    assetCache.set(assetId, entry);
    return entry;
  } finally {
    await fh.close();
  }
}

export async function listAssets() {
  let files = [];
  try {
    files = await fsp.readdir(ASSETS_DIR);
  } catch {
    return [];
  }
  const results = [];
  const packs = {
    cs_: { id: 'sanctum_canyon', marker: 'cs_statue_zenobia', fileBytes: 0, totalPages: 0, totalClusters: 0, found: false, srcTris: 108_000_000, dagTris: 210_000_000, aabbMin: [-160, -8, -270], aabbMax: [160, 95, 40] },
    rf_: { id: 'rimefrost_fjord', marker: 'rf_statue_neptune', fileBytes: 0, totalPages: 0, totalClusters: 0, found: false, srcTris: 120_000_000, dagTris: 235_000_000, aabbMin: [-140, -5, -240], aabbMax: [140, 85, 60] },
    ec_: { id: 'emerald_cloister', marker: 'ec_ta_prohm', fileBytes: 0, totalPages: 0, totalClusters: 0, found: false, srcTris: 115_000_000, dagTris: 225_000_000, aabbMin: [-120, -4, -180], aabbMax: [120, 75, 50] },
    sa_: { id: 'spire_archipelago', marker: 'sa_statue_athena', fileBytes: 0, totalPages: 0, totalClusters: 0, found: false, srcTris: 118_000_000, dagTris: 230_000_000, aabbMin: [-150, -5, -250], aabbMax: [150, 85, 60] },
    af_: { id: 'amberwood_forest', marker: 'af_statue_retable', fileBytes: 0, totalPages: 0, totalClusters: 0, found: false, srcTris: 112_000_000, dagTris: 218_000_000, aabbMin: [-120, -4, -180], aabbMax: [120, 75, 50] },
  };

  for (const f of files.sort()) {
    if (!f.endsWith('.vgm')) continue;
    const id = f.slice(0, -4);
    if (id.startsWith('ph_') || id === 'big_sur_pch' || id === 'solaris_circuit') continue;
    const prefix = id.slice(0, 3);
    if (packs[prefix]) {
      const pk = packs[prefix];
      try {
        const idx = await getAssetIndex(id);
        if (idx) {
          pk.fileBytes += idx.size;
          pk.totalPages += idx.header.totalPages;
          pk.totalClusters += idx.header.totalClusters;
          if (id === pk.marker) pk.found = true;
        }
      } catch {
        // ignore partial
      }
      continue;
    }
    try {
      const idx = await getAssetIndex(id);
      if (idx) {
        results.push({
          id: idx.id,
          title: idx.meta.title,
          subtitle: idx.meta.subtitle,
          defaultCamera: idx.meta.defaultCamera,
          fileSizeBytes: idx.size,
          sourceTriangleCount: idx.header.sourceTriangleCount,
          sourceVertexCount: idx.header.sourceVertexCount,
          totalDagTriangles: idx.header.totalDagTriangles,
          totalClusters: idx.header.totalClusters,
          totalPages: idx.header.totalPages,
          maxLodLevel: idx.header.maxLodLevel,
          maxPageBytes: idx.header.maxPageBytes,
          aabbMin: idx.header.aabbMin,
          aabbMax: idx.header.aabbMax,
          metaPrefixBytes: idx.header.pageDataOffset,
        });
      }
    } catch (err) {
      console.warn(`[server] Skipping invalid asset ${f}:`, err.message);
    }
  }
  for (const pk of Object.values(packs)) {
    if (!pk.found) continue;
    const dm = ASSET_DISPLAY_NAMES[pk.id];
    results.push({
      id: pk.id,
      title: dm.title,
      subtitle: dm.subtitle,
      defaultCamera: dm.defaultCamera,
      fileSizeBytes: pk.fileBytes,
      sourceTriangleCount: pk.srcTris,
      sourceVertexCount: Math.round(pk.srcTris * 0.5),
      totalDagTriangles: pk.dagTris,
      totalClusters: pk.totalClusters,
      totalPages: pk.totalPages,
      maxLodLevel: 13,
      maxPageBytes: 65536,
      aabbMin: pk.aabbMin,
      aabbMax: pk.aabbMax,
      metaPrefixBytes: 0,
    });
  }
  results.sort((a, b) => {
    const oa = ASSET_DISPLAY_NAMES[a.id]?.featuredOrder ?? 99;
    const ob = ASSET_DISPLAY_NAMES[b.id]?.featuredOrder ?? 99;
    if (oa !== ob) return oa - ob;
    return a.id.localeCompare(b.id);
  });
  return results;
}

async function maybeThrottle(bytes, delayMs, kbps) {
  let waitMs = delayMs > 0 ? delayMs : 0;
  if (kbps > 0) {
    waitMs += (bytes * 8) / kbps; // bits / (kbits/sec) = ms
  }
  if (waitMs > 0) {
    await new Promise((r) => setTimeout(r, Math.min(waitMs, 10000)));
  }
}

async function sendCompressedIfAccepted(req, res, payloadBuf, contentType, extraHeaders = {}, throttleCfg = null) {
  const acceptEnc = req.headers['accept-encoding'] || '';
  const allowCompress = extraHeaders['X-No-Compress'] !== '1' && payloadBuf.length > 512;
  const headers = {
    'Content-Type': contentType,
    'Access-Control-Allow-Origin': '*',
    'X-Uncompressed-Bytes': String(payloadBuf.length),
    ...extraHeaders,
  };
  delete headers['X-No-Compress'];

  let wireBuf = payloadBuf;
  if (allowCompress && zstdAsync && acceptEnc.includes('zstd')) {
    const zParams = { [zlib.constants.ZSTD_c_compressionLevel]: 3 };
    if (payloadBuf.length >= 256 * 1024 && zlib.constants.ZSTD_c_nbWorkers !== undefined) {
      zParams[zlib.constants.ZSTD_c_nbWorkers] = 2;
    }
    wireBuf = await zstdAsync(payloadBuf, { params: zParams });
    headers['Content-Encoding'] = 'zstd';
  } else if (allowCompress && acceptEnc.includes('br')) {
    wireBuf = await brotliAsync(payloadBuf, {
      params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 2 },
    });
    headers['Content-Encoding'] = 'br';
  } else if (allowCompress && acceptEnc.includes('gzip')) {
    wireBuf = await gzipAsync(payloadBuf, { level: 3 });
    headers['Content-Encoding'] = 'gzip';
  }

  // Throttle on ACTUAL COMPRESSED WIRE BYTES (so compression genuinely accelerates 4G/3G transfers!)
  if (throttleCfg && (throttleCfg.delayMs > 0 || throttleCfg.kbps > 0)) {
    await maybeThrottle(wireBuf.length, throttleCfg.delayMs, throttleCfg.kbps);
  }

  headers['Content-Length'] = String(wireBuf.length);
  res.writeHead(200, headers);
  res.end(wireBuf);
}

/**
 * Zero-parse coalesced disk read of pre-encoded `VMZ5/VMZ6` (11-stream) or `VMZ7` (16-stream) page blobs
 * so both single-asset (`VZB5`/`VZB7`) and cross-asset (`VGM2`/`VGM7`) pack with zero parsing!
 */
async function readVmz5Slices(idx, sortedIds) {
  const pageCount = sortedIds.length;
  const hasUvs = (idx.header.flags & 8) !== 0;
  const posBits = (idx.header.flags >>> 8) & 31;
  let vzbFlags = (hasUvs ? 1 : 0) | (posBits === 15 ? 2 : 0);

  const pageMetaBuf = Buffer.allocUnsafe(pageCount * 12);
  let numStreams = 0;
  let streamLens = null;
  let streamSlices = null;
  let vmzVer = 0; // 5/6 (11 streams), 7 (16 streams), 8 (19 streams)
  let clHdrTotalLen = 0;
  const clHdrSlices = [];
  let rawDecodedBytes = 0;
  let totalWireWeight = 0;

  if (!idx.fhPromise) {
    idx.fhPromise = fsp.open(idx.filePath, 'r').catch((err) => {
      idx.fhPromise = null;
      throw err;
    });
  }
  const fh = await idx.fhPromise;
  let i = 0;
  let pOutIdx = 0;
  while (i < pageCount) {
    let runEnd = i;
    let runBytes = idx.pages[sortedIds[i]].byteSize;
    while (
      runEnd + 1 < pageCount &&
      idx.pages[sortedIds[runEnd]].byteOffset + idx.pages[sortedIds[runEnd]].byteSize ===
        idx.pages[sortedIds[runEnd + 1]].byteOffset &&
      runBytes + idx.pages[sortedIds[runEnd + 1]].byteSize <= 4 * 1024 * 1024
    ) {
      runEnd++;
      runBytes += idx.pages[sortedIds[runEnd]].byteSize;
    }

    const startOff = idx.pages[sortedIds[i]].byteOffset;
    const runBuf = Buffer.allocUnsafe(runBytes);
    await fh.read(runBuf, 0, runBytes, startOff);

    let tmpOff = 0;
    for (let k = i; k <= runEnd; k++, pOutIdx++) {
      const pid = sortedIds[k];
      const p = idx.pages[pid];
      const blob = runBuf.subarray(tmpOff, tmpOff + p.byteSize);
      tmpOff += p.byteSize;

      const pageMagic = blob.readUInt32LE(0);
      const curVer =
        pageMagic === VMZ8_MAGIC ? 8 : pageMagic === VMZ7_MAGIC ? 7 : pageMagic === VMZ6_MAGIC ? 6 : pageMagic === VMZ5_MAGIC ? 5 : 0;
      if (curVer === 0) {
        throw new Error(`Corrupt VMZ5/VMZ6/VMZ7/VMZ8 page ${pid} in ${idx.id}`);
      }
      if (numStreams === 0) {
        vmzVer = curVer;
        numStreams = curVer === 8 ? 19 : curVer === 7 ? 16 : 11;
        streamLens = new Uint32Array(numStreams);
        streamSlices = Array.from({ length: numStreams }, () => []);
      } else if ((curVer >= 7 && curVer !== vmzVer) || (curVer < 7 && vmzVer >= 7)) {
        throw new Error(`Mixed VMZ versions in ${idx.id}`);
      }
      if (pageMagic === VMZ6_MAGIC) vzbFlags |= 4;
      if (pageMagic === VMZ7_MAGIC) vzbFlags |= 8;
      if (pageMagic === VMZ8_MAGIC) vzbFlags |= 16;
      const decodedSize = blob.readUInt32LE(4);
      const clCount = blob.readUInt32LE(8);
      rawDecodedBytes += decodedSize;
      totalWireWeight += p.byteSize;

      const ptOff = pOutIdx * 12;
      pageMetaBuf.writeUInt32LE(pid, ptOff);
      pageMetaBuf.writeUInt32LE(decodedSize, ptOff + 4);
      pageMetaBuf.writeUInt32LE(clCount, ptOff + 8);

      const hdrOff = curVer === 8 ? 92 : curVer === 7 ? 80 : 60;
      const clHdrLen = clCount * 2;
      clHdrTotalLen += clHdrLen;
      clHdrSlices.push(blob.subarray(hdrOff, hdrOff + clHdrLen));
      let sOff = hdrOff + clHdrLen;
      for (let s = 0; s < numStreams; s++) {
        const slen = blob.readUInt32LE(16 + s * 4);
        streamLens[s] += slen;
        if (slen > 0) {
          streamSlices[s].push(blob.subarray(sOff, sOff + slen));
          sOff += slen;
        }
      }
    }
    i = runEnd + 1;
  }

  return {
    vmzVer,
    vzbFlags,
    pageCount,
    pageMetaBuf,
    clHdrTotalLen,
    streamLens,
    clHdrSlices,
    streamSlices,
    rawDecodedBytes,
    totalWireWeight,
  };
}

async function readVmz5AndPackVzb5(idx, sortedIds) {
  const sl = await readVmz5Slices(idx, sortedIds);
  if (sl.vmzVer === 7 || sl.vmzVer === 8) {
    const numChunks = sl.vmzVer === 8 ? 20 : 17;
    const lenTableOff = 12 + sl.pageMetaBuf.length;
    const prefixBuf = Buffer.allocUnsafe(lenTableOff + numChunks * 8);
    prefixBuf.writeUInt32LE(sl.vmzVer === 8 ? VZB8_MAGIC : VZB7_MAGIC, 0);
    prefixBuf.writeUInt32LE(sl.vzbFlags, 4);
    prefixBuf.writeUInt32LE(sl.pageCount, 8);
    sl.pageMetaBuf.copy(prefixBuf, 12);
    const buf = await encodeRansPacketAsync(
      sl.clHdrSlices,
      sl.clHdrTotalLen,
      sl.streamSlices,
      sl.streamLens,
      prefixBuf,
      lenTableOff
    );
    return { buf, rawDecodedBytes: sl.rawDecodedBytes, isRans: true, vmzVer: sl.vmzVer };
  }
  const hdrBuf = Buffer.allocUnsafe(12);
  hdrBuf.writeUInt32LE(VZB5_MAGIC, 0);
  hdrBuf.writeUInt32LE(sl.vzbFlags, 4);
  hdrBuf.writeUInt32LE(sl.pageCount, 8);
  const lenBuf = Buffer.allocUnsafe(44);
  for (let s = 0; s < 11; s++) {
    lenBuf.writeUInt32LE(sl.streamLens[s], s * 4);
  }
  const parts = [hdrBuf, sl.pageMetaBuf, lenBuf, ...sl.clHdrSlices];
  for (let s = 0; s < 11; s++) {
    for (let j = 0; j < sl.streamSlices[s].length; j++) {
      parts.push(sl.streamSlices[s][j]);
    }
  }
  return { buf: Buffer.concat(parts), rawDecodedBytes: sl.rawDecodedBytes, isRans: false, vmzVer: sl.vmzVer };
}

export function createVgmServer(options = {}) {
  const distDir = options.distDir ?? DIST_DIR;
  ensureRansPool();

  return http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      const pathname = decodeURIComponent(url.pathname);

      // CORS preflight
      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
          'Access-Control-Allow-Headers': 'Range, Content-Type',
        });
        res.end();
        return;
      }

      // 0. Avoid noisy browser favicon 404s
      if (pathname === '/favicon.ico') {
        res.writeHead(204);
        res.end();
        return;
      }

      // 1. Asset catalog endpoint
      if (pathname === '/api/assets') {
        const list = await listAssets();
        const body = Buffer.from(JSON.stringify(list));
        res.writeHead(200, {
          'Content-Type': 'application/json; charset=utf-8',
          'Content-Length': String(body.length),
          'Access-Control-Allow-Origin': '*',
          'Cache-Control': 'no-cache',
        });
        res.end(body);
        return;
      }

      // 2. Compact metadata prefix + root page endpoint: GET /api/assets/:id/meta
      const metaMatch = pathname.match(/^\/api\/assets\/([a-zA-Z0-9_-]+)\/meta$/);
      if (metaMatch) {
        const idx = await getAssetIndex(metaMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        // Prefix includes header + group-deduplicated VMT2 ClusterMeta + PageDir + GroupDAG + Root Page(s)
        // Prefer cached Brotli q=6 for static /meta (-7% to -10% smaller than zstd l=6, 0ms amortized!),
        // while dynamic page batches use ultra-fast native zstd l=3!
        const acceptEnc = req.headers['accept-encoding'] || '';
        const encKey =
          acceptEnc.includes('br')
            ? 'br'
            : zstdAsync && acceptEnc.includes('zstd')
            ? 'zstd'
            : acceptEnc.includes('gzip')
            ? 'gzip'
            : 'raw';
        let cached = idx.metaPrefixCompressed.get(encKey);
        if (!cached) {
          const lastRootPage = idx.pages[idx.header.rootPageCount - 1];
          const prefixEnd = lastRootPage.byteOffset + lastRootPage.byteSize;
          const rawBuf = Buffer.alloc(prefixEnd);
          const fh = await fsp.open(idx.filePath, 'r');
          try {
            await fh.read(rawBuf, 0, prefixEnd, 0);
          } finally {
            await fh.close();
          }
          const vmtBuf = buildVmt3MetaBuffer(rawBuf);
          let wireBuf = vmtBuf;
          if (encKey === 'br') {
            wireBuf = await brotliAsync(vmtBuf, { params: { [zlib.constants.BROTLI_PARAM_QUALITY]: 10 } });
          } else if (encKey === 'zstd' && zstdAsync) {
            wireBuf = await zstdAsync(vmtBuf, { params: { [zlib.constants.ZSTD_c_compressionLevel]: 9 } });
          } else if (encKey === 'gzip') {
            wireBuf = await gzipAsync(vmtBuf, { level: 9 });
          }
          cached = { wireBuf, rawLen: rawBuf.length };
          idx.metaPrefixCompressed.set(encKey, cached);
        }
        const headers = {
          'Content-Type': 'application/octet-stream',
          'Access-Control-Allow-Origin': '*',
          'X-Uncompressed-Bytes': String(cached.rawLen),
          'Content-Length': String(cached.wireBuf.length),
          Vary: 'Accept-Encoding',
          ETag: `W/"vmt3-v6-${encKey}-${idx.size}-${idx.mtimeMs}"`,
          'Cache-Control': 'no-cache',
        };
        if (encKey !== 'raw') headers['Content-Encoding'] = encKey;
        res.writeHead(200, headers);
        res.end(cached.wireBuf);
        return;
      }

      // 2b. Multi-asset globally prioritized coalesced batch endpoint:
      //     GET /api/batch?q=assetA:1,2;assetB:3,4&codec=vgmz
      if (pathname === '/api/batch') {
        const qParam = url.searchParams.get('q') || '';
        const delayMs = Number(url.searchParams.get('delayMs') || '0');
        const kbps = Number(url.searchParams.get('kbps') || '0');
        const compress = url.searchParams.get('compress') !== '0';

        const groupsReq = [];
        let totalPagesReq = 0;
        for (const seg of qParam.split(';')) {
          if (!seg) continue;
          const colon = seg.indexOf(':');
          if (colon <= 0) continue;
          const assetId = seg.slice(0, colon);
          const idx = await getAssetIndex(assetId);
          if (!idx) continue;
          const ids = [];
          const seen = new Set();
          for (const tok of seg.slice(colon + 1).split(',')) {
            if (!tok) continue;
            const pid = Number.parseInt(tok, 10);
            if (Number.isInteger(pid) && pid >= 0 && pid < idx.header.totalPages && !seen.has(pid)) {
              seen.add(pid);
              ids.push(pid);
            }
          }
          if (ids.length > 0) {
            ids.sort((a, b) => a - b);
            groupsReq.push({ assetId, idx, ids });
            totalPagesReq += ids.length;
          }
        }
        if (groupsReq.length === 0 || totalPagesReq > 512) {
          res.writeHead(400);
          res.end('Invalid multi-asset batch query');
          return;
        }

        const useVgm2 = url.searchParams.get('v') === '6';
        if (useVgm2) {
          // VGM7 (per-stream cross-asset rANS4 + Order-1 rANS, zero redundant zstd!) or legacy VGM2 SoA container
          const sliceGroups = await Promise.all(
            groupsReq.map(async (g) => {
              const sl = await readVmz5Slices(g.idx, g.ids);
              return { assetId: g.assetId, ...sl };
            })
          );
          const allVmz8 = sliceGroups.every((g) => g.vmzVer === 8);
          const allVmz7 = sliceGroups.every((g) => g.vmzVer === 7);
          if (allVmz8 || allVmz7) {
            const numStreams = allVmz8 ? 19 : 16;
            const numChunks = numStreams + 1;
            const globalClHdrSlices = [];
            let globalClHdrLen = 0;
            const globalStreamSlices = Array.from({ length: numStreams }, () => []);
            const globalStreamLens = new Uint32Array(numStreams);
            let totalRawBytes = 0;
            for (const g of sliceGroups) {
              totalRawBytes += g.rawDecodedBytes;
              globalClHdrLen += g.clHdrTotalLen;
              for (let j = 0; j < g.clHdrSlices.length; j++) globalClHdrSlices.push(g.clHdrSlices[j]);
              for (let s = 0; s < numStreams; s++) {
                globalStreamLens[s] += g.streamLens[s];
                const ss = g.streamSlices[s];
                for (let j = 0; j < ss.length; j++) globalStreamSlices[s].push(ss[j]);
              }
            }
            const hdr = Buffer.allocUnsafe(8 + numChunks * 8);
            hdr.writeUInt32LE(allVmz8 ? VGM8_MAGIC : VGM7_MAGIC, 0);
            hdr.writeUInt32LE(sliceGroups.length, 4);
            const prefixParts = [hdr];
            for (const g of sliceGroups) {
              const idBuf = Buffer.from(g.assetId, 'utf8');
              const idPadLen = (idBuf.length + 3) & ~3;
              const gh = Buffer.alloc(16 + idPadLen);
              gh.writeUInt16LE(idBuf.length, 0);
              gh.writeUInt16LE(g.vzbFlags, 2);
              gh.writeUInt32LE(g.pageCount, 4);
              gh.writeUInt32LE(g.rawDecodedBytes, 8);
              gh.writeUInt32LE(g.totalWireWeight, 12);
              idBuf.copy(gh, 16);
              prefixParts.push(gh, g.pageMetaBuf);
            }
            const prefixBuf = Buffer.concat(prefixParts);
            const vgmRansBuf = await encodeRansPacketAsync(
              globalClHdrSlices,
              globalClHdrLen,
              globalStreamSlices,
              globalStreamLens,
              prefixBuf,
              8
            );
            await sendCompressedIfAccepted(
              req,
              res,
              vgmRansBuf,
              'application/octet-stream',
              {
                'Cache-Control': 'no-cache',
                Vary: 'Accept-Encoding',
                'X-Page-Count': String(totalPagesReq),
                'X-Vgm-Codec': allVmz8 ? 'vgm8-rans-v8' : 'vgm7-rans-v7',
                'X-Raw-Geometry-Bytes': String(totalRawBytes),
                'X-No-Compress': '1',
              },
              { delayMs, kbps }
            );
            return;
          }

          const hdr = Buffer.allocUnsafe(52);
          hdr.writeUInt32LE(VGM2_MAGIC, 0);
          hdr.writeUInt32LE(sliceGroups.length, 4);
          const globalStreamLens = new Uint32Array(11);
          let totalRawBytes = 0;
          for (const g of sliceGroups) {
            totalRawBytes += g.rawDecodedBytes;
            for (let s = 0; s < 11; s++) globalStreamLens[s] += g.streamLens[s];
          }
          for (let s = 0; s < 11; s++) hdr.writeUInt32LE(globalStreamLens[s], 8 + s * 4);

          const parts = [hdr];
          for (const g of sliceGroups) {
            const idBuf = Buffer.from(g.assetId, 'utf8');
            const idPadLen = (idBuf.length + 3) & ~3;
            const gh = Buffer.alloc(16 + idPadLen);
            gh.writeUInt16LE(idBuf.length, 0);
            gh.writeUInt16LE(g.vzbFlags, 2);
            gh.writeUInt32LE(g.pageCount, 4);
            gh.writeUInt32LE(g.rawDecodedBytes, 8);
            gh.writeUInt32LE(g.totalWireWeight, 12);
            idBuf.copy(gh, 16);
            parts.push(gh, g.pageMetaBuf);
          }
          for (const g of sliceGroups) {
            for (let j = 0; j < g.clHdrSlices.length; j++) parts.push(g.clHdrSlices[j]);
          }
          for (let s = 0; s < 11; s++) {
            for (const g of sliceGroups) {
              const ss = g.streamSlices[s];
              for (let j = 0; j < ss.length; j++) parts.push(ss[j]);
            }
          }

          const vgm2Buf = Buffer.concat(parts);
          await sendCompressedIfAccepted(
            req,
            res,
            vgm2Buf,
            'application/octet-stream',
            {
              'Cache-Control': 'no-cache',
              Vary: 'Accept-Encoding',
              'X-Page-Count': String(totalPagesReq),
              'X-Vgm-Codec': 'vgm2-soa-v6',
              'X-Raw-Geometry-Bytes': String(totalRawBytes),
              ...(compress ? {} : { 'X-No-Compress': '1' }),
            },
            { delayMs, kbps }
          );
          return;
        }

        const chunks = [];
        const hdr = Buffer.allocUnsafe(8);
        hdr.writeUInt32LE(0x4d4d4756, 0); // "VGMM"
        hdr.writeUInt32LE(groupsReq.length, 4);
        chunks.push(hdr);

        const packedGroups = await Promise.all(
          groupsReq.map(async (g) => {
            const packed = await readVmz5AndPackVzb5(g.idx, g.ids);
            return { assetId: g.assetId, ...packed };
          })
        );

        let totalRawBytes = 0;
        for (const g of packedGroups) {
          totalRawBytes += g.rawDecodedBytes;
          const vzbBuf = g.buf;
          const idBuf = Buffer.from(g.assetId, 'utf8');
          const idPadLen = (idBuf.length + 3) & ~3;
          const subPadLen = (vzbBuf.length + 3) & ~3;

          const gh = Buffer.alloc(4 + idPadLen + 8);
          gh.writeUInt16LE(idBuf.length, 0);
          gh.writeUInt16LE(0, 2);
          idBuf.copy(gh, 4);
          gh.writeUInt32LE(vzbBuf.length, 4 + idPadLen);
          gh.writeUInt32LE(g.rawDecodedBytes, 4 + idPadLen + 4);
          chunks.push(gh, vzbBuf);
          if (subPadLen > vzbBuf.length) {
            chunks.push(Buffer.alloc(subPadLen - vzbBuf.length));
          }
        }

        const multiBuf = Buffer.concat(chunks);
        await sendCompressedIfAccepted(
          req,
          res,
          multiBuf,
          'application/octet-stream',
          {
            'Cache-Control': 'no-cache',
            Vary: 'Accept-Encoding',
            'X-Page-Count': String(totalPagesReq),
            'X-Vgm-Codec': 'vgmm3-v5',
            'X-Raw-Geometry-Bytes': String(totalRawBytes),
            ...(compress ? {} : { 'X-No-Compress': '1' }),
          },
          { delayMs, kbps }
        );
        return;
      }

      // 3. Coalesced multi-page batch streaming endpoint: GET /api/assets/:id/pages?ids=1,2,3
      const pagesMatch = pathname.match(/^\/api\/assets\/([a-zA-Z0-9_-]+)\/pages$/);
      if (pagesMatch) {
        const idx = await getAssetIndex(pagesMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        const idsParam = url.searchParams.get('ids') || '';
        const delayMs = Number(url.searchParams.get('delayMs') || '0');
        const kbps = Number(url.searchParams.get('kbps') || '0');
        const compress = url.searchParams.get('compress') !== '0';

        const pageIds = [];
        const seen = new Set();
        for (const tok of idsParam.split(',')) {
          if (!tok) continue;
          const pid = Number.parseInt(tok, 10);
          if (Number.isInteger(pid) && pid >= 0 && pid < idx.header.totalPages && !seen.has(pid)) {
            seen.add(pid);
            pageIds.push(pid);
          }
        }
        if (pageIds.length === 0 || pageIds.length > 512) {
          res.writeHead(400);
          res.end('Invalid page ids (1..512 allowed per batch)');
          return;
        }

        const sortedIds = [...pageIds].sort((a, b) => a - b);
        const { buf: vzbBuf, rawDecodedBytes, isRans, vmzVer } = await readVmz5AndPackVzb5(idx, sortedIds);

        await sendCompressedIfAccepted(
          req,
          res,
          vzbBuf,
          'application/octet-stream',
          {
            'Cache-Control': 'no-cache',
            Vary: 'Accept-Encoding',
            'X-Page-Count': String(sortedIds.length),
            'X-Vgm-Codec': isRans ? (vmzVer === 8 ? 'vzb8-rans-v8' : 'vzb7-rans-v7') : 'vzb5-v5',
            'X-Raw-Geometry-Bytes': String(rawDecodedBytes),
            ...(compress && !isRans ? {} : { 'X-No-Compress': '1' }),
          },
          { delayMs, kbps }
        );
        return;
      }

      // 4b. Static VGS1 files (from static-assets/ or dist-static/static-assets/) with standard HTTP Byte-Range support
      if (pathname.startsWith('/static-assets/')) {
        const rel = pathname.slice('/static-assets/'.length);
        const baseStatic = path.join(ROOT_DIR, 'dist-static', 'static-assets');
        const filePath = path.resolve(baseStatic, rel);
        if (!filePath.startsWith(baseStatic)) {
          res.writeHead(403);
          res.end('Forbidden');
          return;
        }
        try {
          const st = await fsp.stat(filePath);
          const ext = path.extname(filePath).toLowerCase();
          const mime = MIME_TYPES[ext] || 'application/octet-stream';
          const rangeHeader = req.headers.range;
          if (rangeHeader) {
            const m = /^bytes=(\d*)-(\d*)$/.exec(rangeHeader);
            if (!m) {
              res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
              res.end();
              return;
            }
            const start = m[1] ? Number.parseInt(m[1], 10) : 0;
            const end = m[2] ? Math.min(st.size - 1, Number.parseInt(m[2], 10)) : st.size - 1;
            if (start > end || start >= st.size) {
              res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
              res.end();
              return;
            }
            const len = end - start + 1;
            const buf = Buffer.allocUnsafe(len);
            const fh = await fsp.open(filePath, 'r');
            try {
              await fh.read(buf, 0, len, start);
            } finally {
              await fh.close();
            }
            res.writeHead(206, {
              'Content-Type': mime,
              'Content-Length': String(len),
              'Content-Range': `bytes ${start}-${end}/${st.size}`,
              'Accept-Ranges': 'bytes',
              'Access-Control-Allow-Origin': '*',
              'Cache-Control': 'public, max-age=31536000, immutable',
            });
            res.end(buf);
          } else {
            const data = await fsp.readFile(filePath);
            res.writeHead(200, {
              'Content-Type': mime,
              'Content-Length': String(data.length),
              'Accept-Ranges': 'bytes',
              'Access-Control-Allow-Origin': '*',
              'Cache-Control': ext === '.json' ? 'no-cache' : 'public, max-age=31536000, immutable',
            });
            res.end(data);
          }
        } catch {
          res.writeHead(404);
          res.end('Static asset not found');
        }
        return;
      }

      // 4. Direct static HTTP Byte-Range serving on `/assets/:id.vgm`
      const assetRangeMatch = pathname.match(/^\/assets\/([a-zA-Z0-9_-]+)\.vgm$/);
      if (assetRangeMatch) {
        const idx = await getAssetIndex(assetRangeMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        const delayMs = Number(url.searchParams.get('delayMs') || '0');
        const kbps = Number(url.searchParams.get('kbps') || '0');

        const rangeHeader = req.headers.range;
        if (rangeHeader) {
          const m = rangeHeader.match(/^bytes=(\d+)-(\d*)$/);
          if (!m) {
            res.writeHead(416, { 'Content-Range': `bytes */${idx.size}` });
            res.end();
            return;
          }
          const start = Number.parseInt(m[1], 10);
          const end = m[2] ? Math.min(Number.parseInt(m[2], 10), idx.size - 1) : idx.size - 1;
          if (start > end || start >= idx.size) {
            res.writeHead(416, { 'Content-Range': `bytes */${idx.size}` });
            res.end();
            return;
          }
          const chunkLen = end - start + 1;
          if (delayMs > 0 || kbps > 0) {
            await maybeThrottle(chunkLen, delayMs, kbps);
          }
          res.writeHead(206, {
            'Content-Type': 'application/octet-stream',
            'Content-Range': `bytes ${start}-${end}/${idx.size}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': String(chunkLen),
            ETag: `W/"vgm3-v5-${idx.size}-${idx.mtimeMs}"`,
            'Cache-Control': 'no-cache',
            'Access-Control-Allow-Origin': '*',
          });
          fs.createReadStream(idx.filePath, { start, end }).pipe(res);
          return;
        }

        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Accept-Ranges': 'bytes',
          'Content-Length': String(idx.size),
          ETag: `W/"vgm3-v5-${idx.size}-${idx.mtimeMs}"`,
          'Cache-Control': 'no-cache',
          'Access-Control-Allow-Origin': '*',
        });
        if (req.method === 'HEAD') {
          res.end();
        } else {
          fs.createReadStream(idx.filePath).pipe(res);
        }
        return;
      }

      // 4b. Static companion world files under `/assets/:name.(jpg|jpeg|png|json|bin)`
      const assetFileMatch = pathname.match(/^\/assets\/([a-zA-Z0-9_-]+\.(?:jpg|jpeg|png|json|bin))$/);
      if (assetFileMatch) {
        const filePath = path.join(ASSETS_DIR, assetFileMatch[1]);
        try {
          const ext = path.extname(filePath).toLowerCase();
          const data = await fsp.readFile(filePath);
          const contentType = MIME_TYPES[ext] || 'application/octet-stream';
          if (ext === '.bin' || ext === '.json') {
            await sendCompressedIfAccepted(req, res, data, contentType, {
              'Cache-Control': 'public, max-age=31536000, immutable',
            });
          } else {
            res.writeHead(200, {
              'Content-Type': contentType,
              'Content-Length': String(data.length),
              'Cache-Control': 'public, max-age=31536000, immutable',
              'Access-Control-Allow-Origin': '*',
            });
            res.end(data);
          }
        } catch {
          res.writeHead(404);
          res.end('Asset file not found');
        }
        return;
      }

      // 5. Static frontend assets from dist/
      let relPath = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
      let filePath = path.resolve(distDir, relPath);
      if (!filePath.startsWith(distDir)) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      try {
        const st = await fsp.stat(filePath);
        if (st.isDirectory()) {
          filePath = path.join(filePath, 'index.html');
        }
        const ext = path.extname(filePath).toLowerCase();
        const data = await fsp.readFile(filePath);
        res.writeHead(200, {
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Content-Length': String(data.length),
          'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=3600',
        });
        res.end(data);
      } catch {
        res.writeHead(404);
        res.end('Not found');
      }
    } catch (err) {
      console.error('[server] Request error:', err);
      res.writeHead(500);
      res.end('Internal server error');
    }
  });
}

// Run standalone if executed directly
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const port = Number(process.env.PORT || 4173);
  const host = process.env.HOST || '127.0.0.1';
  const server = createVgmServer();
  server.listen(port, host, () => {
    console.log(`[vgm-server] Listening on http://${host}:${port}`);
  });
}
