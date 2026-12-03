import type { Vec3 } from './math.ts';

export const VMZ5_MAGIC = 0x355a4d56; // "VMZ5" adaptive-precision Exp+RawBits predictive meshlet page
export const VMZ6_MAGIC = 0x365a4d56; // "VMZ6" K=160 Exp+RawBits + direct wrapped Nor/Cav + restart-edge predictor
export const VZB5_MAGIC = 0x35425a56; // "VZB5" multi-page SoA coalesced batch
export const VGM2_MAGIC = 0x324d4756; // "VGM2" global cross-asset SoA coalesced batch

export interface DecodedVgmPage {
  pageId: number;
  payload: Uint8Array;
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
const scRotIdx = new Uint8Array(384);
const scGnx = new Float64Array(256);
const scGny = new Float64Array(256);
const scGnz = new Float64Array(256);
const scPredA = new Int16Array(256);
const scPredB = new Int16Array(256);
const scPredC = new Int16Array(256);
const scEdgeA = new Int16Array(256);
const scEdgeB = new Int16Array(256);
const scFifoA = new Int16Array(16);
const scFifoB = new Int16Array(16);
const scFifoOpp = new Int16Array(16);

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
  isVmz6: boolean,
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
  rb: RawBitReader,
  targetBuf?: ArrayBuffer,
  targetByteOffset = 0
): Uint8Array {
  const payload = targetBuf
    ? new Uint8Array(targetBuf, targetByteOffset, decodedByteSize)
    : new Uint8Array(decodedByteSize);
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

  // Hoist all stream cursors & RawBitReader state into local variables so V8 TurboFan keeps them in registers!
  const tcBytes = cTriCode.bytes;
  const teBytes = cTriExtra.bytes;
  const dxBytes = cDx.bytes;
  const dyBytes = cDy.bytes;
  const dzBytes = cDz.bytes;
  const nxBytes = cNx.bytes;
  const nyBytes = cNy.bytes;
  const cavBytes = cCav.bytes;
  const uvUBytes = cUvU.bytes;
  const uvVBytes = cUvV.bytes;
  const rbBytes = rb.bytes;

  let tcPos = cTriCode.pos;
  let tePos = cTriExtra.pos;
  let dxPos = cDx.pos;
  let dyPos = cDy.pos;
  let dzPos = cDz.pos;
  let nxPos = cNx.pos;
  let nyPos = cNy.pos;
  let cavPos = cCav.pos;
  let uvUPos = cUvU.pos;
  let uvVPos = cUvV.pos;
  let rbPos = rb.pos;
  let rbAcc = rb.bitAcc;
  let rbCnt = rb.bitCnt;

  const directK = isVmz6 ? 160 : 16;
  const shiftBack = isVmz6 ? 144 : 0;

  const readExp = (sym: number): number => {
    let u: number;
    if (sym < directK) {
      u = sym;
    } else {
      const adj = sym - directK;
      const extra = (adj >>> 2) + 2; // 2..14
      const top = 4 | (adj & 3);
      while (rbCnt < extra) {
        rbAcc |= rbBytes[rbPos++] << rbCnt;
        rbCnt += 8;
      }
      const low = rbAcc & ((1 << extra) - 1);
      rbAcc >>>= extra;
      rbCnt -= extra;
      u = ((top << extra) | low) + shiftBack;
    }
    return (u >>> 1) ^ -(u & 1);
  };

  for (let c = 0; c < clCount; c++) {
    const hOff = clHdrBase + (clStartIdx + c) * 2;
    const nv = bytes[hOff + 0];
    const nt = bytes[hOff + 1];

    // 1. Decode Edge-FIFO triangles & build parallelogram + restart-edge predictors & pre-rotate CCW tris!
    scPredA.fill(-1, 0, nv);
    scPredB.fill(-1, 0, nv);
    scPredC.fill(-1, 0, nv);
    if (isVmz6) {
      scEdgeA.fill(-1, 0, nv);
      scEdgeB.fill(-1, 0, nv);
    }
    scFifoA.fill(-1);
    scFifoB.fill(-1);
    scFifoOpp.fill(-1);
    let fifoHead = 0;
    let hwm = 0;
    let maxTriDelta = 1;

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
        const n0New = d0 === 0;
        n0 = n0New ? hwm++ : hwm - d0;
        const d1 = teBytes[tePos++];
        const n1New = d1 === 0;
        n1 = n1New ? hwm++ : hwm - d1;
        const d2 = teBytes[tePos++];
        const n2New = d2 === 0;
        n2 = n2New ? hwm++ : hwm - d2;
        if (isVmz6) {
          if (n1New && !n0New) {
            scEdgeA[n1] = n0;
          }
          if (n2New) {
            if (!n0New && !n1New) {
              scEdgeA[n2] = n0;
              scEdgeB[n2] = n1;
            } else if (!n1New) {
              scEdgeA[n2] = n1;
            } else if (!n0New) {
              scEdgeA[n2] = n0;
            } else {
              scEdgeA[n2] = n1;
            }
          }
        }
      }

      const t3 = ti * 3;
      scIdx[t3 + 0] = n0;
      scIdx[t3 + 1] = n1;
      scIdx[t3 + 2] = n2;

      let v0 = n0;
      let v1 = n1;
      let v2 = n2;
      if (n1 < v0 && n1 <= n2) {
        v0 = n1; v1 = n2; v2 = n0;
      } else if (n2 < v0 && n2 < n1) {
        v0 = n2; v1 = n0; v2 = n1;
      }
      scRotIdx[t3 + 0] = v0;
      scRotIdx[t3 + 1] = v1;
      scRotIdx[t3 + 2] = v2;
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

    if (!hasUvs) {
      for (let i = 0; i < nv; i++) {
        let px = prevClX0;
        let py = prevClY0;
        let pz = prevClZ0;
        let pcav = 32;
        const pc = scPredC[i];
        if (pc >= 0) {
          const pa = scPredA[i];
          const pb = scPredB[i];
          px = scGx[pa] + scGx[pb] - scGx[pc];
          py = scGy[pa] + scGy[pb] - scGy[pc];
          pz = scGz[pa] + scGz[pb] - scGz[pc];
          pcav = (scCav[pa] + scCav[pb]) >> 1;
        } else if (i > 0) {
          if (isVmz6 && scEdgeA[i] >= 0) {
            const ea = scEdgeA[i];
            const eb = scEdgeB[i];
            if (eb >= 0) {
              px = (scGx[ea] + scGx[eb]) >> 1;
              py = (scGy[ea] + scGy[eb]) >> 1;
              pz = (scGz[ea] + scGz[eb]) >> 1;
              pcav = (scCav[ea] + scCav[eb]) >> 1;
            } else {
              px = scGx[ea];
              py = scGy[ea];
              pz = scGz[ea];
              pcav = scCav[ea];
            }
          } else {
            const pa = i - 1;
            px = scGx[pa];
            py = scGy[pa];
            pz = scGz[pa];
            pcav = scCav[pa];
          }
        }

        const gx = px + readExp(dxBytes[dxPos++]);
        const gy = py + readExp(dyBytes[dyPos++]);
        const gz = pz + readExp(dzBytes[dzPos++]);
        scGx[i] = gx;
        scGy[i] = gy;
        scGz[i] = gz;

        if (gx < minX) minX = gx;
        if (gx > maxX) maxX = gx;
        if (gy < minY) minY = gy;
        if (gy > maxY) maxY = gy;
        if (gz < minZ) minZ = gz;
        if (gz > maxZ) maxZ = gz;

        if (isVmz6) {
          const cs = cavBytes[cavPos++];
          scCav[i] = (pcav + ((cs >>> 1) ^ -(cs & 1))) & 0x3f;
        } else {
          scCav[i] = (pcav + readExp(cavBytes[cavPos++])) & 0x3f;
        }
      }
    } else {
      for (let i = 0; i < nv; i++) {
        let px = prevClX0;
        let py = prevClY0;
        let pz = prevClZ0;
        let pu = prevClU0;
        let pv = prevClV0;
        const pc = scPredC[i];
        if (pc >= 0) {
          const pa = scPredA[i];
          const pb = scPredB[i];
          px = scGx[pa] + scGx[pb] - scGx[pc];
          py = scGy[pa] + scGy[pb] - scGy[pc];
          pz = scGz[pa] + scGz[pb] - scGz[pc];
          pu = scU16[pa] + scU16[pb] - scU16[pc];
          pv = scV16[pa] + scV16[pb] - scV16[pc];
        } else if (i > 0) {
          if (isVmz6 && scEdgeA[i] >= 0) {
            const ea = scEdgeA[i];
            const eb = scEdgeB[i];
            if (eb >= 0) {
              px = (scGx[ea] + scGx[eb]) >> 1;
              py = (scGy[ea] + scGy[eb]) >> 1;
              pz = (scGz[ea] + scGz[eb]) >> 1;
              pu = (scU16[ea] + scU16[eb]) >> 1;
              pv = (scV16[ea] + scV16[eb]) >> 1;
            } else {
              px = scGx[ea];
              py = scGy[ea];
              pz = scGz[ea];
              pu = scU16[ea];
              pv = scV16[ea];
            }
          } else {
            const pa = i - 1;
            px = scGx[pa];
            py = scGy[pa];
            pz = scGz[pa];
            pu = scU16[pa];
            pv = scV16[pa];
          }
        }

        const gx = px + readExp(dxBytes[dxPos++]);
        const gy = py + readExp(dyBytes[dyPos++]);
        const gz = pz + readExp(dzBytes[dzPos++]);
        scGx[i] = gx;
        scGy[i] = gy;
        scGz[i] = gz;

        if (gx < minX) minX = gx;
        if (gx > maxX) maxX = gx;
        if (gy < minY) minY = gy;
        if (gy > maxY) maxY = gy;
        if (gz < minZ) minZ = gz;
        if (gz > maxZ) maxZ = gz;

        const qu = (pu + readExp(uvUBytes[uvUPos++])) & 0xffff;
        const qv = (pv + readExp(uvVBytes[uvVPos++])) & 0xffff;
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

    // 5. Pass 2: Decode 8-bit normal residuals & write bit-packed vertex + triangle streams
    //    via local 32-bit shift-register accumulator (zero per-field typed-array RMW!)
    let wPos = dataBaseWord;
    let wAcc = 0;
    let wBits = 0;
    const bxMask = (1 << bx) - 1;
    const byMask = (1 << by) - 1;
    const bzMask = (1 << bz) - 1;
    const cavMask = (1 << cavBits) - 1;
    const buMask = (1 << bu) - 1;
    const bvMask = (1 << bv) - 1;
    const idxMask = (1 << idxBits) - 1;
    const dMask = (1 << triDeltaBits) - 1;

    for (let i = 0; i < nv; i++) {
      // Inlined bit-exact double-precision octahedral quantization (zero call / array overhead!)
      let gnx = scGnx[i];
      let gny = scGny[i];
      let gnz = scGnz[i];
      const nLen = Math.sqrt(gnx * gnx + gny * gny + gnz * gnz);
      if (nLen > 1e-12) {
        gnx /= nLen;
        gny /= nLen;
        gnz /= nLen;
      } else {
        gnx = 0;
        gny = 1;
        gnz = 0;
      }
      const l1 = Math.abs(gnx) + Math.abs(gny) + Math.abs(gnz);
      let ox = l1 > 1e-12 ? gnx / l1 : 0;
      let oy = l1 > 1e-12 ? gny / l1 : 0;
      if (gnz < 0) {
        const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
        const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
        ox = tx;
        oy = ty;
      }
      let ix = Math.floor(ox * 127 + 0.5);
      if (ix < -127) ix = -127; else if (ix > 127) ix = 127;
      let iy = Math.floor(oy * 127 + 0.5);
      if (iy < -127) iy = -127; else if (iy > 127) iy = 127;
      let nx: number;
      let ny: number;
      if (isVmz6) {
        const sNx = nxBytes[nxPos++];
        const sNy = nyBytes[nyPos++];
        nx = (((ix + 128) & 0xff) + ((sNx >>> 1) ^ -(sNx & 1))) & 0xff;
        ny = (((iy + 128) & 0xff) + ((sNy >>> 1) ^ -(sNy & 1))) & 0xff;
      } else {
        nx = (((ix + 128) & 0xff) + readExp(nxBytes[nxPos++])) & 0xff;
        ny = (((iy + 128) & 0xff) + readExp(nyBytes[nyPos++])) & 0xff;
      }

      if (bx > 0) {
        const v = (scGx[i] - minX) & bxMask;
        wAcc |= v << wBits;
        wBits += bx;
        if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bx - wBits)) : 0; }
      }
      if (by > 0) {
        const v = (scGy[i] - minY) & byMask;
        wAcc |= v << wBits;
        wBits += by;
        if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (by - wBits)) : 0; }
      }
      if (bz > 0) {
        const v = (scGz[i] - minZ) & bzMask;
        wAcc |= v << wBits;
        wBits += bz;
        if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bz - wBits)) : 0; }
      }
      // Pack both 8-bit normals together as one 16-bit push!
      {
        const v = nx | (ny << 8);
        wAcc |= v << wBits;
        wBits += 16;
        if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (16 - wBits)) : 0; }
      }
      if (cavBits > 0) {
        const v = scCav[i] & cavMask;
        wAcc |= v << wBits;
        wBits += cavBits;
        if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (cavBits - wBits)) : 0; }
      }
      if (hasUvs) {
        if (bu > 0) {
          const v = (scU16[i] - minU) & buMask;
          wAcc |= v << wBits;
          wBits += bu;
          if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bu - wBits)) : 0; }
        }
        if (bv > 0) {
          const v = (scV16[i] - minV) & bvMask;
          wAcc |= v << wBits;
          wBits += bv;
          if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bv - wBits)) : 0; }
        }
      }
    }

    // 6. Write bit-packed pre-rotated CCW delta triangles seamlessly at exact `triBitOff` (zero branches!)
    const d2Shift = idxBits + triDeltaBits;
    for (let ti = 0; ti < nt; ti++) {
      const t3 = ti * 3;
      const v0 = scRotIdx[t3 + 0];
      const v1 = scRotIdx[t3 + 1];
      const v2 = scRotIdx[t3 + 2];
      const packedTri = (v0 & idxMask) | (((v1 - v0) & dMask) << idxBits) | (((v2 - v0) & dMask) << d2Shift);
      wAcc |= packedTri << wBits;
      wBits += triBits;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (packedTri >>> (triBits - wBits)) : 0; }
    }
    if (wBits > 0) {
      outU32[wPos] = wAcc >>> 0;
    }
  }

  // Sync hoisted stream cursors back & align RawBitReader to byte boundary (matches C++ sRawBits.flush()!)
  cTriCode.pos = tcPos;
  cTriExtra.pos = tePos;
  cDx.pos = dxPos;
  cDy.pos = dyPos;
  cDz.pos = dzPos;
  cNx.pos = nxPos;
  cNy.pos = nyPos;
  cCav.pos = cavPos;
  cUvU.pos = uvUPos;
  cUvV.pos = uvVPos;
  rb.pos = rbPos;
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
  if (magic !== VMZ5_MAGIC && magic !== VMZ6_MAGIC) {
    throw new Error(`Invalid VMZ5/VMZ6 magic: 0x${magic.toString(16)}`);
  }
  const decodedByteSize = dv.getUint32(4, true);
  const clCount = dv.getUint32(8, true);
  const flags = dv.getUint32(12, true);
  const hasUvs = (flags & 1) !== 0;
  const isPos15 = (flags & 2) !== 0;
  const isVmz6 = magic === VMZ6_MAGIC || (flags & 4) !== 0;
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
    isVmz6,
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

export interface PackedVzb5Result {
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
  packedBuffer: ArrayBuffer;
}

/**
 * Inspect total decoded byte size of a VZB5 slice without decoding (enables zero-copy packed decoding!).
 */
export function measureVzb5DecodedBytes(buf: ArrayBuffer, byteOffset = 0): number {
  const dv = new DataView(buf, byteOffset);
  if (dv.getUint32(0, true) !== VZB5_MAGIC) return 0;
  const pageCount = dv.getUint32(8, true);
  let total = 0;
  for (let i = 0; i < pageCount; i++) {
    total += dv.getUint32(12 + i * 12 + 4, true);
  }
  return total;
}

/**
 * Zero-copy decode of a `VZB5` batch directly into a caller-supplied contiguous ArrayBuffer!
 * Eliminates 72+ per-page heap allocations and a 1.5 MB redundant memcpy in Web Workers.
 */
export function decodeVzb5BatchInto(
  buf: ArrayBuffer,
  aabbExtent: Vec3,
  targetBuf: ArrayBuffer,
  targetWriteOffset: number,
  byteOffset = 0,
  byteLength = buf.byteLength - byteOffset
): {
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
  nextWriteOffset: number;
} {
  const bytes = new Uint8Array(buf, byteOffset, byteLength);
  const dv = new DataView(buf, byteOffset, byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VZB5_MAGIC) {
    throw new Error(`Invalid VZB5 magic: 0x${magic.toString(16)}`);
  }

  const flags = dv.getUint32(4, true);
  const hasUvs = (flags & 1) !== 0;
  const isPos15 = (flags & 2) !== 0;
  const isVmz6 = (flags & 4) !== 0;
  const pageCount = dv.getUint32(8, true);
  const posMax = isPos15 ? 32767.0 : 16383.0;

  const sx = Math.fround(aabbExtent[0]) / posMax;
  const sy = Math.fround(aabbExtent[1]) / posMax;
  const sz = Math.fround(aabbExtent[2]) / posMax;

  const pageIds = new Uint32Array(pageCount);
  const byteOffsets = new Uint32Array(pageCount);
  const byteLengths = new Uint32Array(pageCount);
  const pageClusterCounts = new Uint32Array(pageCount);
  let totalClusters = 0;
  let writeOff = targetWriteOffset;

  for (let i = 0; i < pageCount; i++) {
    const po = 12 + i * 12;
    pageIds[i] = dv.getUint32(po + 0, true);
    const decSz = dv.getUint32(po + 4, true);
    byteOffsets[i] = writeOff;
    byteLengths[i] = decSz;
    writeOff += decSz;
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

  let clStartIdx = 0;
  for (let p = 0; p < pageCount; p++) {
    const clCount = pageClusterCounts[p];
    decodeClustersIntoGpuBitPack(
      bytes,
      clHdrBase,
      clStartIdx,
      clCount,
      byteLengths[p],
      hasUvs,
      isPos15,
      isVmz6,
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
      rb,
      targetBuf,
      byteOffsets[p]
    );
    clStartIdx += clCount;
  }

  return { pageIds, byteOffsets, byteLengths, nextWriteOffset: writeOff };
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
  const totalBytes = measureVzb5DecodedBytes(buf, byteOffset);
  const packed = new ArrayBuffer(totalBytes);
  const { pageIds, byteOffsets, byteLengths } = decodeVzb5BatchInto(
    buf,
    aabbExtent,
    packed,
    0,
    byteOffset,
    byteLength
  );
  const results: DecodedVgmPage[] = new Array(pageIds.length);
  for (let i = 0; i < pageIds.length; i++) {
    results[i] = {
      pageId: pageIds[i],
      payload: new Uint8Array(packed, byteOffsets[i], byteLengths[i]),
    };
  }
  return results;
}

export interface DecodedVgm2GroupPacked {
  assetId: string;
  wireShare: number;
  rawGeomBytes: number;
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
}

const vgm2TextDecoder = new TextDecoder();

/**
 * Zero-copy decode of a `VGM2` global cross-asset SoA batch directly into ONE contiguous transferable ArrayBuffer!
 * All 11 streams span across all assets in the batch for maximum zstd homogeneity (-10% wire & faster server CPU!).
 */
export function decodeVgm2BatchPacked(
  buf: ArrayBuffer,
  extents: Record<string, Vec3>,
  wireBytesTotal: number
): { groups: DecodedVgm2GroupPacked[]; packedBuffer: ArrayBuffer } {
  const bytes = new Uint8Array(buf);
  const dv = new DataView(buf);
  const magic = dv.getUint32(0, true);
  if (magic !== VGM2_MAGIC) {
    throw new Error(`Invalid VGM2 magic: 0x${magic.toString(16)}`);
  }

  const groupCount = dv.getUint32(4, true);
  const globalStreamLens = new Uint32Array(11);
  for (let s = 0; s < 11; s++) {
    globalStreamLens[s] = dv.getUint32(8 + s * 4, true);
  }

  let off = 52;
  let totalPackedBytes = 0;
  let totalClustersAll = 0;
  let sumWireWeight = 0;

  const metaGroups: Array<{
    assetId: string;
    hasUvs: boolean;
    isPos15: boolean;
    isVmz6: boolean;
    pageCount: number;
    rawDecodedBytes: number;
    wireWeight: number;
    pageIds: Uint32Array;
    byteOffsets: Uint32Array;
    byteLengths: Uint32Array;
    clusterCounts: Uint32Array;
  }> = new Array(groupCount);

  for (let g = 0; g < groupCount; g++) {
    const idLen = dv.getUint16(off, true);
    const vzbFlags = dv.getUint16(off + 2, true);
    const pageCount = dv.getUint32(off + 4, true);
    const rawDecodedBytes = dv.getUint32(off + 8, true);
    const wireWeight = dv.getUint32(off + 12, true);
    off += 16;

    const assetId = vgm2TextDecoder.decode(new Uint8Array(buf, off, idLen));
    off += (idLen + 3) & ~3;

    const pageIds = new Uint32Array(pageCount);
    const byteOffsets = new Uint32Array(pageCount);
    const byteLengths = new Uint32Array(pageCount);
    const clusterCounts = new Uint32Array(pageCount);

    for (let p = 0; p < pageCount; p++) {
      pageIds[p] = dv.getUint32(off, true);
      const decSz = dv.getUint32(off + 4, true);
      const cc = dv.getUint32(off + 8, true);
      off += 12;
      byteOffsets[p] = totalPackedBytes;
      byteLengths[p] = decSz;
      clusterCounts[p] = cc;
      totalPackedBytes += decSz;
      totalClustersAll += cc;
    }

    sumWireWeight += wireWeight;
    metaGroups[g] = {
      assetId,
      hasUvs: (vzbFlags & 1) !== 0,
      isPos15: (vzbFlags & 2) !== 0,
      isVmz6: (vzbFlags & 4) !== 0,
      pageCount,
      rawDecodedBytes,
      wireWeight,
      pageIds,
      byteOffsets,
      byteLengths,
      clusterCounts,
    };
  }

  const clHdrBase = off;
  let streamOff = clHdrBase + totalClustersAll * 2;
  const cursors: StreamCursor[] = new Array(10);
  for (let s = 0; s < 10; s++) {
    cursors[s] = { bytes, pos: streamOff };
    streamOff += globalStreamLens[s];
  }
  const rb: RawBitReader = { bytes, pos: streamOff, bitAcc: 0, bitCnt: 0 };

  const packedBuffer = new ArrayBuffer(totalPackedBytes);
  const groupsOut: DecodedVgm2GroupPacked[] = new Array(groupCount);
  let clStartIdx = 0;

  for (let g = 0; g < groupCount; g++) {
    const mg = metaGroups[g];
    const ext = extents[mg.assetId] ?? [1, 1, 1];
    const posMax = mg.isPos15 ? 32767.0 : 16383.0;
    const sx = Math.fround(ext[0]) / posMax;
    const sy = Math.fround(ext[1]) / posMax;
    const sz = Math.fround(ext[2]) / posMax;

    for (let p = 0; p < mg.pageCount; p++) {
      const clCount = mg.clusterCounts[p];
      decodeClustersIntoGpuBitPack(
        bytes,
        clHdrBase,
        clStartIdx,
        clCount,
        mg.byteLengths[p],
        mg.hasUvs,
        mg.isPos15,
        mg.isVmz6,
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
        rb,
        packedBuffer,
        mg.byteOffsets[p]
      );
      clStartIdx += clCount;
    }

    const wireShare =
      sumWireWeight > 0 ? Math.round((wireBytesTotal * mg.wireWeight) / sumWireWeight) : wireBytesTotal;
    groupsOut[g] = {
      assetId: mg.assetId,
      wireShare,
      rawGeomBytes: mg.rawDecodedBytes,
      pageIds: mg.pageIds,
      byteOffsets: mg.byteOffsets,
      byteLengths: mg.byteLengths,
    };
  }

  return { groups: groupsOut, packedBuffer };
}
