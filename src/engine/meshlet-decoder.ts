import type { Vec3 } from './math.ts';
import { rans4DecodeInto, ransOrder1DecodeInto } from './rans-codec.ts';

export const VMZ5_MAGIC = 0x355a4d56; // "VMZ5" adaptive-precision Exp+RawBits predictive meshlet page
export const VMZ6_MAGIC = 0x365a4d56; // "VMZ6" K=160 Exp+RawBits + direct wrapped Nor/Cav + restart-edge predictor
export const VMZ7_MAGIC = 0x375a4d56; // "VMZ7" Edgebreaker + multi-par + Wiener lift + bnd normal split + int affine UV + K=192
export const VZB5_MAGIC = 0x35425a56; // "VZB5" multi-page SoA coalesced batch
export const VZB7_MAGIC = 0x37425a56; // "VZB7" multi-page per-stream rANS4/Order-1 batch
export const VGM2_MAGIC = 0x324d4756; // "VGM2" global cross-asset SoA coalesced batch
export const VGM7_MAGIC = 0x374d4756; // "VGM7" global cross-asset per-stream rANS4/Order-1 batch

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

// Zero-GC scratch buffers for VMZ7 Edgebreaker + topology pre-scan + rANS slab
const scEbU = new Uint8Array(512);
const scEbV = new Uint8Array(512);
const scEbPrev = new Int16Array(512);
const scEbNext = new Int16Array(512);
const scHeOpp = new Int16Array(65536);
const scIsBnd = new Uint8Array(256);
const scParCnt = new Uint8Array(256);
const scParA = new Uint8Array(256 * 4);
const scParB = new Uint8Array(256 * 4);
const scParC = new Uint8Array(256 * 4);
const scAdjCnt = new Uint8Array(256);
const scAdjV = new Uint8Array(256 * 8);
const scDnx = new Int32Array(256);
const scDny = new Int32Array(256);
let ransSlab = new Uint8Array(2 * 1024 * 1024);

function ensureRansSlab(minBytes: number): Uint8Array {
  if (ransSlab.length < minBytes) {
    ransSlab = new Uint8Array(Math.max(minBytes, ransSlab.length * 2));
  }
  return ransSlab;
}

// Thread-local VMZ7 stream & cluster bounds state (eliminates 50-variable monolithic register spills & 64ms TurboFan compiles!)
let stEbPos = 0;
let stExPos = 0;
let stDxPPos = 0;
let stDyPPos = 0;
let stDzPPos = 0;
let stDxOPos = 0;
let stDyOPos = 0;
let stDzOPos = 0;
let stNxIntPos = 0;
let stNyIntPos = 0;
let stNxBndPos = 0;
let stNyBndPos = 0;
let stCavPos = 0;
let stUvUPos = 0;
let stUvVPos = 0;
let stRbBytes: Uint8Array = ransSlab;
let stRbPos = 0;
let stRbAcc = 0;
let stRbCnt = 0;
let stMinX = 0;
let stMaxX = 0;
let stMinY = 0;
let stMaxY = 0;
let stMinZ = 0;
let stMaxZ = 0;
let stMinU = 0;
let stMaxU = 0;
let stMinV = 0;
let stMaxV = 0;

function roundDivExact(num: number, den: number): number {
  const half = den >> 1;
  return ((num >= 0 ? num + half : num - half) / den) | 0;
}

// Cold escape path (<2% of residuals): keeps RawBitReader state out of hot Pass 1 register sets!
function vmz7ReadExp192Slow(sym: number): number {
  const adj = sym - 192;
  const ex = (adj >>> 2) + 2;
  let acc = stRbAcc;
  let cnt = stRbCnt;
  let pos = stRbPos;
  const bytes = stRbBytes;
  while (cnt < ex) {
    acc |= bytes[pos++] << cnt;
    cnt += 8;
  }
  const u = (((4 | (adj & 3)) << ex) | (acc & ((1 << ex) - 1))) + 176;
  stRbAcc = acc >>> ex;
  stRbCnt = cnt - ex;
  stRbPos = pos;
  return u;
}

// Phase 1: Active-Frontier Edgebreaker triangle decode + pre-rotated CCW tris
function vmz7DecodeEdgebreaker(ebBytes: Uint8Array, exBytes: Uint8Array, nt: number): number {
  const idxArr = scIdx;
  const rotArr = scRotIdx;
  const ebU = scEbU;
  const ebV = scEbV;
  const ebPrev = scEbPrev;
  const ebNext = scEbNext;
  let ebPos = stEbPos;
  let exPos = stExPos;
  let hwm = 0;
  let outT = 0;
  let maxTriDelta = 1;

  while (outT < nt) {
    let na: number;
    let nb: number;
    let nc: number;
    if (outT === 0) {
      na = 0; nb = 1; nc = 2; hwm = 3;
    } else {
      const d0 = exBytes[exPos++];
      na = d0 === 0 ? hwm++ : hwm - d0;
      const d1 = exBytes[exPos++];
      nb = d1 === 0 ? hwm++ : hwm - d1;
      const d2 = exBytes[exPos++];
      nc = d2 === 0 ? hwm++ : hwm - d2;
    }
    {
      const t3 = outT * 3;
      idxArr[t3] = na; idxArr[t3 + 1] = nb; idxArr[t3 + 2] = nc;
      outT++;
      let v0 = na, v1 = nb, v2 = nc;
      if (nb < v0 && nb <= nc) { v0 = nb; v1 = nc; v2 = na; }
      else if (nc < v0 && nc < nb) { v0 = nc; v1 = na; v2 = nb; }
      rotArr[t3] = v0; rotArr[t3 + 1] = v1; rotArr[t3 + 2] = v2;
      const d1 = v1 - v0, d2 = v2 - v0;
      if (d1 > maxTriDelta) maxTriDelta = d1;
      if (d2 > maxTriDelta) maxTriDelta = d2;
    }
    if (outT === nt) break;

    let edgeCount = 3;
    ebU[0] = na; ebV[0] = nb; ebPrev[0] = 2; ebNext[0] = 1;
    ebU[1] = nb; ebV[1] = nc; ebPrev[1] = 0; ebNext[1] = 2;
    ebU[2] = nc; ebV[2] = na; ebPrev[2] = 1; ebNext[2] = 0;
    let g = 1;
    let ringLive = 3;

    while (ringLive > 0 && outT < nt) {
      const code = ebBytes[ebPos++];
      const u = ebU[g];
      const v = ebV[g];
      const ep = ebPrev[g];
      const en = ebNext[g];

      if (code === 5) {
        ringLive--;
        ebNext[ep] = en;
        ebPrev[en] = ep;
        g = en;
        continue;
      }

      let nw: number;
      if (code === 0) {
        nw = hwm++;
        const eL = edgeCount++;
        const eR = edgeCount++;
        ebU[eL] = u; ebV[eL] = nw;
        ebU[eR] = nw; ebV[eR] = v;
        ringLive += 1;
        if (ringLive === 2) {
          ebPrev[eL] = eR; ebNext[eL] = eR;
          ebPrev[eR] = eL; ebNext[eR] = eL;
        } else {
          ebPrev[eL] = ep; ebNext[ep] = eL;
          ebNext[eL] = eR; ebPrev[eR] = eL;
          ebNext[eR] = en; ebPrev[en] = eR;
        }
        g = eR;
      } else if (code === 2) {
        nw = ebV[en];
        const eL = edgeCount++;
        ebU[eL] = u; ebV[eL] = nw;
        ringLive -= 1;
        if (ringLive === 1) {
          ebPrev[eL] = eL; ebNext[eL] = eL;
        } else {
          const nn = ebNext[en];
          ebPrev[eL] = ep; ebNext[ep] = eL;
          ebNext[eL] = nn; ebPrev[nn] = eL;
        }
        g = eL;
      } else if (code === 1) {
        nw = ebU[ep];
        const eR = edgeCount++;
        ebU[eR] = nw; ebV[eR] = v;
        ringLive -= 1;
        if (ringLive === 1) {
          ebPrev[eR] = eR; ebNext[eR] = eR;
        } else {
          const pp = ebPrev[ep];
          ebPrev[eR] = pp; ebNext[pp] = eR;
          ebNext[eR] = en; ebPrev[en] = eR;
        }
        g = eR;
      } else if (code === 3) {
        nw = ebU[ep];
        ringLive -= 3;
        if (ringLive > 0) {
          const pp = ebPrev[ep];
          const nn = ebNext[en];
          ebNext[pp] = nn;
          ebPrev[nn] = pp;
          g = nn;
        }
      } else {
        nw = hwm - exBytes[exPos++];
        const eL = edgeCount++;
        const eR = edgeCount++;
        ebU[eL] = u; ebV[eL] = nw;
        ebU[eR] = nw; ebV[eR] = v;
        ringLive += 1;
        if (ringLive === 2) {
          ebPrev[eL] = eR; ebNext[eL] = eR;
          ebPrev[eR] = eL; ebNext[eR] = eL;
        } else {
          ebPrev[eL] = ep; ebNext[ep] = eL;
          ebNext[eL] = eR; ebPrev[eR] = eL;
          ebNext[eR] = en; ebPrev[en] = eR;
        }
        g = eR;
      }

      const t3 = outT * 3;
      idxArr[t3] = v; idxArr[t3 + 1] = u; idxArr[t3 + 2] = nw;
      outT++;
      let v0 = v, v1 = u, v2 = nw;
      if (u < v0 && u <= nw) { v0 = u; v1 = nw; v2 = v; }
      else if (nw < v0 && nw < u) { v0 = nw; v1 = v; v2 = u; }
      rotArr[t3] = v0; rotArr[t3 + 1] = v1; rotArr[t3 + 2] = v2;
      const d1 = v1 - v0, d2 = v2 - v0;
      if (d1 > maxTriDelta) maxTriDelta = d1;
      if (d2 > maxTriDelta) maxTriDelta = d2;
    }
  }

  stEbPos = ebPos;
  stExPos = exPos;
  return maxTriDelta;
}

// Phase 2: Exact cluster topology pre-scan (100% matched to cluster_dag.hpp!)
function vmz7BuildTopology(nv: number, nt: number): void {
  const idxArr = scIdx;
  const heOpp = scHeOpp;
  const isBnd = scIsBnd;
  const parCnt = scParCnt;
  const parA = scParA;
  const parB = scParB;
  const parC = scParC;
  const adjCnt = scAdjCnt;
  const adjV = scAdjV;
  const nt3 = nt * 3;

  heOpp.fill(-1, 0, nv * nv);
  for (let t3 = 0; t3 < nt3; t3 += 3) {
    const a = idxArr[t3];
    const b = idxArr[t3 + 1];
    const c0 = idxArr[t3 + 2];
    const ab = a * nv + b;
    const bc = b * nv + c0;
    const ca = c0 * nv + a;
    if (heOpp[ab] < 0) heOpp[ab] = c0;
    if (heOpp[bc] < 0) heOpp[bc] = a;
    if (heOpp[ca] < 0) heOpp[ca] = b;
  }
  isBnd.fill(0, 0, nv);
  parCnt.fill(0, 0, nv);
  adjCnt.fill(0, 0, nv);
  for (let t3 = 0; t3 < nt3; t3 += 3) {
    const a = idxArr[t3];
    const b = idxArr[t3 + 1];
    const c0 = idxArr[t3 + 2];
    const oppBA = heOpp[b * nv + a];
    const oppCB = heOpp[c0 * nv + b];
    const oppAC = heOpp[a * nv + c0];
    if (oppBA < 0) { isBnd[a] = 1; isBnd[b] = 1; }
    if (oppCB < 0) { isBnd[b] = 1; isBnd[c0] = 1; }
    if (oppAC < 0) { isBnd[c0] = 1; isBnd[a] = 1; }

    if (a < c0 && b < c0 && oppBA >= 0 && oppBA < c0) {
      const cnt = parCnt[c0];
      if (cnt < 4) {
        const slot = (c0 << 2) + cnt;
        parCnt[c0] = cnt + 1;
        parA[slot] = a; parB[slot] = b; parC[slot] = oppBA;
      }
    }
    if (a < b) { const cnt = adjCnt[b]; if (cnt < 8) { adjCnt[b] = cnt + 1; adjV[(b << 3) + cnt] = a; } }
    else if (b < a) { const cnt = adjCnt[a]; if (cnt < 8) { adjCnt[a] = cnt + 1; adjV[(a << 3) + cnt] = b; } }

    if (b < a && c0 < a && oppCB >= 0 && oppCB < a) {
      const cnt = parCnt[a];
      if (cnt < 4) {
        const slot = (a << 2) + cnt;
        parCnt[a] = cnt + 1;
        parA[slot] = b; parB[slot] = c0; parC[slot] = oppCB;
      }
    }
    if (b < c0) { const cnt = adjCnt[c0]; if (cnt < 8) { adjCnt[c0] = cnt + 1; adjV[(c0 << 3) + cnt] = b; } }
    else if (c0 < b) { const cnt = adjCnt[b]; if (cnt < 8) { adjCnt[b] = cnt + 1; adjV[(b << 3) + cnt] = c0; } }

    if (c0 < b && a < b && oppAC >= 0 && oppAC < b) {
      const cnt = parCnt[b];
      if (cnt < 4) {
        const slot = (b << 2) + cnt;
        parCnt[b] = cnt + 1;
        parA[slot] = c0; parB[slot] = a; parC[slot] = oppAC;
      }
    }
    if (c0 < a) { const cnt = adjCnt[a]; if (cnt < 8) { adjCnt[a] = cnt + 1; adjV[(a << 3) + cnt] = c0; } }
    else if (a < c0) { const cnt = adjCnt[c0]; if (cnt < 8) { adjCnt[c0] = cnt + 1; adjV[(c0 << 3) + cnt] = a; } }
  }
}

// Phase 3A: Non-UV Pass 1 (multi-par + Wiener-3/4 lifting + midpoint cavity, zero UV/RawBitReader regs!)
function vmz7Pass1NoUv(
  nv: number,
  posMax: number,
  prevClX0: number,
  prevClY0: number,
  prevClZ0: number,
  dxPBytes: Uint8Array,
  dyPBytes: Uint8Array,
  dzPBytes: Uint8Array,
  dxOBytes: Uint8Array,
  dyOBytes: Uint8Array,
  dzOBytes: Uint8Array,
  cavBytes: Uint8Array
): void {
  const parCnt = scParCnt;
  const parA = scParA;
  const parB = scParB;
  const parC = scParC;
  const adjCnt = scAdjCnt;
  const adjV = scAdjV;
  const gxArr = scGx;
  const gyArr = scGy;
  const gzArr = scGz;
  const cavArr = scCav;

  let dxPPos = stDxPPos;
  let dyPPos = stDyPPos;
  let dzPPos = stDzPPos;
  let dxOPos = stDxOPos;
  let dyOPos = stDyOPos;
  let dzOPos = stDzOPos;
  let cavPos = stCavPos;

  let minX = posMax, minY = posMax, minZ = posMax;
  let maxX = 0, maxY = 0, maxZ = 0;

  for (let i = 0; i < nv; i++) {
    const nPar = parCnt[i];
    let px = prevClX0, py = prevClY0, pz = prevClZ0;
    let pcav = 32;
    let dx: number, dy: number, dz: number;

    if (nPar > 0) {
      const base = i << 2;
      const refA = parA[base], refB = parB[base], refC = parC[base];
      if (nPar === 1) {
        px = gxArr[refA] + gxArr[refB] - gxArr[refC];
        py = gyArr[refA] + gyArr[refB] - gyArr[refC];
        pz = gzArr[refA] + gzArr[refB] - gzArr[refC];
        pcav = (cavArr[refA] + cavArr[refB] + 1) >> 1;
      } else if (nPar === 2) {
        const a1 = parA[base + 1], b1 = parB[base + 1], c1 = parC[base + 1];
        const sx2 = gxArr[refA] + gxArr[refB] - gxArr[refC] + gxArr[a1] + gxArr[b1] - gxArr[c1];
        const sy2 = gyArr[refA] + gyArr[refB] - gyArr[refC] + gyArr[a1] + gyArr[b1] - gyArr[c1];
        const sz2 = gzArr[refA] + gzArr[refB] - gzArr[refC] + gzArr[a1] + gzArr[b1] - gzArr[c1];
        px = sx2 >= 0 ? (sx2 + 1) >> 1 : -((1 - sx2) >> 1);
        py = sy2 >= 0 ? (sy2 + 1) >> 1 : -((1 - sy2) >> 1);
        pz = sz2 >= 0 ? (sz2 + 1) >> 1 : -((1 - sz2) >> 1);
        pcav = (cavArr[refA] + cavArr[refB] + cavArr[a1] + cavArr[b1] + 2) >> 2;
      } else {
        let sumX = 0, sumY = 0, sumZ = 0, sumCav = 0;
        for (let k = 0; k < nPar; k++) {
          const a = parA[base + k], b = parB[base + k], c0 = parC[base + k];
          sumX += gxArr[a] + gxArr[b] - gxArr[c0];
          sumY += gyArr[a] + gyArr[b] - gyArr[c0];
          sumZ += gzArr[a] + gzArr[b] - gzArr[c0];
          sumCav += cavArr[a] + cavArr[b];
        }
        px = roundDivExact(sumX, nPar);
        py = roundDivExact(sumY, nPar);
        pz = roundDivExact(sumZ, nPar);
        pcav = ((sumCav + nPar) / (nPar << 1)) | 0;
      }

      let s = dxPBytes[dxPPos++];
      let u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldx = (u >>> 1) ^ -(u & 1);
      s = dyPBytes[dyPPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldy = (u >>> 1) ^ -(u & 1);
      s = dzPBytes[dzPPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldz = (u >>> 1) ^ -(u & 1);

      const e1x = gxArr[refA] - gxArr[refC], e1y = gyArr[refA] - gyArr[refC], e1z = gzArr[refA] - gzArr[refC];
      const e2x = gxArr[refB] - gxArr[refC], e2y = gyArr[refB] - gyArr[refC], e2z = gzArr[refB] - gzArr[refC];
      const nxT = e1y * e2z - e1z * e2y;
      const nyT = e1z * e2x - e1x * e2z;
      const nzT = e1x * e2y - e1y * e2x;
      const ax = nxT < 0 ? -nxT : nxT;
      const ay = nyT < 0 ? -nyT : nyT;
      const az = nzT < 0 ? -nzT : nzT;
      if (az >= ax && az >= ay && az > 0) {
        dx = ldx; dy = ldy;
        dz = ldz + (((-3 * (nxT * dx + nyT * dy)) / (4 * nzT)) | 0);
      } else if (ay >= ax && ay > 0) {
        dx = ldx; dz = ldz;
        dy = ldy + (((-3 * (nxT * dx + nzT * dz)) / (4 * nyT)) | 0);
      } else if (ax > 0) {
        dy = ldy; dz = ldz;
        dx = ldx + (((-3 * (nyT * dy + nzT * dz)) / (4 * nxT)) | 0);
      } else {
        dx = ldx; dy = ldy; dz = ldz;
      }
    } else {
      const kCnt = adjCnt[i];
      if (kCnt === 1) {
        const u0 = adjV[i << 3];
        px = gxArr[u0]; py = gyArr[u0]; pz = gzArr[u0]; pcav = cavArr[u0];
      } else if (kCnt > 1) {
        let sumX = 0, sumY = 0, sumZ = 0, sumCav = 0;
        const base = i << 3;
        for (let k = 0; k < kCnt; k++) {
          const u0 = adjV[base + k];
          sumX += gxArr[u0]; sumY += gyArr[u0]; sumZ += gzArr[u0]; sumCav += cavArr[u0];
        }
        px = roundDivExact(sumX, kCnt);
        py = roundDivExact(sumY, kCnt);
        pz = roundDivExact(sumZ, kCnt);
        pcav = roundDivExact(sumCav, kCnt);
      } else if (i > 0) {
        px = gxArr[i - 1]; py = gyArr[i - 1]; pz = gzArr[i - 1]; pcav = cavArr[i - 1];
      }

      let s = dxOBytes[dxOPos++];
      let u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dx = (u >>> 1) ^ -(u & 1);
      s = dyOBytes[dyOPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dy = (u >>> 1) ^ -(u & 1);
      s = dzOBytes[dzOPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dz = (u >>> 1) ^ -(u & 1);
    }

    const gx = px + dx, gy = py + dy, gz = pz + dz;
    gxArr[i] = gx; gyArr[i] = gy; gzArr[i] = gz;
    if (gx < minX) minX = gx;
    if (gx > maxX) maxX = gx;
    if (gy < minY) minY = gy;
    if (gy > maxY) maxY = gy;
    if (gz < minZ) minZ = gz;
    if (gz > maxZ) maxZ = gz;

    const cs = cavBytes[cavPos++];
    cavArr[i] = (pcav + ((cs >>> 1) ^ -(cs & 1))) & 0x3f;
  }

  stDxPPos = dxPPos; stDyPPos = dyPPos; stDzPPos = dzPPos;
  stDxOPos = dxOPos; stDyOPos = dyOPos; stDzOPos = dzOPos;
  stCavPos = cavPos;
  stMinX = minX; stMaxX = maxX;
  stMinY = minY; stMaxY = maxY;
  stMinZ = minZ; stMaxZ = maxZ;
}

// Phase 3B: UV Pass 1 (multi-par + Wiener-3/4 lifting + exact integer 3D-guided affine UV prediction!)
function vmz7Pass1Uv(
  nv: number,
  posMax: number,
  prevClX0: number,
  prevClY0: number,
  prevClZ0: number,
  prevClU0: number,
  prevClV0: number,
  dxPBytes: Uint8Array,
  dyPBytes: Uint8Array,
  dzPBytes: Uint8Array,
  dxOBytes: Uint8Array,
  dyOBytes: Uint8Array,
  dzOBytes: Uint8Array,
  uvUBytes: Uint8Array,
  uvVBytes: Uint8Array
): void {
  const parCnt = scParCnt;
  const parA = scParA;
  const parB = scParB;
  const parC = scParC;
  const adjCnt = scAdjCnt;
  const adjV = scAdjV;
  const gxArr = scGx;
  const gyArr = scGy;
  const gzArr = scGz;
  const u16Arr = scU16;
  const v16Arr = scV16;

  let dxPPos = stDxPPos;
  let dyPPos = stDyPPos;
  let dzPPos = stDzPPos;
  let dxOPos = stDxOPos;
  let dyOPos = stDyOPos;
  let dzOPos = stDzOPos;
  let uvUPos = stUvUPos;
  let uvVPos = stUvVPos;

  let minX = posMax, minY = posMax, minZ = posMax;
  let maxX = 0, maxY = 0, maxZ = 0;
  let minU = 65535, maxU = 0, minV = 65535, maxV = 0;

  for (let i = 0; i < nv; i++) {
    const nPar = parCnt[i];
    let px = prevClX0, py = prevClY0, pz = prevClZ0;
    let pu = prevClU0, pv = prevClV0;
    let refA = -1, refB = -1, refC = -1;
    let dx: number, dy: number, dz: number;

    if (nPar > 0) {
      const base = i << 2;
      refA = parA[base]; refB = parB[base]; refC = parC[base];
      if (nPar === 1) {
        px = gxArr[refA] + gxArr[refB] - gxArr[refC];
        py = gyArr[refA] + gyArr[refB] - gyArr[refC];
        pz = gzArr[refA] + gzArr[refB] - gzArr[refC];
        pu = u16Arr[refA] + u16Arr[refB] - u16Arr[refC];
        pv = v16Arr[refA] + v16Arr[refB] - v16Arr[refC];
      } else if (nPar === 2) {
        const a1 = parA[base + 1], b1 = parB[base + 1], c1 = parC[base + 1];
        const sx2 = gxArr[refA] + gxArr[refB] - gxArr[refC] + gxArr[a1] + gxArr[b1] - gxArr[c1];
        const sy2 = gyArr[refA] + gyArr[refB] - gyArr[refC] + gyArr[a1] + gyArr[b1] - gyArr[c1];
        const sz2 = gzArr[refA] + gzArr[refB] - gzArr[refC] + gzArr[a1] + gzArr[b1] - gzArr[c1];
        const su2 = u16Arr[refA] + u16Arr[refB] - u16Arr[refC] + u16Arr[a1] + u16Arr[b1] - u16Arr[c1];
        const sv2 = v16Arr[refA] + v16Arr[refB] - v16Arr[refC] + v16Arr[a1] + v16Arr[b1] - v16Arr[c1];
        px = sx2 >= 0 ? (sx2 + 1) >> 1 : -((1 - sx2) >> 1);
        py = sy2 >= 0 ? (sy2 + 1) >> 1 : -((1 - sy2) >> 1);
        pz = sz2 >= 0 ? (sz2 + 1) >> 1 : -((1 - sz2) >> 1);
        pu = su2 >= 0 ? (su2 + 1) >> 1 : -((1 - su2) >> 1);
        pv = sv2 >= 0 ? (sv2 + 1) >> 1 : -((1 - sv2) >> 1);
      } else {
        let sumX = 0, sumY = 0, sumZ = 0, sumU = 0, sumV = 0;
        for (let k = 0; k < nPar; k++) {
          const a = parA[base + k], b = parB[base + k], c0 = parC[base + k];
          sumX += gxArr[a] + gxArr[b] - gxArr[c0];
          sumY += gyArr[a] + gyArr[b] - gyArr[c0];
          sumZ += gzArr[a] + gzArr[b] - gzArr[c0];
          sumU += u16Arr[a] + u16Arr[b] - u16Arr[c0];
          sumV += v16Arr[a] + v16Arr[b] - v16Arr[c0];
        }
        px = roundDivExact(sumX, nPar);
        py = roundDivExact(sumY, nPar);
        pz = roundDivExact(sumZ, nPar);
        pu = roundDivExact(sumU, nPar);
        pv = roundDivExact(sumV, nPar);
      }

      let s = dxPBytes[dxPPos++];
      let u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldx = (u >>> 1) ^ -(u & 1);
      s = dyPBytes[dyPPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldy = (u >>> 1) ^ -(u & 1);
      s = dzPBytes[dzPPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      const ldz = (u >>> 1) ^ -(u & 1);

      const e1x = gxArr[refA] - gxArr[refC], e1y = gyArr[refA] - gyArr[refC], e1z = gzArr[refA] - gzArr[refC];
      const e2x = gxArr[refB] - gxArr[refC], e2y = gyArr[refB] - gyArr[refC], e2z = gzArr[refB] - gzArr[refC];
      const nxT = e1y * e2z - e1z * e2y;
      const nyT = e1z * e2x - e1x * e2z;
      const nzT = e1x * e2y - e1y * e2x;
      const ax = nxT < 0 ? -nxT : nxT;
      const ay = nyT < 0 ? -nyT : nyT;
      const az = nzT < 0 ? -nzT : nzT;
      if (az >= ax && az >= ay && az > 0) {
        dx = ldx; dy = ldy;
        dz = ldz + (((-3 * (nxT * dx + nyT * dy)) / (4 * nzT)) | 0);
      } else if (ay >= ax && ay > 0) {
        dx = ldx; dz = ldz;
        dy = ldy + (((-3 * (nxT * dx + nzT * dz)) / (4 * nyT)) | 0);
      } else if (ax > 0) {
        dy = ldy; dz = ldz;
        dx = ldx + (((-3 * (nyT * dy + nzT * dz)) / (4 * nxT)) | 0);
      } else {
        dx = ldx; dy = ldy; dz = ldz;
      }
    } else {
      const kCnt = adjCnt[i];
      if (kCnt === 1) {
        const u0 = adjV[i << 3];
        px = gxArr[u0]; py = gyArr[u0]; pz = gzArr[u0]; pu = u16Arr[u0]; pv = v16Arr[u0];
      } else if (kCnt > 1) {
        let sumX = 0, sumY = 0, sumZ = 0, sumU = 0, sumV = 0;
        const base = i << 3;
        for (let k = 0; k < kCnt; k++) {
          const u0 = adjV[base + k];
          sumX += gxArr[u0]; sumY += gyArr[u0]; sumZ += gzArr[u0]; sumU += u16Arr[u0]; sumV += v16Arr[u0];
        }
        px = roundDivExact(sumX, kCnt);
        py = roundDivExact(sumY, kCnt);
        pz = roundDivExact(sumZ, kCnt);
        pu = roundDivExact(sumU, kCnt);
        pv = roundDivExact(sumV, kCnt);
      } else if (i > 0) {
        px = gxArr[i - 1]; py = gyArr[i - 1]; pz = gzArr[i - 1]; pu = u16Arr[i - 1]; pv = v16Arr[i - 1];
      }

      let s = dxOBytes[dxOPos++];
      let u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dx = (u >>> 1) ^ -(u & 1);
      s = dyOBytes[dyOPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dy = (u >>> 1) ^ -(u & 1);
      s = dzOBytes[dzOPos++];
      u = s < 192 ? s : vmz7ReadExp192Slow(s);
      dz = (u >>> 1) ^ -(u & 1);
    }

    const gx = px + dx, gy = py + dy, gz = pz + dz;
    gxArr[i] = gx; gyArr[i] = gy; gzArr[i] = gz;
    if (gx < minX) minX = gx;
    if (gx > maxX) maxX = gx;
    if (gy < minY) minY = gy;
    if (gy > maxY) maxY = gy;
    if (gz < minZ) minZ = gz;
    if (gz > maxZ) maxZ = gz;

    if (refC >= 0) {
      const e1x = gxArr[refA] - gxArr[refC], e1y = gyArr[refA] - gyArr[refC], e1z = gzArr[refA] - gzArr[refC];
      const e2x = gxArr[refB] - gxArr[refC], e2y = gyArr[refB] - gyArr[refC], e2z = gzArr[refB] - gzArr[refC];
      const dpx = gx - gxArr[refC], dpy = gy - gyArr[refC], dpz = gz - gzArr[refC];
      let maxC = e1x < 0 ? -e1x : e1x;
      let t = e1y < 0 ? -e1y : e1y; if (t > maxC) maxC = t;
      t = e1z < 0 ? -e1z : e1z; if (t > maxC) maxC = t;
      t = e2x < 0 ? -e2x : e2x; if (t > maxC) maxC = t;
      t = e2y < 0 ? -e2y : e2y; if (t > maxC) maxC = t;
      t = e2z < 0 ? -e2z : e2z; if (t > maxC) maxC = t;
      t = dpx < 0 ? -dpx : dpx; if (t > maxC) maxC = t;
      t = dpy < 0 ? -dpy : dpy; if (t > maxC) maxC = t;
      t = dpz < 0 ? -dpz : dpz; if (t > maxC) maxC = t;
      let sh = 0;
      while (maxC > 255) { maxC >>= 1; sh++; }
      const a1x = e1x >> sh, a1y = e1y >> sh, a1z = e1z >> sh;
      const a2x = e2x >> sh, a2y = e2y >> sh, a2z = e2z >> sh;
      const bpx = dpx >> sh, bpy = dpy >> sh, bpz = dpz >> sh;
      const d11 = a1x * a1x + a1y * a1y + a1z * a1z;
      const d12 = a1x * a2x + a1y * a2y + a1z * a2z;
      const d22 = a2x * a2x + a2y * a2y + a2z * a2z;
      const det = d11 * d22 - d12 * d12;
      if (det > 0) {
        const r1 = bpx * a1x + bpy * a1y + bpz * a1z;
        const r2 = bpx * a2x + bpy * a2y + bpz * a2z;
        const alQ = (((r1 * d22 - r2 * d12) * 256) / det) | 0;
        const beQ = (((d11 * r2 - d12 * r1) * 256) / det) | 0;
        if (alQ > -1024 && alQ < 1024 && beQ > -1024 && beQ < 1024) {
          const duA = ((u16Arr[refA] - u16Arr[refC] + 32768) & 0xffff) - 32768;
          const duB = ((u16Arr[refB] - u16Arr[refC] + 32768) & 0xffff) - 32768;
          const dvA = ((v16Arr[refA] - v16Arr[refC] + 32768) & 0xffff) - 32768;
          const dvB = ((v16Arr[refB] - v16Arr[refC] + 32768) & 0xffff) - 32768;
          pu = (u16Arr[refC] + (((alQ * duA + beQ * duB) / 256) | 0)) & 0xffff;
          pv = (v16Arr[refC] + (((alQ * dvA + beQ * dvB) / 256) | 0)) & 0xffff;
        }
      }
    }

    let s = uvUBytes[uvUPos++];
    let u = s < 192 ? s : vmz7ReadExp192Slow(s);
    const qu = (pu + ((u >>> 1) ^ -(u & 1))) & 0xffff;
    s = uvVBytes[uvVPos++];
    u = s < 192 ? s : vmz7ReadExp192Slow(s);
    const qv = (pv + ((u >>> 1) ^ -(u & 1))) & 0xffff;

    u16Arr[i] = qu; v16Arr[i] = qv;
    if (qu < minU) minU = qu;
    if (qu > maxU) maxU = qu;
    if (qv < minV) minV = qv;
    if (qv > maxV) maxV = qv;
  }

  stDxPPos = dxPPos; stDyPPos = dyPPos; stDzPPos = dzPPos;
  stDxOPos = dxOPos; stDyOPos = dyOPos; stDzOPos = dzOPos;
  stUvUPos = uvUPos; stUvVPos = uvVPos;
  stMinX = minX; stMaxX = maxX;
  stMinY = minY; stMaxY = maxY;
  stMinZ = minZ; stMaxZ = maxZ;
  stMinU = minU; stMaxU = maxU;
  stMinV = minV; stMaxV = maxV;
}

// Phase 4: Reconstruct exact area-weighted smooth geometric normals
function vmz7ComputeGeoNormals(nv: number, nt: number, sx: number, sy: number, sz: number): void {
  const idxArr = scIdx;
  const gxArr = scGx;
  const gyArr = scGy;
  const gzArr = scGz;
  const gnxArr = scGnx;
  const gnyArr = scGny;
  const gnzArr = scGnz;
  gnxArr.fill(0, 0, nv);
  gnyArr.fill(0, 0, nv);
  gnzArr.fill(0, 0, nv);
  for (let t3 = 0, nt3 = nt * 3; t3 < nt3; t3 += 3) {
    const n0 = idxArr[t3];
    const n1 = idxArr[t3 + 1];
    const n2 = idxArr[t3 + 2];
    const e1x = (gxArr[n1] - gxArr[n0]) * sx;
    const e1y = (gyArr[n1] - gyArr[n0]) * sy;
    const e1z = (gzArr[n1] - gzArr[n0]) * sz;
    const e2x = (gxArr[n2] - gxArr[n0]) * sx;
    const e2y = (gyArr[n2] - gyArr[n0]) * sy;
    const e2z = (gzArr[n2] - gzArr[n0]) * sz;
    const cx = e1y * e2z - e1z * e2y;
    const cy = e1z * e2x - e1x * e2z;
    const cz = e1x * e2y - e1y * e2x;
    gnxArr[n0] += cx; gnyArr[n0] += cy; gnzArr[n0] += cz;
    gnxArr[n1] += cx; gnyArr[n1] += cy; gnzArr[n1] += cz;
    gnxArr[n2] += cx; gnyArr[n2] += cy; gnzArr[n2] += cz;
  }
}

// Phase 5A: Non-UV normal decode + GPU bit-pack (zero UV branch / register overhead!)
function vmz7Pass2PackNoUv(
  outU32: Uint32Array,
  wStart: number,
  nv: number,
  nt: number,
  bx: number,
  by: number,
  bz: number,
  idxBits: number,
  triDeltaBits: number,
  triBits: number,
  minX: number,
  minY: number,
  minZ: number,
  nxIntBytes: Uint8Array,
  nyIntBytes: Uint8Array,
  nxBndBytes: Uint8Array,
  nyBndBytes: Uint8Array
): void {
  const gxArr = scGx;
  const gyArr = scGy;
  const gzArr = scGz;
  const cavArr = scCav;
  const gnxArr = scGnx;
  const gnyArr = scGny;
  const gnzArr = scGnz;
  const isBnd = scIsBnd;
  const adjCnt = scAdjCnt;
  const adjV = scAdjV;
  const dnxArr = scDnx;
  const dnyArr = scDny;
  const rotArr = scRotIdx;

  let nxIntPos = stNxIntPos;
  let nyIntPos = stNyIntPos;
  let nxBndPos = stNxBndPos;
  let nyBndPos = stNyBndPos;

  let wPos = wStart;
  let wAcc = 0;
  let wBits = 0;
  const bxMask = (1 << bx) - 1;
  const byMask = (1 << by) - 1;
  const bzMask = (1 << bz) - 1;
  const idxMask = (1 << idxBits) - 1;
  const dMask = (1 << triDeltaBits) - 1;

  for (let i = 0; i < nv; i++) {
    let gnx = gnxArr[i], gny = gnyArr[i], gnz = gnzArr[i];
    const nLen = Math.sqrt(gnx * gnx + gny * gny + gnz * gnz);
    if (nLen > 1e-12) { gnx /= nLen; gny /= nLen; gnz /= nLen; }
    else { gnx = 0; gny = 1; gnz = 0; }
    const l1 = Math.abs(gnx) + Math.abs(gny) + Math.abs(gnz);
    let ox = l1 > 1e-12 ? gnx / l1 : 0;
    let oy = l1 > 1e-12 ? gny / l1 : 0;
    if (gnz < 0) {
      const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
      const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
      ox = tx; oy = ty;
    }
    let ix = Math.floor(ox * 127 + 0.5);
    if (ix < -127) ix = -127; else if (ix > 127) ix = 127;
    let iy = Math.floor(oy * 127 + 0.5);
    if (iy < -127) iy = -127; else if (iy > 127) iy = 127;

    let dnx: number;
    let dny: number;
    if (isBnd[i] !== 0) {
      let sxR = 0, syR = 0, kR = 0;
      const kCnt = adjCnt[i];
      const base = i << 3;
      for (let k = 0; k < kCnt; k++) {
        const u0 = adjV[base + k];
        if (isBnd[u0] !== 0) { sxR += dnxArr[u0]; syR += dnyArr[u0]; kR++; }
      }
      const pRx = kR > 0 ? ((sxR / (kR << 1)) | 0) : 0;
      const pRy = kR > 0 ? ((syR / (kR << 1)) | 0) : 0;
      const sNx = nxBndBytes[nxBndPos++];
      const sNy = nyBndBytes[nyBndPos++];
      dnx = (pRx + ((sNx >>> 1) ^ -(sNx & 1))) & 0xff;
      if (dnx >= 128) dnx -= 256;
      dny = (pRy + ((sNy >>> 1) ^ -(sNy & 1))) & 0xff;
      if (dny >= 128) dny -= 256;
    } else {
      const sNx = nxIntBytes[nxIntPos++];
      const sNy = nyIntBytes[nyIntPos++];
      dnx = (sNx >>> 1) ^ -(sNx & 1);
      dny = (sNy >>> 1) ^ -(sNy & 1);
    }
    dnxArr[i] = dnx;
    dnyArr[i] = dny;
    const nx = (((ix + 128) & 0xff) + dnx) & 0xff;
    const ny = (((iy + 128) & 0xff) + dny) & 0xff;

    if (bx > 0) {
      const v = (gxArr[i] - minX) & bxMask;
      wAcc |= v << wBits; wBits += bx;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bx - wBits)) : 0; }
    }
    if (by > 0) {
      const v = (gyArr[i] - minY) & byMask;
      wAcc |= v << wBits; wBits += by;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (by - wBits)) : 0; }
    }
    if (bz > 0) {
      const v = (gzArr[i] - minZ) & bzMask;
      wAcc |= v << wBits; wBits += bz;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bz - wBits)) : 0; }
    }
    // Pack nx (8b) + ny (8b) + cav (6b) as one 22-bit push!
    {
      const v = nx | (ny << 8) | ((cavArr[i] & 0x3f) << 16);
      wAcc |= v << wBits; wBits += 22;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (22 - wBits)) : 0; }
    }
  }

  const d2Shift = idxBits + triDeltaBits;
  for (let t3 = 0, nt3 = nt * 3; t3 < nt3; t3 += 3) {
    const v0 = rotArr[t3];
    const v1 = rotArr[t3 + 1];
    const v2 = rotArr[t3 + 2];
    const packedTri = (v0 & idxMask) | (((v1 - v0) & dMask) << idxBits) | (((v2 - v0) & dMask) << d2Shift);
    wAcc |= packedTri << wBits; wBits += triBits;
    if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (packedTri >>> (triBits - wBits)) : 0; }
  }
  if (wBits > 0) {
    outU32[wPos] = wAcc >>> 0;
  }

  stNxIntPos = nxIntPos;
  stNyIntPos = nyIntPos;
  stNxBndPos = nxBndPos;
  stNyBndPos = nyBndPos;
}

// Phase 5B: UV normal decode + GPU bit-pack (zero cavity branch overhead!)
function vmz7Pass2PackUv(
  outU32: Uint32Array,
  wStart: number,
  nv: number,
  nt: number,
  bx: number,
  by: number,
  bz: number,
  bu: number,
  bv: number,
  idxBits: number,
  triDeltaBits: number,
  triBits: number,
  minX: number,
  minY: number,
  minZ: number,
  minU: number,
  minV: number,
  nxIntBytes: Uint8Array,
  nyIntBytes: Uint8Array,
  nxBndBytes: Uint8Array,
  nyBndBytes: Uint8Array
): void {
  const gxArr = scGx;
  const gyArr = scGy;
  const gzArr = scGz;
  const u16Arr = scU16;
  const v16Arr = scV16;
  const gnxArr = scGnx;
  const gnyArr = scGny;
  const gnzArr = scGnz;
  const isBnd = scIsBnd;
  const adjCnt = scAdjCnt;
  const adjV = scAdjV;
  const dnxArr = scDnx;
  const dnyArr = scDny;
  const rotArr = scRotIdx;

  let nxIntPos = stNxIntPos;
  let nyIntPos = stNyIntPos;
  let nxBndPos = stNxBndPos;
  let nyBndPos = stNyBndPos;

  let wPos = wStart;
  let wAcc = 0;
  let wBits = 0;
  const bxMask = (1 << bx) - 1;
  const byMask = (1 << by) - 1;
  const bzMask = (1 << bz) - 1;
  const buMask = (1 << bu) - 1;
  const bvMask = (1 << bv) - 1;
  const idxMask = (1 << idxBits) - 1;
  const dMask = (1 << triDeltaBits) - 1;

  for (let i = 0; i < nv; i++) {
    let gnx = gnxArr[i], gny = gnyArr[i], gnz = gnzArr[i];
    const nLen = Math.sqrt(gnx * gnx + gny * gny + gnz * gnz);
    if (nLen > 1e-12) { gnx /= nLen; gny /= nLen; gnz /= nLen; }
    else { gnx = 0; gny = 1; gnz = 0; }
    const l1 = Math.abs(gnx) + Math.abs(gny) + Math.abs(gnz);
    let ox = l1 > 1e-12 ? gnx / l1 : 0;
    let oy = l1 > 1e-12 ? gny / l1 : 0;
    if (gnz < 0) {
      const tx = (1 - Math.abs(oy)) * (ox >= 0 ? 1 : -1);
      const ty = (1 - Math.abs(ox)) * (oy >= 0 ? 1 : -1);
      ox = tx; oy = ty;
    }
    let ix = Math.floor(ox * 127 + 0.5);
    if (ix < -127) ix = -127; else if (ix > 127) ix = 127;
    let iy = Math.floor(oy * 127 + 0.5);
    if (iy < -127) iy = -127; else if (iy > 127) iy = 127;

    let dnx: number;
    let dny: number;
    if (isBnd[i] !== 0) {
      let sxR = 0, syR = 0, kR = 0;
      const kCnt = adjCnt[i];
      const base = i << 3;
      for (let k = 0; k < kCnt; k++) {
        const u0 = adjV[base + k];
        if (isBnd[u0] !== 0) { sxR += dnxArr[u0]; syR += dnyArr[u0]; kR++; }
      }
      const pRx = kR > 0 ? ((sxR / (kR << 1)) | 0) : 0;
      const pRy = kR > 0 ? ((syR / (kR << 1)) | 0) : 0;
      const sNx = nxBndBytes[nxBndPos++];
      const sNy = nyBndBytes[nyBndPos++];
      dnx = (pRx + ((sNx >>> 1) ^ -(sNx & 1))) & 0xff;
      if (dnx >= 128) dnx -= 256;
      dny = (pRy + ((sNy >>> 1) ^ -(sNy & 1))) & 0xff;
      if (dny >= 128) dny -= 256;
    } else {
      const sNx = nxIntBytes[nxIntPos++];
      const sNy = nyIntBytes[nyIntPos++];
      dnx = (sNx >>> 1) ^ -(sNx & 1);
      dny = (sNy >>> 1) ^ -(sNy & 1);
    }
    dnxArr[i] = dnx;
    dnyArr[i] = dny;
    const nx = (((ix + 128) & 0xff) + dnx) & 0xff;
    const ny = (((iy + 128) & 0xff) + dny) & 0xff;

    if (bx > 0) {
      const v = (gxArr[i] - minX) & bxMask;
      wAcc |= v << wBits; wBits += bx;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bx - wBits)) : 0; }
    }
    if (by > 0) {
      const v = (gyArr[i] - minY) & byMask;
      wAcc |= v << wBits; wBits += by;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (by - wBits)) : 0; }
    }
    if (bz > 0) {
      const v = (gzArr[i] - minZ) & bzMask;
      wAcc |= v << wBits; wBits += bz;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bz - wBits)) : 0; }
    }
    {
      const v = nx | (ny << 8);
      wAcc |= v << wBits; wBits += 16;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (16 - wBits)) : 0; }
    }
    if (bu > 0) {
      const v = (u16Arr[i] - minU) & buMask;
      wAcc |= v << wBits; wBits += bu;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bu - wBits)) : 0; }
    }
    if (bv > 0) {
      const v = (v16Arr[i] - minV) & bvMask;
      wAcc |= v << wBits; wBits += bv;
      if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (v >>> (bv - wBits)) : 0; }
    }
  }

  const d2Shift = idxBits + triDeltaBits;
  for (let t3 = 0, nt3 = nt * 3; t3 < nt3; t3 += 3) {
    const v0 = rotArr[t3];
    const v1 = rotArr[t3 + 1];
    const v2 = rotArr[t3 + 2];
    const packedTri = (v0 & idxMask) | (((v1 - v0) & dMask) << idxBits) | (((v2 - v0) & dMask) << d2Shift);
    wAcc |= packedTri << wBits; wBits += triBits;
    if (wBits >= 32) { outU32[wPos++] = wAcc >>> 0; wBits -= 32; wAcc = wBits > 0 ? (packedTri >>> (triBits - wBits)) : 0; }
  }
  if (wBits > 0) {
    outU32[wPos] = wAcc >>> 0;
  }

  stNxIntPos = nxIntPos;
  stNyIntPos = nyIntPos;
  stNxBndPos = nxBndPos;
  stNyBndPos = nyBndPos;
}

/**
 * Decode `clCount` VMZ7 clusters from 16 SoA streams straight into an O(1) GPU bit-packed page payload!
 * Split into 5 compact register-resident phases so V8 Maglev/TurboFan compiles in ~3ms with zero register spills!
 */
function decodeVmz7ClustersIntoGpuBitPack(
  clHdrBytes: Uint8Array,
  clHdrBase: number,
  clStartIdx: number,
  clCount: number,
  decodedByteSize: number,
  hasUvs: boolean,
  isPos15: boolean,
  sx: number,
  sy: number,
  sz: number,
  cEb: StreamCursor,
  cEbExtra: StreamCursor,
  cDxP: StreamCursor,
  cDyP: StreamCursor,
  cDzP: StreamCursor,
  cDxO: StreamCursor,
  cDyO: StreamCursor,
  cDzO: StreamCursor,
  cNxInt: StreamCursor,
  cNyInt: StreamCursor,
  cNxBnd: StreamCursor,
  cNyBnd: StreamCursor,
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

  const ebBytes = cEb.bytes;
  const exBytes = cEbExtra.bytes;
  const dxPBytes = cDxP.bytes;
  const dyPBytes = cDyP.bytes;
  const dzPBytes = cDzP.bytes;
  const dxOBytes = cDxO.bytes;
  const dyOBytes = cDyO.bytes;
  const dzOBytes = cDzO.bytes;
  const nxIntBytes = cNxInt.bytes;
  const nyIntBytes = cNyInt.bytes;
  const nxBndBytes = cNxBnd.bytes;
  const nyBndBytes = cNyBnd.bytes;
  const cavBytes = cCav.bytes;
  const uvUBytes = cUvU.bytes;
  const uvVBytes = cUvV.bytes;

  stEbPos = cEb.pos;
  stExPos = cEbExtra.pos;
  stDxPPos = cDxP.pos;
  stDyPPos = cDyP.pos;
  stDzPPos = cDzP.pos;
  stDxOPos = cDxO.pos;
  stDyOPos = cDyO.pos;
  stDzOPos = cDzO.pos;
  stNxIntPos = cNxInt.pos;
  stNyIntPos = cNyInt.pos;
  stNxBndPos = cNxBnd.pos;
  stNyBndPos = cNyBnd.pos;
  stCavPos = cCav.pos;
  stUvUPos = cUvU.pos;
  stUvVPos = cUvV.pos;
  stRbBytes = rb.bytes;
  stRbPos = rb.pos;
  stRbAcc = rb.bitAcc;
  stRbCnt = rb.bitCnt;

  for (let c = 0; c < clCount; c++) {
    const hOff = clHdrBase + (clStartIdx + c) * 2;
    const nv = clHdrBytes[hOff + 0];
    const nt = clHdrBytes[hOff + 1];

    const maxTriDelta = vmz7DecodeEdgebreaker(ebBytes, exBytes, nt);
    vmz7BuildTopology(nv, nt);

    if (!hasUvs) {
      vmz7Pass1NoUv(nv, posMax, prevClX0, prevClY0, prevClZ0, dxPBytes, dyPBytes, dzPBytes, dxOBytes, dyOBytes, dzOBytes, cavBytes);
    } else {
      vmz7Pass1Uv(nv, posMax, prevClX0, prevClY0, prevClZ0, prevClU0, prevClV0, dxPBytes, dyPBytes, dzPBytes, dxOBytes, dyOBytes, dzOBytes, uvUBytes, uvVBytes);
    }

    if (nv > 0) {
      prevClX0 = scGx[0]; prevClY0 = scGy[0]; prevClZ0 = scGz[0];
      if (hasUvs) { prevClU0 = scU16[0]; prevClV0 = scV16[0]; }
    }

    vmz7ComputeGeoNormals(nv, nt, sx, sy, sz);

    const minX = stMinX, minY = stMinY, minZ = stMinZ;
    const bx = ceilLog2(stMaxX - minX + 1);
    const by = ceilLog2(stMaxY - minY + 1);
    const bz = ceilLog2(stMaxZ - minZ + 1);
    const bu = hasUvs ? ceilLog2(stMaxU - stMinU + 1) : 0;
    const bv = hasUvs ? ceilLog2(stMaxV - stMinV + 1) : 0;
    const idxBits = Math.max(1, ceilLog2(nv));
    const triDeltaBits = Math.max(1, ceilLog2(maxTriDelta + 1));
    const vertBits = bx + by + bz + 2 * norBits + cavBits + bu + bv;
    const triBitOff = nv * vertBits;
    const triBits = idxBits + 2 * triDeltaBits;
    const dataWords = (triBitOff + nt * triBits + 31) >>> 5;

    const dataOff = wordCursor;
    wordCursor += hdrWords + dataWords;
    outU32[dataOff + 0] = ((minX & 0xffff) | ((minY & 0xffff) << 16)) >>> 0;
    outU32[dataOff + 1] = ((minZ & 0xffff) | ((bx & 31) << 16) | ((by & 31) << 21) | ((bz & 31) << 26) | pos15Flag) >>> 0;
    outU32[dataOff + 2] =
      ((idxBits & 15) | ((triDeltaBits & 15) << 4) | ((norBits & 15) << 8) | ((cavBits & 15) << 12) | ((triBitOff & 0xffff) << 16)) >>> 0;

    if (!hasUvs) {
      vmz7Pass2PackNoUv(
        outU32, dataOff + 3, nv, nt, bx, by, bz, idxBits, triDeltaBits, triBits,
        minX, minY, minZ, nxIntBytes, nyIntBytes, nxBndBytes, nyBndBytes
      );
    } else {
      const minU = stMinU, minV = stMinV;
      outU32[dataOff + 3] = ((minU & 0xffff) | ((minV & 0xffff) << 16)) >>> 0;
      outU32[dataOff + 4] = ((bu & 31) | ((bv & 31) << 5)) >>> 0;
      vmz7Pass2PackUv(
        outU32, dataOff + 5, nv, nt, bx, by, bz, bu, bv, idxBits, triDeltaBits, triBits,
        minX, minY, minZ, minU, minV, nxIntBytes, nyIntBytes, nxBndBytes, nyBndBytes
      );
    }
  }

  cEb.pos = stEbPos;
  cEbExtra.pos = stExPos;
  cDxP.pos = stDxPPos;
  cDyP.pos = stDyPPos;
  cDzP.pos = stDzPPos;
  cDxO.pos = stDxOPos;
  cDyO.pos = stDyOPos;
  cDzO.pos = stDzOPos;
  cNxInt.pos = stNxIntPos;
  cNyInt.pos = stNyIntPos;
  cNxBnd.pos = stNxBndPos;
  cNyBnd.pos = stNyBndPos;
  cCav.pos = stCavPos;
  cUvU.pos = stUvUPos;
  cUvV.pos = stUvVPos;
  rb.pos = stRbPos;
  rb.bitAcc = 0;
  rb.bitCnt = 0;

  return payload;
}

function decodeRans17Chunks(
  src: Uint8Array,
  dv: DataView,
  lenTableOff: number,
  bodyOff: number
): { clHdr: Uint8Array; cursors: StreamCursor[]; rb: RawBitReader } {
  let totalDecoded = 0;
  for (let k = 0; k < 16; k++) {
    totalDecoded += dv.getUint32(lenTableOff + k * 4, true);
  }
  const slab = ensureRansSlab(totalDecoded);
  let srcCur = bodyOff;
  let dstCur = 0;

  // Chunk 0: clHdr (rANS4)
  const clHdrRawLen = dv.getUint32(lenTableOff, true);
  const clHdrEncLen = dv.getUint32(lenTableOff + 68, true);
  const clHdr = slab.subarray(dstCur, dstCur + clHdrRawLen);
  rans4DecodeInto(src, srcCur, clHdrRawLen, clHdr);
  srcCur += clHdrEncLen;
  dstCur += clHdrRawLen;

  // Chunk 1: sEb (Order-1 rANS)
  const cursors: StreamCursor[] = new Array(15);
  {
    const rawLen = dv.getUint32(lenTableOff + 4, true);
    const encLen = dv.getUint32(lenTableOff + 72, true);
    const view = slab.subarray(dstCur, dstCur + rawLen);
    ransOrder1DecodeInto(src, srcCur, rawLen, view);
    cursors[0] = { bytes: slab, pos: dstCur };
    srcCur += encLen;
    dstCur += rawLen;
  }

  // Chunks 2..15: s1..s14 (rANS4)
  for (let s = 1; s < 15; s++) {
    const rawLen = dv.getUint32(lenTableOff + (s + 1) * 4, true);
    const encLen = dv.getUint32(lenTableOff + 68 + (s + 1) * 4, true);
    const view = slab.subarray(dstCur, dstCur + rawLen);
    rans4DecodeInto(src, srcCur, rawLen, view);
    cursors[s] = { bytes: slab, pos: dstCur };
    srcCur += encLen;
    dstCur += rawLen;
  }

  // Chunk 16: sRawBits (raw passthrough right from src!)
  const rb: RawBitReader = { bytes: src, pos: srcCur, bitAcc: 0, bitCnt: 0 };
  return { clHdr, cursors, rb };
}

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
  if (magic === VMZ7_MAGIC) {
    const decodedByteSize = dv.getUint32(4, true);
    const clCount = dv.getUint32(8, true);
    const flags = dv.getUint32(12, true);
    const hasUvs = (flags & 1) !== 0;
    const isPos15 = (flags & 2) !== 0;
    const posMax = isPos15 ? 32767.0 : 16383.0;
    const sx = Math.fround(aabbExtent[0]) / posMax;
    const sy = Math.fround(aabbExtent[1]) / posMax;
    const sz = Math.fround(aabbExtent[2]) / posMax;
    const clHdrBase = 80;
    let streamOff = clHdrBase + clCount * 2;
    const cursors: StreamCursor[] = new Array(15);
    for (let s = 0; s < 15; s++) {
      const len = dv.getUint32(16 + s * 4, true);
      cursors[s] = { bytes, pos: streamOff };
      streamOff += len;
    }
    const rb: RawBitReader = { bytes, pos: streamOff, bitAcc: 0, bitCnt: 0 };
    return decodeVmz7ClustersIntoGpuBitPack(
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
      cursors[0], cursors[1], cursors[2], cursors[3], cursors[4],
      cursors[5], cursors[6], cursors[7], cursors[8], cursors[9],
      cursors[10], cursors[11], cursors[12], cursors[13], cursors[14],
      rb
    );
  }
  if (magic !== VMZ5_MAGIC && magic !== VMZ6_MAGIC) {
    throw new Error(`Invalid VMZ5/VMZ6/VMZ7 magic: 0x${magic.toString(16)}`);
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
  const magic = dv.getUint32(0, true);
  if (magic !== VZB5_MAGIC && magic !== VZB7_MAGIC) return 0;
  const pageCount = dv.getUint32(8, true);
  let total = 0;
  for (let i = 0; i < pageCount; i++) {
    total += dv.getUint32(12 + i * 12 + 4, true);
  }
  return total;
}

/**
 * Zero-copy decode of a `VZB5` or `VZB7` (rANS4/Order-1) batch directly into a caller-supplied contiguous ArrayBuffer!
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
  if (magic !== VZB5_MAGIC && magic !== VZB7_MAGIC) {
    throw new Error(`Invalid VZB5/VZB7 magic: 0x${magic.toString(16)}`);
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

  if (magic === VZB7_MAGIC) {
    const lenOff = 12 + pageCount * 12;
    const bodyOff = lenOff + 17 * 8;
    const { clHdr, cursors, rb } = decodeRans17Chunks(bytes, dv, lenOff, bodyOff);
    let clStartIdx = 0;
    for (let p = 0; p < pageCount; p++) {
      const clCount = pageClusterCounts[p];
      decodeVmz7ClustersIntoGpuBitPack(
        clHdr,
        0,
        clStartIdx,
        clCount,
        byteLengths[p],
        hasUvs,
        isPos15,
        sx,
        sy,
        sz,
        cursors[0], cursors[1], cursors[2], cursors[3], cursors[4],
        cursors[5], cursors[6], cursors[7], cursors[8], cursors[9],
        cursors[10], cursors[11], cursors[12], cursors[13], cursors[14],
        rb,
        targetBuf,
        byteOffsets[p]
      );
      clStartIdx += clCount;
    }
    return { pageIds, byteOffsets, byteLengths, nextWriteOffset: writeOff };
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
  if (magic !== VGM2_MAGIC && magic !== VGM7_MAGIC) {
    throw new Error(`Invalid VGM2/VGM7 magic: 0x${magic.toString(16)}`);
  }

  const isVgm7 = magic === VGM7_MAGIC;
  const groupCount = dv.getUint32(4, true);
  const globalStreamLens = isVgm7 ? null : new Uint32Array(11);
  if (globalStreamLens) {
    for (let s = 0; s < 11; s++) {
      globalStreamLens[s] = dv.getUint32(8 + s * 4, true);
    }
  }

  let off = isVgm7 ? 8 + 17 * 8 : 52;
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

  const packedBuffer = new ArrayBuffer(totalPackedBytes);
  const groupsOut: DecodedVgm2GroupPacked[] = new Array(groupCount);

  if (isVgm7) {
    const { clHdr, cursors, rb } = decodeRans17Chunks(bytes, dv, 8, off);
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
        decodeVmz7ClustersIntoGpuBitPack(
          clHdr,
          0,
          clStartIdx,
          clCount,
          mg.byteLengths[p],
          mg.hasUvs,
          mg.isPos15,
          sx,
          sy,
          sz,
          cursors[0], cursors[1], cursors[2], cursors[3], cursors[4],
          cursors[5], cursors[6], cursors[7], cursors[8], cursors[9],
          cursors[10], cursors[11], cursors[12], cursors[13], cursors[14],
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

  const clHdrBase = off;
  let streamOff = clHdrBase + totalClustersAll * 2;
  const cursors: StreamCursor[] = new Array(10);
  for (let s = 0; s < 10; s++) {
    cursors[s] = { bytes, pos: streamOff };
    streamOff += globalStreamLens![s];
  }
  const rb: RawBitReader = { bytes, pos: streamOff, bitAcc: 0, bitCnt: 0 };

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
