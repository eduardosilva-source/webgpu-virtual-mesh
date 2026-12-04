import { parentPort } from 'node:worker_threads';

// Zero-GC, reciprocal-multiply 11-bit 4-way rANS & 8-bit 6-context Order-1 rANS encoder worker!
const RANS4_BITS = 11;
const RANS4_M = 1 << RANS4_BITS; // 2048
const RANS4_L = 1 << 20;         // 1048576
const RANS1_BITS = 8;
const RANS1_M = 1 << RANS1_BITS; // 256
const RANS1_L = 1 << 20;         // 1048576
const RANS1_ALPHA = 6;

let _scratch = new Uint8Array(4 * 1024 * 1024);
const _counts = new Uint32Array(256);
const _freqs = new Uint16Array(256);
const _cum = new Uint16Array(256);
const _invF = new Float64Array(256);
const _lim = new Uint32Array(256);

const _c1Cnt = new Uint32Array(RANS1_ALPHA * RANS1_ALPHA);
const _c1Tot = new Uint32Array(RANS1_ALPHA);
const _c1Freq = new Uint16Array(RANS1_ALPHA * RANS1_ALPHA);
const _c1Cum = new Uint16Array(RANS1_ALPHA * RANS1_ALPHA);
const _c1InvF = new Float64Array(RANS1_ALPHA * RANS1_ALPHA);
const _c1Lim = new Uint32Array(RANS1_ALPHA * RANS1_ALPHA);

function ensureScratch(minBytes) {
  if (_scratch.length < minBytes) _scratch = new Uint8Array(minBytes * 2);
}

function normalizeFreqs(counts, countOff, alpha, total, M, freqs, freqOff) {
  for (let s = 0; s < alpha; s++) freqs[freqOff + s] = 0;
  let sum = 0;
  let maxS = 0;
  const scale = M / total;
  for (let s = 0; s < alpha; s++) {
    const c = counts[countOff + s];
    if (c > 0) {
      let f = (c * scale + 0.5) | 0;
      if (f < 1) f = 1;
      freqs[freqOff + s] = f;
      sum += f;
      if (f > freqs[freqOff + maxS]) maxS = s;
    }
  }
  while (sum > M) {
    let best = maxS;
    let bestScore = 1e30;
    for (let s = 0; s < alpha; s++) {
      const f = freqs[freqOff + s];
      if (f > 1) {
        const sc = counts[countOff + s] / (f * (f - 1));
        if (sc < bestScore) { bestScore = sc; best = s; }
      }
    }
    freqs[freqOff + best]--;
    sum--;
  }
  while (sum < M) {
    let best = maxS;
    let bestScore = -1;
    for (let s = 0; s < alpha; s++) {
      const f = freqs[freqOff + s];
      if (f > 0) {
        const sc = counts[countOff + s] / (f * (f + 1));
        if (sc > bestScore) { bestScore = sc; best = s; }
      }
    }
    freqs[freqOff + best]++;
    sum++;
  }
}

function rans4EncodeBuf(data, off, totalLen) {
  if (totalLen === 0) return new Uint8Array(0);
  if (totalLen < 64) {
    const out = new Uint8Array(1 + totalLen);
    out[0] = 0;
    out.set(data.subarray(off, off + totalLen), 1);
    return out;
  }
  _counts.fill(0);
  let nSym = 0;
  let singleSym = 0;
  let maxSym = 0;
  const end = off + totalLen;
  let pH = off;
  const end4 = end - 3;
  for (; pH < end4; pH += 4) {
    const v0 = data[pH];
    if (_counts[v0]++ === 0) { nSym++; singleSym = v0; if (v0 > maxSym) maxSym = v0; }
    const v1 = data[pH + 1];
    if (_counts[v1]++ === 0) { nSym++; singleSym = v1; if (v1 > maxSym) maxSym = v1; }
    const v2 = data[pH + 2];
    if (_counts[v2]++ === 0) { nSym++; singleSym = v2; if (v2 > maxSym) maxSym = v2; }
    const v3 = data[pH + 3];
    if (_counts[v3]++ === 0) { nSym++; singleSym = v3; if (v3 > maxSym) maxSym = v3; }
  }
  for (; pH < end; pH++) {
    const v = data[pH];
    if (_counts[v]++ === 0) { nSym++; singleSym = v; if (v > maxSym) maxSym = v; }
  }
  if (nSym === 1) return new Uint8Array([2, singleSym]);

  const alpha = maxSym + 1;
  normalizeFreqs(_counts, 0, alpha, totalLen, RANS4_M, _freqs, 0);
  const shiftLim = (RANS4_L >>> RANS4_BITS) << 8;
  let acc = 0;
  let hdrLen = 2 + 16;
  for (let s = 0; s < alpha; s++) {
    const f = _freqs[s];
    _cum[s] = acc;
    acc += f;
    if (f > 0) {
      _invF[s] = 1.0 / f;
      _lim[s] = shiftLim * f;
      hdrLen += f >= 128 ? 3 : 2;
    }
  }

  ensureScratch(totalLen * 2 + 256);
  const scratch = _scratch;
  const freqs = _freqs;
  const cum = _cum;
  const invF = _invF;
  const limArr = _lim;
  let wPos = scratch.length;
  let x0 = RANS4_L, x1 = RANS4_L, x2 = RANS4_L, x3 = RANS4_L;

  let i = totalLen - 1;
  while (i >= 0 && (i & 3) !== 3) {
    const sym = data[off + i];
    const f = freqs[sym];
    const lim = limArr[sym];
    const lane = i & 3;
    let x = lane === 0 ? x0 : lane === 1 ? x1 : x2;
    while (x >= lim) { scratch[--wPos] = x & 0xff; x >>>= 8; }
    let q = (x * invF[sym]) | 0;
    let r = x - q * f;
    if (r >= f) { q++; r -= f; }
    x = (q << RANS4_BITS) + r + cum[sym];
    if (lane === 0) x0 = x; else if (lane === 1) x1 = x; else x2 = x;
    i--;
  }
  for (; i >= 3; i -= 4) {
    let sym = data[off + i]; let f = freqs[sym]; let lim = limArr[sym];
    if (x3 >= lim) { scratch[--wPos] = x3 & 0xff; x3 >>>= 8; if (x3 >= lim) { scratch[--wPos] = x3 & 0xff; x3 >>>= 8; } }
    let q = (x3 * invF[sym]) | 0; let r = x3 - Math.imul(q, f); if (r >= f) { q++; r -= f; }
    x3 = (q << RANS4_BITS) + r + cum[sym];

    sym = data[off + i - 1]; f = freqs[sym]; lim = limArr[sym];
    if (x2 >= lim) { scratch[--wPos] = x2 & 0xff; x2 >>>= 8; if (x2 >= lim) { scratch[--wPos] = x2 & 0xff; x2 >>>= 8; } }
    q = (x2 * invF[sym]) | 0; r = x2 - Math.imul(q, f); if (r >= f) { q++; r -= f; }
    x2 = (q << RANS4_BITS) + r + cum[sym];

    sym = data[off + i - 2]; f = freqs[sym]; lim = limArr[sym];
    if (x1 >= lim) { scratch[--wPos] = x1 & 0xff; x1 >>>= 8; if (x1 >= lim) { scratch[--wPos] = x1 & 0xff; x1 >>>= 8; } }
    q = (x1 * invF[sym]) | 0; r = x1 - Math.imul(q, f); if (r >= f) { q++; r -= f; }
    x1 = (q << RANS4_BITS) + r + cum[sym];

    sym = data[off + i - 3]; f = freqs[sym]; lim = limArr[sym];
    if (x0 >= lim) { scratch[--wPos] = x0 & 0xff; x0 >>>= 8; if (x0 >= lim) { scratch[--wPos] = x0 & 0xff; x0 >>>= 8; } }
    q = (x0 * invF[sym]) | 0; r = x0 - Math.imul(q, f); if (r >= f) { q++; r -= f; }
    x0 = (q << RANS4_BITS) + r + cum[sym];
  }

  const payLen = scratch.length - wPos;
  if (hdrLen + payLen >= totalLen + 1) {
    const out = new Uint8Array(1 + totalLen);
    out[0] = 0;
    out.set(data.subarray(off, end), 1);
    return out;
  }
  const out = new Uint8Array(hdrLen + payLen);
  let p = 0;
  out[p++] = 1;
  out[p++] = nSym - 1;
  for (let s = 0; s < alpha; s++) {
    const f = freqs[s];
    if (f > 0) {
      out[p++] = s;
      if (f < 128) out[p++] = f;
      else { out[p++] = (f & 0x7f) | 0x80; out[p++] = f >>> 7; }
    }
  }
  out[p++] = x0 & 0xff; out[p++] = (x0 >>> 8) & 0xff; out[p++] = (x0 >>> 16) & 0xff; out[p++] = (x0 >>> 24) & 0xff;
  out[p++] = x1 & 0xff; out[p++] = (x1 >>> 8) & 0xff; out[p++] = (x1 >>> 16) & 0xff; out[p++] = (x1 >>> 24) & 0xff;
  out[p++] = x2 & 0xff; out[p++] = (x2 >>> 8) & 0xff; out[p++] = (x2 >>> 16) & 0xff; out[p++] = (x2 >>> 24) & 0xff;
  out[p++] = x3 & 0xff; out[p++] = (x3 >>> 8) & 0xff; out[p++] = (x3 >>> 16) & 0xff; out[p++] = (x3 >>> 24) & 0xff;
  out.set(scratch.subarray(wPos), p);
  return out;
}

function ransOrder1EncodeBuf(data, off, totalLen) {
  if (totalLen === 0) return new Uint8Array(0);
  if (totalLen < 48) {
    const out = new Uint8Array(1 + totalLen);
    out[0] = 0;
    out.set(data.subarray(off, off + totalLen), 1);
    return out;
  }
  _c1Cnt.fill(0);
  _c1Tot.fill(0);
  let prev = 0;
  let allSame = true;
  const firstSym = data[off];
  const end = off + totalLen;
  for (let i = off; i < end; i++) {
    const sym = data[i];
    if (sym !== firstSym) allSame = false;
    _c1Cnt[prev * RANS1_ALPHA + sym]++;
    _c1Tot[prev]++;
    prev = sym;
  }
  if (allSame) return new Uint8Array([2, firstSym]);

  const shiftLim = (RANS1_L >>> RANS1_BITS) << 8;
  let hdrLen = 1 + 4;
  for (let c = 0; c < RANS1_ALPHA; c++) {
    const cOff = c * RANS1_ALPHA;
    if (_c1Tot[c] > 0) {
      normalizeFreqs(_c1Cnt, cOff, RANS1_ALPHA, _c1Tot[c], RANS1_M, _c1Freq, cOff);
    } else {
      for (let s = 0; s < RANS1_ALPHA; s++) _c1Freq[cOff + s] = 0;
      _c1Freq[cOff] = RANS1_M;
    }
    let acc = 0;
    hdrLen++;
    for (let s = 0; s < RANS1_ALPHA; s++) {
      const f = _c1Freq[cOff + s];
      _c1Cum[cOff + s] = acc;
      if (f > 0) {
        acc += f;
        hdrLen++;
        _c1InvF[cOff + s] = 1.0 / f;
        _c1Lim[cOff + s] = shiftLim * f;
      }
    }
  }

  ensureScratch(totalLen * 2 + 256);
  const scratch = _scratch;
  const freqs = _c1Freq;
  const cum = _c1Cum;
  const invF = _c1InvF;
  const limArr = _c1Lim;
  let wPos = scratch.length;
  let x = RANS1_L;
  for (let i = totalLen - 1; i >= 0; i--) {
    const ctx = i === 0 ? 0 : data[off + i - 1];
    const sym = data[off + i];
    const idx = ctx * RANS1_ALPHA + sym;
    const f = freqs[idx];
    const lim = limArr[idx];
    while (x >= lim) { scratch[--wPos] = x & 0xff; x >>>= 8; }
    let q = (x * invF[idx]) | 0;
    let r = x - q * f;
    if (r >= f) { q++; r -= f; }
    x = (q << RANS1_BITS) + r + cum[idx];
  }

  const payLen = scratch.length - wPos;
  if (hdrLen + payLen >= totalLen + 1) {
    const out = new Uint8Array(1 + totalLen);
    out[0] = 0;
    out.set(data.subarray(off, end), 1);
    return out;
  }
  const out = new Uint8Array(hdrLen + payLen);
  let p = 0;
  out[p++] = 3;
  for (let c = 0; c < RANS1_ALPHA; c++) {
    const cOff = c * RANS1_ALPHA;
    let mask = 0;
    for (let s = 0; s < RANS1_ALPHA; s++) if (freqs[cOff + s] > 0) mask |= 1 << s;
    out[p++] = mask;
    for (let s = 0; s < RANS1_ALPHA; s++) {
      const f = freqs[cOff + s];
      if (f > 0) out[p++] = f - 1;
    }
  }
  out[p++] = x & 0xff; out[p++] = (x >>> 8) & 0xff; out[p++] = (x >>> 16) & 0xff; out[p++] = (x >>> 24) & 0xff;
  out.set(scratch.subarray(wPos), p);
  return out;
}

// Pre-warm V8 TurboFan JIT at worker startup (triggers full TURBOFAN_JS on both encoders + normalizeFreqs!)
{
  const dummyA = new Uint8Array(16384);
  const dummyB = new Uint8Array(16384);
  const dummyEb = new Uint8Array(16384);
  for (let i = 0; i < 16384; i++) {
    // Distribution A (peaked -> hits sum < M) & B (many rare symbols -> hits sum > M)
    dummyA[i] = i % 19 === 0 ? (i * 17) & 127 : (i & 7);
    dummyB[i] = i < 200 ? i : (i & 3);
    dummyEb[i] = i % 5 === 0 ? (i * 7) % 6 : (i & 1);
  }
  for (let w = 0; w < 10; w++) {
    rans4EncodeBuf(dummyA, 0, 16384);
    rans4EncodeBuf(dummyB, 0, 16384);
    ransOrder1EncodeBuf(dummyEb, 0, 16384);
  }
}

parentPort.on('message', (msg) => {
  const { id, rawBuf, rawLens, prefixBuf, lenTableOffset } = msg;
  const numChunks = rawLens.length; // 17 for VMZ7/VZB7/VGM7, 20 for VMZ8/VZB8/VGM8
  const rawU8 = new Uint8Array(rawBuf);
  const chunks = new Array(numChunks);
  const encLens = new Uint32Array(numChunks);
  let off = 0;
  let bodyLen = 0;

  // Chunk 0: clHdr (rANS4)
  chunks[0] = rans4EncodeBuf(rawU8, off, rawLens[0]);
  encLens[0] = chunks[0].length;
  off += rawLens[0];
  bodyLen += encLens[0];

  // Chunk 1: sEb (Order-1 rANS)
  chunks[1] = ransOrder1EncodeBuf(rawU8, off, rawLens[1]);
  encLens[1] = chunks[1].length;
  off += rawLens[1];
  bodyLen += encLens[1];

  // Chunks 2..numChunks-2: predictive streams (rANS4)
  for (let k = 2; k < numChunks - 1; k++) {
    chunks[k] = rans4EncodeBuf(rawU8, off, rawLens[k]);
    encLens[k] = chunks[k].length;
    off += rawLens[k];
    bodyLen += encLens[k];
  }

  // Last chunk: sRawBits (raw passthrough)
  const rbIdx = numChunks - 1;
  const rbLen = rawLens[rbIdx];
  chunks[rbIdx] = rbLen > 0 ? rawU8.subarray(off, off + rbLen) : new Uint8Array(0);
  encLens[rbIdx] = rbLen;
  bodyLen += rbLen;

  const prefixU8 = new Uint8Array(prefixBuf);
  const outBuf = new ArrayBuffer(prefixU8.length + bodyLen);
  const outU8 = new Uint8Array(outBuf);
  const outDv = new DataView(outBuf);
  outU8.set(prefixU8, 0);
  const encTableOff = lenTableOffset + numChunks * 4;
  for (let k = 0; k < numChunks; k++) {
    outDv.setUint32(lenTableOffset + k * 4, rawLens[k], true);
    outDv.setUint32(encTableOff + k * 4, encLens[k], true);
  }
  let writeOff = prefixU8.length;
  for (let k = 0; k < numChunks; k++) {
    if (chunks[k].length > 0) {
      outU8.set(chunks[k], writeOff);
      writeOff += chunks[k].length;
    }
  }
  parentPort.postMessage({ id, outBuf }, [outBuf]);
});
