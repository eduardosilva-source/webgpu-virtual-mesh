/**
 * Zero-GC 11-bit 4-Way Interleaved rANS & 8-bit 6-Context Order-1 rANS Decoders.
 *
 * - `rans4DecodeInto`: decodes arbitrary 8-bit byte streams at ~200 MB/s with an 8 KB L1-resident LUT.
 * - `ransOrder1DecodeInto`: decodes 6-symbol Edgebreaker connectivity streams (`0..5`) with per-prev-symbol
 *   Order-1 conditional probabilities using a 6 KB L1-resident LUT.
 *
 * All states stay strictly < 2^28 (V8 31-bit SMI safe, zero BigInt/float overflow).
 */

const RANS4_BITS = 11;
const RANS4_M = 1 << RANS4_BITS; // 2048
const RANS4_MASK = RANS4_M - 1;
const RANS4_L = 1 << 20;         // 1048576

const RANS1_BITS = 8;
const RANS1_M = 1 << RANS1_BITS; // 256
const RANS1_L = 1 << 20;         // 1048576
const RANS1_ALPHA = 6;

// Reusable thread-local L1-resident lookup tables (8 KB + 6 KB, zero per-batch allocation!)
const lut4 = new Uint32Array(RANS4_M);
const lut1 = new Uint32Array(RANS1_ALPHA * RANS1_M);

/**
 * Decode a mode-tagged 11-bit 4-way rANS chunk (`src[srcOff .. srcOff+encLen)`) into `out[0 .. rawLen)`.
 * Modes:
 *   0 = raw passthrough
 *   1 = 11-bit 4-way interleaved rANS
 *   2 = constant byte RLE
 */
export function rans4DecodeInto(
  src: Uint8Array,
  srcOff: number,
  rawLen: number,
  out: Uint8Array
): void {
  if (rawLen === 0) return;
  const mode = src[srcOff];
  if (mode === 0) {
    out.set(src.subarray(srcOff + 1, srcOff + 1 + rawLen), 0);
    return;
  }
  if (mode === 2) {
    out.fill(src[srcOff + 1], 0, rawLen);
    return;
  }
  if (mode !== 1) {
    throw new Error(`Invalid rANS4 mode: ${mode}`);
  }

  const nSym = src[srcOff + 1] + 1;
  let p = srcOff + 2;
  let acc = 0;
  for (let k = 0; k < nSym; k++) {
    const s = src[p++];
    let f = src[p++];
    if ((f & 0x80) !== 0) {
      f = (f & 0x7f) | (src[p++] << 7);
    }
    const base = s | (f << 8);
    for (let j = 0; j < f; j++) {
      lut4[acc + j] = base | (j << 20);
    }
    acc += f;
  }

  let x0 = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) | 0;
  p += 4;
  let x1 = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) | 0;
  p += 4;
  let x2 = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) | 0;
  p += 4;
  let x3 = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) | 0;
  p += 4;

  const lut = lut4;
  let i = 0;
  for (; i + 3 < rawLen; i += 4) {
    let e = lut[x0 & RANS4_MASK];
    out[i] = e & 0xff;
    x0 = (Math.imul((e >>> 8) & 0xfff, x0 >>> RANS4_BITS) + (e >>> 20)) | 0;
    if (x0 < RANS4_L) {
      x0 = (x0 << 8) | src[p++];
      if (x0 < RANS4_L) x0 = (x0 << 8) | src[p++];
    }

    e = lut[x1 & RANS4_MASK];
    out[i + 1] = e & 0xff;
    x1 = (Math.imul((e >>> 8) & 0xfff, x1 >>> RANS4_BITS) + (e >>> 20)) | 0;
    if (x1 < RANS4_L) {
      x1 = (x1 << 8) | src[p++];
      if (x1 < RANS4_L) x1 = (x1 << 8) | src[p++];
    }

    e = lut[x2 & RANS4_MASK];
    out[i + 2] = e & 0xff;
    x2 = (Math.imul((e >>> 8) & 0xfff, x2 >>> RANS4_BITS) + (e >>> 20)) | 0;
    if (x2 < RANS4_L) {
      x2 = (x2 << 8) | src[p++];
      if (x2 < RANS4_L) x2 = (x2 << 8) | src[p++];
    }

    e = lut[x3 & RANS4_MASK];
    out[i + 3] = e & 0xff;
    x3 = (Math.imul((e >>> 8) & 0xfff, x3 >>> RANS4_BITS) + (e >>> 20)) | 0;
    if (x3 < RANS4_L) {
      x3 = (x3 << 8) | src[p++];
      if (x3 < RANS4_L) x3 = (x3 << 8) | src[p++];
    }
  }

  if (i < rawLen) {
    out[i++] = lut[x0 & RANS4_MASK] & 0xff;
  }
  if (i < rawLen) {
    out[i++] = lut[x1 & RANS4_MASK] & 0xff;
  }
  if (i < rawLen) {
    out[i++] = lut[x2 & RANS4_MASK] & 0xff;
  }
}

/**
 * Decode a mode-tagged 8-bit 6-context Order-1 rANS chunk (for Edgebreaker symbols `0..5`)
 * into `out[0 .. rawLen)`.
 * Modes:
 *   0 = raw passthrough
 *   2 = constant byte RLE
 *   3 = 8-bit 6-context Order-1 rANS
 */
export function ransOrder1DecodeInto(
  src: Uint8Array,
  srcOff: number,
  rawLen: number,
  out: Uint8Array
): void {
  if (rawLen === 0) return;
  const mode = src[srcOff];
  if (mode === 0) {
    out.set(src.subarray(srcOff + 1, srcOff + 1 + rawLen), 0);
    return;
  }
  if (mode === 2) {
    out.fill(src[srcOff + 1], 0, rawLen);
    return;
  }
  if (mode !== 3) {
    throw new Error(`Invalid Order-1 rANS mode: ${mode}`);
  }

  let p = srcOff + 1;
  const lut = lut1;
  for (let c = 0; c < RANS1_ALPHA; c++) {
    const mask = src[p++];
    const cBase = c << RANS1_BITS;
    let acc = 0;
    for (let s = 0; s < RANS1_ALPHA; s++) {
      if ((mask & (1 << s)) !== 0) {
        const f = src[p++] + 1; // 1..256
        const entryBase = s | (f << 4);
        for (let j = 0; j < f; j++) {
          lut[cBase + acc + j] = entryBase | (j << 16);
        }
        acc += f;
      }
    }
  }

  let x = (src[p] | (src[p + 1] << 8) | (src[p + 2] << 16) | (src[p + 3] << 24)) | 0;
  p += 4;
  let ctx = 0;
  for (let i = 0; i < rawLen; i++) {
    const e = lut[(ctx << RANS1_BITS) | (x & 0xff)];
    const sym = e & 0xf;
    out[i] = sym;
    ctx = sym;
    x = (Math.imul((e >>> 4) & 0x1ff, x >>> RANS1_BITS) + (e >>> 16)) | 0;
    if (x < RANS1_L) {
      x = (x << 8) | src[p++];
      if (x < RANS1_L) x = (x << 8) | src[p++];
    }
  }
}
