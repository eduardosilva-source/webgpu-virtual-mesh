import fs from 'node:fs';
import { PNG } from 'pngjs';

export function percentile(arr, p) {
  if (!arr.length) return 0;
  const sorted = [...arr].sort((a, b) => a - b);
  const idx = Math.min(sorted.length - 1, Math.max(0, Math.floor((p / 100) * (sorted.length - 1))));
  return sorted[idx];
}

export function mean(arr) {
  if (!arr.length) return 0;
  return arr.reduce((s, v) => s + v, 0) / arr.length;
}

export function mseToPsnr(mse) {
  if (mse <= 1e-9) return null; // Bit-identical (MSE = 0, mathematically +Infinity)
  return Number((10 * Math.log10((255 * 255) / mse)).toFixed(2));
}

export function summarizePsnr(entries, psnrKey, mseKey) {
  const mses = entries.map((e) => e[mseKey] ?? 0);
  const finite = entries.map((e) => e[psnrKey]).filter((v) => typeof v === 'number' && Number.isFinite(v));
  const bitIdenticalCount = entries.length - finite.length;
  const avgMse = mean(mses);
  return {
    bitIdenticalCount,
    totalCount: entries.length,
    finiteMean: finite.length ? Number(mean(finite).toFixed(2)) : null,
    pooledPsnr: mseToPsnr(avgMse),
  };
}

/**
 * Compute comprehensive perceptual & geometric fidelity metrics comparing
 * virtualized RGBA (`virt`) against full-fidelity ground-truth RGBA (`ref`).
 * Alpha channel carries exact mesh mask (255 = rendered mesh, 0 = backdrop).
 */
export function computeImageMetrics(virt, ref, width, height) {
  const nPx = width * height;
  let mseAll = 0;
  let mseMask = 0;
  let maeAll = 0;
  let maeMask = 0;
  let maskCount = 0;
  let maxErr = 0;
  let silhouetteHolePx = 0;
  let interiorCrackPx = 0;

  const perPxErr = new Float32Array(nPx);
  const lumA = new Float32Array(nPx);
  const lumB = new Float32Array(nPx);

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const idx = y * width + x;
      const o = idx * 4;
      const rA = virt[o], gA = virt[o + 1], bA = virt[o + 2], aA = virt[o + 3];
      const rB = ref[o], gB = ref[o + 1], bB = ref[o + 2], aB = ref[o + 3];

      lumA[idx] = 0.2126 * rA + 0.7152 * gA + 0.0722 * bA;
      lumB[idx] = 0.2126 * rB + 0.7152 * gB + 0.0722 * bB;

      const dr = rA - rB;
      const dg = gA - gB;
      const db = bA - bB;
      const sq = dr * dr + dg * dg + db * db;
      const ab = Math.abs(dr) + Math.abs(dg) + Math.abs(db);
      const pxErr = ab / 3;
      perPxErr[idx] = pxErr;

      mseAll += sq;
      maeAll += ab;
      if (pxErr > maxErr) maxErr = pxErr;

      const inRef = aB > 127;
      const inVirt = aA > 127;
      if (inRef || inVirt) {
        mseMask += sq;
        maeMask += ab;
        maskCount++;
      }

      if (inRef && !inVirt) {
        silhouetteHolePx++;
        // Check if strictly interior to reference mesh (all 8 neighbors in ref are also mesh)
        if (x > 0 && x + 1 < width && y > 0 && y + 1 < height) {
          let allNbrInRef = true;
          for (let dy = -1; dy <= 1 && allNbrInRef; dy++) {
            for (let dx = -1; dx <= 1; dx++) {
              if (ref[((y + dy) * width + (x + dx)) * 4 + 3] <= 127) {
                allNbrInRef = false;
                break;
              }
            }
          }
          if (allNbrInRef) {
            interiorCrackPx++;
          }
        }
      }
    }
  }

  const mseFull = mseAll / Math.max(1, nPx * 3);
  const psnrFull = mseToPsnr(mseFull);
  const mseMasked = mseMask / Math.max(1, maskCount * 3);
  const psnrMasked = mseToPsnr(mseMasked);
  const maeFull = maeAll / Math.max(1, nPx * 3);
  const maeMasked = maeMask / Math.max(1, maskCount * 3);

  // Exact 8x8 windowed luminance SSIM
  const win = 8;
  const C1 = (0.01 * 255) ** 2;
  const C2 = (0.03 * 255) ** 2;
  let ssimSum = 0;
  let ssimBlocks = 0;
  for (let by = 0; by + win <= height; by += win) {
    for (let bx = 0; bx + win <= width; bx += win) {
      let sumA = 0, sumB = 0;
      for (let dy = 0; dy < win; dy++) {
        const row = (by + dy) * width + bx;
        for (let dx = 0; dx < win; dx++) {
          sumA += lumA[row + dx];
          sumB += lumB[row + dx];
        }
      }
      const n = win * win;
      const muA = sumA / n;
      const muB = sumB / n;
      let varA = 0, varB = 0, cov = 0;
      for (let dy = 0; dy < win; dy++) {
        const row = (by + dy) * width + bx;
        for (let dx = 0; dx < win; dx++) {
          const dA = lumA[row + dx] - muA;
          const dB = lumB[row + dx] - muB;
          varA += dA * dA;
          varB += dB * dB;
          cov += dA * dB;
        }
      }
      varA /= n - 1;
      varB /= n - 1;
      cov /= n - 1;
      const ssim =
        ((2 * muA * muB + C1) * (2 * cov + C2)) /
        ((muA * muA + muB * muB + C1) * (varA + varB + C2));
      ssimSum += ssim;
      ssimBlocks++;
    }
  }
  const ssim = ssimSum / Math.max(1, ssimBlocks);

  // P99 pixel error across mesh pixels (sampled accurately)
  const sortedErr = Array.from(perPxErr).sort((a, b) => a - b);
  const p99Err = sortedErr[Math.floor(sortedErr.length * 0.99)] ?? 0;

  return {
    psnrFull,
    psnrMasked,
    mseFull: Number(mseFull.toFixed(6)),
    mseMasked: Number(mseMasked.toFixed(6)),
    bitIdentical: mseFull <= 1e-9,
    ssim: Number(ssim.toFixed(5)),
    maeFull: Number(maeFull.toFixed(3)),
    maeMasked: Number(maeMasked.toFixed(3)),
    p99Err: Number(p99Err.toFixed(2)),
    maxErr: Number(maxErr.toFixed(2)),
    silhouetteHolePx,
    interiorCrackPx,
    meshCoveragePct: Number(((maskCount / Math.max(1, nPx)) * 100).toFixed(1)),
  };
}

/**
 * Save a single RGBA buffer as an opaque PNG (for clear visual inspection).
 */
export function saveRgbaPng(rgba, width, height, outPath) {
  const png = new PNG({ width, height });
  for (let i = 0; i < width * height; i++) {
    const o = i * 4;
    png.data[o] = rgba[o];
    png.data[o + 1] = rgba[o + 1];
    png.data[o + 2] = rgba[o + 2];
    png.data[o + 3] = 255;
  }
  fs.writeFileSync(outPath, PNG.sync.write(png));
}

/**
 * Save a 3-panel visual comparison PNG: [Virtualized | Ground-Truth Reference | 10x Error Heatmap].
 * Interior crack pixels (if any) are highlighted in bright magenta!
 */
export function saveComparisonTriptychPng(virt, ref, width, height, outPath) {
  const png = new PNG({ width: width * 3, height });
  const stride = width * 3 * 4;

  for (let y = 0; y < height; y++) {
    for (let x = 0; x < width; x++) {
      const src = (y * width + x) * 4;
      const dstRow = y * stride;

      // Panel 1: Virtualized
      const p1 = dstRow + x * 4;
      png.data[p1] = virt[src];
      png.data[p1 + 1] = virt[src + 1];
      png.data[p1 + 2] = virt[src + 2];
      png.data[p1 + 3] = 255;

      // Panel 2: Reference
      const p2 = dstRow + (width + x) * 4;
      png.data[p2] = ref[src];
      png.data[p2 + 1] = ref[src + 1];
      png.data[p2 + 2] = ref[src + 2];
      png.data[p2 + 3] = 255;

      // Panel 3: 10x amplified absolute difference heatmap
      const p3 = dstRow + (width * 2 + x) * 4;
      const dr = Math.abs(virt[src] - ref[src]);
      const dg = Math.abs(virt[src + 1] - ref[src + 1]);
      const db = Math.abs(virt[src + 2] - ref[src + 2]);
      const err = (dr + dg + db) / 3;

      const isHole = ref[src + 3] > 127 && virt[src + 3] <= 127;
      if (isHole) {
        png.data[p3] = 255;
        png.data[p3 + 1] = 0;
        png.data[p3 + 2] = 255;
      } else {
        const amp = Math.min(255, Math.round(err * 10));
        // Inferno-like heat ramp
        png.data[p3] = Math.min(255, amp * 2);
        png.data[p3 + 1] = Math.max(0, Math.min(255, (amp - 64) * 2));
        png.data[p3 + 2] = Math.min(255, amp < 128 ? amp : 255 - (amp - 128));
      }
      png.data[p3 + 3] = 255;
    }
  }
  fs.writeFileSync(outPath, PNG.sync.write(png));
}
