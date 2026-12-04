import type { Vec3 } from './math.ts';
import {
  decodeVgm2BatchPacked,
  decodeVmz8FromVgsStreamsInto,
  decodeVzb5BatchInto,
  measureVzb5DecodedBytes,
  VGM2_MAGIC,
  VGM7_MAGIC,
  VGM8_MAGIC,
  VZB5_MAGIC,
  VZB7_MAGIC,
  VZB8_MAGIC,
  warmUpVmz8Decoder,
} from './meshlet-decoder.ts';
import {
  decodeVgs1PageStreams,
  parseVgsCodebooks,
  type VgsCodebookSet,
} from './vgs-codec.ts';

const VGMM_MAGIC = 0x4d4d4756; // "VGMM" multi-asset coalesced batch

export type DecodeWorkerRequest =
  | {
      type: 'vzb5';
      jobId: number;
      url: string;
      aabbExtent: Vec3;
    }
  | {
      type: 'vgmm';
      jobId: number;
      url: string;
      extents: Record<string, Vec3>;
    }
  | {
      type: 'vgs_init';
      jobId: number;
      assetId: string;
      vgsFlags: number;
      numCodebooks: number;
      codebookBlob: Uint8Array;
      aabbExtent: Vec3;
    }
  | {
      type: 'vgs_range';
      jobId: number;
      assetId: string;
      url: string;
      rangeStart: number;
      rangeEnd: number;
      wantPageIds: Uint32Array;
      wantRelOffsets: Uint32Array;
      wantDecodedBytes: Uint32Array;
      wantClusterCounts: Uint32Array;
      gapPageIds?: Uint32Array;
      gapRelOffsets?: Uint32Array;
      gapByteLengths?: Uint32Array;
      preloadedBuf?: ArrayBuffer;
      simDelayMs?: number;
      simKbps?: number;
    }
  | {
      type: 'abort';
      jobId: number;
    }
  | {
      type: 'ping';
      jobId: number;
    };

export interface VgsRangeWorkerResult {
  type: 'vgs_range_ok';
  jobId: number;
  wireBytes: number;
  rawBytes: number;
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
  packedBuffer: ArrayBuffer;
  gapPageIds?: Uint32Array;
  gapOffsets?: Uint32Array;
  gapLengths?: Uint32Array;
  gapBuffer?: ArrayBuffer;
}

export interface Vzb5WorkerResult {
  type: 'vzb5_ok';
  jobId: number;
  wireBytes: number;
  rawBytes: number;
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
  packedBuffer: ArrayBuffer;
}

export interface VgmmWorkerGroupResult {
  assetId: string;
  wireShare: number;
  rawGeomBytes: number;
  pageIds: Uint32Array;
  byteOffsets: Uint32Array;
  byteLengths: Uint32Array;
}

export interface VgmmWorkerResult {
  type: 'vgmm_ok';
  jobId: number;
  groups: VgmmWorkerGroupResult[];
  packedBuffer: ArrayBuffer;
}

export type DecodeWorkerResponse =
  | Vzb5WorkerResult
  | VgmmWorkerResult
  | VgsRangeWorkerResult
  | { type: 'fetched'; jobId: number }
  | { type: 'pong'; jobId: number }
  | { type: 'err'; jobId: number; aborted: boolean; message: string };

const activeControllers = new Map<number, AbortController>();
const textDecoder = new TextDecoder();
const vgsAssetCache = new Map<string, { cbSet: VgsCodebookSet; aabbExtent: Vec3 }>();

self.onmessage = async (ev: MessageEvent<DecodeWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'ping') {
    warmUpVmz8Decoder();
    self.postMessage({ type: 'pong', jobId: msg.jobId } satisfies DecodeWorkerResponse);
    return;
  }
  if (msg.type === 'vgs_init') {
    const cbSet = parseVgsCodebooks(msg.codebookBlob, msg.numCodebooks, msg.vgsFlags);
    vgsAssetCache.set(msg.assetId, { cbSet, aabbExtent: msg.aabbExtent });
    self.postMessage({ type: 'pong', jobId: msg.jobId } satisfies DecodeWorkerResponse);
    return;
  }
  if (msg.type === 'abort') {
    const ctrl = activeControllers.get(msg.jobId);
    if (ctrl) {
      ctrl.abort();
      activeControllers.delete(msg.jobId);
    }
    return;
  }

  const controller = new AbortController();
  activeControllers.set(msg.jobId, controller);

  try {
    if (msg.type === 'vgs_range') {
      const cached = vgsAssetCache.get(msg.assetId);
      if (!cached) {
        throw new Error(`VGS1 codebooks not initialized for asset ${msg.assetId}`);
      }
      let buf: ArrayBuffer;
      let wireBytes = 0;
      if (msg.preloadedBuf) {
        buf = msg.preloadedBuf;
        wireBytes = 0;
        self.postMessage({ type: 'fetched', jobId: msg.jobId } satisfies DecodeWorkerResponse);
      } else {
        // Append deterministic `?r=start-end` so Chromium/WebKit/Firefox allocate an independent HTTP cache
        // entry per byte-range instead of acquiring an exclusive per-URL sparse cache lock (which otherwise
        // serializes all concurrent HTTP/2 Range streams 1-by-1 at 8-12x latency!), while STILL preserving
        // immutable browser disk caching on revisits/reloads!
        const sep = msg.url.includes('?') ? '&' : '?';
        const rangeUrl = `${msg.url}${sep}r=${msg.rangeStart}-${msg.rangeEnd}`;
        const resp = await fetch(rangeUrl, {
          headers: { Range: `bytes=${msg.rangeStart}-${msg.rangeEnd}` },
          signal: controller.signal,
        });
        if (!resp.ok && resp.status !== 206) {
          throw new Error(`HTTP ${resp.status} for Range ${msg.rangeStart}-${msg.rangeEnd}`);
        }
        buf = await resp.arrayBuffer();
        if (controller.signal.aborted) {
          throw new DOMException('Aborted', 'AbortError');
        }
        wireBytes = buf.byteLength;
        // Client-side network throttling simulation (matches server delayMs/kbps for fair static vs server benchmarking!)
        if ((msg.simDelayMs && msg.simDelayMs > 0) || (msg.simKbps && msg.simKbps > 0)) {
          const xferMs = msg.simKbps && msg.simKbps > 0 ? (wireBytes * 8) / msg.simKbps : 0;
          const waitMs = Math.max(0, (msg.simDelayMs || 0) + xferMs);
          if (waitMs > 0) {
            await new Promise<void>((resolve, reject) => {
              const t = setTimeout(resolve, waitMs);
              controller.signal.addEventListener(
                'abort',
                () => {
                  clearTimeout(t);
                  reject(new DOMException('Aborted', 'AbortError'));
                },
                { once: true }
              );
            });
          }
        }
        self.postMessage({ type: 'fetched', jobId: msg.jobId } satisfies DecodeWorkerResponse);
      }

      const src = new Uint8Array(buf);
      const wantCount = msg.wantPageIds.length;
      const byteOffsets = new Uint32Array(wantCount);
      const byteLengths = new Uint32Array(wantCount);
      let totalDecoded = 0;
      for (let i = 0; i < wantCount; i++) {
        byteOffsets[i] = totalDecoded;
        const decLen = msg.wantDecodedBytes[i];
        byteLengths[i] = decLen;
        totalDecoded += decLen;
      }

      const packedBuffer = new ArrayBuffer(totalDecoded);
      const { cbSet, aabbExtent } = cached;
      for (let i = 0; i < wantCount; i++) {
        const relOff = msg.wantRelOffsets[i];
        const streams = decodeVgs1PageStreams(src, relOff, cbSet);
        decodeVmz8FromVgsStreamsInto(
          streams.clHdr,
          msg.wantClusterCounts[i],
          byteLengths[i],
          cbSet.vgsFlags,
          aabbExtent,
          streams.cursors,
          streams.rb,
          packedBuffer,
          byteOffsets[i]
        );
      }

      const transfers: Transferable[] = [
        packedBuffer,
        msg.wantPageIds.buffer,
        byteOffsets.buffer,
        byteLengths.buffer,
      ];
      let gapPageIds: Uint32Array | undefined;
      let gapOffsets: Uint32Array | undefined;
      let gapLengths: Uint32Array | undefined;
      let gapBuffer: ArrayBuffer | undefined;
      if (msg.gapPageIds && msg.gapPageIds.length > 0 && msg.gapRelOffsets && msg.gapByteLengths) {
        const gc = msg.gapPageIds.length;
        let gTot = 0;
        for (let i = 0; i < gc; i++) gTot += msg.gapByteLengths[i];
        gapBuffer = new ArrayBuffer(gTot);
        const gapU8 = new Uint8Array(gapBuffer);
        gapPageIds = msg.gapPageIds;
        gapOffsets = new Uint32Array(gc);
        gapLengths = msg.gapByteLengths;
        let gPos = 0;
        for (let i = 0; i < gc; i++) {
          const ro = msg.gapRelOffsets[i];
          const gl = msg.gapByteLengths[i];
          gapOffsets[i] = gPos;
          gapU8.set(src.subarray(ro, ro + gl), gPos);
          gPos += gl;
        }
        transfers.push(gapBuffer, gapPageIds.buffer, gapOffsets.buffer, gapLengths.buffer);
      }

      const res: VgsRangeWorkerResult = {
        type: 'vgs_range_ok',
        jobId: msg.jobId,
        wireBytes,
        rawBytes: totalDecoded,
        pageIds: msg.wantPageIds,
        byteOffsets,
        byteLengths,
        packedBuffer,
        gapPageIds,
        gapOffsets,
        gapLengths,
        gapBuffer,
      };
      (self as unknown as Worker).postMessage(res, transfers);
      return;
    }

    const resp = await fetch(msg.url, { signal: controller.signal });
    if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

    const contentLenHeader = resp.headers.get('content-length');
    const rawGeomHeader = resp.headers.get('x-raw-geometry-bytes');
    const buf = await resp.arrayBuffer();
    if (controller.signal.aborted) {
      throw new DOMException('Aborted', 'AbortError');
    }
    // Signal main thread IMMEDIATELY that the HTTP connection is now free so the next wave can overlap
    // with synchronous off-thread meshlet decoding (~20-27 ms hidden per wave!)
    self.postMessage({ type: 'fetched', jobId: msg.jobId } satisfies DecodeWorkerResponse);

    const parsedWire = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : buf.byteLength;
    const wireBytes = Number.isFinite(parsedWire) ? parsedWire : buf.byteLength;

    if (msg.type === 'vzb5') {
      const parsedRaw = rawGeomHeader ? Number.parseInt(rawGeomHeader, 10) : buf.byteLength;
      const rawBytes = Number.isFinite(parsedRaw) ? parsedRaw : buf.byteLength;
      const dv = new DataView(buf);
      const magic = buf.byteLength >= 4 ? dv.getUint32(0, true) : 0;
      if (magic !== VZB5_MAGIC && magic !== VZB7_MAGIC && magic !== VZB8_MAGIC) {
        throw new Error('Invalid VZB5/VZB7/VZB8 batch magic');
      }
      const totalBytes = measureVzb5DecodedBytes(buf, 0);
      const packedBuffer = new ArrayBuffer(totalBytes);
      const { pageIds, byteOffsets, byteLengths } = decodeVzb5BatchInto(
        buf,
        msg.aabbExtent,
        packedBuffer,
        0,
        0,
        buf.byteLength
      );

      const res: Vzb5WorkerResult = {
        type: 'vzb5_ok',
        jobId: msg.jobId,
        wireBytes,
        rawBytes,
        pageIds,
        byteOffsets,
        byteLengths,
        packedBuffer,
      };
      (self as unknown as Worker).postMessage(res, [
        packedBuffer,
        pageIds.buffer,
        byteOffsets.buffer,
        byteLengths.buffer,
      ]);
      return;
    }

    // VGM7 / VGM2 global cross-asset SoA batch (or legacy VGMM per-asset batch): decode off-thread into ONE packedBuffer!
    const dv = new DataView(buf);
    const topMagic = buf.byteLength >= 8 ? dv.getUint32(0, true) : 0;
    if (topMagic === VGM2_MAGIC || topMagic === VGM7_MAGIC || topMagic === VGM8_MAGIC) {
      const dec = decodeVgm2BatchPacked(buf, msg.extents, wireBytes);
      const transfers: Transferable[] = [dec.packedBuffer];
      for (let g = 0; g < dec.groups.length; g++) {
        const gr = dec.groups[g];
        transfers.push(gr.pageIds.buffer, gr.byteOffsets.buffer, gr.byteLengths.buffer);
      }
      const res: VgmmWorkerResult = {
        type: 'vgmm_ok',
        jobId: msg.jobId,
        groups: dec.groups,
        packedBuffer: dec.packedBuffer,
      };
      (self as unknown as Worker).postMessage(res, transfers);
      return;
    }

    if (buf.byteLength < 8 || dv.getUint32(0, true) !== VGMM_MAGIC) {
      throw new Error('Invalid VGMM multi-asset batch response');
    }
    const groupCount = dv.getUint32(4, true);
    let off = 8;
    const parsed: Array<{
      assetId: string;
      subOff: number;
      subLen: number;
      rawGeomBytes: number;
    }> = [];
    let sumSubLen = 0;
    for (let g = 0; g < groupCount; g++) {
      const idLen = dv.getUint16(off, true);
      off += 4;
      const assetId = textDecoder.decode(new Uint8Array(buf, off, idLen));
      off += (idLen + 3) & ~3;
      const subLen = dv.getUint32(off, true);
      const rawGeomBytes = dv.getUint32(off + 4, true);
      off += 8;
      parsed.push({ assetId, subOff: off, subLen, rawGeomBytes });
      sumSubLen += subLen;
      off += (subLen + 3) & ~3;
    }

    // Pre-size ONE packedBuffer across all sub-batches -> zero intermediate allocations & zero memcpy!
    let totalPackedBytes = 0;
    const validParsed: Array<{
      assetId: string;
      subOff: number;
      subLen: number;
      rawGeomBytes: number;
      ext: Vec3;
      wireShare: number;
    }> = [];
    for (let g = 0; g < parsed.length; g++) {
      const p = parsed[g];
      const ext = msg.extents[p.assetId];
      if (!ext) continue;
      const subMagic = p.subLen >= 4 ? dv.getUint32(p.subOff, true) : 0;
      if (subMagic === VZB5_MAGIC || subMagic === VZB7_MAGIC || subMagic === VZB8_MAGIC) {
        totalPackedBytes += measureVzb5DecodedBytes(buf, p.subOff);
        const wireShare =
          sumSubLen > 0 ? Math.round((wireBytes * p.subLen) / sumSubLen) : wireBytes;
        validParsed.push({ ...p, ext, wireShare });
      }
    }

    const packedBuffer = new ArrayBuffer(totalPackedBytes);
    const groupsOut: VgmmWorkerGroupResult[] = new Array(validParsed.length);
    const transfers: Transferable[] = [packedBuffer];
    let writeOff = 0;

    for (let g = 0; g < validParsed.length; g++) {
      const vp = validParsed[g];
      const dec = decodeVzb5BatchInto(buf, vp.ext, packedBuffer, writeOff, vp.subOff, vp.subLen);
      writeOff = dec.nextWriteOffset;
      groupsOut[g] = {
        assetId: vp.assetId,
        wireShare: vp.wireShare,
        rawGeomBytes: vp.rawGeomBytes,
        pageIds: dec.pageIds,
        byteOffsets: dec.byteOffsets,
        byteLengths: dec.byteLengths,
      };
      transfers.push(dec.pageIds.buffer, dec.byteOffsets.buffer, dec.byteLengths.buffer);
    }

    const res: VgmmWorkerResult = {
      type: 'vgmm_ok',
      jobId: msg.jobId,
      groups: groupsOut,
      packedBuffer,
    };
    (self as unknown as Worker).postMessage(res, transfers);
  } catch (err: unknown) {
    const aborted =
      controller.signal.aborted ||
      (err as { name?: string })?.name === 'AbortError';
    const message = err instanceof Error ? err.message : String(err);
    self.postMessage({
      type: 'err',
      jobId: msg.jobId,
      aborted,
      message,
    } satisfies DecodeWorkerResponse);
  } finally {
    activeControllers.delete(msg.jobId);
  }
};
