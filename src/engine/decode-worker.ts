import type { Vec3 } from './math.ts';
import {
  decodeVgm2BatchPacked,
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
      type: 'abort';
      jobId: number;
    }
  | {
      type: 'ping';
      jobId: number;
    };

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
  | { type: 'fetched'; jobId: number }
  | { type: 'pong'; jobId: number }
  | { type: 'err'; jobId: number; aborted: boolean; message: string };

const activeControllers = new Map<number, AbortController>();
const textDecoder = new TextDecoder();

self.onmessage = async (ev: MessageEvent<DecodeWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'ping') {
    warmUpVmz8Decoder();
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
