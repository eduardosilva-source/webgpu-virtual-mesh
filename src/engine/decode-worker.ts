import type { Vec3 } from './math.ts';
import { decodeVzb5Batch, VZB5_MAGIC } from './meshlet-decoder.ts';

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
  | { type: 'pong'; jobId: number }
  | { type: 'err'; jobId: number; aborted: boolean; message: string };

const activeControllers = new Map<number, AbortController>();
const textDecoder = new TextDecoder();

self.onmessage = async (ev: MessageEvent<DecodeWorkerRequest>) => {
  const msg = ev.data;
  if (msg.type === 'ping') {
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

    const parsedWire = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : buf.byteLength;
    const wireBytes = Number.isFinite(parsedWire) ? parsedWire : buf.byteLength;

    if (msg.type === 'vzb5') {
      const parsedRaw = rawGeomHeader ? Number.parseInt(rawGeomHeader, 10) : buf.byteLength;
      const rawBytes = Number.isFinite(parsedRaw) ? parsedRaw : buf.byteLength;
      const dv = new DataView(buf);
      if (buf.byteLength < 4 || dv.getUint32(0, true) !== VZB5_MAGIC) {
        throw new Error('Invalid VZB5 batch magic');
      }
      const decoded = decodeVzb5Batch(buf, msg.aabbExtent);
      const count = decoded.length;
      const pageIds = new Uint32Array(count);
      const byteOffsets = new Uint32Array(count);
      const byteLengths = new Uint32Array(count);
      let totalBytes = 0;
      for (let i = 0; i < count; i++) {
        pageIds[i] = decoded[i].pageId;
        byteOffsets[i] = totalBytes;
        const len = decoded[i].payload.byteLength;
        byteLengths[i] = len;
        totalBytes += len;
      }
      const packedBuffer = new ArrayBuffer(totalBytes);
      const packedU8 = new Uint8Array(packedBuffer);
      for (let i = 0; i < count; i++) {
        packedU8.set(decoded[i].payload, byteOffsets[i]);
      }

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

    // VGMM multi-asset coalesced batch: parse all sub-batches & decode every VZB5 off-thread!
    const dv = new DataView(buf);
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

    const decodedGroups: Array<{
      assetId: string;
      wireShare: number;
      rawGeomBytes: number;
      pages: ReturnType<typeof decodeVzb5Batch>;
    }> = [];
    let totalPackedBytes = 0;

    for (let g = 0; g < parsed.length; g++) {
      const p = parsed[g];
      const ext = msg.extents[p.assetId];
      if (!ext) continue;
      const wireShare =
        sumSubLen > 0 ? Math.round((wireBytes * p.subLen) / sumSubLen) : wireBytes;
      if (p.subLen >= 4 && dv.getUint32(p.subOff, true) === VZB5_MAGIC) {
        const pages = decodeVzb5Batch(buf, ext, p.subOff, p.subLen);
        for (let i = 0; i < pages.length; i++) {
          totalPackedBytes += pages[i].payload.byteLength;
        }
        decodedGroups.push({
          assetId: p.assetId,
          wireShare,
          rawGeomBytes: p.rawGeomBytes,
          pages,
        });
      }
    }

    const packedBuffer = new ArrayBuffer(totalPackedBytes);
    const packedU8 = new Uint8Array(packedBuffer);
    const groupsOut: VgmmWorkerGroupResult[] = new Array(decodedGroups.length);
    const transfers: Transferable[] = [packedBuffer];
    let writeOff = 0;

    for (let g = 0; g < decodedGroups.length; g++) {
      const dg = decodedGroups[g];
      const cnt = dg.pages.length;
      const pageIds = new Uint32Array(cnt);
      const byteOffsets = new Uint32Array(cnt);
      const byteLengths = new Uint32Array(cnt);
      for (let i = 0; i < cnt; i++) {
        const pay = dg.pages[i].payload;
        pageIds[i] = dg.pages[i].pageId;
        byteOffsets[i] = writeOff;
        byteLengths[i] = pay.byteLength;
        packedU8.set(pay, writeOff);
        writeOff += pay.byteLength;
      }
      groupsOut[g] = {
        assetId: dg.assetId,
        wireShare: dg.wireShare,
        rawGeomBytes: dg.rawGeomBytes,
        pageIds,
        byteOffsets,
        byteLengths,
      };
      transfers.push(pageIds.buffer, byteOffsets.buffer, byteLengths.buffer);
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
