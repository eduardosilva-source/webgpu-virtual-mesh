import { getSharedDecodePool } from './decode-pool.ts';
import type { Vec3 } from './math.ts';
import {
  decodeVgm2BatchPacked,
  decodeVzb5Batch,
  VGM2_MAGIC,
  VGM7_MAGIC,
  VGM8_MAGIC,
  VZB5_MAGIC,
  VZB7_MAGIC,
  VZB8_MAGIC,
} from './meshlet-decoder.ts';
import type { NetworkSimulationConfig, StreamingManager, TransportMode } from './streaming-manager.ts';

const VGMM_MAGIC = 0x4d4d4756; // "VGMM" multi-asset coalesced batch

interface CoordinatedMember {
  assetId: string;
  streaming: StreamingManager;
}

interface ActiveGlobalBatch {
  id: number;
  items: Array<{ member: CoordinatedMember; pageIds: number[] }>;
  controller: AbortController;
  startedAt: number;
  estEndAt: number;
  rawBytes: number;
  pageCount: number;
  networkActive: boolean;
}

/**
 * Global Cross-Asset Priority Streaming Coordinator:
 * Solves HTTP/1.1 6-connection head-of-line starvation across multi-asset virtualized scenes.
 * Instead of 12 assets independently firing 72 uncoordinated fetches in array order (blocking hero statues
 * behind distant boulders for 700+ ms), this coordinator merges ALL missing demanded pages across ALL assets
 * into ONE global screen-space pixel-error priority queue and packs multi-asset waves into <= 6 concurrent
 * HTTP requests to `/api/batch`!
 */
export class MultiAssetStreamCoordinator {
  private members = new Map<string, CoordinatedMember>();
  private memberList: CoordinatedMember[] = [];
  private activeBatches = new Map<number, ActiveGlobalBatch>();
  private activeNetBatches = 0;
  private completedWaveBatches = 0;
  private fastLinkDetected = false;
  private estRawBytesPerMs = 2000;
  private availTimesScratch = new Float64Array(16);
  private nextBatchId = 1;
  private pumpScheduled = false;
  private destroyed = false;
  // Zero-GC reusable unboxed Float64Array sort buffers (53-bit exact int keys -> 0 objects, 0 BigInt allocs!)
  private tier0Keys = new Float64Array(4096);
  private tier1Keys = new Float64Array(16384);
  private batchEntryMap: Array<{ member: CoordinatedMember; pageIds: number[] } | null> = [];
  private batchActiveMembers: number[] = [];

  maxConcurrentBatches = 6;
  pilotBatchPages = 16;
  maxPagesPerBatch = 88;
  bulkMaxPagesPerBatch = 128;
  fastLinkMaxPagesPerBatch = 52;
  private lastNetSimKey = '0:0';
  transportMode: TransportMode = 'coalesced';
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };

  register(assetId: string, streaming: StreamingManager): void {
    const member: CoordinatedMember = { assetId, streaming };
    this.members.set(assetId, member);
    // Keep memberList sorted alphabetically by assetId so dense memberIdx matches assetId ordering!
    this.memberList = Array.from(this.members.values()).sort((a, b) =>
      a.assetId < b.assetId ? -1 : a.assetId > b.assetId ? 1 : 0
    );
    this.batchEntryMap = new Array(this.memberList.length).fill(null);
    streaming.setExternalCoordinator(() => this.schedulePump());
  }

  clear(): void {
    this.abortAll();
    this.members.clear();
    this.memberList.length = 0;
    this.batchEntryMap.length = 0;
  }

  private releaseNetworkSlot(batch: ActiveGlobalBatch): void {
    if (batch.networkActive) {
      batch.networkActive = false;
      this.activeNetBatches = Math.max(0, this.activeNetBatches - 1);
    }
  }

  abortAll(): void {
    for (const b of this.activeBatches.values()) {
      this.releaseNetworkSlot(b);
      b.controller.abort();
      for (const it of b.items) {
        it.member.streaming.clearExternalInFlight(it.pageIds);
      }
    }
    this.activeBatches.clear();
    this.activeNetBatches = 0;
    this.completedWaveBatches = 0;
  }

  /**
   * Cancel any in-flight global batch where ZERO pages across all assets are still demanded.
   */
  pruneStaleBatches(): void {
    if (this.activeBatches.size === 0) return;
    for (const batch of this.activeBatches.values()) {
      let anyWanted = false;
      for (const it of batch.items) {
        if (it.member.streaming.hasAnyDemanded(it.pageIds)) {
          anyWanted = true;
          break;
        }
      }
      if (!anyWanted) {
        this.releaseNetworkSlot(batch);
        batch.controller.abort();
        this.activeBatches.delete(batch.id);
        for (const it of batch.items) {
          it.member.streaming.clearExternalInFlight(it.pageIds, true);
        }
      }
    }
  }

  schedulePump(): void {
    if (this.destroyed || this.pumpScheduled) return;
    this.pumpScheduled = true;
    // Coalesce all 12 asset feedback microtasks arriving in the same frame into ONE global priority sort!
    queueMicrotask(() => {
      this.pumpScheduled = false;
      if (!this.destroyed) {
        this.pruneStaleBatches();
        this.pump();
      }
    });
  }

  private computeWaterFillTargetBytes(
    now: number,
    remBytes: number,
    rttMs: number,
    rateBPerMs: number
  ): number {
    const nSlots = this.maxConcurrentBatches;
    const avail = this.availTimesScratch;
    let count = 0;
    const freeSlots = Math.max(1, nSlots - this.activeNetBatches);
    for (let i = 0; i < freeSlots && count < nSlots; i++) {
      avail[count++] = now;
    }
    for (const b of this.activeBatches.values()) {
      if (b.networkActive && count < nSlots) {
        const liveEnd = b.startedAt + rttMs + b.rawBytes / rateBPerMs;
        avail[count++] = liveEnd > now + 12 ? liveEnd : now + 12;
      }
    }
    if (count <= 1) return remBytes;
    // Small insertion sort (n <= 6)
    for (let i = 1; i < count; i++) {
      const v = avail[i];
      let j = i - 1;
      while (j >= 0 && avail[j] > v) {
        avail[j + 1] = avail[j];
        j--;
      }
      avail[j + 1] = v;
    }
    const workMs = remBytes / rateBPerMs;
    let sumReady = 0;
    let bestT = now + rttMs + workMs;
    for (let m = 1; m <= count; m++) {
      sumReady += avail[m - 1] + rttMs;
      const tStar = (workMs + sumReady) / m;
      if (m === count || tStar <= avail[m] + rttMs) {
        bestT = tStar;
        break;
      }
    }
    const allocMs = bestT - now - rttMs;
    return allocMs > 0 ? Math.ceil(allocMs * rateBPerMs) : 0;
  }

  private pump(): void {
    if (this.destroyed) return;
    const simKey = `${this.netSim.delayMs}:${this.netSim.kbps}`;
    if (simKey !== this.lastNetSimKey) {
      this.lastNetSimKey = simKey;
      this.fastLinkDetected = false;
      this.estRawBytesPerMs = 2000;
    }
    const maxNetPipe = this.maxConcurrentBatches + 2;
    const maxTotalActive = this.maxConcurrentBatches + 6;
    if (this.activeNetBatches >= maxNetPipe || this.activeBatches.size >= maxTotalActive) return;

    // Fast-exit BEFORE collecting/sorting when all 6 primary HTTP slots are full and pipelining isn't eligible!
    const mList = this.memberList;
    const mCount = mList.length;
    if (mCount === 0) return;
    let totalDemandHint = 0;
    for (let mi = 0; mi < mCount; mi++) {
      totalDemandHint += mList[mi].streaming.getPendingDemandHint();
    }
    if (totalDemandHint === 0) return;
    if (
      this.activeNetBatches >= this.maxConcurrentBatches &&
      (this.transportMode === 'range' ||
        (!this.fastLinkDetected && (this.completedWaveBatches < 2 || totalDemandHint <= 160)) ||
        (this.fastLinkDetected && totalDemandHint <= 48))
    ) {
      return;
    }

    // Ensure reusable zero-GC Float64Array scratch capacities
    if (this.tier0Keys.length < totalDemandHint) {
      this.tier0Keys = new Float64Array(Math.max(totalDemandHint * 2, 4096));
    }
    if (this.tier1Keys.length < totalDemandHint) {
      this.tier1Keys = new Float64Array(Math.max(totalDemandHint * 2, 16384));
    }
    const t0Keys = this.tier0Keys;
    const t1Keys = this.tier1Keys;
    let t0Count = 0;
    let t1Count = 0;
    let remBytes = 0;

    for (let mi = 0; mi < mCount; mi++) {
      const r = mList[mi].streaming.collectPendingPacked(mi, t0Keys, t0Count, t1Keys, t1Count);
      t0Count = r.t0;
      t1Count = r.t1;
      remBytes += r.remBytes;
    }
    const totalCands = t0Count + t1Count;
    if (totalCands === 0) return;

    // Coalesce tiny fine-detail trickles (< 8 pages) ONLY when >= 4 sockets are busy on high-RTT links:
    // avoids burning 38ms 4G RTTs mid-wave while NEVER stranding a tail trickle behind 1 slow socket!
    if (
      this.transportMode !== 'range' &&
      !this.fastLinkDetected &&
      this.activeNetBatches >= 4 &&
      totalCands < 8 &&
      t0Count === 0
    ) {
      return;
    }

    // Native V8 C++ uint64 sort: zero JS comparator calls, zero object allocs, zero string comparisons!
    //   1. Tier 0 (coarse lod >= 3) strictly top-down by (lod desc, prio desc, pageId asc)
    //   2. Tier 1 (fine subtree-coherent lod <= 2) by (subtreePrio desc, assetId asc, subtreeId asc, lod desc, prio desc, pageId asc)
    if (t0Count > 1) t0Keys.subarray(0, t0Count).sort();
    if (t1Count > 1) t1Keys.subarray(0, t1Count).sort();

    let cursor = 0;
    const entryMap = this.batchEntryMap;
    const activeMembers = this.batchActiveMembers;
    const hasCoarse = t0Count >= 8;
    while (
      this.activeNetBatches <
        (this.transportMode !== 'range' &&
        ((this.fastLinkDetected && totalCands - cursor > 48) ||
          (!this.fastLinkDetected && this.completedWaveBatches >= 2 && totalCands - cursor > 160))
          ? maxNetPipe
          : this.maxConcurrentBatches) &&
      this.activeBatches.size < maxTotalActive &&
      cursor < totalCands
    ) {
      if (this.transportMode === 'range') {
        let mIdx: number;
        let pid: number;
        if (cursor < t0Count) {
          const k = t0Keys[cursor++];
          const lo24 = k - Math.floor(k * (1 / 16777216)) * 16777216;
          mIdx = lo24 & 255;
          pid = (lo24 >>> 8) & 0xffff;
        } else {
          const k = t1Keys[cursor++ - t0Count];
          const hi20 = Math.floor(k * (1 / 8589934592));
          mIdx = hi20 & 63;
          pid = (k - hi20 * 8589934592) & 0xffff;
        }
        mList[mIdx].streaming.dispatchExternalRangeSingle(pid);
        if (cursor >= this.maxConcurrentBatches) break;
        continue;
      }

      const rem = totalCands - cursor;
      if (this.activeBatches.size === 0) {
        this.completedWaveBatches = 0;
      }
      // Send a single 16-page coarse silhouette/Hi-Z pilot ONLY when coarse pages (lod >= 3) are missing;
      // on warm teleports where the coarse pyramid is already resident, balance ALL 6 sockets evenly on Wave 1!
      const isPilot =
        hasCoarse &&
        this.activeBatches.size === 0 &&
        rem > 64;

      const limit = isPilot
        ? this.pilotBatchPages
        : this.fastLinkDetected
        ? rem > 360
          ? 52
          : 40
        : this.completedWaveBatches === 0
        ? rem > 900
          ? 112
          : 76
        : rem > 800
        ? this.bulkMaxPagesPerBatch
        : rem > 360
        ? this.maxPagesPerBatch
        : 64;

      // Exact water-filling over all 6 sockets' estimated completion times (reduces to remBytes/freeSlots on
      // fresh parallel wave launches and eliminates Zeno/Wave-6 tiny tails when sockets reopen staggered!)
      const now = performance.now();
      const rttMs = this.fastLinkDetected ? 4 : 40;
      const rateBPerMs = this.fastLinkDetected ? Math.max(this.estRawBytesPerMs, 24000) : this.estRawBytesPerMs;
      const minBatchBytes = this.fastLinkDetected ? 96 * 1024 : 160 * 1024;
      const minBatchPages = this.fastLinkDetected ? 10 : 16;
      const wfBytes = !isPilot
        ? this.computeWaterFillTargetBytes(now, remBytes, rttMs, rateBPerMs)
        : 0x7fffffff;
      const targetBytes = !isPilot ? Math.max(minBatchBytes, wfBytes) : 0x7fffffff;

      activeMembers.length = 0;
      let count = 0;
      let batchBytes = 0;
      while (count < limit && cursor < totalCands) {
        let mIdx: number;
        let pid: number;
        if (cursor < t0Count) {
          const k = t0Keys[cursor];
          const lo24 = k - Math.floor(k * (1 / 16777216)) * 16777216;
          mIdx = lo24 & 255;
          pid = (lo24 >>> 8) & 0xffff;
        } else {
          const k = t1Keys[cursor - t0Count];
          const hi20 = Math.floor(k * (1 / 8589934592));
          mIdx = hi20 & 63;
          pid = (k - hi20 * 8589934592) & 0xffff;
        }
        const member = mList[mIdx];
        const pBytes = member.streaming.pageByteSizeArr[pid];
        if (count >= minBatchPages && batchBytes + pBytes > targetBytes) {
          break;
        }
        cursor++;
        batchBytes += pBytes;
        remBytes -= pBytes;
        let entry = entryMap[mIdx];
        if (entry === null) {
          entry = { member, pageIds: [] };
          entryMap[mIdx] = entry;
          activeMembers.push(mIdx);
        }
        entry.pageIds.push(pid);
        count++;
      }

      const items: Array<{ member: CoordinatedMember; pageIds: number[] }> = [];
      for (let i = 0; i < activeMembers.length; i++) {
        const mIdx = activeMembers[i];
        const it = entryMap[mIdx]!;
        entryMap[mIdx] = null;
        it.member.streaming.markExternalInFlight(it.pageIds);
        items.push(it);
      }
      activeMembers.length = 0;
      this.dispatchMultiBatch(items, batchBytes, now + rttMs + batchBytes / rateBPerMs);
    }
  }

  private buildSimQuery(): string {
    const parts: string[] = [];
    if (this.netSim.delayMs > 0) parts.push(`delayMs=${Math.round(this.netSim.delayMs)}`);
    if (this.netSim.kbps > 0) parts.push(`kbps=${Math.round(this.netSim.kbps)}`);
    return parts.join('&');
  }

  private async dispatchMultiBatch(
    items: Array<{ member: CoordinatedMember; pageIds: number[] }>,
    rawBytes: number,
    estEndAt: number
  ): Promise<void> {
    const batchId = this.nextBatchId++;
    const controller = new AbortController();
    let pageCount = 0;
    for (let i = 0; i < items.length; i++) pageCount += items[i].pageIds.length;
    const batch: ActiveGlobalBatch = {
      id: batchId,
      items,
      controller,
      startedAt: performance.now(),
      estEndAt,
      rawBytes,
      pageCount,
      networkActive: true,
    };
    this.activeBatches.set(batchId, batch);
    this.activeNetBatches++;

    const q = items
      .map((it) => `${encodeURIComponent(it.member.assetId)}:${it.pageIds.join(',')}`)
      .join(';');
    const sim = this.buildSimQuery();
    const url = `/api/batch?q=${q}&v=6${sim ? '&' + sim : ''}`;

    try {
      const decodePool = getSharedDecodePool();
      if (decodePool.available) {
        const extents: Record<string, Vec3> = {};
        for (let i = 0; i < items.length; i++) {
          const id = items[i].member.assetId;
          extents[id] = items[i].member.streaming.meta.header.aabbExtent;
        }
        const groups = await decodePool.fetchAndDecodeVgmm(
          url,
          extents,
          controller.signal,
          () => {
            const fetchDurMs = performance.now() - batch.startedAt;
            if (batch.pageCount >= 10 && fetchDurMs < 24 + batch.pageCount * 0.35) {
              this.fastLinkDetected = true;
            } else if (fetchDurMs > 34 + batch.pageCount * 0.65) {
              this.fastLinkDetected = false;
            }
            const rttEst = this.fastLinkDetected ? 4 : 40;
            if (batch.rawBytes >= 64 * 1024 && fetchDurMs > rttEst + 4) {
              const sample = Math.max(400, Math.min(500000, batch.rawBytes / (fetchDurMs - rttEst)));
              const alpha = this.completedWaveBatches < 4 ? 0.5 : 0.35;
              this.estRawBytesPerMs = this.estRawBytesPerMs * (1 - alpha) + sample * alpha;
            }
            this.completedWaveBatches++;
            this.releaseNetworkSlot(batch);
            if (!this.destroyed) {
              this.pump();
            }
          },
          batch.pageCount
        );
        if (this.destroyed || controller.signal.aborted) return;
        for (let i = 0; i < groups.length; i++) {
          const gr = groups[i];
          const member = this.members.get(gr.assetId);
          if (!member) continue;
          member.streaming.onExternalBatchDecoded(gr.pages, gr.wireShare, gr.rawGeomBytes);
        }
        return;
      }

      const resp = await fetch(url, { signal: controller.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const contentLenHeader = resp.headers.get('content-length');
      const buf = await resp.arrayBuffer();
      if (this.destroyed || controller.signal.aborted) return;

      const totalWire = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : buf.byteLength;
      const wireBytesTotal = Number.isFinite(totalWire) ? totalWire : buf.byteLength;

      const dv = new DataView(buf);
      const topMagic = buf.byteLength >= 8 ? dv.getUint32(0, true) : 0;
      if (topMagic === VGM2_MAGIC || topMagic === VGM7_MAGIC || topMagic === VGM8_MAGIC) {
        const extents: Record<string, Vec3> = {};
        for (let i = 0; i < items.length; i++) {
          const id = items[i].member.assetId;
          extents[id] = items[i].member.streaming.meta.header.aabbExtent;
        }
        const dec = decodeVgm2BatchPacked(buf, extents, wireBytesTotal);
        for (let i = 0; i < dec.groups.length; i++) {
          const gr = dec.groups[i];
          const member = this.members.get(gr.assetId);
          if (!member) continue;
          const cnt = gr.pageIds.length;
          const pages = new Array(cnt);
          for (let j = 0; j < cnt; j++) {
            pages[j] = {
              pageId: gr.pageIds[j],
              payload: new Uint8Array(dec.packedBuffer, gr.byteOffsets[j], gr.byteLengths[j]),
            };
          }
          member.streaming.onExternalBatchDecoded(pages, gr.wireShare, gr.rawGeomBytes);
        }
        return;
      }

      if (buf.byteLength < 8 || dv.getUint32(0, true) !== VGMM_MAGIC) {
        throw new Error('Invalid VGMM multi-asset batch response');
      }
      const groupCount = dv.getUint32(4, true);
      const td = new TextDecoder();

      // First pass: parse group slices & total sub-payload length for exact proportional wire attribution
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
        const assetId = td.decode(new Uint8Array(buf, off, idLen));
        off += (idLen + 3) & ~3;
        const subLen = dv.getUint32(off, true);
        const rawGeomBytes = dv.getUint32(off + 4, true);
        off += 8;
        parsed.push({ assetId, subOff: off, subLen, rawGeomBytes });
        sumSubLen += subLen;
        off += (subLen + 3) & ~3;
      }

      for (const p of parsed) {
        const member = this.members.get(p.assetId);
        if (!member) continue;
        const wireShare =
          sumSubLen > 0 ? Math.round((wireBytesTotal * p.subLen) / sumSubLen) : wireBytesTotal;
        const subMagic = p.subLen >= 4 ? dv.getUint32(p.subOff, true) : 0;
        if (subMagic === VZB5_MAGIC || subMagic === VZB7_MAGIC || subMagic === VZB8_MAGIC) {
          const decoded = decodeVzb5Batch(
            buf,
            member.streaming.meta.header.aabbExtent,
            p.subOff,
            p.subLen
          );
          member.streaming.onExternalBatchDecoded(decoded, wireShare, p.rawGeomBytes);
        }
      }
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[multi-stream] Batch fetch error:', err);
      }
    } finally {
      this.releaseNetworkSlot(batch);
      // Only clear inFlightPages if this batch is still active (prevents an aborted batch from
      // wiping a newer batch's inFlightPages markers and triggering duplicate re-fetches!).
      if (this.activeBatches.delete(batchId)) {
        for (const it of items) {
          it.member.streaming.clearExternalInFlight(it.pageIds);
        }
      }
      if (!this.destroyed) {
        this.pump();
      }
    }
  }

  destroy(): void {
    this.destroyed = true;
    this.abortAll();
    this.members.clear();
  }
}
