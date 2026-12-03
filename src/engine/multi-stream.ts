import { getSharedDecodePool } from './decode-pool.ts';
import type { Vec3 } from './math.ts';
import { decodeVgm2BatchPacked, decodeVzb5Batch, VGM2_MAGIC, VZB5_MAGIC } from './meshlet-decoder.ts';
import type { NetworkSimulationConfig, StreamingManager, TransportMode } from './streaming-manager.ts';

const VGMM_MAGIC = 0x4d4d4756; // "VGMM" multi-asset coalesced batch

interface CoordinatedMember {
  assetId: string;
  streaming: StreamingManager;
}

interface GlobalCandidate {
  member: CoordinatedMember;
  pageId: number;
  lod: number;
  prio: number;
  subtreeId: number;
  subtreePrio: number;
  tier: number; // 0 = coarse (lod >= 3), 1 = fine/medium subtree-coherent (lod <= 2)
}

interface ActiveGlobalBatch {
  id: number;
  items: Array<{ member: CoordinatedMember; pageIds: number[] }>;
  controller: AbortController;
  startedAt: number;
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
  private activeBatches = new Map<number, ActiveGlobalBatch>();
  private activeNetBatches = 0;
  private completedWaveBatches = 0;
  private fastLinkDetected = false;
  private nextBatchId = 1;
  private pumpScheduled = false;
  private destroyed = false;

  maxConcurrentBatches = 6;
  pilotBatchPages = 14;
  rampBatchPages = 28;
  ramp2BatchPages = 48;
  maxPagesPerBatch = 72;
  bulkMaxPagesPerBatch = 144;
  transportMode: TransportMode = 'coalesced';
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };

  register(assetId: string, streaming: StreamingManager): void {
    const member: CoordinatedMember = { assetId, streaming };
    this.members.set(assetId, member);
    streaming.setExternalCoordinator(() => this.schedulePump());
  }

  clear(): void {
    this.abortAll();
    this.members.clear();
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
    this.fastLinkDetected = false;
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

  private pump(): void {
    if (this.destroyed) return;
    const maxTotalActive = this.maxConcurrentBatches + 6;
    if (this.activeNetBatches >= this.maxConcurrentBatches + 2 || this.activeBatches.size >= maxTotalActive) return;

    // In explicit HTTP Range mode, delegate single-page Range requests directly in global priority order
    const allCands: GlobalCandidate[] = [];
    for (const member of this.members.values()) {
      const cands = member.streaming.collectPendingCandidates();
      for (let i = 0; i < cands.length; i++) {
        const c = cands[i];
        const tier = c.lod >= 3 ? 0 : 1;
        allCands.push({
          member,
          pageId: c.pageId,
          lod: c.lod,
          prio: c.prio,
          subtreeId: c.subtreeId,
          subtreePrio: c.subtreePrio,
          tier,
        });
      }
    }
    if (allCands.length === 0) return;

    // Global Priority Order:
    //   1. Coarse ancestor tier (lod >= 3) across ALL assets first (instant zero-pop rough-in & Hi-Z!)
    //   2. Subtree-coherent fine/medium detail (lod <= 2) sorted by highest foreground hero subtree error:
    //      completes ghost-bypassed hero patches in early waves -> huge PSNR@120/300ms + tighter zstd compression!
    allCands.sort((a, b) => {
      if (a.tier !== b.tier) return a.tier - b.tier;
      if (a.tier === 0) {
        if (b.lod !== a.lod) return b.lod - a.lod;
        if (b.prio !== a.prio) return b.prio - a.prio;
        return a.pageId - b.pageId;
      }
      if (b.subtreePrio !== a.subtreePrio) return b.subtreePrio - a.subtreePrio;
      if (a.member !== b.member) return a.member.assetId < b.member.assetId ? -1 : 1;
      if (a.subtreeId !== b.subtreeId) return a.subtreeId - b.subtreeId;
      if (b.lod !== a.lod) return b.lod - a.lod;
      if (b.prio !== a.prio) return b.prio - a.prio;
      return a.pageId - b.pageId;
    });

    // Coalesce tiny fine-detail trickles (< 8 pages) while HTTP requests are already in flight:
    // avoids burning 38ms 4G RTTs and poor 1-page zstd ratios; flushes immediately on completion!
    if (
      this.transportMode !== 'range' &&
      this.activeNetBatches > 0 &&
      allCands.length < 8 &&
      allCands[0].tier > 0
    ) {
      return;
    }

    // Pre-sum remaining encoded byte size for byte-balanced parallel 4G wave scheduling:
    // eliminates uneven straggler tail batches across the 6 HTTP connections while preserving >= 360 KB
    // per non-pilot batch for full cross-asset zstd l=3 SoA compression!
    let remBytes = 0;
    for (let i = 0; i < allCands.length; i++) {
      const c = allCands[i];
      remBytes += c.member.streaming.meta.pages[c.pageId].byteSize;
    }

    let cursor = 0;
    const initialFreeSlots = Math.max(1, this.maxConcurrentBatches - this.activeNetBatches);
    while (
      this.activeNetBatches <
        (this.transportMode !== 'range' &&
        this.completedWaveBatches >= 2 &&
        allCands.length - cursor > 160
          ? this.maxConcurrentBatches + 2
          : this.maxConcurrentBatches) &&
      this.activeBatches.size < maxTotalActive &&
      cursor < allCands.length
    ) {
      if (this.transportMode === 'range') {
        const c = allCands[cursor++];
        c.member.streaming.dispatchExternalRangeSingle(c.pageId);
        // Track lightweight slot via member's own in-flight count
        if (cursor >= this.maxConcurrentBatches) break;
        continue;
      }

      const rem = allCands.length - cursor;
      if (this.activeBatches.size === 0) {
        this.completedWaveBatches = 0;
      }
      const isPilot =
        this.activeBatches.size === 0 &&
        rem > this.pilotBatchPages &&
        allCands[cursor].tier <= 1;
      const isRamp =
        !this.fastLinkDetected &&
        this.activeBatches.size === 1 &&
        rem > this.rampBatchPages &&
        allCands[cursor].tier <= 1;
      const isRamp2 =
        !this.fastLinkDetected &&
        this.activeBatches.size === 2 &&
        this.completedWaveBatches === 0 &&
        rem > this.ramp2BatchPages &&
        allCands[cursor].tier <= 1;
      // Progressive slow-start on Wave 1 (14 -> 28 -> 48 -> 72) for instant early pop-in PSNR & Hi-Z refinement,
      // then ramp to 144-page bulk SoA batches on deep Wave 2+ queues (or immediately on fast low-RTT links!),
      // while exact N-way byte-balance eliminates straggler tail waves across all 6 parallel connections!
      const bulkCap =
        (this.fastLinkDetected && rem > 160) || (this.completedWaveBatches >= 2 && rem > 360)
          ? this.bulkMaxPagesPerBatch
          : this.maxPagesPerBatch;
      const limit = isPilot
        ? this.pilotBatchPages
        : isRamp
        ? this.rampBatchPages
        : isRamp2
        ? this.ramp2BatchPages
        : bulkCap;

      // Exact N-way byte-balanced parallel scheduling: divides remaining bytes by remaining open slots (6..1)
      // on parallel waves so 100% of the tail finishes in 1 single RTT wave instead of leaving (5/6)^6 behind!
      const useByteBalance = !isPilot && !isRamp && !isRamp2;
      const remSlots = Math.max(1, this.maxConcurrentBatches - this.activeNetBatches);
      const divisor = initialFreeSlots >= 2 && this.activeNetBatches < this.maxConcurrentBatches
        ? remSlots
        : this.maxConcurrentBatches;
      const targetBytes = useByteBalance
        ? Math.max(360 * 1024, Math.ceil(remBytes / divisor))
        : 0x7fffffff;

      const byAsset = new Map<string, { member: CoordinatedMember; pageIds: number[] }>();
      let count = 0;
      let batchBytes = 0;
      while (count < limit && cursor < allCands.length) {
        const c = allCands[cursor];
        const pBytes = c.member.streaming.meta.pages[c.pageId].byteSize;
        if (count >= 24 && batchBytes + pBytes > targetBytes) {
          break;
        }
        cursor++;
        batchBytes += pBytes;
        remBytes -= pBytes;
        let entry = byAsset.get(c.member.assetId);
        if (!entry) {
          entry = { member: c.member, pageIds: [] };
          byAsset.set(c.member.assetId, entry);
        }
        entry.pageIds.push(c.pageId);
        count++;
      }

      const items = Array.from(byAsset.values());
      for (const it of items) {
        it.member.streaming.markExternalInFlight(it.pageIds);
      }
      this.dispatchMultiBatch(items);
    }
  }

  private buildSimQuery(): string {
    const parts: string[] = [];
    if (this.netSim.delayMs > 0) parts.push(`delayMs=${Math.round(this.netSim.delayMs)}`);
    if (this.netSim.kbps > 0) parts.push(`kbps=${Math.round(this.netSim.kbps)}`);
    return parts.join('&');
  }

  private async dispatchMultiBatch(
    items: Array<{ member: CoordinatedMember; pageIds: number[] }>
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
        const groups = await decodePool.fetchAndDecodeVgmm(url, extents, controller.signal, () => {
          const fetchDurMs = performance.now() - batch.startedAt;
          if (batch.pageCount >= 10 && fetchDurMs < 24) {
            this.fastLinkDetected = true;
          } else if (fetchDurMs > 55) {
            this.fastLinkDetected = false;
          }
          this.completedWaveBatches++;
          this.releaseNetworkSlot(batch);
          if (!this.destroyed) {
            this.pump();
          }
        });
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
      if (buf.byteLength >= 8 && dv.getUint32(0, true) === VGM2_MAGIC) {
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
        if (p.subLen >= 4 && dv.getUint32(p.subOff, true) === VZB5_MAGIC) {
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
