import type { IPagePool, PoolUploadStats } from './gpu-pool.ts';
import { getSharedDecodePool } from './decode-pool.ts';
import {
  decodeVmz5SinglePage,
  decodeVzb5Batch,
  VZB5_MAGIC,
} from './meshlet-decoder.ts';
import type { VgmMetadata } from './vgm-format.ts';

export type TransportMode = 'coalesced' | 'range';

export interface NetworkSimulationConfig {
  delayMs: number;
  kbps: number;
}

export interface StreamingStats {
  totalNetworkBytes: number;
  totalWireBytes: number;
  pagesStreamed: number;
  droppedPages: number;
  batchesCompleted: number;
  batchesAborted: number;
  inFlightPages: number;
  queuedPages: number;
  pendingInstallPages: number;
  isConverged: boolean;
  lastUploadStats: PoolUploadStats;
}

interface ActiveBatch {
  id: number;
  pageIds: number[];
  controller: AbortController;
  startedAt: number;
}

/**
 * Per-group watertight streaming manager:
 * Resolves ONLY the 1-2 ancestor groups directly above each visible missing group
 * (zero off-screen sibling flooding!), fetches coalesced or HTTP byte-range pages,
 * and installs in strict topological order.
 */
export class StreamingManager {
  readonly meta: VgmMetadata;
  readonly pool: IPagePool;

  transportMode: TransportMode = 'coalesced';
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };
  maxConcurrentBatches = 6;
  maxPagesPerBatch = 72;
  maxInstallsPerFrame = 256;

  private inFlightPages = new Set<number>();
  private activeBatches = new Map<number, ActiveBatch>();
  private nextBatchId = 1;

  // Page-level demand derived strictly from visible missing groups + their narrow 1-2 ancestor cones!
  private pageDemandPriorities = new Map<number, number>();
  private lastKnownPriorities: Uint32Array;
  private readyToInstall = new Map<number, Uint8Array>();
  private readyDeferCounts = new Map<number, number>();
  private protectedAncestors = new Set<number>();

  // Zero-GC flat-array scratch buffers for main-thread onGpuFeedback() (replaces per-frame Map hashing!)
  private visitedGroupPrio: Uint32Array;
  private visitedGroupList: number[] = [];
  private rawPageDemandArr: Uint32Array;
  private rawPageDemandList: number[] = [];
  private newMissingScratch: Array<{ pageId: number; lod: number; prio: number }> = [];

  private totalNetworkBytes = 0;
  private totalWireBytes = 0;
  private pagesStreamed = 0;
  private droppedPages = 0;
  private batchesCompleted = 0;
  private batchesAborted = 0;
  private lastUploadStats: PoolUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
  private lastDemandCount = 0;
  private lastFeedbackFrame = 0;
  private lastInstallFrame = -100;
  private externalCoordinatorWake: (() => void) | null = null;
  private destroyed = false;

  constructor(meta: VgmMetadata, pool: IPagePool) {
    this.meta = meta;
    this.pool = pool;
    this.totalNetworkBytes = meta.initialBytesDownloaded;
    this.totalWireBytes = meta.initialWireBytes;
    this.lastKnownPriorities = new Uint32Array(meta.header.totalPages);
    this.visitedGroupPrio = new Uint32Array(meta.header.totalGroups);
    this.rawPageDemandArr = new Uint32Array(meta.header.totalPages);
    if ('committedBlocksProvider' in pool && 'pageBlocks' in pool) {
      const p = pool as unknown as {
        pageBlocks: Uint16Array;
        committedBlocksProvider: (() => number) | null;
        inFlightReadyBlocksProvider: (() => number) | null;
      };
      const pb = p.pageBlocks;
      p.inFlightReadyBlocksProvider = () => {
        let blocks = 0;
        for (const pid of this.inFlightPages) blocks += pb[pid];
        for (const pid of this.readyToInstall.keys()) {
          if (!this.inFlightPages.has(pid)) blocks += pb[pid];
        }
        return blocks;
      };
      p.committedBlocksProvider = () => {
        // Exact 4 KB block count across ALL inFlight + readyToInstall + approved-queued demand (no double-count!)
        let blocks = 0;
        for (const pid of this.inFlightPages) blocks += pb[pid];
        for (const pid of this.readyToInstall.keys()) {
          if (!this.inFlightPages.has(pid)) blocks += pb[pid];
        }
        for (const pid of this.pageDemandPriorities.keys()) {
          if (!this.inFlightPages.has(pid) && !this.readyToInstall.has(pid) && !this.pool.isResident(pid)) {
            blocks += pb[pid];
          }
        }
        return blocks;
      };
    }
  }

  setExternalCoordinator(wakeFn: (() => void) | null): void {
    this.externalCoordinatorWake = wakeFn;
  }

  collectPendingCandidates(): Array<{ pageId: number; lod: number; prio: number }> {
    const out: Array<{ pageId: number; lod: number; prio: number }> = [];
    for (const [pid, prio] of this.pageDemandPriorities.entries()) {
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid)) continue;
      if (this.readyToInstall.has(pid)) continue;
      out.push({ pageId: pid, lod: this.meta.pages[pid].lodLevel, prio });
    }
    return out;
  }

  hasAnyDemanded(pageIds: number[]): boolean {
    for (let i = 0; i < pageIds.length; i++) {
      if (this.pageDemandPriorities.has(pageIds[i])) return true;
    }
    return false;
  }

  markExternalInFlight(pageIds: number[]): void {
    for (let i = 0; i < pageIds.length; i++) {
      this.inFlightPages.add(pageIds[i]);
    }
  }

  clearExternalInFlight(pageIds: number[], aborted = false): void {
    for (let i = 0; i < pageIds.length; i++) {
      this.inFlightPages.delete(pageIds[i]);
    }
    if (aborted) this.batchesAborted++;
  }

  onExternalBatchDecoded(
    decoded: Array<{ pageId: number; payload: Uint8Array }>,
    wireBytesShare: number,
    rawBytesShare: number
  ): void {
    if (this.destroyed) return;
    this.totalWireBytes += wireBytesShare;
    this.totalNetworkBytes += rawBytesShare;
    for (let i = 0; i < decoded.length; i++) {
      this.readyToInstall.set(decoded[i].pageId, decoded[i].payload);
      this.pagesStreamed++;
    }
    this.batchesCompleted++;
  }

  dispatchExternalRangeSingle(pageId: number): void {
    if (this.inFlightPages.has(pageId)) return;
    this.inFlightPages.add(pageId);
    this.dispatchBatch([pageId]);
  }

  getPendingInstallCount(): number {
    return this.readyToInstall.size;
  }

  onGpuFeedback(
    groupRequests: Uint32Array,
    pageLastUsed: Uint32Array,
    currentFrame = 0,
    reportedRequestedGroups = -1,
    skipUpdateLastUsed = false
  ): void {
    if (this.destroyed) return;
    this.lastFeedbackFrame = Math.max(this.lastFeedbackFrame, currentFrame);

    if (!skipUpdateLastUsed) {
      this.pool.updateLastUsedFromGpu(pageLastUsed, currentFrame);
    }

    // Zero-scan fast-path when GPU reported 0 missing groups!
    if (reportedRequestedGroups === 0) {
      const emptyProtected = new Set<number>();
      this.protectedAncestors = emptyProtected;
      // Always clear slice protection/committed state on SharedGpuPageArena so old stop's ancestors stay evictable!
      this.pool.filterAdmissibleCandidates([], 0, currentFrame, emptyProtected);
      if (this.readyToInstall.size > 0 && !this.pool.hasFreeSlots()) {
        this.readyToInstall.clear();
        this.readyDeferCounts.clear();
      }
      this.lastDemandCount = 0;
      if (this.pageDemandPriorities.size > 0) {
        this.pageDemandPriorities.clear();
      }
      return;
    }

    // 1. Collect missing visible groups & walk ONLY their narrow 1-2 parent group cone (zero-GC flat Uint32Array!)
    const visitedPrio = this.visitedGroupPrio;
    const visitedList = this.visitedGroupList;
    const rawDemand = this.rawPageDemandArr;
    const rawList = this.rawPageDemandList;
    visitedList.length = 0;
    rawList.length = 0;
    const protectedRes = new Set<number>();
    const totalGroups = this.meta.header.totalGroups;

    // 4-way unrolled sparse scan with exact early-exit once all reportedRequestedGroups are found!
    const targetNonZero = reportedRequestedGroups > 0 ? reportedRequestedGroups : 0x7fffffff;
    let foundNonZero = 0;
    let gid = 0;
    const end4 = totalGroups & ~3;
    for (; gid < end4; gid += 4) {
      const p0 = groupRequests[gid];
      const p1 = groupRequests[gid + 1];
      const p2 = groupRequests[gid + 2];
      const p3 = groupRequests[gid + 3];
      if ((p0 | p1 | p2 | p3) === 0) continue;
      if (p0 !== 0) {
        foundNonZero++;
        if (!this.pool.isGroupReady(gid)) {
          this.addGroupDemandWithAncestors(gid, p0, visitedPrio, visitedList, rawDemand, rawList, protectedRes);
        }
      }
      if (p1 !== 0) {
        foundNonZero++;
        if (!this.pool.isGroupReady(gid + 1)) {
          this.addGroupDemandWithAncestors(gid + 1, p1, visitedPrio, visitedList, rawDemand, rawList, protectedRes);
        }
      }
      if (p2 !== 0) {
        foundNonZero++;
        if (!this.pool.isGroupReady(gid + 2)) {
          this.addGroupDemandWithAncestors(gid + 2, p2, visitedPrio, visitedList, rawDemand, rawList, protectedRes);
        }
      }
      if (p3 !== 0) {
        foundNonZero++;
        if (!this.pool.isGroupReady(gid + 3)) {
          this.addGroupDemandWithAncestors(gid + 3, p3, visitedPrio, visitedList, rawDemand, rawList, protectedRes);
        }
      }
      if (foundNonZero >= targetNonZero) break;
    }
    if (foundNonZero < targetNonZero) {
      for (; gid < totalGroups; gid++) {
        const prio = groupRequests[gid];
        if (prio === 0) continue;
        foundNonZero++;
        if (!this.pool.isGroupReady(gid)) {
          this.addGroupDemandWithAncestors(gid, prio, visitedPrio, visitedList, rawDemand, rawList, protectedRes);
        }
        if (foundNonZero >= targetNonZero) break;
      }
    }

    this.protectedAncestors = protectedRes;

    // 2. Cancel completely stale in-flight batches FIRST so they don't eat capacity budget!
    if (this.activeBatches.size > 0 && rawList.length > 0) {
      for (const batch of this.activeBatches.values()) {
        let stillWanted = false;
        for (let i = 0; i < batch.pageIds.length; i++) {
          if (rawDemand[batch.pageIds[i]] !== 0) {
            stillWanted = true;
            break;
          }
        }
        if (!stillWanted) {
          batch.controller.abort();
          this.activeBatches.delete(batch.id);
          for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
          this.batchesAborted++;
        }
      }
    }

    // Drop stale un-installed ready pages that are no longer demanded when pool is full
    if (this.readyToInstall.size > 0 && !this.pool.hasFreeSlots()) {
      for (const pid of this.readyToInstall.keys()) {
        if (rawDemand[pid] === 0) {
          this.readyToInstall.delete(pid);
          this.readyDeferCounts.delete(pid);
        }
      }
    }

    // 3. Exact-capacity admission planning: ONLY approve as many new pages as have verified slots!
    let alreadyCommitted = 0;
    const newMissing = this.newMissingScratch;
    newMissing.length = 0;
    const lastKnown = this.lastKnownPriorities;
    for (let i = 0; i < rawList.length; i++) {
      const pid = rawList[i];
      const prio = rawDemand[pid];
      lastKnown[pid] = prio;
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) {
        alreadyCommitted++;
      } else {
        newMissing.push({ pageId: pid, lod: this.meta.pages[pid].lodLevel, prio });
      }
    }

    // Sort highest priority first, coarser ancestor LOD first on ties -> any admitted prefix is topologically valid!
    newMissing.sort((a, b) => {
      if (b.prio !== a.prio) return b.prio - a.prio;
      if (b.lod !== a.lod) return b.lod - a.lod;
      return a.pageId - b.pageId;
    });

    const admitted = this.pool.filterAdmissibleCandidates(
      newMissing,
      alreadyCommitted,
      currentFrame,
      protectedRes
    );

    const demandMap = this.pageDemandPriorities;
    demandMap.clear();
    for (let i = 0; i < rawList.length; i++) {
      const pid = rawList[i];
      const prio = rawDemand[pid];
      if (admitted.has(pid) || this.inFlightPages.has(pid) || this.readyToInstall.has(pid)) {
        demandMap.set(pid, prio);
      }
      rawDemand[pid] = 0; // O(demanded) sparse reset!
    }
    for (let i = 0; i < visitedList.length; i++) {
      visitedPrio[visitedList[i]] = 0; // O(visited) sparse reset!
    }
    rawList.length = 0;
    visitedList.length = 0;
    newMissing.length = 0;

    this.lastDemandCount = demandMap.size;

    this.pumpNetworkQueue();
  }

  private addGroupDemandWithAncestors(
    gid: number,
    prio: number,
    visitedGroupPrio: Uint32Array,
    visitedGroupList: number[],
    rawPageDemand: Uint32Array,
    rawPageDemandList: number[],
    protectedResident: Set<number>
  ): void {
    const prev = visitedGroupPrio[gid];
    if (prio <= prev) return; // O(V + E) memoization!
    if (prev === 0) visitedGroupList.push(gid);
    visitedGroupPrio[gid] = prio;

    const g = this.meta.groups[gid];
    if (!this.pool.isResident(g.pageId)) {
      const existingP = rawPageDemand[g.pageId];
      if (prio > existingP) {
        if (existingP === 0) rawPageDemandList.push(g.pageId);
        rawPageDemand[g.pageId] = prio;
      }
    } else {
      protectedResident.add(g.pageId);
    }

    // Walk ONLY this visible group's own 1-2 parent groups (NEVER off-screen sibling groups!)
    for (let i = 0; i < g.parentGroups.length; i++) {
      const pg = g.parentGroups[i];
      if (!this.pool.isGroupReady(pg)) {
        // Keep pure pixel-error priority (tiny +1 tie-breaker so ancestor fetches ahead without LOD inversion!)
        this.addGroupDemandWithAncestors(
          pg,
          Math.min(0x0fffffff, prio + 1),
          visitedGroupPrio,
          visitedGroupList,
          rawPageDemand,
          rawPageDemandList,
          protectedResident
        );
      } else {
        protectedResident.add(this.meta.groups[pg].pageId);
      }
    }
  }

  flushReadyInstalls(currentFrame: number, maxPagesOverride?: number): PoolUploadStats {
    if (this.readyToInstall.size === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    const limit = maxPagesOverride ?? this.maxInstallsPerFrame;
    if (limit <= 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    // Install ascending by pageId (coarse top-down order so parent groups activate first!)
    const candidateIds = Array.from(this.readyToInstall.keys()).sort((a, b) => a - b);
    const toInstall: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];

    for (const pid of candidateIds) {
      if (toInstall.length >= limit) break;
      if (this.pool.isResident(pid)) {
        this.readyToInstall.delete(pid);
        this.readyDeferCounts.delete(pid);
        continue;
      }
      const payload = this.readyToInstall.get(pid)!;
      const prio = this.pageDemandPriorities.get(pid) ?? (this.lastKnownPriorities[pid] || 1);
      toInstall.push({ pageId: pid, payload, priority: prio });
    }

    if (toInstall.length === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
      return this.lastUploadStats;
    }

    const hasEpochStamp = 'stampRejectedEpoch' in this.pool;
    const stats = hasEpochStamp
      ? (
          this.pool as IPagePool & {
            stampRejectedEpoch: (pid: number) => void;
            installPagesBatch: (
              batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
              currentFrame: number,
              pin?: boolean,
              protectedResidentPages?: Set<number>,
              stampRejectedEpoch?: boolean
            ) => PoolUploadStats;
          }
        ).installPagesBatch(toInstall, currentFrame, false, this.protectedAncestors, false)
      : this.pool.installPagesBatch(toInstall, currentFrame, false, this.protectedAncestors);

    if (hasEpochStamp && stats.rejectedPageIds && stats.rejectedPageIds.length > 0) {
      const rejSet = new Set(stats.rejectedPageIds);
      const stamper = this.pool as IPagePool & { stampRejectedEpoch: (pid: number) => void };
      let finalDrops = 0;
      for (const item of toInstall) {
        const pid = item.pageId;
        if (!rejSet.has(pid)) {
          this.readyToInstall.delete(pid);
          this.readyDeferCounts.delete(pid);
          continue;
        }
        const defers = this.readyDeferCounts.get(pid) ?? 0;
        // Defer still-demanded pages past the 12-frame loadAge + 4G wave feedback grace window!
        if (this.pageDemandPriorities.has(pid) && defers < 24) {
          this.readyDeferCounts.set(pid, defers + 1);
        } else {
          this.readyToInstall.delete(pid);
          this.readyDeferCounts.delete(pid);
          stamper.stampRejectedEpoch(pid);
          finalDrops++;
        }
      }
      this.droppedPages += finalDrops;
    } else {
      this.droppedPages += stats.pagesRejected ?? 0;
      for (const item of toInstall) {
        this.readyToInstall.delete(item.pageId);
        this.readyDeferCounts.delete(item.pageId);
      }
    }

    this.lastUploadStats = stats;
    if (stats.pagesInstalled > 0) {
      this.lastInstallFrame = currentFrame;
    }

    if (stats.pagesInstalled > 0 && this.pageDemandPriorities.size > 0) {
      this.pumpNetworkQueue();
    }
    return stats;
  }

  private pumpNetworkQueue(): void {
    if (this.destroyed) return;
    if (this.externalCoordinatorWake) {
      this.externalCoordinatorWake();
      return;
    }
    if (this.activeBatches.size >= this.maxConcurrentBatches) return;

    const candidates: Array<{ pageId: number; lod: number; prio: number }> = [];
    for (const [pid, prio] of this.pageDemandPriorities.entries()) {
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid)) continue;
      if (this.readyToInstall.has(pid)) continue;
      candidates.push({ pageId: pid, lod: this.meta.pages[pid].lodLevel, prio });
    }

    if (candidates.length === 0) return;

    // Fetch coarser ancestor LODs first for instant smooth progressive refinement,
    // then highest screen-space pixel error within the same LOD!
    candidates.sort((a, b) => {
      if (b.lod !== a.lod) return b.lod - a.lod;
      if (b.prio !== a.prio) return b.prio - a.prio;
      return a.pageId - b.pageId;
    });

    // Pre-sum remaining encoded byte size so parallel connections get equal byte-balanced waves
    // (eliminates 72+16+0+0 straggler tails on 4G while keeping >= 360 KB per batch for full zstd compression!)
    let remBytes = 0;
    for (let i = 0; i < candidates.length; i++) {
      remBytes += this.meta.pages[candidates[i].pageId].byteSize;
    }

    let cursor = 0;
    while (this.activeBatches.size < this.maxConcurrentBatches && cursor < candidates.length) {
      const rem = candidates.length - cursor;
      const freeSlots = this.maxConcurrentBatches - this.activeBatches.size;
      const isPilot =
        this.transportMode !== 'range' &&
        this.activeBatches.size === 0 &&
        rem > 20 &&
        candidates[cursor].lod > 0;
      const isRamp =
        this.transportMode !== 'range' &&
        this.activeBatches.size === 1 &&
        rem > 36 &&
        candidates[cursor].lod > 0;

      const batchLimit =
        this.transportMode === 'range'
          ? 1
          : isPilot
          ? 14
          : isRamp
          ? 28
          : this.maxPagesPerBatch;

      // Byte-balanced target across remaining free connections (floor 360 KB raw keeps full zstd efficiency!)
      const useByteBalance = this.transportMode !== 'range' && !isPilot && !isRamp && freeSlots > 1;
      const targetBytes = useByteBalance
        ? Math.max(360 * 1024, Math.ceil(remBytes / freeSlots))
        : 0x7fffffff;

      const batchIds: number[] = [];
      let batchBytes = 0;
      while (batchIds.length < batchLimit && cursor < candidates.length) {
        const pid = candidates[cursor].pageId;
        const pBytes = this.meta.pages[pid].byteSize;
        if (batchIds.length >= 24 && batchBytes + pBytes > targetBytes) {
          break;
        }
        cursor++;
        batchBytes += pBytes;
        remBytes -= pBytes;
        batchIds.push(pid);
        this.inFlightPages.add(pid);
      }
      if (batchIds.length > 0) {
        this.dispatchBatch(batchIds);
      }
    }
  }

  private dispatchBatch(pageIds: number[]): void {
    const batchId = this.nextBatchId++;
    const controller = new AbortController();
    const batch: ActiveBatch = {
      id: batchId,
      pageIds,
      controller,
      startedAt: performance.now(),
    };
    this.activeBatches.set(batchId, batch);

    if (this.transportMode === 'range') {
      this.fetchSinglePageRange(batch, pageIds[0]);
    } else {
      this.fetchCoalescedBatch(batch);
    }
  }

  private buildSimQuery(): string {
    const parts: string[] = [];
    if (this.netSim.delayMs > 0) parts.push(`delayMs=${Math.round(this.netSim.delayMs)}`);
    if (this.netSim.kbps > 0) parts.push(`kbps=${Math.round(this.netSim.kbps)}`);
    return parts.join('&');
  }

  private async fetchCoalescedBatch(batch: ActiveBatch): Promise<void> {
    const sim = this.buildSimQuery();
    const url = `/api/assets/${encodeURIComponent(this.meta.assetId)}/pages?ids=${batch.pageIds.join(',')}&v=5${sim ? '&' + sim : ''}`;
    try {
      const decodePool = getSharedDecodePool();
      if (decodePool.available) {
        const res = await decodePool.fetchAndDecodeVzb5(
          url,
          this.meta.header.aabbExtent,
          batch.controller.signal
        );
        if (this.destroyed || batch.controller.signal.aborted) return;
        this.totalWireBytes += res.wireBytes;
        this.totalNetworkBytes += res.rawBytes;
        for (let i = 0; i < res.pages.length; i++) {
          this.readyToInstall.set(res.pages[i].pageId, res.pages[i].payload);
          this.pagesStreamed++;
        }
        this.batchesCompleted++;
        return;
      }

      const resp = await fetch(url, { signal: batch.controller.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const contentLenHeader = resp.headers.get('content-length');
      const rawGeomHeader = resp.headers.get('x-raw-geometry-bytes');
      const buf = await resp.arrayBuffer();
      if (this.destroyed || batch.controller.signal.aborted) return;

      const wireBytes = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : buf.byteLength;
      const rawBytes = rawGeomHeader ? Number.parseInt(rawGeomHeader, 10) : buf.byteLength;
      this.totalWireBytes += Number.isFinite(wireBytes) ? wireBytes : buf.byteLength;
      this.totalNetworkBytes += Number.isFinite(rawBytes) ? rawBytes : buf.byteLength;

      const dv = new DataView(buf);
      if (buf.byteLength < 4 || dv.getUint32(0, true) !== VZB5_MAGIC) {
        throw new Error(`Invalid VZB5 batch magic`);
      }
      const decoded = decodeVzb5Batch(buf, this.meta.header.aabbExtent);
      for (let i = 0; i < decoded.length; i++) {
        this.readyToInstall.set(decoded[i].pageId, decoded[i].payload);
        this.pagesStreamed++;
      }
      this.batchesCompleted++;
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[streaming] Batch fetch error:', err);
      }
    } finally {
      if (this.activeBatches.delete(batch.id)) {
        for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
      }
      if (!this.destroyed && this.pageDemandPriorities.size > 0) {
        this.pumpNetworkQueue();
      }
    }
  }

  private async fetchSinglePageRange(batch: ActiveBatch, pageId: number): Promise<void> {
    const entry = this.meta.pages[pageId];
    const start = entry.byteOffset;
    const end = entry.byteOffset + entry.byteSize - 1;
    const sim = this.buildSimQuery();
    const url = `/assets/${encodeURIComponent(this.meta.assetId)}.vgm?v=5${sim ? '&' + sim : ''}`;
    try {
      const resp = await fetch(url, {
        headers: { Range: `bytes=${start}-${end}` },
        signal: batch.controller.signal,
      });
      if (!resp.ok && resp.status !== 206) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      if (this.destroyed || batch.controller.signal.aborted) return;

      const decoded = decodeVmz5SinglePage(new Uint8Array(buf), this.meta.header.aabbExtent);
      this.totalWireBytes += buf.byteLength;
      this.totalNetworkBytes += decoded.byteLength;
      this.readyToInstall.set(pageId, decoded);
      this.pagesStreamed++;
      this.batchesCompleted++;
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[streaming] Range fetch error:', err);
      }
    } finally {
      if (this.activeBatches.delete(batch.id)) {
        this.inFlightPages.delete(pageId);
      }
      if (!this.destroyed && this.pageDemandPriorities.size > 0) {
        this.pumpNetworkQueue();
      }
    }
  }

  resetCountersAndAbort(): void {
    for (const b of this.activeBatches.values()) {
      b.controller.abort();
    }
    this.activeBatches.clear();
    this.inFlightPages.clear();
    this.pageDemandPriorities.clear();
    this.lastKnownPriorities.fill(0);
    this.readyToInstall.clear();
    this.readyDeferCounts.clear();
    this.protectedAncestors.clear();
    this.totalNetworkBytes = this.meta.initialBytesDownloaded;
    this.totalWireBytes = this.meta.initialWireBytes;
    this.pagesStreamed = 0;
    this.droppedPages = 0;
    this.batchesCompleted = 0;
    this.batchesAborted = 0;
    this.lastDemandCount = 0;
    this.lastInstallFrame = -100;
  }

  isConverged(): boolean {
    if (
      this.activeBatches.size > 0 ||
      this.inFlightPages.size > 0 ||
      this.readyToInstall.size > 0 ||
      this.pageDemandPriorities.size > 0 ||
      this.lastDemandCount > 0
    ) {
      return false;
    }
    // When the GPU pool is completely full, wait for freshly installed pages to finish their 8-frame
    // feedback grace check so occluded pages finish settling before reporting steady-state convergence!
    if (!this.pool.hasFreeSlots() && this.lastInstallFrame >= 0 && this.lastFeedbackFrame - this.lastInstallFrame < 10) {
      return false;
    }
    return true;
  }

  getStats(): StreamingStats {
    return {
      totalNetworkBytes: this.totalNetworkBytes,
      totalWireBytes: this.totalWireBytes,
      pagesStreamed: this.pagesStreamed,
      droppedPages: this.droppedPages,
      batchesCompleted: this.batchesCompleted,
      batchesAborted: this.batchesAborted,
      inFlightPages: this.inFlightPages.size,
      queuedPages: this.pageDemandPriorities.size,
      pendingInstallPages: this.readyToInstall.size,
      isConverged: this.isConverged(),
      lastUploadStats: this.lastUploadStats,
    };
  }

  destroy(): void {
    this.destroyed = true;
    for (const b of this.activeBatches.values()) {
      b.controller.abort();
    }
    this.activeBatches.clear();
    this.inFlightPages.clear();
    this.readyToInstall.clear();
  }
}
