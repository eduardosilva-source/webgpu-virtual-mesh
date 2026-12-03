import type { GpuPagePool, PoolUploadStats } from './gpu-pool.ts';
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
  readonly pool: GpuPagePool;

  transportMode: TransportMode = 'coalesced';
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };
  maxConcurrentBatches = 4;
  maxPagesPerBatch = 32;
  maxInstallsPerFrame = 48;

  private inFlightPages = new Set<number>();
  private activeBatches = new Map<number, ActiveBatch>();
  private nextBatchId = 1;

  // Page-level demand derived strictly from visible missing groups + their narrow 1-2 ancestor cones!
  private pageDemandPriorities = new Map<number, number>();
  private lastKnownPriorities = new Map<number, number>();
  private readyToInstall = new Map<number, Uint8Array>();

  private totalNetworkBytes = 0;
  private totalWireBytes = 0;
  private pagesStreamed = 0;
  private batchesCompleted = 0;
  private batchesAborted = 0;
  private lastUploadStats: PoolUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
  private lastDemandCount = 0;
  private destroyed = false;

  constructor(meta: VgmMetadata, pool: GpuPagePool) {
    this.meta = meta;
    this.pool = pool;
    this.totalNetworkBytes = meta.initialBytesDownloaded;
    this.totalWireBytes = meta.initialBytesDownloaded;
  }

  onGpuFeedback(groupRequests: Uint32Array, pageLastUsed: Uint32Array, currentFrame = 0): void {
    if (this.destroyed) return;

    this.pool.updateLastUsedFromGpu(pageLastUsed, currentFrame);

    // 1. Collect missing visible groups & walk ONLY their narrow 1-2 parent group cone (O(V+E) memoized!)
    const visitedGroupPrio = new Map<number, number>();
    const nextPageDemand = new Map<number, number>();
    const totalGroups = this.meta.header.totalGroups;

    for (let gid = 0; gid < totalGroups; gid++) {
      const prio = groupRequests[gid];
      if (prio === 0) continue;
      if (this.pool.isGroupReady(gid)) continue;
      this.addGroupDemandWithAncestors(gid, prio, visitedGroupPrio, nextPageDemand);
    }

    // 2. Filter out page demands that cannot displace higher-priority active pages (zero thrashing!)
    for (const [pid, prio] of nextPageDemand.entries()) {
      this.lastKnownPriorities.set(pid, prio);
      if (!this.pool.canAccommodate(pid, prio)) {
        nextPageDemand.delete(pid);
      }
    }

    this.lastDemandCount = nextPageDemand.size;
    this.pageDemandPriorities = nextPageDemand;

    // 3. Cancel completely stale in-flight batches when simulated latency is active and camera moved
    if (this.activeBatches.size > 0 && nextPageDemand.size > 0) {
      for (const batch of this.activeBatches.values()) {
        let stillWanted = false;
        for (let i = 0; i < batch.pageIds.length; i++) {
          if (nextPageDemand.has(batch.pageIds[i])) {
            stillWanted = true;
            break;
          }
        }
        if (!stillWanted && (this.netSim.delayMs > 0 || this.netSim.kbps > 0)) {
          batch.controller.abort();
          this.activeBatches.delete(batch.id);
          for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
          this.batchesAborted++;
        }
      }
    }

    if (this.readyToInstall.size > 160) {
      for (const pid of this.readyToInstall.keys()) {
        if (!nextPageDemand.has(pid) && this.readyToInstall.size > 80) {
          this.readyToInstall.delete(pid);
        }
      }
    }

    this.pumpNetworkQueue();
  }

  private addGroupDemandWithAncestors(
    gid: number,
    prio: number,
    visitedGroupPrio: Map<number, number>,
    pageDemand: Map<number, number>
  ): void {
    const prev = visitedGroupPrio.get(gid) ?? 0;
    if (prio <= prev) return; // O(V + E) memoization!
    visitedGroupPrio.set(gid, prio);

    const g = this.meta.groups[gid];
    if (!this.pool.isResident(g.pageId)) {
      const existingP = pageDemand.get(g.pageId) ?? 0;
      if (prio > existingP) pageDemand.set(g.pageId, prio);
    }

    // Walk ONLY this visible group's own 1-2 parent groups (NEVER off-screen sibling groups!)
    for (let i = 0; i < g.parentGroups.length; i++) {
      const pg = g.parentGroups[i];
      if (!this.pool.isGroupReady(pg)) {
        // Keep pure pixel-error priority (tiny +1 tie-breaker so ancestor fetches ahead without LOD inversion!)
        this.addGroupDemandWithAncestors(pg, Math.min(0x0fffffff, prio + 1), visitedGroupPrio, pageDemand);
      }
    }
  }

  flushReadyInstalls(currentFrame: number): PoolUploadStats {
    if (this.readyToInstall.size === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
      return this.lastUploadStats;
    }

    // Install ascending by pageId (coarse top-down order so parent groups activate first!)
    const candidateIds = Array.from(this.readyToInstall.keys()).sort((a, b) => a - b);
    const toInstall: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];

    for (const pid of candidateIds) {
      if (toInstall.length >= this.maxInstallsPerFrame) break;
      if (this.pool.isResident(pid)) {
        this.readyToInstall.delete(pid);
        continue;
      }
      const payload = this.readyToInstall.get(pid)!;
      const prio = this.pageDemandPriorities.get(pid) ?? this.lastKnownPriorities.get(pid) ?? 1;
      toInstall.push({ pageId: pid, payload, priority: prio });
    }

    if (toInstall.length === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
      return this.lastUploadStats;
    }

    const stats = this.pool.installPagesBatch(toInstall, currentFrame);
    for (const item of toInstall) {
      this.readyToInstall.delete(item.pageId);
    }
    this.lastUploadStats = stats;

    if (stats.pagesInstalled > 0 && this.pageDemandPriorities.size > 0) {
      this.pumpNetworkQueue();
    }
    return stats;
  }

  private pumpNetworkQueue(): void {
    if (this.destroyed) return;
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

    let cursor = 0;
    while (this.activeBatches.size < this.maxConcurrentBatches && cursor < candidates.length) {
      const batchLimit = this.transportMode === 'range' ? 1 : this.maxPagesPerBatch;
      const batchIds: number[] = [];
      for (let k = 0; k < batchLimit && cursor < candidates.length; k++, cursor++) {
        const pid = candidates[cursor].pageId;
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
    const url = `/api/assets/${encodeURIComponent(this.meta.assetId)}/pages?ids=${batch.pageIds.join(',')}${sim ? '&' + sim : ''}`;
    try {
      const resp = await fetch(url, { signal: batch.controller.signal });
      if (!resp.ok) throw new Error(`HTTP ${resp.status}`);

      const contentLenHeader = resp.headers.get('content-length');
      const buf = await resp.arrayBuffer();
      if (this.destroyed) return;

      const wireBytes = contentLenHeader ? Number.parseInt(contentLenHeader, 10) : buf.byteLength;
      this.totalWireBytes += Number.isFinite(wireBytes) ? wireBytes : buf.byteLength;
      this.totalNetworkBytes += buf.byteLength;

      const dv = new DataView(buf);
      const count = dv.getUint32(0, true);
      let off = 4;
      for (let i = 0; i < count; i++) {
        const pid = dv.getUint32(off, true);
        const size = dv.getUint32(off + 4, true);
        off += 8;
        const payload = new Uint8Array(size);
        payload.set(new Uint8Array(buf, off, size));
        off += size;
        this.readyToInstall.set(pid, payload);
        this.pagesStreamed++;
      }
      this.batchesCompleted++;
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[streaming] Batch fetch error:', err);
      }
    } finally {
      this.activeBatches.delete(batch.id);
      for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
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
    const url = `/assets/${encodeURIComponent(this.meta.assetId)}.vgm${sim ? '?' + sim : ''}`;
    try {
      const resp = await fetch(url, {
        headers: { Range: `bytes=${start}-${end}` },
        signal: batch.controller.signal,
      });
      if (!resp.ok && resp.status !== 206) throw new Error(`HTTP ${resp.status}`);
      const buf = await resp.arrayBuffer();
      if (this.destroyed) return;

      this.totalWireBytes += buf.byteLength;
      this.totalNetworkBytes += buf.byteLength;
      this.readyToInstall.set(pageId, new Uint8Array(buf));
      this.pagesStreamed++;
      this.batchesCompleted++;
    } catch (err: unknown) {
      if ((err as { name?: string })?.name !== 'AbortError') {
        console.warn('[streaming] Range fetch error:', err);
      }
    } finally {
      this.activeBatches.delete(batch.id);
      this.inFlightPages.delete(pageId);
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
    this.lastKnownPriorities.clear();
    this.readyToInstall.clear();
    this.totalNetworkBytes = this.meta.initialBytesDownloaded;
    this.totalWireBytes = this.meta.initialBytesDownloaded;
    this.pagesStreamed = 0;
    this.batchesCompleted = 0;
    this.batchesAborted = 0;
    this.lastDemandCount = 0;
  }

  isConverged(): boolean {
    return (
      this.activeBatches.size === 0 &&
      this.readyToInstall.size === 0 &&
      this.pageDemandPriorities.size === 0 &&
      this.lastDemandCount === 0
    );
  }

  getStats(): StreamingStats {
    return {
      totalNetworkBytes: this.totalNetworkBytes,
      totalWireBytes: this.totalWireBytes,
      pagesStreamed: this.pagesStreamed,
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
