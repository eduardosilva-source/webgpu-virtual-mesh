import type { GpuPagePool, PoolUploadStats } from './gpu-pool.ts';
import type { VgmMetadata } from './vgm-format.ts';

export type TransportMode = 'coalesced' | 'range';

export interface NetworkSimulationConfig {
  delayMs: number;
  kbps: number; // 0 = unlimited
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
 * Non-blocking, priority-driven page streaming manager with ancestor dependency resolution,
 * request coalescing, deduplication, stale-batch cancellation, and batched GPU installs.
 */
export class StreamingManager {
  readonly meta: VgmMetadata;
  readonly pool: GpuPagePool;

  transportMode: TransportMode = 'coalesced';
  netSim: NetworkSimulationConfig = { delayMs: 0, kbps: 0 };
  maxConcurrentBatches = 4;
  maxPagesPerBatch = 24;
  maxInstallsPerFrame = 32; // caps per-frame upload work to prevent frame hitches

  private inFlightPages = new Set<number>();
  private activeBatches = new Map<number, ActiveBatch>();
  private nextBatchId = 1;

  // Priority queue rebuilt from latest GPU residency feedback
  private demandPriorities = new Map<number, number>();
  // Downloaded pages awaiting topological GPU installation (bounded)
  private readyToInstall = new Map<number, Uint8Array>();

  // Cumulative telemetry
  private totalNetworkBytes = 0;
  private totalWireBytes = 0;
  private pagesStreamed = 0;
  private batchesCompleted = 0;
  private batchesAborted = 0;
  private lastUploadStats: PoolUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
  private lastRequestedCount = 0;
  private lastFeedbackFrame = 0;
  private destroyed = false;

  constructor(meta: VgmMetadata, pool: GpuPagePool) {
    this.meta = meta;
    this.pool = pool;
    this.totalNetworkBytes = meta.initialBytesDownloaded;
    this.totalWireBytes = meta.initialBytesDownloaded;
  }

  /**
   * Process latest async GPU residency feedback snapshot (never runs inside GPU encode hot path).
   */
  onGpuFeedback(pageRequests: Uint32Array, pageLastUsed: Uint32Array, currentFrame = 0): void {
    if (this.destroyed) return;
    this.lastFeedbackFrame = Math.max(this.lastFeedbackFrame, currentFrame);

    this.pool.updateLastUsedFromGpu(pageLastUsed);

    // Rebuild demand map from GPU atomic priority output, injecting missing ancestor dependencies
    const nextDemand = new Map<number, number>();
    const totalPages = this.meta.header.totalPages;
    let rawRequested = 0;

    for (let pid = 0; pid < totalPages; pid++) {
      const prio = pageRequests[pid];
      if (prio === 0) continue;
      rawRequested++;
      if (this.pool.isResident(pid)) continue;
      this.addDemandWithAncestors(pid, prio, nextDemand);
    }

    // Filter out demands that cannot displace higher-priority active same-frame pages (prevents thrashing!)
    for (const [pid, prio] of nextDemand.entries()) {
      if (!this.pool.canAccommodate(pid, prio, this.lastFeedbackFrame)) {
        nextDemand.delete(pid);
      }
    }

    this.lastRequestedCount = nextDemand.size;
    this.demandPriorities = nextDemand;

    // Cancel completely stale in-flight batches when camera teleports / demand shifts
    if (this.activeBatches.size > 0 && nextDemand.size > 0) {
      for (const batch of this.activeBatches.values()) {
        let stillWanted = false;
        for (let i = 0; i < batch.pageIds.length; i++) {
          if (nextDemand.has(batch.pageIds[i])) {
            stillWanted = true;
            break;
          }
        }
        // Only cancel if genuinely stale (zero overlap AND took > 25ms or simulated delay active)
        if (!stillWanted && (this.netSim.delayMs > 0 || this.netSim.kbps > 0)) {
          batch.controller.abort();
          this.activeBatches.delete(batch.id);
          for (const pid of batch.pageIds) this.inFlightPages.delete(pid);
          this.batchesAborted++;
        }
      }
    }

    // Prune readyToInstall if it ever grows unbounded during frantic camera motion
    if (this.readyToInstall.size > 128) {
      for (const pid of this.readyToInstall.keys()) {
        if (!nextDemand.has(pid) && this.readyToInstall.size > 64) {
          this.readyToInstall.delete(pid);
        }
      }
    }

    this.pumpNetworkQueue();
  }

  private addDemandWithAncestors(pageId: number, prio: number, demand: Map<number, number>): void {
    const existing = demand.get(pageId) ?? 0;
    if (prio > existing) {
      demand.set(pageId, prio);
    }
    const deps = this.meta.pages[pageId].deps;
    for (let i = 0; i < deps.length; i++) {
      const parentId = deps[i];
      if (!this.pool.isResident(parentId)) {
        // Strictly boost ancestor priority above child so parents always fetch & arrive first
        const boosted = Math.min(0xffffffff, prio + 0x02000000);
        this.addDemandWithAncestors(parentId, boosted, demand);
      }
    }
  }

  /**
   * Called once per frame BEFORE GPU command encoding to install a bounded batch of newly arrived pages.
   * Returns exact CPU->GPU bytes uploaded this frame (0 when stationary!).
   */
  flushReadyInstalls(currentFrame: number): PoolUploadStats {
    if (this.readyToInstall.size === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
      return this.lastUploadStats;
    }

    // Sort candidate pageIds ascending (topological parent-before-child order!)
    const candidateIds = Array.from(this.readyToInstall.keys()).sort((a, b) => a - b);
    const toInstall: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];
    const willBeResident = new Set<number>();

    for (const pid of candidateIds) {
      if (toInstall.length >= this.maxInstallsPerFrame) break;
      if (this.pool.isResident(pid)) {
        this.readyToInstall.delete(pid);
        continue;
      }
      // Check if all parent deps are either already resident OR included earlier in this batch!
      const deps = this.meta.pages[pid].deps;
      let depsReady = true;
      for (let i = 0; i < deps.length; i++) {
        const d = deps[i];
        if (!this.pool.isResident(d) && !willBeResident.has(d)) {
          depsReady = false;
          break;
        }
      }
      if (depsReady) {
        const payload = this.readyToInstall.get(pid)!;
        const prio = this.demandPriorities.get(pid) ?? 1;
        toInstall.push({ pageId: pid, payload, priority: prio });
        willBeResident.add(pid);
      }
    }

    if (toInstall.length === 0) {
      this.lastUploadStats = { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
      return this.lastUploadStats;
    }

    const stats = this.pool.installPagesBatch(toInstall, currentFrame);
    for (const item of toInstall) {
      // Remove from ready queue whether installed or rejected by thrash guard (prevents retry spin!)
      this.readyToInstall.delete(item.pageId);
    }
    this.lastUploadStats = stats;

    // Trigger follow-up fetches if pool freed capacity or parents just landed
    if (stats.pagesInstalled > 0 && this.demandPriorities.size > 0) {
      this.pumpNetworkQueue();
    }
    return stats;
  }

  private pumpNetworkQueue(): void {
    if (this.destroyed) return;
    if (this.activeBatches.size >= this.maxConcurrentBatches) return;

    // Collect highest-priority unresident, not-in-flight, not-ready pages
    const candidates: Array<{ pageId: number; prio: number }> = [];
    for (const [pid, prio] of this.demandPriorities.entries()) {
      if (this.pool.isResident(pid)) continue;
      if (this.inFlightPages.has(pid)) continue;
      if (this.readyToInstall.has(pid)) continue;
      candidates.push({ pageId: pid, prio });
    }

    if (candidates.length === 0) return;

    // Highest priority first; tie-break by smaller pageId (coarser ancestor first)
    candidates.sort((a, b) => (b.prio !== a.prio ? b.prio - a.prio : a.pageId - b.pageId));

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

      // Unpack coalesced batch envelope: [u32 count] [u32 pageId, u32 byteSize, payload...]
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
      if (!this.destroyed && this.demandPriorities.size > 0) {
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
      if (!this.destroyed && this.demandPriorities.size > 0) {
        this.pumpNetworkQueue();
      }
    }
  }

  /**
   * Abort all in-flight requests and clear streaming queues (e.g. for clean benchmark runs).
   */
  resetCountersAndAbort(): void {
    for (const b of this.activeBatches.values()) {
      b.controller.abort();
    }
    this.activeBatches.clear();
    this.inFlightPages.clear();
    this.demandPriorities.clear();
    this.readyToInstall.clear();
    this.totalNetworkBytes = this.meta.initialBytesDownloaded;
    this.totalWireBytes = this.meta.initialBytesDownloaded;
    this.pagesStreamed = 0;
    this.batchesCompleted = 0;
    this.batchesAborted = 0;
    this.lastRequestedCount = 0;
  }

  isConverged(): boolean {
    return (
      this.activeBatches.size === 0 &&
      this.readyToInstall.size === 0 &&
      this.demandPriorities.size === 0 &&
      this.lastRequestedCount === 0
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
      queuedPages: this.demandPriorities.size,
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
