import { INVALID_PAGE, type VgmMetadata } from './vgm-format.ts';

export interface PoolUploadStats {
  bytesUploaded: number;
  pagesInstalled: number;
  pagesEvicted: number;
}

/**
 * Fixed-budget persistent GPU resident page pool with strict Parent-Before-Child
 * dependency safety and deterministic LRU eviction.
 */
export class GpuPagePool {
  readonly device: GPUDevice;
  readonly meta: VgmMetadata;
  readonly maxPageBytes: number;
  readonly pageStrideWords: number;
  readonly maxSlots: number;
  readonly budgetBytes: number;

  readonly pagePoolBuffer: GPUBuffer;
  readonly pageTableBuffer: GPUBuffer;
  readonly pageLoadFramesBuffer: GPUBuffer;

  // CPU mirror of residency state (compact typed arrays, zero per-frame allocations)
  readonly pageToSlot: Int32Array;
  readonly slotToPage: Int32Array;
  readonly residentChildCount: Uint32Array;
  readonly pageLastUsedFrame: Uint32Array;
  readonly pageLoadFrame: Uint32Array;
  readonly pagePriority: Uint32Array;
  readonly pinned: Uint8Array;

  private freeSlots: number[] = [];
  private residentPageCount = 0;
  private residentGeometryBytes = 0;
  private totalEvictions = 0;
  private totalInstalls = 0;
  private dirtyPageTableIds: number[] = [];
  private dirtyPageTableMark: Uint8Array;
  private scratchU32 = new Uint32Array(1);

  // Reusable staging buffer for batched page uploads (zero per-frame allocations)
  private stagingBuffer: GPUBuffer;
  private readonly stagingCapacityBytes: number;

  constructor(device: GPUDevice, meta: VgmMetadata, memoryBudgetBytes: number) {
    this.device = device;
    this.meta = meta;
    this.maxPageBytes = meta.header.maxPageBytes;
    this.pageStrideWords = this.maxPageBytes >>> 2;

    const maxAllowedByDevice = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize
    );
    const clampedBudget = Math.max(
      this.maxPageBytes * Math.max(meta.header.rootPageCount + 4, 16),
      Math.min(memoryBudgetBytes, maxAllowedByDevice - 4096)
    );
    this.maxSlots = Math.min(
      meta.header.totalPages,
      Math.floor(clampedBudget / this.maxPageBytes)
    );
    this.budgetBytes = this.maxSlots * this.maxPageBytes;

    const totalPages = meta.header.totalPages;
    this.pageToSlot = new Int32Array(totalPages).fill(-1);
    this.slotToPage = new Int32Array(this.maxSlots).fill(-1);
    this.residentChildCount = new Uint32Array(totalPages);
    this.pageLastUsedFrame = new Uint32Array(totalPages);
    this.pageLoadFrame = new Uint32Array(totalPages);
    this.pagePriority = new Uint32Array(totalPages);
    this.pinned = new Uint8Array(totalPages);
    this.dirtyPageTableMark = new Uint8Array(totalPages);

    for (let s = this.maxSlots - 1; s >= 0; s--) {
      this.freeSlots.push(s);
    }

    // Allocate persistent GPU storage buffers ONCE
    this.pagePoolBuffer = device.createBuffer({
      label: 'vgm-page-pool',
      size: this.budgetBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const pageTableBytes = Math.max(4, totalPages * 4);
    this.pageTableBuffer = device.createBuffer({
      label: 'vgm-page-table',
      size: pageTableBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.pageLoadFramesBuffer = device.createBuffer({
      label: 'vgm-page-load-frames',
      size: pageTableBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    // Initialize entire pageTable to INVALID_PAGE (0xFFFFFFFF)
    const initTable = new Uint32Array(totalPages).fill(INVALID_PAGE);
    device.queue.writeBuffer(this.pageTableBuffer, 0, initTable);

    // Pre-allocate reusable staging buffer (2 MB) for batched GPU page copies
    this.stagingCapacityBytes = Math.min(2 * 1024 * 1024, Math.max(this.maxPageBytes * 32, 256 * 1024));
    this.stagingBuffer = device.createBuffer({
      label: 'vgm-page-upload-staging',
      size: this.stagingCapacityBytes,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });

    // Install and pin always-resident root page(s)
    for (let r = 0; r < meta.header.rootPageCount; r++) {
      this.pinned[r] = 1;
      const data = meta.rootPagesData.get(r);
      if (data) {
        this.installPagesBatch([{ pageId: r, payload: data }], 0);
      }
    }
  }

  isResident(pageId: number): boolean {
    return pageId >= 0 && pageId < this.pageToSlot.length && this.pageToSlot[pageId] >= 0;
  }

  areDepsResident(pageId: number): boolean {
    const deps = this.meta.pages[pageId].deps;
    for (let i = 0; i < deps.length; i++) {
      if (this.pageToSlot[deps[i]] < 0) return false;
    }
    return true;
  }

  updateLastUsedFromGpu(gpuLastUsed: Uint32Array): void {
    const n = Math.min(gpuLastUsed.length, this.pageLastUsedFrame.length);
    for (let i = 0; i < n; i++) {
      const f = gpuLastUsed[i];
      if (f > this.pageLastUsedFrame[i]) {
        this.pageLastUsedFrame[i] = f;
      }
    }
  }

  private markDirty(pageId: number): void {
    if (!this.dirtyPageTableMark[pageId]) {
      this.dirtyPageTableMark[pageId] = 1;
      this.dirtyPageTableIds.push(pageId);
    }
  }

  /**
   * Collect all ancestors of `pageId` so we never evict a dependency of a page we are about to install.
   */
  private collectAncestors(pageId: number, outSet: Set<number>): void {
    const stack = [pageId];
    while (stack.length > 0) {
      const cur = stack.pop()!;
      const deps = this.meta.pages[cur].deps;
      for (let i = 0; i < deps.length; i++) {
        const d = deps[i];
        if (!outSet.has(d)) {
          outSet.add(d);
          stack.push(d);
        }
      }
    }
  }

  /**
   * Check whether a candidate page with `incomingPrio` can either take a free slot or
   * legitimately displace an evictable LRU page without causing cache thrashing.
   */
  canAccommodate(incomingPageId: number, incomingPrio: number, currentFrame: number): boolean {
    if (this.freeSlots.length > 0) return true;
    const incomingLod = this.meta.pages[incomingPageId].lodLevel;
    for (let slot = 0; slot < this.maxSlots; slot++) {
      const pid = this.slotToPage[slot];
      if (pid < 0 || this.pinned[pid] || this.residentChildCount[pid] > 0) continue;
      const age = currentFrame - this.pageLastUsedFrame[pid];
      // Stale page (not rendered recently): always evictable
      if (age >= 6) return true;
      // Active same-frame page: only allow eviction if incoming has strictly higher priority or coarser LOD
      if (incomingLod > this.meta.pages[pid].lodLevel) return true;
      if (incomingPrio > this.pagePriority[pid] * 1.25) return true;
    }
    return false;
  }

  /**
   * Evict a single leaf-resident LRU page (residentChildCount === 0 && !pinned).
   * Enforces hysteresis against active same-frame pages to prevent thrashing under tight budgets.
   * Returns freed slot index, or -1 if no evictable page exists.
   */
  private evictOneLru(
    protectedPages: Set<number>,
    currentFrame: number,
    incomingPageId: number,
    incomingPrio: number
  ): number {
    let bestPage = -1;
    let bestScore = Infinity;
    const incomingLod = this.meta.pages[incomingPageId].lodLevel;

    for (let slot = 0; slot < this.maxSlots; slot++) {
      const pid = this.slotToPage[slot];
      if (pid < 0) continue;
      if (this.pinned[pid]) continue;
      if (this.residentChildCount[pid] > 0) continue;
      if (protectedPages.has(pid)) continue;

      const lastUsed = this.pageLastUsedFrame[pid];
      const age = currentFrame > lastUsed ? currentFrame - lastUsed : 0;

      // Thrash guard: do NOT evict an actively used page unless incoming has strictly higher priority!
      if (age < 6) {
        const victimLod = this.meta.pages[pid].lodLevel;
        if (incomingLod <= victimLod && incomingPrio <= this.pagePriority[pid] * 1.25) {
          continue;
        }
      }

      // Strongly prefer evicting genuinely stale pages first; among active pages, evict lowest priority
      const activePenalty = age < 6 ? 1e9 + this.pagePriority[pid] : 0;
      const score = lastUsed + activePenalty + this.meta.pages[pid].lodLevel * 2;
      if (score < bestScore) {
        bestScore = score;
        bestPage = pid;
      }
    }

    if (bestPage < 0) return -1;

    const slot = this.pageToSlot[bestPage];
    this.pageToSlot[bestPage] = -1;
    this.slotToPage[slot] = -1;
    this.pagePriority[bestPage] = 0;
    this.residentPageCount--;
    this.residentGeometryBytes -= this.meta.pages[bestPage].byteSize;
    this.totalEvictions++;
    this.markDirty(bestPage);

    // Decrement parent pages' residentChildCount so they become eligible if all children evict
    const deps = this.meta.pages[bestPage].deps;
    for (let i = 0; i < deps.length; i++) {
      const parentId = deps[i];
      if (this.residentChildCount[parentId] > 0) {
        this.residentChildCount[parentId]--;
      }
    }

    return slot;
  }

  /**
   * Install a batch of verified page payloads in strict topological order (parents before children).
   * Uploads page data via a single batched command encoder before flipping pageTable entries,
   * guaranteeing the GPU never reads partially initialized slots.
   */
  installPagesBatch(
    items: Array<{ pageId: number; payload: Uint8Array; priority?: number }>,
    currentFrame: number,
    skipDepCheck = false
  ): PoolUploadStats {
    if (items.length === 0) {
      return { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0 };
    }

    // Sort ascending by pageId (topological parent-before-child order guaranteed by `.vgm` format)
    const sorted = [...items].sort((a, b) => a.pageId - b.pageId);

    // Protect all pages in this batch and their ancestors from eviction during this install pass
    const protectedSet = new Set<number>();
    for (const it of sorted) {
      protectedSet.add(it.pageId);
      if (!skipDepCheck) this.collectAncestors(it.pageId, protectedSet);
    }

    const uploads: Array<{ pageId: number; slot: number; payload: Uint8Array }> = [];
    let pagesEvicted = 0;

    for (const it of sorted) {
      const pid = it.pageId;
      if (this.pageToSlot[pid] >= 0) continue; // already resident
      if (!skipDepCheck && !this.areDepsResident(pid)) continue; // parent missing

      const prio = it.priority ?? 1;
      let slot: number;
      if (this.freeSlots.length > 0) {
        slot = this.freeSlots.pop()!;
      } else {
        slot = this.evictOneLru(protectedSet, currentFrame, pid, prio);
        if (slot < 0) {
          // Pool saturated with higher-priority active pages -> stop without thrashing!
          continue;
        }
        pagesEvicted++;
      }

      this.pageToSlot[pid] = slot;
      this.slotToPage[slot] = pid;
      this.pageLastUsedFrame[pid] = currentFrame;
      this.pageLoadFrame[pid] = currentFrame;
      this.pagePriority[pid] = prio;
      this.residentPageCount++;
      this.residentGeometryBytes += it.payload.byteLength;
      this.totalInstalls++;
      this.markDirty(pid);

      if (!skipDepCheck) {
        const deps = this.meta.pages[pid].deps;
        for (let i = 0; i < deps.length; i++) {
          this.residentChildCount[deps[i]]++;
        }
      }

      uploads.push({ pageId: pid, slot, payload: it.payload });
    }

    let bytesUploaded = 0;

    // 1. Copy page geometry payloads into pagePoolBuffer using reusable staging buffer
    if (uploads.length > 0) {
      let stagingOffset = 0;
      const pendingCopies: Array<{ srcOff: number; dstOff: number; size: number }> = [];

      const flushStaging = () => {
        if (pendingCopies.length === 0) return;
        const enc = this.device.createCommandEncoder({ label: 'vgm-page-upload' });
        for (const c of pendingCopies) {
          enc.copyBufferToBuffer(this.stagingBuffer, c.srcOff, this.pagePoolBuffer, c.dstOff, c.size);
        }
        this.device.queue.submit([enc.finish()]);
        pendingCopies.length = 0;
        stagingOffset = 0;
      };

      for (const u of uploads) {
        const alignedSize = (u.payload.byteLength + 3) & ~3;
        if (stagingOffset + alignedSize > this.stagingCapacityBytes) {
          flushStaging();
        }
        this.device.queue.writeBuffer(
          this.stagingBuffer,
          stagingOffset,
          u.payload.buffer,
          u.payload.byteOffset,
          u.payload.byteLength
        );
        pendingCopies.push({
          srcOff: stagingOffset,
          dstOff: u.slot * this.maxPageBytes,
          size: alignedSize,
        });
        stagingOffset += alignedSize;
        bytesUploaded += alignedSize;
      }
      flushStaging();
    }

    // 2. Upload ONLY the dirty pageTable & pageLoadFrames entries (typically 4-64 bytes!)
    if (this.dirtyPageTableIds.length > 0) {
      // Sort dirty IDs and coalesce contiguous runs into minimal writeBuffer calls
      this.dirtyPageTableIds.sort((a, b) => a - b);
      let i = 0;
      while (i < this.dirtyPageTableIds.length) {
        const startId = this.dirtyPageTableIds[i];
        let endId = startId;
        while (
          i + 1 < this.dirtyPageTableIds.length &&
          this.dirtyPageTableIds[i + 1] === endId + 1
        ) {
          i++;
          endId = this.dirtyPageTableIds[i];
        }
        const count = endId - startId + 1;
        if (count === 1) {
          const slot = this.pageToSlot[startId];
          this.scratchU32[0] = slot >= 0 ? slot : INVALID_PAGE;
          this.device.queue.writeBuffer(this.pageTableBuffer, startId * 4, this.scratchU32);
          this.scratchU32[0] = this.pageLoadFrame[startId];
          this.device.queue.writeBuffer(this.pageLoadFramesBuffer, startId * 4, this.scratchU32);
        } else {
          const tableRun = new Uint32Array(count);
          const frameRun = new Uint32Array(count);
          for (let k = 0; k < count; k++) {
            const pid = startId + k;
            const slot = this.pageToSlot[pid];
            tableRun[k] = slot >= 0 ? slot : INVALID_PAGE;
            frameRun[k] = this.pageLoadFrame[pid];
          }
          this.device.queue.writeBuffer(this.pageTableBuffer, startId * 4, tableRun);
          this.device.queue.writeBuffer(this.pageLoadFramesBuffer, startId * 4, frameRun);
        }
        bytesUploaded += count * 8;
        i++;
      }

      for (const pid of this.dirtyPageTableIds) {
        this.dirtyPageTableMark[pid] = 0;
      }
      this.dirtyPageTableIds.length = 0;
    }

    return { bytesUploaded, pagesInstalled: uploads.length, pagesEvicted };
  }

  /**
   * Evict all non-pinned pages (used when resetting streaming benchmarks cleanly).
   */
  resetToRootOnly(): void {
    const totalPages = this.meta.header.totalPages;
    for (let pid = 0; pid < totalPages; pid++) {
      if (this.pinned[pid]) {
        this.residentChildCount[pid] = 0;
        continue;
      }
      const slot = this.pageToSlot[pid];
      if (slot >= 0) {
        this.pageToSlot[pid] = -1;
        this.slotToPage[slot] = -1;
        this.freeSlots.push(slot);
        this.residentPageCount--;
        this.residentGeometryBytes -= this.meta.pages[pid].byteSize;
        this.markDirty(pid);
      }
      this.residentChildCount[pid] = 0;
      this.pageLastUsedFrame[pid] = 0;
    }
    // Flush dirty table entries
    if (this.dirtyPageTableIds.length > 0) {
      const fullTable = new Uint32Array(totalPages);
      for (let pid = 0; pid < totalPages; pid++) {
        fullTable[pid] = this.pageToSlot[pid] >= 0 ? this.pageToSlot[pid] : INVALID_PAGE;
        this.dirtyPageTableMark[pid] = 0;
      }
      this.device.queue.writeBuffer(this.pageTableBuffer, 0, fullTable);
      this.dirtyPageTableIds.length = 0;
    }
  }

  getStats() {
    return {
      residentPages: this.residentPageCount,
      maxSlots: this.maxSlots,
      totalPages: this.meta.header.totalPages,
      residentGeometryBytes: this.residentGeometryBytes,
      poolAllocatedBytes: this.budgetBytes,
      totalEvictions: this.totalEvictions,
      totalInstalls: this.totalInstalls,
    };
  }

  destroy(): void {
    this.pagePoolBuffer.destroy();
    this.pageTableBuffer.destroy();
    this.pageLoadFramesBuffer.destroy();
    this.stagingBuffer.destroy();
  }
}
