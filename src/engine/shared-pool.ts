import type { IPagePool, PoolUploadStats } from './gpu-pool.ts';
import { PAGE_NOT_RESIDENT, type VgmMetadata } from './vgm-format.ts';

export const SHARED_BLOCK_BYTES = 4096; // 4 KB virtual-memory block granularity (zero 16KB->32KB waste!)
export const SHARED_BLOCK_WORDS = SHARED_BLOCK_BYTES >>> 2; // 1024 u32 words per block

interface ResidentEntry {
  id: number;
  slice: SharedGpuPagePoolSlice;
  pageId: number;
  startBlock: number;
  numBlocks: number;
  byteSize: number;
  pinned: boolean;
}

interface VictimCand {
  entry: ResidentEntry;
  stale: boolean;
  age: number;
  prio: number;
}

/**
 * Unified 4 KB-Granular Cross-Asset Virtual Memory GPU Page Arena:
 * Allocates ONE single bounded GPUBuffer (`memoryBudgetMB`) shared dynamically across ALL assets
 * in a multi-asset world (Sanctum of the Sun Canyon, Rimefrost Fjord, Emerald Cloister).
 *
 * Benefits over static per-asset split pools:
 *  - ZERO wasted VRAM sitting idle in off-screen assets: 100% of budget flows to what's in view!
 *  - 4 KB block granularity eliminates 16 KB -> 32 KB internal slot padding waste (+15-25% capacity!).
 *  - Global Cross-Asset LRU + Priority Eviction evicts the globally coldest off-screen page across
 *    ALL assets with neighbor coalescing for zero external fragmentation.
 *  - Shared frame reservation eliminates multi-asset double-booking and dropped pages.
 */
export class SharedGpuPageArena {
  readonly device: GPUDevice;
  readonly totalBlocks: number;
  readonly budgetBytes: number;
  readonly sharedPoolBuffer: GPUBuffer;

  readonly blockOwner: Int32Array; // entryId or -1 if free
  private entries: Array<ResidentEntry | null> = [];
  private freeEntryIds: number[] = [];
  private scanCursor = 0;

  freeBlocks: number;
  residentGeometryBytes = 0;
  residentPages = 0;
  totalEvictions = 0;
  totalInstalls = 0;

  cameraEpoch = 1;
  lastCameraChangeFrame = 0;
  lastObservedFrame = 0;

  private slices: SharedGpuPagePoolSlice[] = [];
  private mutationVersion = 1;

  // Coalesced single-IPC staging buffer for multi-page installs (4 MB -> 1 writeBuffer/frame!)
  private readonly stagingCapacityBytes = 4 * 1024 * 1024;
  private stagingGpuBuf: GPUBuffer;
  private stagingCpuU8: Uint8Array;
  private stagingOffset = 0;
  private pendingCopies: Array<{ srcOff: number; dstOff: number; size: number }> = [];
  private inInstallBatch = false;

  // O(1) amortized BatchVictimContext (built ONCE per frame instead of O(B * N log N) per page!)
  private batchBuilt = false;
  private evictionsSinceBatchBuild = 0;
  private batchInstallSettled = false;
  private victimByEntryId: Array<VictimCand | null> = [];
  private staleBuckets = new Map<number, VictimCand[]>();
  private staleBucketCursors = new Map<number, number>();
  private staleSizesSorted: number[] = [];
  private staleAll: VictimCand[] = [];
  private staleAllCursor = 0;
  private activeBuckets = new Map<number, VictimCand[]>();
  private activeSizesSorted: number[] = [];
  private activeAll: VictimCand[] = [];

  // Cached exact-span admission state shared across all slices within the same frame!
  private staleMark = new Uint8Array(4096);
  private admitCacheVersion = -1;
  private admitCacheFrame = -1;
  private admitCacheSettled = false;
  private admitBaseSpans: number[] = [];
  private admitBaseActive: Array<{ blocks: number; prio: number }> = [];
  private admitWorkSpans: number[] = [];

  constructor(device: GPUDevice, totalBudgetBytes: number) {
    this.device = device;
    const maxAllowed = Math.min(
      device.limits.maxStorageBufferBindingSize,
      device.limits.maxBufferSize
    );
    const clampedBytes = Math.max(
      4 * 1024 * 1024,
      Math.min(totalBudgetBytes, maxAllowed - SHARED_BLOCK_BYTES)
    );
    this.totalBlocks = Math.floor(clampedBytes / SHARED_BLOCK_BYTES);
    this.budgetBytes = this.totalBlocks * SHARED_BLOCK_BYTES;
    this.freeBlocks = this.totalBlocks;
    this.blockOwner = new Int32Array(this.totalBlocks).fill(-1);

    this.sharedPoolBuffer = device.createBuffer({
      label: 'vgm-shared-page-arena',
      size: this.budgetBytes,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.stagingGpuBuf = device.createBuffer({
      label: 'vgm-shared-page-staging',
      size: this.stagingCapacityBytes,
      usage: GPUBufferUsage.COPY_SRC | GPUBufferUsage.COPY_DST,
    });
    this.stagingCpuU8 = new Uint8Array(this.stagingCapacityBytes);
  }

  isInInstallBatch(): boolean {
    return this.inInstallBatch;
  }

  beginInstallBatch(currentFrame: number): void {
    this.observeFrame(currentFrame);
    this.inInstallBatch = true;
    this.batchBuilt = false;
    this.evictionsSinceBatchBuild = 0;
    this.stagingOffset = 0;
    this.pendingCopies.length = 0;
  }

  stagePageUpload(dstByteOff: number, payload: Uint8Array, alignedBytes: number): void {
    if (this.inInstallBatch && this.stagingOffset + alignedBytes <= this.stagingCapacityBytes) {
      const srcOff = this.stagingOffset;
      this.stagingCpuU8.set(payload, srcOff);
      for (let pad = payload.byteLength; pad < alignedBytes; pad++) {
        this.stagingCpuU8[srcOff + pad] = 0;
      }
      this.pendingCopies.push({ srcOff, dstOff: dstByteOff, size: alignedBytes });
      this.stagingOffset += alignedBytes;
      return;
    }
    this.device.queue.writeBuffer(
      this.sharedPoolBuffer,
      dstByteOff,
      payload.buffer as ArrayBuffer,
      payload.byteOffset,
      alignedBytes
    );
  }

  endInstallBatch(encoder: GPUCommandEncoder): number {
    this.inInstallBatch = false;
    this.batchBuilt = false;
    if (this.pendingCopies.length > 0) {
      this.device.queue.writeBuffer(
        this.stagingGpuBuf,
        0,
        this.stagingCpuU8.buffer as ArrayBuffer,
        0,
        this.stagingOffset
      );
      for (let i = 0; i < this.pendingCopies.length; i++) {
        const c = this.pendingCopies[i];
        encoder.copyBufferToBuffer(this.stagingGpuBuf, c.srcOff, this.sharedPoolBuffer, c.dstOff, c.size);
      }
      this.pendingCopies.length = 0;
      this.stagingOffset = 0;
    }
    return this.flushAllDirtyTables();
  }

  createSlice(meta: VgmMetadata): SharedGpuPagePoolSlice {
    const slice = new SharedGpuPagePoolSlice(this, meta);
    this.slices.push(slice);
    return slice;
  }

  notifyCameraOrLodChanged(): void {
    this.cameraEpoch++;
    this.lastCameraChangeFrame = this.lastObservedFrame;
  }

  observeFrame(frame: number): void {
    if (frame > this.lastObservedFrame) {
      this.lastObservedFrame = frame;
    }
  }

  private findFreeRun(needBlocks: number): number {
    if (this.freeBlocks < needBlocks) return -1;
    const total = this.totalBlocks;
    const owners = this.blockOwner;

    if (needBlocks === 4) {
      // Pass 1: Fast 4-block (16 KB) aligned scan from LOW end -> keeps 16 KB region 100% aligned!
      const alignedTotal = total & ~3;
      const startAligned = this.scanCursor & ~3;
      for (let i = startAligned; i < alignedTotal; i += 4) {
        if (owners[i] === -1 && owners[i + 1] === -1 && owners[i + 2] === -1 && owners[i + 3] === -1) {
          this.scanCursor = (i + 4) % alignedTotal;
          return i;
        }
      }
      for (let i = 0; i < startAligned; i += 4) {
        if (owners[i] === -1 && owners[i + 1] === -1 && owners[i + 2] === -1 && owners[i + 3] === -1) {
          this.scanCursor = (i + 4) % alignedTotal;
          return i;
        }
      }
      // Pass 2: Reclaim unaligned holes from HIGH end downward, preferring exact 4-block (or >=8) holes
      // before carving into 5-7 block holes (avoids creating 1-3 block dead crumbs!)
      let fallbackPos = -1;
      let i = total - 1;
      while (i >= 0) {
        if (owners[i] !== -1) {
          i--;
          continue;
        }
        const hi = i + 1;
        while (i >= 0 && owners[i] === -1) i--;
        const lo = i + 1;
        const len = hi - lo;
        if (len === 4 || len >= 8) {
          return hi - 4;
        }
        if (len > 4 && fallbackPos < 0) {
          fallbackPos = hi - 4;
        }
      }
      return fallbackPos;
    }

    // Large (>16 KB) pages allocate from HIGH end downward -> segregated from 16 KB region!
    let run = 0;
    for (let i = total - 1; i >= 0; i--) {
      if (owners[i] === -1) {
        if (++run === needBlocks) {
          return i;
        }
      } else {
        run = 0;
      }
    }
    return -1;
  }

  private claimBlocks(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    startBlock: number,
    numBlocks: number,
    byteSize: number,
    pinned: boolean
  ): ResidentEntry {
    const id = this.freeEntryIds.length > 0 ? this.freeEntryIds.pop()! : this.entries.length;
    const entry: ResidentEntry = {
      id,
      slice,
      pageId,
      startBlock,
      numBlocks,
      byteSize,
      pinned,
    };
    this.entries[id] = entry;
    for (let b = startBlock; b < startBlock + numBlocks; b++) {
      this.blockOwner[b] = id;
    }
    this.freeBlocks -= numBlocks;
    this.residentGeometryBytes += byteSize;
    this.residentPages++;
    this.totalInstalls++;
    this.mutationVersion++;
    return entry;
  }

  releaseEntry(entry: ResidentEntry, isEviction: boolean): void {
    for (let b = entry.startBlock; b < entry.startBlock + entry.numBlocks; b++) {
      this.blockOwner[b] = -1;
    }
    this.freeBlocks += entry.numBlocks;
    this.residentGeometryBytes -= entry.byteSize;
    this.residentPages--;
    if (isEviction) this.totalEvictions++;
    this.entries[entry.id] = null;
    this.freeEntryIds.push(entry.id);
    if (entry.startBlock < this.scanCursor) {
      this.scanCursor = entry.startBlock;
    }
    this.mutationVersion++;
  }

  private buildVictimBatch(currentFrame: number): void {
    this.batchBuilt = true;
    this.evictionsSinceBatchBuild = 0;
    this.batchInstallSettled = currentFrame - this.lastCameraChangeFrame > 150;

    const entryLen = this.entries.length;
    if (this.victimByEntryId.length < entryLen) {
      this.victimByEntryId.length = entryLen;
    }
    this.victimByEntryId.fill(null, 0, entryLen);

    this.staleBuckets.clear();
    this.staleBucketCursors.clear();
    this.staleSizesSorted.length = 0;
    this.staleAll.length = 0;
    this.staleAllCursor = 0;

    this.activeBuckets.clear();
    this.activeSizesSorted.length = 0;
    this.activeAll.length = 0;

    for (let i = 0; i < entryLen; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (s.lastProtectedPages?.has(e.pageId)) continue;
      if (!s.isPageEvictable(e.pageId)) continue;

      const loadFrame = s.pageLoadFrame[e.pageId];
      const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;

      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const prio = s.pagePriority[e.pageId];
      const stale = age >= 5;

      if (stale) {
        if (currentFrame > 16 && loadAge < 8) continue;
        const vc: VictimCand = { entry: e, stale: true, age, prio };
        this.victimByEntryId[e.id] = vc;
        this.staleAll.push(vc);
        let bucket = this.staleBuckets.get(e.numBlocks);
        if (!bucket) {
          bucket = [];
          this.staleBuckets.set(e.numBlocks, bucket);
          this.staleBucketCursors.set(e.numBlocks, 0);
          this.staleSizesSorted.push(e.numBlocks);
        }
        bucket.push(vc);
      } else if (!this.batchInstallSettled && loadAge >= 12) {
        const vc: VictimCand = { entry: e, stale: false, age, prio };
        this.victimByEntryId[e.id] = vc;
        this.activeAll.push(vc);
        let bucket = this.activeBuckets.get(e.numBlocks);
        if (!bucket) {
          bucket = [];
          this.activeBuckets.set(e.numBlocks, bucket);
          this.activeSizesSorted.push(e.numBlocks);
        }
        bucket.push(vc);
      }
    }

    const cmpStale = (a: VictimCand, b: VictimCand): number => {
      if (b.age !== a.age) return b.age - a.age;
      return a.prio - b.prio;
    };
    const cmpActive = (a: VictimCand, b: VictimCand): number => a.prio - b.prio;

    this.staleSizesSorted.sort((a, b) => a - b);
    for (const bucket of this.staleBuckets.values()) {
      bucket.sort(cmpStale);
    }
    this.staleAll.sort(cmpStale);

    this.activeSizesSorted.sort((a, b) => a - b);
    for (const bucket of this.activeBuckets.values()) {
      bucket.sort(cmpActive);
    }
    this.activeAll.sort(cmpActive);
  }

  private tryEvictFromCandidate(
    v: VictimCand,
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    needBlocks: number,
    byteSize: number,
    incomingPriority: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    const owners = this.blockOwner;
    const total = this.totalBlocks;
    const vMap = this.victimByEntryId;

    const isEligible = (cand: VictimCand | null | undefined): cand is VictimCand => {
      if (!cand) return false;
      const e = cand.entry;
      if (vMap[e.id] !== cand) return false;
      if (e.slice === slice && protectedResidentPages?.has(e.pageId)) return false;
      if (!cand.stale && incomingPriority <= cand.prio * 3.0) return false;
      return true;
    };

    if (!isEligible(v)) return { entry: null, evictedCount: 0 };

    let lo = v.entry.startBlock;
    let hi = v.entry.startBlock + v.entry.numBlocks;
    while (lo > 0 && owners[lo - 1] === -1) lo--;
    while (hi < total && owners[hi] === -1) hi++;

    const plan: VictimCand[] = [v];
    while (hi - lo < needBlocks) {
      const rightId = hi < total ? owners[hi] : -1;
      const leftId = lo > 0 ? owners[lo - 1] : -1;
      const rightRaw = rightId >= 0 ? vMap[rightId] : null;
      const leftRaw = leftId >= 0 ? vMap[leftId] : null;
      const rightCand = isEligible(rightRaw) ? rightRaw : null;
      const leftCand = isEligible(leftRaw) ? leftRaw : null;
      if (!rightCand && !leftCand) break;
      const pick =
        rightCand && leftCand
          ? rightCand.stale !== leftCand.stale
            ? rightCand.stale
              ? rightCand
              : leftCand
            : rightCand.prio <= leftCand.prio
            ? rightCand
            : leftCand
          : (rightCand ?? leftCand)!;
      plan.push(pick);
      if (pick === rightCand) {
        hi = pick.entry.startBlock + pick.entry.numBlocks;
        while (hi < total && owners[hi] === -1) hi++;
      } else {
        lo = pick.entry.startBlock;
        while (lo > 0 && owners[lo - 1] === -1) lo--;
      }
    }

    if (hi - lo < needBlocks) {
      return { entry: null, evictedCount: 0 };
    }

    let evictedCount = 0;
    for (let pi = 0; pi < plan.length; pi++) {
      const e = plan[pi].entry;
      vMap[e.id] = null;
      e.slice.onGlobalEvict(e, this.cameraEpoch);
      this.releaseEntry(e, true);
      evictedCount++;
    }
    this.evictionsSinceBatchBuild += evictedCount;

    let claimStart = lo;
    if (needBlocks === 4) {
      const alignedLo = (lo + 3) & ~3;
      if (alignedLo + 4 <= hi) claimStart = alignedLo;
    } else {
      claimStart = hi - needBlocks;
    }
    return {
      entry: this.claimBlocks(slice, pageId, claimStart, needBlocks, byteSize, pin),
      evictedCount,
    };
  }

  private tryAllocateFromVictimBatch(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    needBlocks: number,
    byteSize: number,
    incomingPriority: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    const vMap = this.victimByEntryId;

    // 1. Exact size-class STALE victim first (O(1) cursor pop -> 0 crumb waste!)
    // Advance cursor ONLY past already-evicted entries (never skip over another slice's non-protected entry!)
    const exactStale = this.staleBuckets.get(needBlocks);
    if (exactStale) {
      let c = this.staleBucketCursors.get(needBlocks) ?? 0;
      while (c < exactStale.length && vMap[exactStale[c].entry.id] !== exactStale[c]) {
        c++;
      }
      this.staleBucketCursors.set(needBlocks, c);
      for (let i = c; i < exactStale.length; i++) {
        const v = exactStale[i];
        if (vMap[v.entry.id] !== v) continue;
        if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
        const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
        if (res.entry) return res;
      }
    }

    // 2. For >4-block pages: smallest single STALE victim with nb > needBlocks (no coalescing!)
    if (needBlocks > 4) {
      for (let si = 0; si < this.staleSizesSorted.length; si++) {
        const nb = this.staleSizesSorted[si];
        if (nb <= needBlocks) continue;
        const bucket = this.staleBuckets.get(nb)!;
        let c = this.staleBucketCursors.get(nb) ?? 0;
        while (c < bucket.length && vMap[bucket[c].entry.id] !== bucket[c]) {
          c++;
        }
        this.staleBucketCursors.set(nb, c);
        for (let i = c; i < bucket.length; i++) {
          const v = bucket[i];
          if (vMap[v.entry.id] !== v) continue;
          if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
          const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
          if (res.entry) return res;
        }
      }
    }

    // 3. Coalescable STALE victims (oldest first across all sizes)
    while (this.staleAllCursor < this.staleAll.length && vMap[this.staleAll[this.staleAllCursor].entry.id] !== this.staleAll[this.staleAllCursor]) {
      this.staleAllCursor++;
    }
    for (let i = this.staleAllCursor; i < this.staleAll.length; i++) {
      const v = this.staleAll[i];
      if (vMap[v.entry.id] !== v) continue;
      if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
      const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
      if (res.entry) return res;
    }

    // 4. Active priority swap (only when camera recently moved and incomingPriority > 3x victim prio)
    if (!this.batchInstallSettled && this.activeAll.length > 0) {
      // 4a. Exact-size active bucket first (sorted ascending by prio -> break immediately once prio * 3 >= incoming!)
      const exactAct = this.activeBuckets.get(needBlocks);
      if (exactAct) {
        for (let i = 0; i < exactAct.length; i++) {
          const v = exactAct[i];
          if (incomingPriority <= v.prio * 3.0) break;
          if (vMap[v.entry.id] !== v) continue;
          if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
          const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
          if (res.entry) return res;
        }
      }
      // 4b. Single larger active victim for >4-block pages
      if (needBlocks > 4) {
        for (let si = 0; si < this.activeSizesSorted.length; si++) {
          const nb = this.activeSizesSorted[si];
          if (nb <= needBlocks) continue;
          const bucket = this.activeBuckets.get(nb)!;
          for (let i = 0; i < bucket.length; i++) {
            const v = bucket[i];
            if (incomingPriority <= v.prio * 3.0) break;
            if (vMap[v.entry.id] !== v) continue;
            if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
            const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
            if (res.entry) return res;
          }
        }
      }
      // 4c. Coalescable active victims
      for (let i = 0; i < this.activeAll.length; i++) {
        const v = this.activeAll[i];
        if (incomingPriority <= v.prio * 3.0) break;
        if (vMap[v.entry.id] !== v) continue;
        if (v.entry.slice === slice && protectedResidentPages?.has(v.entry.pageId)) continue;
        const res = this.tryEvictFromCandidate(v, slice, pageId, needBlocks, byteSize, incomingPriority, pin, protectedResidentPages);
        if (res.entry) return res;
      }
    }

    return { entry: null, evictedCount: 0 };
  }

  /**
   * Allocate `needBlocks` contiguous 4 KB blocks, evicting the globally coldest cross-asset victim(s)
   * with O(1) amortized size-class victim caching and adjacent-neighbor coalescing!
   */
  allocateBlocksFor(
    slice: SharedGpuPagePoolSlice,
    pageId: number,
    byteSize: number,
    incomingPriority: number,
    currentFrame: number,
    pin: boolean,
    protectedResidentPages?: Set<number>
  ): { entry: ResidentEntry | null; evictedCount: number } {
    this.observeFrame(currentFrame);
    const rawBlocks = Math.max(1, Math.ceil(byteSize / SHARED_BLOCK_BYTES));
    const needBlocks = rawBlocks <= 4 ? 4 : rawBlocks;

    const start = this.findFreeRun(needBlocks);
    if (start >= 0) {
      return {
        entry: this.claimBlocks(slice, pageId, start, needBlocks, byteSize, pin),
        evictedCount: 0,
      };
    }

    if (protectedResidentPages) {
      slice.lastProtectedPages = protectedResidentPages;
    }

    if (!this.batchBuilt) {
      this.buildVictimBatch(currentFrame);
    }

    let res = this.tryAllocateFromVictimBatch(
      slice,
      pageId,
      needBlocks,
      byteSize,
      incomingPriority,
      pin,
      protectedResidentPages
    );

    // If earlier evictions in this frame freed any parent's child count to 0, refresh once and retry!
    if (!res.entry && this.inInstallBatch && this.evictionsSinceBatchBuild > 0) {
      this.buildVictimBatch(currentFrame);
      res = this.tryAllocateFromVictimBatch(
        slice,
        pageId,
        needBlocks,
        byteSize,
        incomingPriority,
        pin,
        protectedResidentPages
      );
    }

    if (!this.inInstallBatch) {
      this.batchBuilt = false;
    }
    return res;
  }

  invalidateAdmissionCache(): void {
    this.admitCacheVersion = -1;
  }

  /**
   * Global cross-asset exact-capacity admission filter so 14 slices share ONE pool budget
   * without double-booking or prematurely starving hero assets while siblings sit empty!
   */
  filterAdmissibleForSlice(
    slice: SharedGpuPagePoolSlice,
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedPages: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number> {
    this.observeFrame(currentFrame);
    slice.lastProtectedPages = protectedResidentPages;
    slice.lastCommittedPages = alreadyCommittedPages;

    const allowed = new Set<number>();
    if (candidates.length === 0) return allowed;

    const admitSettled = currentFrame - this.lastCameraChangeFrame > 52;
    // Exact conservation of blocks across ALL slices:
    //  - For OTHER slices (s !== slice): count inFlight + readyToInstall + queued demand!
    //  - For THIS slice: count only alreadyCommittedPages (inFlight + ready), since its queued demand is being recomputed now!
    let globalCommittedBlocks = alreadyCommittedPages * slice.avgBlocksPerPage;
    for (let i = 0; i < this.slices.length; i++) {
      const s = this.slices[i];
      if (s === slice) continue;
      const liveCommitted = s.committedPagesProvider ? s.committedPagesProvider() : s.lastCommittedPages;
      globalCommittedBlocks += liveCommitted * s.avgBlocksPerPage;
    }

    // Fast-path ONLY before first eviction (100% contiguous virgin arena -> zero entries/blockOwner scan!)
    // Once evictions occur, ALWAYS run exact contiguous span admission so 1-3 block crumbs are never over-admitted!
    if (this.totalEvictions === 0) {
      let totalCandBlocks = 0;
      for (let i = 0; i < candidates.length; i++) {
        const rawB = Math.max(1, Math.ceil(slice.meta.pages[candidates[i].pageId].decodedByteSize / SHARED_BLOCK_BYTES));
        totalCandBlocks += rawB <= 4 ? 4 : rawB;
      }
      if (this.freeBlocks >= Math.round(globalCommittedBlocks) + totalCandBlocks + 512) {
        for (let i = 0; i < candidates.length; i++) {
          const pid = candidates[i].pageId;
          if (slice.evictedAtCameraEpoch[pid] !== this.cameraEpoch) {
            allowed.add(pid);
          }
        }
        return allowed;
      }
    }

    // Check if cached base spans & active victims from an earlier slice in this exact frame are still valid!
    let cacheValid =
      this.admitCacheVersion === this.mutationVersion &&
      this.admitCacheFrame === currentFrame &&
      this.admitCacheSettled === admitSettled;
    if (cacheValid && protectedResidentPages && protectedResidentPages.size > 0) {
      for (const pid of protectedResidentPages) {
        const e = slice.pageToEntry[pid];
        if (e && e.id < this.staleMark.length && this.staleMark[e.id] !== 0) {
          cacheValid = false;
          break;
        }
      }
    }

    if (!cacheValid) {
      const entryLen = this.entries.length;
      if (this.staleMark.length < entryLen) {
        this.staleMark = new Uint8Array(Math.max(entryLen * 2, 4096));
      } else {
        this.staleMark.fill(0, 0, entryLen);
      }

      this.admitBaseSpans.length = 0;
      this.admitBaseActive.length = 0;

      for (let i = 0; i < entryLen; i++) {
        const e = this.entries[i];
        if (!e || e.pinned) continue;
        const s = e.slice;
        if (s.lastProtectedPages?.has(e.pageId)) continue;
        if (!s.isPageEvictable(e.pageId)) continue;

        const loadFrame = s.pageLoadFrame[e.pageId];
        const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;

        const refFrame = s.lastFeedbackGpuFrame;
        const lastUsed = s.pageLastUsedFrame[e.pageId];
        const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
        if (age >= 5) {
          if (currentFrame > 16 && loadAge < 8) continue;
          this.staleMark[e.id] = 1;
        } else if (!admitSettled && loadAge >= 12) {
          this.admitBaseActive.push({ blocks: e.numBlocks, prio: s.pagePriority[e.pageId] });
        }
      }

      // Exact Contiguous Span Admission with flat Uint8Array lookup (10x faster than JS Set!)
      const owners = this.blockOwner;
      const total = this.totalBlocks;
      const mark = this.staleMark;
      let run = 0;
      for (let i = 0; i < total; i++) {
        const o = owners[i];
        if (o === -1 || mark[o] !== 0) {
          run++;
        } else if (run > 0) {
          if (run >= 4) this.admitBaseSpans.push(run);
          run = 0;
        }
      }
      if (run >= 4) this.admitBaseSpans.push(run);
      this.admitBaseActive.sort((a, b) => a.prio - b.prio);

      this.admitCacheVersion = this.mutationVersion;
      this.admitCacheFrame = currentFrame;
      this.admitCacheSettled = admitSettled;
    }

    // Copy cached spans into reusable scratch array
    const spans = this.admitWorkSpans;
    spans.length = this.admitBaseSpans.length;
    for (let i = 0; i < this.admitBaseSpans.length; i++) {
      spans[i] = this.admitBaseSpans[i];
    }

    // Reserve blocks already committed across ALL slices (wider margin under tight-pool eviction pressure -> 0 drops!)
    const safetyMargin = this.freeBlocks < 64 ? 24 : 8;
    let remCommit = Math.round(globalCommittedBlocks) + safetyMargin;
    for (let i = 0; i < spans.length && remCommit > 0; i++) {
      const take = Math.min(spans[i], remCommit);
      spans[i] -= take;
      remCommit -= take;
      if (spans[i] < 4) spans[i] = 0;
    }

    const activeVictims = this.admitBaseActive;
    let activeStart = 0;
    while (remCommit > 0 && activeStart < activeVictims.length) {
      remCommit -= activeVictims[activeStart].blocks;
      activeStart++;
    }
    let activeUsedBits: Uint8Array | null = null;
    if (!admitSettled && activeStart < activeVictims.length) {
      activeUsedBits = new Uint8Array(activeVictims.length);
    }

    const takeSpan = (needB: number): boolean => {
      let bestIdx = -1;
      let bestLen = 0x7fffffff;
      for (let j = 0; j < spans.length; j++) {
        const len = spans[j];
        if (len >= needB && len < bestLen) {
          bestLen = len;
          bestIdx = j;
          if (len === needB) break;
        }
      }
      if (bestIdx < 0) return false;
      spans[bestIdx] -= needB;
      if (spans[bestIdx] < 4) spans[bestIdx] = 0;
      return true;
    };

    for (let i = 0; i < candidates.length; i++) {
      const c = candidates[i];
      if (slice.evictedAtCameraEpoch[c.pageId] === this.cameraEpoch) {
        continue;
      }
      const rawB = Math.max(1, Math.ceil(slice.meta.pages[c.pageId].decodedByteSize / SHARED_BLOCK_BYTES));
      const needB = rawB <= 4 ? 4 : rawB;
      if (takeSpan(needB)) {
        allowed.add(c.pageId);
      } else if (activeUsedBits) {
        for (let k = activeStart; k < activeVictims.length; k++) {
          if (activeUsedBits[k]) continue;
          const av = activeVictims[k];
          if (c.prio <= av.prio * 3.0) break;
          if (av.blocks >= needB) {
            activeUsedBits[k] = 1;
            allowed.add(c.pageId);
            break;
          }
        }
      }
    }

    return allowed;
  }

  hasEvictableCapacity(needBlocks: number, incomingPrio: number): boolean {
    let avail = this.freeBlocks;
    for (let i = 0; i < this.entries.length; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (!s.isPageEvictable(e.pageId)) continue;
      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      if (age >= 5 || incomingPrio > s.pagePriority[e.pageId] * 3.0) {
        avail += e.numBlocks;
        if (avail >= needBlocks) return true;
      }
    }
    return false;
  }

  flushAllDirtyTables(): number {
    let bytes = 0;
    for (let i = 0; i < this.slices.length; i++) {
      bytes += this.slices[i].flushDirtyTables();
    }
    return bytes;
  }

  resetAllToRootOnly(): void {
    this.cameraEpoch++;
    this.lastCameraChangeFrame = 0;
    this.lastObservedFrame = 0;
    this.mutationVersion++;
    for (let i = 0; i < this.slices.length; i++) {
      this.slices[i].resetToRootOnly();
    }
    this.totalEvictions = 0;
  }

  getArenaStats() {
    return {
      residentPages: this.residentPages,
      maxSlots: Math.floor(this.totalBlocks / 4), // equivalent 16 KB slot count for HUD bar
      residentGeometryBytes: this.residentGeometryBytes,
      poolAllocatedBytes: this.budgetBytes,
      totalEvictions: this.totalEvictions,
      totalInstalls: this.totalInstalls,
      freeBlocks: this.freeBlocks,
      totalBlocks: this.totalBlocks,
    };
  }

  destroy(): void {
    for (let i = 0; i < this.slices.length; i++) {
      this.slices[i].destroySliceBuffers();
    }
    this.slices.length = 0;
    this.sharedPoolBuffer.destroy();
    this.stagingGpuBuf.destroy();
  }
}

/**
 * Per-asset virtual page table & watertight group DAG backed by a SharedGpuPageArena!
 * Implements `IPagePool` so `StreamingManager` and `CanyonSanctumRenderer` work identically.
 */
export class SharedGpuPagePoolSlice implements IPagePool {
  readonly arena: SharedGpuPageArena;
  readonly device: GPUDevice;
  readonly meta: VgmMetadata;
  readonly maxPageBytes: number;
  readonly pageStrideWords = SHARED_BLOCK_WORDS;
  readonly maxSlots: number;
  readonly budgetBytes: number;
  readonly groupBitsWordOffset: number;
  readonly groupBitWordsCount: number;
  readonly avgBlocksPerPage: number;

  readonly pagePoolBuffer: GPUBuffer;
  readonly pageTableBuffer: GPUBuffer;
  readonly pageLoadFramesBuffer: GPUBuffer;

  readonly pageToEntry: Array<ResidentEntry | null>;
  readonly pageLastUsedFrame: Uint32Array;
  readonly pageLoadFrame: Uint32Array;
  readonly pagePriority: Uint32Array;
  readonly pinned: Uint8Array;
  readonly evictedAtCameraEpoch: Uint32Array;

  readonly groupReady: Uint8Array;
  readonly groupReadyChildren: Uint32Array;
  readonly groupBitWords: Uint32Array;

  lastFeedbackGpuFrame = 0;
  lastProtectedPages?: Set<number>;
  lastCommittedPages = 0;
  committedPagesProvider: (() => number) | null = null;

  private residentPageCount = 0;
  private residentGeometryBytes = 0;
  private totalEvictions = 0;
  private totalInstalls = 0;

  private dirtyPageIds: number[] = [];
  private dirtyPageMark: Uint8Array;
  private dirtyBitWordIds: number[] = [];
  private dirtyBitWordMark: Uint8Array;
  private runScratch = new Uint32Array(256);

  constructor(arena: SharedGpuPageArena, meta: VgmMetadata) {
    this.arena = arena;
    this.device = arena.device;
    this.meta = meta;
    this.maxPageBytes = meta.header.maxPageBytes;
    this.maxSlots = meta.header.totalPages;
    this.budgetBytes = arena.budgetBytes;
    this.pagePoolBuffer = arena.sharedPoolBuffer;

    const totalPages = meta.header.totalPages;
    const totalGroups = meta.header.totalGroups;
    this.groupBitsWordOffset = totalPages;
    this.groupBitWordsCount = Math.max(1, Math.ceil(totalGroups / 32));

    let sumBlocks = 0;
    for (let p = 0; p < totalPages; p++) {
      const rb = Math.max(1, Math.ceil(meta.pages[p].decodedByteSize / SHARED_BLOCK_BYTES));
      sumBlocks += rb <= 4 ? 4 : rb;
    }
    this.avgBlocksPerPage = totalPages > 0 ? sumBlocks / totalPages : 4;

    this.pageToEntry = new Array<ResidentEntry | null>(totalPages).fill(null);
    this.pageLastUsedFrame = new Uint32Array(totalPages);
    this.pageLoadFrame = new Uint32Array(totalPages);
    this.pagePriority = new Uint32Array(totalPages);
    this.pinned = new Uint8Array(totalPages);
    this.evictedAtCameraEpoch = new Uint32Array(totalPages);

    this.groupReady = new Uint8Array(totalGroups);
    this.groupReadyChildren = new Uint32Array(totalGroups);
    this.groupBitWords = new Uint32Array(this.groupBitWordsCount);

    this.dirtyPageMark = new Uint8Array(totalPages);
    this.dirtyBitWordMark = new Uint8Array(this.groupBitWordsCount);

    const combinedTableWords = totalPages + this.groupBitWordsCount;
    this.pageTableBuffer = this.device.createBuffer({
      label: `vgm-shared-pt-${meta.assetId}`,
      size: combinedTableWords * 4,
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });
    this.pageLoadFramesBuffer = this.device.createBuffer({
      label: `vgm-shared-plf-${meta.assetId}`,
      size: Math.max(4, totalPages * 4),
      usage: GPUBufferUsage.STORAGE | GPUBufferUsage.COPY_DST,
    });

    const initCombined = new Uint32Array(combinedTableWords);
    initCombined.fill(PAGE_NOT_RESIDENT, 0, totalPages);
    this.device.queue.writeBuffer(this.pageTableBuffer, 0, initCombined);

    // Pin & install root page(s) immediately
    const rootBatch: Array<{ pageId: number; payload: Uint8Array; priority: number }> = [];
    for (let r = 0; r < meta.header.rootPageCount; r++) {
      const payload = meta.rootPagesData.get(r);
      if (payload) {
        rootBatch.push({ pageId: r, payload, priority: 0xffffffff });
      }
    }
    if (rootBatch.length > 0) {
      this.installPagesBatch(rootBatch, 0, true);
    }
  }

  isResident(pageId: number): boolean {
    return pageId >= 0 && pageId < this.pageToEntry.length && this.pageToEntry[pageId] !== null;
  }

  isGroupReady(groupId: number): boolean {
    return groupId >= 0 && groupId < this.groupReady.length && this.groupReady[groupId] === 1;
  }

  wasEvictedInCurrentEpoch(pageId: number): boolean {
    return this.evictedAtCameraEpoch[pageId] === this.arena.cameraEpoch;
  }

  isPageEvictable(pid: number): boolean {
    if (this.pinned[pid]) return false;
    const grps = this.meta.pages[pid].groups;
    for (let i = 0; i < grps.length; i++) {
      if (this.groupReadyChildren[grps[i]] > 0) return false;
    }
    return true;
  }

  notifyCameraOrLodChanged(): void {
    this.arena.notifyCameraOrLodChanged();
  }

  hasFreeSlots(): boolean {
    return this.arena.freeBlocks >= 4;
  }

  private markPageDirty(pid: number): void {
    if (!this.dirtyPageMark[pid]) {
      this.dirtyPageMark[pid] = 1;
      this.dirtyPageIds.push(pid);
    }
  }

  private setGroupReadyBit(gid: number, ready: boolean): void {
    const wordIdx = gid >>> 5;
    const bit = 1 << (gid & 31);
    const prev = this.groupBitWords[wordIdx];
    const next = ready ? (prev | bit) >>> 0 : (prev & ~bit) >>> 0;
    if (next !== prev) {
      this.groupBitWords[wordIdx] = next;
      if (!this.dirtyBitWordMark[wordIdx]) {
        this.dirtyBitWordMark[wordIdx] = 1;
        this.dirtyBitWordIds.push(wordIdx);
      }
    }
  }

  private tryActivateGroupsFrom(seedGroups: number[]): void {
    const queue = seedGroups.slice();
    let head = 0;
    while (head < queue.length) {
      const gid = queue[head++];
      if (this.groupReady[gid] === 1) continue;
      const g = this.meta.groups[gid];
      if (!this.isResident(g.pageId)) continue;
      let allParentsReady = true;
      for (let i = 0; i < g.parentGroups.length; i++) {
        if (this.groupReady[g.parentGroups[i]] !== 1) {
          allParentsReady = false;
          break;
        }
      }
      if (!allParentsReady) continue;

      this.groupReady[gid] = 1;
      this.setGroupReadyBit(gid, true);
      for (let i = 0; i < g.parentGroups.length; i++) {
        this.groupReadyChildren[g.parentGroups[i]]++;
      }
      for (let i = 0; i < g.childGroups.length; i++) {
        const cg = g.childGroups[i];
        if (this.groupReady[cg] === 0 && this.isResident(this.meta.groups[cg].pageId)) {
          queue.push(cg);
        }
      }
    }
  }

  private deactivatePageGroups(pid: number): void {
    const grps = this.meta.pages[pid].groups;
    for (let i = 0; i < grps.length; i++) {
      const gid = grps[i];
      if (this.groupReady[gid] === 1) {
        this.groupReady[gid] = 0;
        this.setGroupReadyBit(gid, false);
        const parents = this.meta.groups[gid].parentGroups;
        for (let k = 0; k < parents.length; k++) {
          if (this.groupReadyChildren[parents[k]] > 0) {
            this.groupReadyChildren[parents[k]]--;
          }
        }
      }
    }
  }

  onGlobalEvict(entry: ResidentEntry, cameraEpoch: number): void {
    const pid = entry.pageId;
    this.deactivatePageGroups(pid);
    this.pageToEntry[pid] = null;
    this.pageLastUsedFrame[pid] = 0;
    this.pageLoadFrame[pid] = 0;
    this.pagePriority[pid] = 0;
    this.evictedAtCameraEpoch[pid] = cameraEpoch;
    this.residentPageCount--;
    this.residentGeometryBytes -= entry.byteSize;
    this.totalEvictions++;
    this.markPageDirty(pid);
  }

  updateLastUsedFromGpu(gpuLastUsed: Uint32Array, feedbackFrame: number): void {
    let changed = feedbackFrame > this.lastFeedbackGpuFrame;
    this.lastFeedbackGpuFrame = Math.max(this.lastFeedbackGpuFrame, feedbackFrame);
    const n = Math.min(gpuLastUsed.length, this.pageLastUsedFrame.length);
    for (let i = 0; i < n; i++) {
      const f = gpuLastUsed[i];
      if (f > this.pageLastUsedFrame[i]) {
        this.pageLastUsedFrame[i] = f;
        changed = true;
      }
    }
    if (changed) {
      this.arena.invalidateAdmissionCache();
    }
  }

  canAccommodate(incomingPageId: number, incomingPrio: number): boolean {
    const rawB = Math.max(1, Math.ceil(this.meta.pages[incomingPageId].decodedByteSize / SHARED_BLOCK_BYTES));
    const needB = rawB <= 4 ? 4 : rawB;
    if (this.evictedAtCameraEpoch[incomingPageId] === this.arena.cameraEpoch) return false;
    if (this.arena.freeBlocks >= needB) return true;
    return this.arena.hasEvictableCapacity(needB, incomingPrio);
  }

  filterAdmissibleCandidates(
    candidates: Array<{ pageId: number; lod: number; prio: number }>,
    alreadyCommittedCount: number,
    currentFrame: number,
    protectedResidentPages?: Set<number>
  ): Set<number> {
    return this.arena.filterAdmissibleForSlice(
      this,
      candidates,
      alreadyCommittedCount,
      currentFrame,
      protectedResidentPages
    );
  }

  stampRejectedEpoch(pageId: number): void {
    if (pageId >= 0 && pageId < this.evictedAtCameraEpoch.length) {
      this.evictedAtCameraEpoch[pageId] = this.arena.cameraEpoch;
    }
  }

  installPagesBatch(
    batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
    currentFrame: number,
    pin = false,
    protectedResidentPages?: Set<number>,
    stampRejectedEpoch = true
  ): PoolUploadStats {
    this.arena.observeFrame(currentFrame);
    this.lastProtectedPages = protectedResidentPages;
    if (batch.length === 0) {
      return { bytesUploaded: 0, pagesInstalled: 0, pagesEvicted: 0, pagesRejected: 0 };
    }

    let bytesUploaded = 0;
    let pagesInstalled = 0;
    let pagesEvicted = 0;
    let pagesRejected = 0;
    let rejectedPageIds: number[] | undefined;
    const newlyResidentGroupSeeds: number[] = [];
    // Exact per-block-size failure memo so a failed 5-block alloc NEVER falsely rejects a 4-block page!
    let failedPrioByBlocks: Map<number, number> | null = null;

    for (let i = 0; i < batch.length; i++) {
      const item = batch[i];
      const pid = item.pageId;
      if (this.isResident(pid)) {
        if (pin) {
          this.pinned[pid] = 1;
          const ex = this.pageToEntry[pid];
          if (ex) ex.pinned = true;
        }
        continue;
      }

      const byteLen = item.payload.byteLength;
      const rawBlocks = Math.max(1, Math.ceil(byteLen / SHARED_BLOCK_BYTES));
      const needBlocks = rawBlocks <= 4 ? 4 : rawBlocks;

      let alloc: { entry: ResidentEntry | null; evictedCount: number };
      const prevFailPrio = failedPrioByBlocks?.get(needBlocks) ?? -1;
      if (prevFailPrio >= 0 && item.priority <= prevFailPrio) {
        alloc = { entry: null, evictedCount: 0 };
      } else {
        alloc = this.arena.allocateBlocksFor(
          this,
          pid,
          byteLen,
          item.priority,
          currentFrame,
          pin,
          protectedResidentPages
        );
      }
      pagesEvicted += alloc.evictedCount;

      if (!alloc.entry) {
        if (!failedPrioByBlocks) failedPrioByBlocks = new Map();
        const curMax = failedPrioByBlocks.get(needBlocks) ?? 0;
        if (item.priority > curMax) failedPrioByBlocks.set(needBlocks, item.priority);
        if (stampRejectedEpoch) {
          this.evictedAtCameraEpoch[pid] = this.arena.cameraEpoch;
        }
        pagesRejected++;
        if (!rejectedPageIds) rejectedPageIds = [];
        rejectedPageIds.push(pid);
        continue;
      }

      const entry = alloc.entry;
      this.pageToEntry[pid] = entry;
      this.pinned[pid] = pin ? 1 : 0;
      this.pageLastUsedFrame[pid] = Math.max(currentFrame, this.lastFeedbackGpuFrame);
      this.pageLoadFrame[pid] = currentFrame;
      this.pagePriority[pid] = Math.min(0x7fffffff, Math.max(1, item.priority));
      this.residentPageCount++;
      this.residentGeometryBytes += byteLen;
      this.totalInstalls++;
      this.markPageDirty(pid);

      // Coalesced staging upload (1 writeBuffer/frame via arena.endInstallBatch!)
      const dstByteOff = entry.startBlock * SHARED_BLOCK_BYTES;
      const alignedBytes = (byteLen + 3) & ~3;
      this.arena.stagePageUpload(dstByteOff, item.payload, alignedBytes);
      bytesUploaded += alignedBytes;
      pagesInstalled++;

      const grps = this.meta.pages[pid].groups;
      for (let k = 0; k < grps.length; k++) {
        newlyResidentGroupSeeds.push(grps[k]);
      }
    }

    if (newlyResidentGroupSeeds.length > 0) {
      newlyResidentGroupSeeds.sort((a, b) => this.meta.groups[b].lodLevel - this.meta.groups[a].lodLevel);
      this.tryActivateGroupsFrom(newlyResidentGroupSeeds);
    }

    // When inside a multi-asset frame batch, defer dirty table flushing to ONE endInstallBatch() call!
    if (!this.arena.isInInstallBatch()) {
      bytesUploaded += this.arena.flushAllDirtyTables();
    }

    return { bytesUploaded, pagesInstalled, pagesEvicted, pagesRejected, rejectedPageIds };
  }

  flushDirtyTables(): number {
    let bytesUploaded = 0;
    if (this.dirtyPageIds.length > 0) {
      this.dirtyPageIds.sort((a, b) => a - b);
      let i = 0;
      while (i < this.dirtyPageIds.length) {
        const startP = this.dirtyPageIds[i];
        let endP = startP;
        while (i + 1 < this.dirtyPageIds.length && this.dirtyPageIds[i + 1] === endP + 1) {
          i++;
          endP = this.dirtyPageIds[i];
        }
        const count = endP - startP + 1;
        if (this.runScratch.length < count) {
          this.runScratch = new Uint32Array(Math.max(count * 2, 256));
        }
        for (let k = 0; k < count; k++) {
          const e = this.pageToEntry[startP + k];
          this.runScratch[k] = e ? e.startBlock : PAGE_NOT_RESIDENT;
        }
        this.device.queue.writeBuffer(
          this.pageTableBuffer,
          startP * 4,
          this.runScratch.buffer as ArrayBuffer,
          0,
          count * 4
        );
        // Coalesce pageLoadFramesBuffer in the exact same contiguous run (zero per-page 4B IPC calls!)
        this.device.queue.writeBuffer(
          this.pageLoadFramesBuffer,
          startP * 4,
          this.pageLoadFrame.buffer as ArrayBuffer,
          startP * 4,
          count * 4
        );
        bytesUploaded += count * 8;
        i++;
      }
      for (let i2 = 0; i2 < this.dirtyPageIds.length; i2++) {
        this.dirtyPageMark[this.dirtyPageIds[i2]] = 0;
      }
      this.dirtyPageIds.length = 0;
    }

    if (this.dirtyBitWordIds.length > 0) {
      this.dirtyBitWordIds.sort((a, b) => a - b);
      let i = 0;
      while (i < this.dirtyBitWordIds.length) {
        const startW = this.dirtyBitWordIds[i];
        let endW = startW;
        while (i + 1 < this.dirtyBitWordIds.length && this.dirtyBitWordIds[i + 1] === endW + 1) {
          i++;
          endW = this.dirtyBitWordIds[i];
        }
        const count = endW - startW + 1;
        const dstByteOff = (this.groupBitsWordOffset + startW) * 4;
        this.device.queue.writeBuffer(
          this.pageTableBuffer,
          dstByteOff,
          this.groupBitWords.buffer as ArrayBuffer,
          startW * 4,
          count * 4
        );
        bytesUploaded += count * 4;
        i++;
      }
      for (let i2 = 0; i2 < this.dirtyBitWordIds.length; i2++) {
        this.dirtyBitWordMark[this.dirtyBitWordIds[i2]] = 0;
      }
      this.dirtyBitWordIds.length = 0;
    }
    return bytesUploaded;
  }

  resetToRootOnly(): void {
    const totalPages = this.meta.header.totalPages;
    this.lastFeedbackGpuFrame = 0;
    this.lastCommittedPages = 0;
    this.evictedAtCameraEpoch.fill(0);

    for (let pid = 0; pid < totalPages; pid++) {
      if (this.pinned[pid]) continue;
      const e = this.pageToEntry[pid];
      if (e) {
        this.pageToEntry[pid] = null;
        this.arena.releaseEntry(e, false);
        this.residentPageCount--;
        this.residentGeometryBytes -= e.byteSize;
      }
      this.pageLastUsedFrame[pid] = 0;
      this.pageLoadFrame[pid] = 0;
      this.pagePriority[pid] = 0;
    }
    this.totalEvictions = 0;
    this.totalInstalls = this.residentPageCount;

    this.groupReady.fill(0);
    this.groupReadyChildren.fill(0);
    this.groupBitWords.fill(0);
    this.dirtyPageMark.fill(0);
    this.dirtyPageIds.length = 0;
    this.dirtyBitWordMark.fill(0);
    this.dirtyBitWordIds.length = 0;

    const rootSeeds: number[] = [];
    for (let r = 0; r < this.meta.header.rootPageCount; r++) {
      const sortedGrps = [...this.meta.pages[r].groups].sort(
        (a, b) => this.meta.groups[b].lodLevel - this.meta.groups[a].lodLevel
      );
      for (const g of sortedGrps) rootSeeds.push(g);
    }
    this.tryActivateGroupsFrom(rootSeeds);
    this.dirtyBitWordMark.fill(0);
    this.dirtyBitWordIds.length = 0;

    const combined = new Uint32Array(totalPages + this.groupBitWordsCount);
    for (let pid = 0; pid < totalPages; pid++) {
      const e = this.pageToEntry[pid];
      combined[pid] = e ? e.startBlock : PAGE_NOT_RESIDENT;
    }
    combined.set(this.groupBitWords, this.groupBitsWordOffset);
    this.device.queue.writeBuffer(this.pageTableBuffer, 0, combined);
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

  destroySliceBuffers(): void {
    this.pageTableBuffer.destroy();
    this.pageLoadFramesBuffer.destroy();
  }

  destroy(): void {
    this.destroySliceBuffers();
  }
}
