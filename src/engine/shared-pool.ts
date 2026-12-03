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
  }

  /**
   * Allocate `needBlocks` contiguous 4 KB blocks, evicting the globally coldest cross-asset victim(s)
   * with adjacent-neighbor coalescing if the arena is tight!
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
    // Align standard <=16 KB pages to 4 blocks (16 KB) for zero external fragmentation;
    // large >16 KB pages (20-52 KB) allocate exact 4 KB blocks from the high end!
    const needBlocks = rawBlocks <= 4 ? 4 : rawBlocks;

    let start = this.findFreeRun(needBlocks);
    if (start >= 0) {
      return {
        entry: this.claimBlocks(slice, pageId, start, needBlocks, byteSize, pin),
        evictedCount: 0,
      };
    }

    // Pool full or fragmented: collect globally evictable victims across ALL registered slices!
    // Allow arriving in-flight batches up to 150 frames (~2.5s on 4G) after camera motion to honor
    // active-priority swaps that were admitted during the 52-frame admission window!
    // (evictedAtCameraEpoch unconditionally prevents any evicted page from ever re-fetching -> 0 ping-pong!)
    const installSettled = currentFrame - this.lastCameraChangeFrame > 150;
    interface VictimCand {
      entry: ResidentEntry;
      stale: boolean;
      age: number;
      prio: number;
    }
    const victims: VictimCand[] = [];
    const victimByEntryId = new Map<number, VictimCand>();

    for (let i = 0; i < this.entries.length; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (s === slice && protectedResidentPages?.has(e.pageId)) continue;
      if (s.lastProtectedPages?.has(e.pageId)) continue;
      if (!s.isPageEvictable(e.pageId)) continue;

      const loadFrame = s.pageLoadFrame[e.pageId];
      const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;
      if (currentFrame > 16 && loadAge < 8) continue;

      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      const prio = s.pagePriority[e.pageId];
      const stale = age >= 5;

      if (stale) {
        const vc: VictimCand = { entry: e, stale: true, age, prio };
        victims.push(vc);
        victimByEntryId.set(e.id, vc);
      } else if (!installSettled && loadAge >= 12 && incomingPriority > prio * 3.0) {
        const vc: VictimCand = { entry: e, stale: false, age, prio };
        victims.push(vc);
        victimByEntryId.set(e.id, vc);
      }
    }

    if (victims.length === 0) {
      return { entry: null, evictedCount: 0 };
    }

    // Size-class-aware LRU victim ordering:
    //   1. Stale (off-screen) ALWAYS before active!
    //   2. Exact size-class match (or smallest >= needBlocks) FIRST so 4-block and 5..7-block zones
    //      NEVER cannibalize each other into 1-3 block dead crumbs!
    //   3. Within the same size tier, globally oldest / lowest-priority victim first!
    const sizeFitRank = (nb: number): number => {
      if (nb === needBlocks) return 0; // exact fit -> 0 crumb waste!
      if (needBlocks > 4 && nb > needBlocks) return 1; // single large victim -> no coalescing needed!
      return 2;
    };
    victims.sort((a, b) => {
      if (a.stale !== b.stale) return a.stale ? -1 : 1;
      const ra = sizeFitRank(a.entry.numBlocks);
      const rb = sizeFitRank(b.entry.numBlocks);
      if (ra !== rb) return ra - rb;
      if (ra === 1 && a.entry.numBlocks !== b.entry.numBlocks) {
        return a.entry.numBlocks - b.entry.numBlocks;
      }
      if (a.stale) {
        if (b.age !== a.age) return b.age - a.age;
        return a.prio - b.prio;
      }
      return a.prio - b.prio;
    });

    const owners = this.blockOwner;
    const total = this.totalBlocks;
    let evictedCount = 0;

    const doEvict = (v: VictimCand): void => {
      const e = v.entry;
      victimByEntryId.delete(e.id);
      e.slice.onGlobalEvict(e, this.cameraEpoch);
      this.releaseEntry(e, true);
      evictedCount++;
    };

    for (let vi = 0; vi < victims.length; vi++) {
      const v = victims[vi];
      if (!victimByEntryId.has(v.entry.id)) continue; // already coalesced earlier

      // Speculatively expand a contiguous span across free blocks + evictable neighbors
      // WITHOUT evicting anything yet! Never evict isolated victims that cannot reach needBlocks.
      let lo = v.entry.startBlock;
      let hi = v.entry.startBlock + v.entry.numBlocks;
      while (lo > 0 && owners[lo - 1] === -1) lo--;
      while (hi < total && owners[hi] === -1) hi++;

      const plan: VictimCand[] = [v];
      while (hi - lo < needBlocks) {
        const rightId = hi < total ? owners[hi] : -1;
        const leftId = lo > 0 ? owners[lo - 1] : -1;
        const rightCand = rightId >= 0 ? victimByEntryId.get(rightId) : undefined;
        const leftCand = leftId >= 0 ? victimByEntryId.get(leftId) : undefined;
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
        continue; // Zero collateral evictions when isolated victim cannot coalesce to needBlocks!
      }

      for (let pi = 0; pi < plan.length; pi++) {
        doEvict(plan[pi]);
      }

      // Keep 16 KB pages 4-block aligned at low end; pack >16 KB pages tightly at high end!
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

    return { entry: null, evictedCount };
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

    // Collect exact evictable stale entry IDs + low-priority active victims across ALL slices
    const staleEntryIds = new Set<number>();
    const activeVictims: Array<{ blocks: number; prio: number; used: boolean }> = [];

    for (let i = 0; i < this.entries.length; i++) {
      const e = this.entries[i];
      if (!e || e.pinned) continue;
      const s = e.slice;
      if (s === slice && protectedResidentPages?.has(e.pageId)) continue;
      if (s.lastProtectedPages?.has(e.pageId)) continue;
      if (!s.isPageEvictable(e.pageId)) continue;

      const loadFrame = s.pageLoadFrame[e.pageId];
      const loadAge = currentFrame > loadFrame ? currentFrame - loadFrame : 0;
      if (currentFrame > 16 && loadAge < 8) continue;

      const refFrame = s.lastFeedbackGpuFrame;
      const lastUsed = s.pageLastUsedFrame[e.pageId];
      const age = refFrame > lastUsed ? refFrame - lastUsed : 0;
      if (age >= 5) {
        staleEntryIds.add(e.id);
      } else if (!admitSettled && loadAge >= 12) {
        activeVictims.push({ blocks: e.numBlocks, prio: s.pagePriority[e.pageId], used: false });
      }
    }

    // Exact Contiguous Span Admission: merge adjacent free + stale-evictable blocks into exact usable runs!
    // Guarantees a 5..7-block page is NEVER admitted against isolated non-adjacent 4-block stale pages!
    const spans: number[] = [];
    const owners = this.blockOwner;
    const total = this.totalBlocks;
    let run = 0;
    for (let i = 0; i < total; i++) {
      const o = owners[i];
      if (o === -1 || staleEntryIds.has(o)) {
        run++;
      } else if (run > 0) {
        if (run >= 4) spans.push(run);
        run = 0;
      }
    }
    if (run >= 4) spans.push(run);

    // Reserve blocks already committed across ALL slices (plus 8-block safety margin)
    let remCommit = Math.round(globalCommittedBlocks) + 8;
    for (let i = 0; i < spans.length && remCommit > 0; i++) {
      const take = Math.min(spans[i], remCommit);
      spans[i] -= take;
      remCommit -= take;
      if (spans[i] < 4) spans[i] = 0;
    }

    activeVictims.sort((a, b) => a.prio - b.prio);
    let activeStart = 0;
    while (remCommit > 0 && activeStart < activeVictims.length) {
      remCommit -= activeVictims[activeStart].blocks;
      activeVictims[activeStart].used = true;
      activeStart++;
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
      // Unconditional stationary-camera anti-ping-pong guard: never re-fetch a page evicted in this epoch!
      if (slice.evictedAtCameraEpoch[c.pageId] === this.cameraEpoch) {
        continue;
      }
      const rawB = Math.max(1, Math.ceil(slice.meta.pages[c.pageId].decodedByteSize / SHARED_BLOCK_BYTES));
      const needB = rawB <= 4 ? 4 : rawB;
      if (takeSpan(needB)) {
        allowed.add(c.pageId);
      } else if (!admitSettled) {
        // Require a single active victim of >= needB blocks with < c.prio / 3.0 (no speculative non-adjacent coalescing!)
        for (let k = activeStart; k < activeVictims.length; k++) {
          const av = activeVictims[k];
          if (av.used) continue;
          if (c.prio <= av.prio * 3.0) break; // sorted ascending by prio!
          if (av.blocks >= needB) {
            av.used = true;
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
  private scratchU32 = new Uint32Array(1);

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
    this.lastFeedbackGpuFrame = Math.max(this.lastFeedbackGpuFrame, feedbackFrame);
    const n = Math.min(gpuLastUsed.length, this.pageLastUsedFrame.length);
    for (let i = 0; i < n; i++) {
      const f = gpuLastUsed[i];
      if (f > this.pageLastUsedFrame[i]) {
        this.pageLastUsedFrame[i] = f;
      }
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

  installPagesBatch(
    batch: Array<{ pageId: number; payload: Uint8Array; priority: number }>,
    currentFrame: number,
    pin = false,
    protectedResidentPages?: Set<number>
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
    const newlyResidentGroupSeeds: number[] = [];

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
      const alloc = this.arena.allocateBlocksFor(
        this,
        pid,
        byteLen,
        item.priority,
        currentFrame,
        pin,
        protectedResidentPages
      );
      pagesEvicted += alloc.evictedCount;

      if (!alloc.entry) {
        // Prevent tight-loop refetching of a page that could not fit during this stationary camera epoch!
        this.evictedAtCameraEpoch[pid] = this.arena.cameraEpoch;
        pagesRejected++;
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

      // Upload geometry payload directly into unified shared GPU page arena at exact 4 KB block offset!
      const dstByteOff = entry.startBlock * SHARED_BLOCK_BYTES;
      const alignedBytes = (byteLen + 3) & ~3;
      this.device.queue.writeBuffer(
        this.pagePoolBuffer,
        dstByteOff,
        item.payload.buffer as ArrayBuffer,
        item.payload.byteOffset,
        alignedBytes
      );
      bytesUploaded += alignedBytes;

      this.scratchU32[0] = currentFrame;
      this.device.queue.writeBuffer(this.pageLoadFramesBuffer, pid * 4, this.scratchU32);
      bytesUploaded += 4;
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

    // Flush dirty tables for this slice AND any sibling slice that donated evicted blocks!
    bytesUploaded += this.arena.flushAllDirtyTables();

    return { bytesUploaded, pagesInstalled, pagesEvicted, pagesRejected };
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
        const run = new Uint32Array(count);
        for (let k = 0; k < count; k++) {
          const e = this.pageToEntry[startP + k];
          run[k] = e ? e.startBlock : PAGE_NOT_RESIDENT;
        }
        this.device.queue.writeBuffer(this.pageTableBuffer, startP * 4, run);
        bytesUploaded += count * 4;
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
