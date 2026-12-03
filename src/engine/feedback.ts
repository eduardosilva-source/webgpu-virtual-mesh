export interface GpuFrameStats {
  visibleClusters: number;
  visibleTriangles: number;
  frustumCulled: number;
  backfaceCulled: number;
  fallbackClusters: number;
  requestedPages: number;
  occludedCulled: number;
}

export interface FeedbackSnapshot {
  frameIndex: number;
  stats: GpuFrameStats;
  pageRequests: Uint32Array;
  pageLastUsed: Uint32Array;
  bytesReadBack: number;
}

interface ReadbackSlot {
  buffer: GPUBuffer;
  state: 'idle' | 'mapping';
  frameIndex: number;
}

/**
 * Compact, throttled, double-buffered async GPU->CPU residency feedback reader.
 * Never blocks or awaits inside the render loop.
 */
export class GpuFeedbackRing {
  readonly totalPages: number;
  readonly statsOffset = 0;
  readonly statsBytes = 32; // 8 x u32
  readonly reqOffset: number;
  readonly reqBytes: number;
  readonly useOffset: number;
  readonly useBytes: number;
  readonly totalSlotBytes: number;

  private slots: ReadbackSlot[];
  private nextSlotIdx = 0;
  private lastCopyFrame = -100;
  private latestSnapshot: FeedbackSnapshot | null = null;
  private pendingCallbacks: Array<(snap: FeedbackSnapshot) => void> = [];
  private destroyed = false;

  // Reusable CPU copy buffers (zero per-frame allocations)
  private cpuPageRequests: Uint32Array;
  private cpuPageLastUsed: Uint32Array;

  constructor(device: GPUDevice, totalPages: number) {
    this.totalPages = totalPages;
    this.reqOffset = this.statsBytes;
    this.reqBytes = Math.max(4, totalPages * 4);
    this.useOffset = this.reqOffset + this.reqBytes;
    this.useBytes = Math.max(4, totalPages * 4);
    this.totalSlotBytes = this.useOffset + this.useBytes;

    this.cpuPageRequests = new Uint32Array(totalPages);
    this.cpuPageLastUsed = new Uint32Array(totalPages);

    this.slots = [0, 1].map((i) => ({
      buffer: device.createBuffer({
        label: `vgm-feedback-readback-${i}`,
        size: this.totalSlotBytes,
        usage: GPUBufferUsage.MAP_READ | GPUBufferUsage.COPY_DST,
      }),
      state: 'idle',
      frameIndex: 0,
    }));
  }

  /**
   * Conditionally encodes feedback copies into the current command encoder if a ring slot is idle
   * and the throttle interval has elapsed. Returns slot index if encoded, else -1.
   */
  encodeIfReady(
    encoder: GPUCommandEncoder,
    statsBuffer: GPUBuffer,
    statsSrcOffset: number,
    pageRequestBuffer: GPUBuffer,
    pageLastUsedBuffer: GPUBuffer,
    frameIndex: number,
    minIntervalFrames: number
  ): number {
    if (this.destroyed) return -1;
    if (frameIndex - this.lastCopyFrame < minIntervalFrames) return -1;

    let slotIdx = -1;
    for (let k = 0; k < this.slots.length; k++) {
      const idx = (this.nextSlotIdx + k) % this.slots.length;
      if (this.slots[idx].state === 'idle') {
        slotIdx = idx;
        break;
      }
    }
    if (slotIdx < 0) return -1;

    const slot = this.slots[slotIdx];
    this.nextSlotIdx = (slotIdx + 1) % this.slots.length;
    this.lastCopyFrame = frameIndex;
    slot.frameIndex = frameIndex;

    encoder.copyBufferToBuffer(statsBuffer, statsSrcOffset, slot.buffer, this.statsOffset, this.statsBytes);
    encoder.copyBufferToBuffer(pageRequestBuffer, 0, slot.buffer, this.reqOffset, this.reqBytes);
    encoder.copyBufferToBuffer(pageLastUsedBuffer, 0, slot.buffer, this.useOffset, this.useBytes);
    // Clear pageRequestBuffer directly on the GPU so no CPU upload is needed!
    encoder.clearBuffer(pageRequestBuffer, 0, this.reqBytes);

    return slotIdx;
  }

  /**
   * Call immediately AFTER `device.queue.submit(...)` with the slot returned by `encodeIfReady`.
   * Starts non-blocking async mapping; invokes `onComplete` when GPU finishes.
   */
  beginAsyncReadback(slotIdx: number, onComplete?: (snap: FeedbackSnapshot) => void): void {
    if (slotIdx < 0 || this.destroyed) return;
    const slot = this.slots[slotIdx];
    slot.state = 'mapping';

    slot.buffer
      .mapAsync(GPUMapMode.READ)
      .then(() => {
        if (this.destroyed) {
          slot.buffer.unmap();
          slot.state = 'idle';
          return;
        }
        const mapped = slot.buffer.getMappedRange();
        const u32 = new Uint32Array(mapped);

        const stats: GpuFrameStats = {
          visibleClusters: u32[0],
          visibleTriangles: u32[1],
          frustumCulled: u32[2],
          backfaceCulled: u32[3],
          fallbackClusters: u32[4],
          requestedPages: u32[5],
          occludedCulled: u32[6],
        };

        const reqStart = this.reqOffset >>> 2;
        const useStart = this.useOffset >>> 2;
        this.cpuPageRequests.set(u32.subarray(reqStart, reqStart + this.totalPages));
        this.cpuPageLastUsed.set(u32.subarray(useStart, useStart + this.totalPages));

        slot.buffer.unmap();
        slot.state = 'idle';

        const snap: FeedbackSnapshot = {
          frameIndex: slot.frameIndex,
          stats,
          pageRequests: this.cpuPageRequests,
          pageLastUsed: this.cpuPageLastUsed,
          bytesReadBack: this.totalSlotBytes,
        };
        this.latestSnapshot = snap;
        if (onComplete) onComplete(snap);
        if (this.pendingCallbacks.length > 0) {
          const cbs = this.pendingCallbacks.splice(0, this.pendingCallbacks.length);
          for (const cb of cbs) cb(snap);
        }
      })
      .catch(() => {
        slot.state = 'idle';
      });
  }

  getLatest(): FeedbackSnapshot | null {
    return this.latestSnapshot;
  }

  clearLatest(): void {
    this.latestSnapshot = null;
    this.lastCopyFrame = -100;
  }

  waitNextSnapshot(): Promise<FeedbackSnapshot> {
    return new Promise((resolve) => {
      this.pendingCallbacks.push(resolve);
    });
  }

  destroy(): void {
    this.destroyed = true;
    for (const s of this.slots) {
      s.buffer.destroy();
    }
  }
}
