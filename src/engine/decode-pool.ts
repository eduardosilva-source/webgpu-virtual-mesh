import type { Vec3 } from './math.ts';
import type { DecodedVgmPage } from './meshlet-decoder.ts';
import type {
  DecodeWorkerRequest,
  DecodeWorkerResponse,
  VgmmWorkerResult,
  Vzb5WorkerResult,
} from './decode-worker.ts';

interface WorkerSlot {
  worker: Worker;
  inFlight: number;
  fetchingPages: number;
  decodingPages: number;
}

interface PendingJob {
  slot: WorkerSlot;
  pageWeight: number;
  fetched: boolean;
  resolve: (res: DecodeWorkerResponse) => void;
  reject: (err: unknown) => void;
  onFetched?: () => void;
  cleanupAbort?: () => void;
  aborted?: boolean;
}

export interface DecodedVzb5Fetch {
  pages: DecodedVgmPage[];
  wireBytes: number;
  rawBytes: number;
}

export interface DecodedVgmmGroup {
  assetId: string;
  wireShare: number;
  rawGeomBytes: number;
  pages: DecodedVgmPage[];
}

/**
 * Persistent Multi-Core Web Worker Fetch + Decode Pool:
 * Offloads HTTP fetch + native zstd/br decompression + VZB5/VGMM Edge-FIFO/parallelogram/octahedral
 * meshlet decoding off the main thread onto up to 6 parallel CPU worker threads with ZERO-COPY
 * single-ArrayBuffer Transferable handoff!
 */
export class DecodeWorkerPool {
  private slots: WorkerSlot[] = [];
  private jobs = new Map<number, PendingJob>();
  private nextJobId = 1;
  private initialized = false;
  readonly available: boolean;

  constructor(private readonly maxWorkers = 12) {
    this.available = typeof Worker !== 'undefined' && typeof window !== 'undefined';
  }

  private ensureWorkers(): void {
    if (this.initialized || !this.available) return;
    this.initialized = true;
    const hw = typeof navigator !== 'undefined' && navigator.hardwareConcurrency ? navigator.hardwareConcurrency : 4;
    const count = Math.min(this.maxWorkers, Math.max(2, hw));
    for (let i = 0; i < count; i++) {
      const worker = new Worker(new URL('./decode-worker.ts', import.meta.url), {
        type: 'module',
      });
      const slot: WorkerSlot = { worker, inFlight: 0, fetchingPages: 0, decodingPages: 0 };
      worker.onmessage = (ev: MessageEvent<DecodeWorkerResponse>) => {
        const res = ev.data;
        const job = this.jobs.get(res.jobId);
        if (!job) return;
        if (res.type === 'fetched') {
          if (!job.fetched) {
            job.fetched = true;
            job.slot.fetchingPages = Math.max(0, job.slot.fetchingPages - job.pageWeight);
            job.slot.decodingPages += job.pageWeight;
          }
          if (!job.aborted) {
            job.onFetched?.();
          }
          return;
        }
        this.jobs.delete(res.jobId);
        job.slot.inFlight = Math.max(0, job.slot.inFlight - 1);
        if (job.fetched) {
          job.slot.decodingPages = Math.max(0, job.slot.decodingPages - job.pageWeight);
        } else {
          job.slot.fetchingPages = Math.max(0, job.slot.fetchingPages - job.pageWeight);
        }
        job.cleanupAbort?.();
        if (job.aborted) return;
        if (res.type === 'err') {
          if (res.aborted) {
            job.reject(new DOMException('Aborted', 'AbortError'));
          } else {
            job.reject(new Error(res.message));
          }
        } else {
          job.resolve(res);
        }
      };
      worker.onerror = (ev) => {
        console.warn('[decode-pool] Worker error:', ev.message || ev);
      };
      this.slots.push(slot);
    }
  }

  /** Eagerly spawn & warm up all worker threads during engine init (zero cold-start latency on first wave!). */
  warmUp(): void {
    if (!this.available) return;
    this.ensureWorkers();
    for (const slot of this.slots) {
      const jobId = this.nextJobId++;
      slot.inFlight++;
      const promise = new Promise<DecodeWorkerResponse>((resolve, reject) => {
        this.jobs.set(jobId, { slot, pageWeight: 0, fetched: false, resolve, reject });
      });
      slot.worker.postMessage({ type: 'ping', jobId } satisfies DecodeWorkerRequest);
      void promise.catch(() => {});
    }
  }

  private pickLeastBusySlot(): WorkerSlot {
    this.ensureWorkers();
    let best = this.slots[0];
    let bestScore = best.decodingPages * 4 + best.fetchingPages;
    for (let i = 1; i < this.slots.length; i++) {
      const s = this.slots[i];
      const score = s.decodingPages * 4 + s.fetchingPages;
      if (score < bestScore || (score === bestScore && s.inFlight < best.inFlight)) {
        best = s;
        bestScore = score;
      }
    }
    return best;
  }

  private resolveUrl(url: string): string {
    if (typeof globalThis.location !== 'undefined' && globalThis.location.href) {
      return new URL(url, globalThis.location.href).href;
    }
    return url;
  }

  private runJob(
    req: DecodeWorkerRequest,
    pageWeight: number,
    signal?: AbortSignal,
    onFetched?: () => void
  ): Promise<DecodeWorkerResponse> {
    if (signal?.aborted) {
      return Promise.reject(new DOMException('Aborted', 'AbortError'));
    }
    const slot = this.pickLeastBusySlot();
    const jobId = req.jobId;
    slot.inFlight++;
    slot.fetchingPages += pageWeight;

    return new Promise<DecodeWorkerResponse>((resolve, reject) => {
      const job: PendingJob = { slot, pageWeight, fetched: false, resolve, reject, onFetched };
      if (signal) {
        const onAbort = () => {
          if (job.aborted) return;
          job.aborted = true;
          job.cleanupAbort?.();
          slot.worker.postMessage({ type: 'abort', jobId } satisfies DecodeWorkerRequest);
          job.reject(new DOMException('Aborted', 'AbortError'));
        };
        signal.addEventListener('abort', onAbort, { once: true });
        job.cleanupAbort = () => signal.removeEventListener('abort', onAbort);
      }
      this.jobs.set(jobId, job);
      slot.worker.postMessage(req);
    });
  }

  async fetchAndDecodeVzb5(
    url: string,
    aabbExtent: Vec3,
    signal?: AbortSignal,
    onFetched?: () => void,
    pageCount = 16
  ): Promise<DecodedVzb5Fetch> {
    const jobId = this.nextJobId++;
    const res = (await this.runJob(
      {
        type: 'vzb5',
        jobId,
        url: this.resolveUrl(url),
        aabbExtent,
      },
      pageCount,
      signal,
      onFetched
    )) as Vzb5WorkerResult;

    const count = res.pageIds.length;
    const pages: DecodedVgmPage[] = new Array(count);
    for (let i = 0; i < count; i++) {
      pages[i] = {
        pageId: res.pageIds[i],
        payload: new Uint8Array(res.packedBuffer, res.byteOffsets[i], res.byteLengths[i]),
      };
    }
    return {
      pages,
      wireBytes: res.wireBytes,
      rawBytes: res.rawBytes,
    };
  }

  async fetchAndDecodeVgmm(
    url: string,
    extents: Record<string, Vec3>,
    signal?: AbortSignal,
    onFetched?: () => void,
    pageCount = 16
  ): Promise<DecodedVgmmGroup[]> {
    const jobId = this.nextJobId++;
    const res = (await this.runJob(
      {
        type: 'vgmm',
        jobId,
        url: this.resolveUrl(url),
        extents,
      },
      pageCount,
      signal,
      onFetched
    )) as VgmmWorkerResult;

    const out: DecodedVgmmGroup[] = new Array(res.groups.length);
    for (let g = 0; g < res.groups.length; g++) {
      const gr = res.groups[g];
      const cnt = gr.pageIds.length;
      const pages: DecodedVgmPage[] = new Array(cnt);
      for (let i = 0; i < cnt; i++) {
        pages[i] = {
          pageId: gr.pageIds[i],
          payload: new Uint8Array(res.packedBuffer, gr.byteOffsets[i], gr.byteLengths[i]),
        };
      }
      out[g] = {
        assetId: gr.assetId,
        wireShare: gr.wireShare,
        rawGeomBytes: gr.rawGeomBytes,
        pages,
      };
    }
    return out;
  }
}

let sharedPool: DecodeWorkerPool | null = null;

export function getSharedDecodePool(): DecodeWorkerPool {
  if (!sharedPool) {
    sharedPool = new DecodeWorkerPool(12);
  }
  return sharedPool;
}
