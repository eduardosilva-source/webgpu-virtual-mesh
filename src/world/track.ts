export const SOLARIS_WORLD_HALF = 700.0;
export const SOLARIS_ROAD_HALF_WIDTH = 7.4;
export const SOLARIS_CURB_OUTER_DIST = 8.5;
export const SOLARIS_PARAPET_OUTER_DIST = 9.8;
export const SOLARIS_TRACK_SAMPLES = 2048;

export interface PhotoInstancePlacement {
  asset: string;
  pos: [number, number, number];
  rotY: number;
  scale: number;
}

export interface BigSurTrackJson {
  worldName: string;
  worldSizeM: number;
  demRes: number;
  centerLonLat: [number, number];
  lapLengthM: number;
  bixbyBridgeIndex: number;
  startIndex: number;
  samples: Array<[number, number, number, number, number]>; // [x, y, z, isBridge, groundY]
  photoInstances: PhotoInstancePlacement[];
}

export interface TrackSample {
  x: number;
  y: number;
  z: number;
  tx: number;
  ty: number;
  tz: number;
  rx: number; // horizontal right unit vector: cross(T_xz, +Y) = (-tz, tx)
  rz: number;
  s: number; // cumulative arc length in meters
  turnRight: number; // signed horizontal curvature (>0 turning right)
  bankSlope: number; // dy / d(signedOff)
  isBridge: number; // 1.0 when soaring over a canyon on a 3D arch viaduct bridge
  groundY: number; // underlying real LiDAR ground elevation beneath deck
}

export interface TrackQuery {
  nearTrack: boolean;
  absDist: number;
  signedOff: number;
  arcS: number;
  roadCenterY: number;
  bankSlope: number;
  turnRight: number;
  isBridge: number;
  tx: number;
  ty: number;
  tz: number;
  rx: number;
  rz: number;
}

export interface RoadSurfaceSample {
  x: number;
  y: number;
  z: number;
  tx: number;
  ty: number;
  tz: number;
  rx: number;
  ry: number;
  rz: number;
  ux: number;
  uy: number;
  uz: number;
  turnRight: number;
  bankSlope: number;
  isBridge: number;
}

function clamp(v: number, lo: number, hi: number): number {
  return v < lo ? lo : v > hi ? hi : v;
}

function smoothstep(e0: number, e1: number, x: number): number {
  const t = clamp((x - e0) / (e1 - e0), 0, 1);
  return t * t * (3 - 2 * t);
}

// Fast exact IEEE-754 float32 -> float16 converter for universal WebGPU rgba16float textures
const f32View = new Float32Array(1);
const u32View = new Uint32Array(f32View.buffer);

function floatToHalf(val: number): number {
  f32View[0] = val;
  const x = u32View[0];
  const sign = (x >>> 16) & 0x8000;
  let exp = ((x >>> 23) & 0xff) - 127 + 15;
  let frac = x & 0x007fffff;
  if (exp <= 0) {
    if (exp < -10) return sign;
    frac = (frac | 0x00800000) >>> (1 - exp);
    return sign | ((frac + 0x00001000) >>> 13);
  }
  if (exp >= 31) {
    return sign | 0x7c00;
  }
  return sign | (exp << 10) | ((frac + 0x00001000) >>> 13);
}

export function evalSolarisTrackRaw(t: number): [number, number, number] {
  const r =
    392.0 +
    92.0 * Math.cos(2.0 * t - 0.30) +
    70.0 * Math.sin(3.0 * t + 0.50) -
    46.0 * Math.cos(4.0 * t - 0.15) +
    30.0 * Math.sin(5.0 * t + 0.70);
  const x = r * Math.cos(t) + 14.0 * Math.sin(2.0 * t);
  const z = r * Math.sin(t) - 14.0 * Math.cos(3.0 * t);
  const y =
    36.5 -
    24.5 * Math.cos(t - 0.25) +
    5.5 * Math.sin(2.0 * t - 0.50) +
    2.2 * Math.cos(3.0 * t + 0.35);
  return [x, y, z];
}

export class SolarisTrack {
  readonly kind: 'bigsur' | 'solaris';
  readonly worldHalf: number;
  readonly roadHalfWidth: number;
  readonly samples: TrackSample[];
  readonly totalLength: number;
  readonly startS: number;
  readonly bixbyBridgeS: number;
  readonly photoInstances: PhotoInstancePlacement[];

  private readonly gridN = 128;
  private readonly cellSize: number;
  private readonly cells: number[][];

  constructor(
    kind: 'bigsur' | 'solaris',
    worldHalf: number,
    roadHalfWidth: number,
    rawPoints: Array<{ x: number; y: number; z: number; isBridge: number; groundY: number }>,
    bankGain: number,
    bankMax: number,
    startIndex: number,
    bixbyIndex: number,
    photoInstances: PhotoInstancePlacement[]
  ) {
    this.kind = kind;
    this.worldHalf = worldHalf;
    this.roadHalfWidth = roadHalfWidth;
    this.photoInstances = photoInstances;

    const N = rawPoints.length;
    const samples: TrackSample[] = new Array(N);
    for (let i = 0; i < N; i++) {
      const p = rawPoints[i];
      samples[i] = {
        x: p.x,
        y: p.y,
        z: p.z,
        tx: 0,
        ty: 0,
        tz: 1,
        rx: -1,
        rz: 0,
        s: 0,
        turnRight: 0,
        bankSlope: 0,
        isBridge: p.isBridge,
        groundY: p.groundY,
      };
    }

    let cumS = 0;
    for (let i = 0; i < N; i++) {
      const prev = (i + N - 1) % N;
      const next = (i + 1) % N;
      if (i > 0) {
        cumS += Math.hypot(
          samples[i].x - samples[prev].x,
          samples[i].y - samples[prev].y,
          samples[i].z - samples[prev].z
        );
      }
      samples[i].s = cumS;

      const dx = samples[next].x - samples[prev].x;
      const dy = samples[next].y - samples[prev].y;
      const dz = samples[next].z - samples[prev].z;
      const len3 = Math.hypot(dx, dy, dz) || 1;
      const len2 = Math.hypot(dx, dz) || 1;
      samples[i].tx = dx / len3;
      samples[i].ty = dy / len3;
      samples[i].tz = dz / len3;
      const hx = dx / len2;
      const hz = dz / len2;
      samples[i].rx = -hz;
      samples[i].rz = hx;
    }

    const lastLen = Math.hypot(
      samples[0].x - samples[N - 1].x,
      samples[0].y - samples[N - 1].y,
      samples[0].z - samples[N - 1].z
    );
    this.totalLength = cumS + lastLen;
    this.startS = samples[clamp(startIndex, 0, N - 1)].s;
    this.bixbyBridgeS = samples[clamp(bixbyIndex, 0, N - 1)].s;

    const rawTurn = new Float32Array(N);
    for (let i = 0; i < N; i++) {
      const prev = (i + N - 4) % N;
      const next = (i + 4) % N;
      const hPrevX = samples[prev].rz;
      const hPrevZ = -samples[prev].rx;
      const hNextX = samples[next].rz;
      const hNextZ = -samples[next].rx;
      const dtx = hNextX - hPrevX;
      const dtz = hNextZ - hPrevZ;
      const ds = Math.hypot(samples[next].x - samples[prev].x, samples[next].z - samples[prev].z);
      rawTurn[i] = (dtx * samples[i].rx + dtz * samples[i].rz) / Math.max(ds, 1e-4);
    }

    for (let i = 0; i < N; i++) {
      let sum = 0;
      for (let k = -8; k <= 8; k++) {
        sum += rawTurn[(i + N + k) % N];
      }
      const avgTurn = sum / 17.0;
      samples[i].turnRight = avgTurn;
      samples[i].bankSlope =
        samples[i].isBridge > 0.5 ? 0.0 : clamp(-avgTurn * bankGain, -bankMax, bankMax);
    }

    this.samples = samples;

    // Build 2D spatial acceleration grid
    const G = this.gridN;
    this.cellSize = (2.0 * worldHalf) / G;
    this.cells = Array.from({ length: G * G }, () => []);
    const padCells = 4;

    for (let i = 0; i < N; i++) {
      const cx = clamp(Math.floor((samples[i].x + worldHalf) / this.cellSize), 0, G - 1);
      const cz = clamp(Math.floor((samples[i].z + worldHalf) / this.cellSize), 0, G - 1);
      for (let dz = -padCells; dz <= padCells; dz++) {
        const gz = cz + dz;
        if (gz < 0 || gz >= G) continue;
        for (let dx = -padCells; dx <= padCells; dx++) {
          const gx = cx + dx;
          if (gx < 0 || gx >= G) continue;
          this.cells[gz * G + gx].push(i);
        }
      }
    }
  }

  wrapS(s: number): number {
    const L = this.totalLength;
    return ((s % L) + L) % L;
  }

  sampleAtS(sIn: number): TrackSample {
    const s = this.wrapS(sIn);
    const arr = this.samples;
    const N = arr.length;

    let lo = 0;
    let hi = N - 1;
    while (lo < hi) {
      const mid = (lo + hi + 1) >>> 1;
      if (arr[mid].s <= s) lo = mid;
      else hi = mid - 1;
    }

    const i0 = lo;
    const i1 = (i0 + 1) % N;
    const a = arr[i0];
    const b = arr[i1];
    const segLen = i1 === 0 ? this.totalLength - a.s : b.s - a.s;
    const u = segLen > 1e-6 ? clamp((s - a.s) / segLen, 0, 1) : 0;

    let tx = a.tx + (b.tx - a.tx) * u;
    let ty = a.ty + (b.ty - a.ty) * u;
    let tz = a.tz + (b.tz - a.tz) * u;
    const tLen = Math.hypot(tx, ty, tz) || 1;
    tx /= tLen;
    ty /= tLen;
    tz /= tLen;

    let rx = a.rx + (b.rx - a.rx) * u;
    let rz = a.rz + (b.rz - a.rz) * u;
    const rLen = Math.hypot(rx, rz) || 1;
    rx /= rLen;
    rz /= rLen;

    return {
      x: a.x + (b.x - a.x) * u,
      y: a.y + (b.y - a.y) * u,
      z: a.z + (b.z - a.z) * u,
      tx,
      ty,
      tz,
      rx,
      rz,
      s,
      turnRight: a.turnRight + (b.turnRight - a.turnRight) * u,
      bankSlope: a.bankSlope + (b.bankSlope - a.bankSlope) * u,
      isBridge: a.isBridge + (b.isBridge - a.isBridge) * u,
      groundY: a.groundY + (b.groundY - a.groundY) * u,
    };
  }

  sampleRoadSurface(sIn: number, lateralOff: number): RoadSurfaceSample {
    const sp = this.sampleAtS(sIn);
    const rw = this.roadHalfWidth;
    const clampedOff = clamp(lateralOff, -(rw + 1.5), rw + 1.5);
    const d = Math.abs(lateralOff);

    let y = sp.y + sp.bankSlope * clampedOff;
    if (d <= rw) {
      const u = d / rw;
      y += 0.05 * (1.0 - u * u);
    } else if (this.kind === 'solaris' && d <= SOLARIS_CURB_OUTER_DIST) {
      const tCurb = (d - rw) / (SOLARIS_CURB_OUTER_DIST - rw);
      const cornerAmt = smoothstep(0.0022, 0.0052, Math.abs(sp.turnRight));
      const bevel = Math.sin(clamp(tCurb, 0, 1) * Math.PI);
      y += cornerAmt * 0.15 * bevel;
    }

    const ryRaw = sp.bankSlope;
    const rLen = Math.hypot(sp.rx, ryRaw, sp.rz) || 1;
    const rx = sp.rx / rLen;
    const ry = ryRaw / rLen;
    const rz = sp.rz / rLen;

    let ux = ry * sp.tz - rz * sp.ty;
    let uy = rz * sp.tx - rx * sp.tz;
    let uz = rx * sp.ty - ry * sp.tx;
    const uLen = Math.hypot(ux, uy, uz) || 1;
    ux /= uLen;
    uy /= uLen;
    uz /= uLen;

    return {
      x: sp.x + sp.rx * lateralOff,
      y,
      z: sp.z + sp.rz * lateralOff,
      tx: sp.tx,
      ty: sp.ty,
      tz: sp.tz,
      rx,
      ry,
      rz,
      ux,
      uy,
      uz,
      turnRight: sp.turnRight,
      bankSlope: sp.bankSlope,
      isBridge: sp.isBridge,
    };
  }

  queryClosest(x: number, z: number): TrackQuery {
    const G = this.gridN;
    const gx = clamp(Math.floor((x + this.worldHalf) / this.cellSize), 0, G - 1);
    const gz = clamp(Math.floor((z + this.worldHalf) / this.cellSize), 0, G - 1);
    const bucket = this.cells[gz * G + gx];
    if (bucket.length === 0) {
      return {
        nearTrack: false,
        absDist: 1e6,
        signedOff: 64,
        arcS: 0,
        roadCenterY: 0,
        bankSlope: 0,
        turnRight: 0,
        isBridge: 0,
        tx: 0,
        ty: 0,
        tz: 1,
        rx: -1,
        rz: 0,
      };
    }

    let bestD2 = 1e18;
    let bestIdx = 0;
    const samples = this.samples;
    for (let k = 0; k < bucket.length; k++) {
      const idx = bucket[k];
      const sp = samples[idx];
      const dx = x - sp.x;
      const dz = z - sp.z;
      const d2 = dx * dx + dz * dz;
      if (d2 < bestD2) {
        bestD2 = d2;
        bestIdx = idx;
      }
    }

    if (bestD2 > 55.0 * 55.0) {
      return {
        nearTrack: false,
        absDist: Math.sqrt(bestD2),
        signedOff: 64,
        arcS: 0,
        roadCenterY: 0,
        bankSlope: 0,
        turnRight: 0,
        isBridge: 0,
        tx: 0,
        ty: 0,
        tz: 1,
        rx: -1,
        rz: 0,
      };
    }

    const N = samples.length;
    const seg0 = (bestIdx + N - 1) % N;
    const seg1 = bestIdx;
    let minD2 = 1e18;
    let bestA = bestIdx;
    let bestU = 0;

    for (let pass = 0; pass < 2; pass++) {
      const ia = pass === 0 ? seg0 : seg1;
      const ib = (ia + 1) % N;
      const a = samples[ia];
      const b = samples[ib];
      const vx = b.x - a.x;
      const vz = b.z - a.z;
      const len2 = vx * vx + vz * vz;
      const u = len2 > 1e-8 ? clamp(((x - a.x) * vx + (z - a.z) * vz) / len2, 0, 1) : 0;
      const px = a.x + vx * u;
      const pz = a.z + vz * u;
      const d2 = (x - px) * (x - px) + (z - pz) * (z - pz);
      if (d2 < minD2) {
        minD2 = d2;
        bestA = ia;
        bestU = u;
      }
    }

    const bestB = (bestA + 1) % N;
    const a = samples[bestA];
    const b = samples[bestB];
    const cx = a.x + (b.x - a.x) * bestU;
    const cy = a.y + (b.y - a.y) * bestU;
    const cz = a.z + (b.z - a.z) * bestU;
    let rx = a.rx + (b.rx - a.rx) * bestU;
    let rz = a.rz + (b.rz - a.rz) * bestU;
    const rLen = Math.hypot(rx, rz) || 1;
    rx /= rLen;
    rz /= rLen;

    const segS = bestB === 0 ? this.totalLength - a.s : b.s - a.s;

    return {
      nearTrack: true,
      absDist: Math.sqrt(minD2),
      signedOff: (x - cx) * rx + (z - cz) * rz,
      arcS: a.s + segS * bestU,
      roadCenterY: cy,
      bankSlope: a.bankSlope + (b.bankSlope - a.bankSlope) * bestU,
      turnRight: a.turnRight + (b.turnRight - a.turnRight) * bestU,
      isBridge: a.isBridge + (b.isBridge - a.isBridge) * bestU,
      tx: a.tx + (b.tx - a.tx) * bestU,
      ty: a.ty + (b.ty - a.ty) * bestU,
      tz: a.tz + (b.tz - a.tz) * bestU,
      rx,
      rz,
    };
  }

  /**
   * Build 1024x1024 rgba16float world road-SDF & stripe-phase lookup texture.
   * Skips open-air viaduct bridge spans (`isBridge > 0.5`) so highway markings never project onto
   * Bixby Cove beach 75 meters beneath Bixby Creek Arch Bridge!
   */
  buildRoadSdfHalfFloat(size = 1024): Uint16Array {
    const out = new Uint16Array(size * size * 4);
    const farR = floatToHalf(64.0);
    const oneH = floatToHalf(1.0);
    const zeroH = floatToHalf(0.0);

    const step = (2.0 * this.worldHalf) / size;
    const stripeFreq = (Math.PI * 2) / 12.0;
    const G = this.gridN;

    for (let iz = 0; iz < size; iz++) {
      const z = -this.worldHalf + (iz + 0.5) * step;
      const gz = clamp(Math.floor((z + this.worldHalf) / this.cellSize), 0, G - 1);
      const rowOff = iz * size * 4;

      for (let ix = 0; ix < size; ix++) {
        const x = -this.worldHalf + (ix + 0.5) * step;
        const gx = clamp(Math.floor((x + this.worldHalf) / this.cellSize), 0, G - 1);
        const dst = rowOff + ix * 4;

        if (this.cells[gz * G + gx].length === 0) {
          out[dst + 0] = farR;
          out[dst + 1] = oneH;
          out[dst + 2] = zeroH;
          out[dst + 3] = zeroH;
          continue;
        }

        const q = this.queryClosest(x, z);
        if (!q.nearTrack || q.absDist > 42.0 || q.isBridge > 0.45) {
          out[dst + 0] = farR;
          out[dst + 1] = oneH;
          out[dst + 2] = zeroH;
          out[dst + 3] = zeroH;
          continue;
        }

        const phase = q.arcS * stripeFreq;
        out[dst + 0] = floatToHalf(clamp(q.signedOff, -64.0, 64.0));
        out[dst + 1] = floatToHalf(Math.cos(phase));
        out[dst + 2] = floatToHalf(Math.sin(phase));
        out[dst + 3] = floatToHalf(clamp(q.turnRight * 180.0, -1.0, 1.0));
      }
    }

    return out;
  }

  getSectorName(sMeters: number): string {
    const prog = this.wrapS(sMeters) / this.totalLength;
    if (this.kind === 'bigsur') {
      if (Math.abs(this.wrapS(sMeters) - this.bixbyBridgeS) < 160.0) {
        return 'Bixby Creek Arch Bridge';
      }
      if (prog < 0.14) return 'Rocky Creek Coastal Headland';
      if (prog < 0.36) return 'Hurricane Point · Highway 1';
      if (prog < 0.58) return 'Santa Lucia Ridge Switchbacks';
      if (prog < 0.80) return 'Old Coast Road · Bixby Rim';
      return 'Pacific Cliffside Approach';
    }
    if (prog > 0.84) return 'Pacific Cliffside Corniche';
    if (prog > 0.66) return 'Emerald Valley Sweepers';
    if (prog > 0.45) return 'Mount Solaris Alpine Pass';
    if (prog > 0.22) return 'Red-Rock Canyon Climb';
    if (prog > 0.08) return 'Turquoise Cove Straight';
    return 'Coastal Promenade';
  }
}

let cachedSolarisTrack: SolarisTrack | null = null;
export function getSolarisTrack(): SolarisTrack {
  if (!cachedSolarisTrack) {
    const N = SOLARIS_TRACK_SAMPLES;
    const TWO_PI = Math.PI * 2;
    const raw: Array<{ x: number; y: number; z: number; isBridge: number; groundY: number }> = new Array(N);
    for (let i = 0; i < N; i++) {
      const [x, y, z] = evalSolarisTrackRaw((TWO_PI * i) / N);
      raw[i] = { x, y, z, isBridge: 0, groundY: y };
    }
    cachedSolarisTrack = new SolarisTrack(
      'solaris',
      SOLARIS_WORLD_HALF,
      SOLARIS_ROAD_HALF_WIDTH,
      raw,
      8.5,
      0.095,
      24,
      0,
      []
    );
  }
  return cachedSolarisTrack;
}

let cachedBigSurTrack: SolarisTrack | null = null;
export async function loadBigSurTrack(): Promise<SolarisTrack> {
  if (cachedBigSurTrack) return cachedBigSurTrack;
  const resp = await fetch('/assets/big_sur_track.json');
  if (!resp.ok) {
    throw new Error(`Failed to fetch Big Sur track JSON: HTTP ${resp.status}`);
  }
  const data: BigSurTrackJson = await resp.json();
  const raw = data.samples.map(([x, y, z, isBridge, groundY]) => ({
    x,
    y,
    z,
    isBridge,
    groundY,
  }));
  cachedBigSurTrack = new SolarisTrack(
    'bigsur',
    data.worldSizeM * 0.5,
    6.8,
    raw,
    6.5,
    0.07,
    data.startIndex,
    data.bixbyBridgeIndex,
    data.photoInstances ?? []
  );
  return cachedBigSurTrack;
}
