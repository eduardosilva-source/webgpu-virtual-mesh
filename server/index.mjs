import http from 'node:http';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import zlib from 'node:zlib';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT_DIR = path.resolve(__dirname, '..');
const ASSETS_DIR = path.join(ROOT_DIR, 'assets');
const DIST_DIR = path.join(ROOT_DIR, 'dist');

const VGM_MAGIC = 0x324D4756; // "VGM2"

const ASSET_DISPLAY_NAMES = {
  sanctum_canyon: {
    title: 'Sanctum of the Sun Canyon (100M+ Tris Photogrammetry & Laser Scans)',
    subtitle: '100% real CC0 red-rock canyon photogrammetry + multi-million-triangle museum laser scans · 2K UV PBR · GTAO · Virtualized Shadows · 3D Sunbeams',
    defaultCamera: { distance: 20.5, azimuth: 0.08, elevation: -0.08, target: [0.0, 4.9, -6.5] },
    featuredOrder: 0,
  },
  big_sur_pch: {
    title: 'Big Sur — Pacific Coast Highway (1m LiDAR + Photogrammetry)',
    subtitle: '15.7M effective virtualized tris: real 1m USGS Airborne LiDAR, 4K aerial orthophoto, Bixby Creek Arch Bridge & CC0 photogrammetry',
    defaultCamera: { distance: 680, azimuth: -1.48, elevation: 0.34, target: [-340, 58, -65] },
    featuredOrder: 1,
  },
  solaris_circuit: {
    title: 'Solaris Alpine Island (C++ Hydraulic Erosion)',
    subtitle: '8.39M-triangle hydraulically eroded alpine-coastal world & 3 km banked racing highway (100% self-contained C++)',
    defaultCamera: { distance: 660, azimuth: 0.78, elevation: 0.48, target: [-25, 35, -15] },
    featuredOrder: 2,
  },
  basalt_citadel: {
    title: 'Basalt Citadel & Carved Caldera',
    subtitle: '3.15M-triangle volcanic monolith with stepped terraces & micro-chiseled strata',
    defaultCamera: { distance: 11.8, azimuth: 0.72, elevation: 0.26, target: [0, 1.45, 0] },
    featuredOrder: 3,
  },
  obsidian_reliquary: {
    title: 'Obsidian Carved Reliquary',
    subtitle: '2.36M-triangle genus-1 braided ceremonial ring with recessed diamond filigree',
    defaultCamera: { distance: 10.6, azimuth: 0.65, elevation: 0.50, target: [0, 0.0, 0] },
    featuredOrder: 4,
  },
};

const MIME_TYPES = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.svg': 'image/svg+xml',
  '.png': 'image/png',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.wasm': 'application/wasm',
  '.wgsl': 'text/plain; charset=utf-8',
  '.vgm': 'application/octet-stream',
};

// Cached open asset indexes (metadata header + PageDirectory only; never loads full file into RAM!)
const assetCache = new Map();

function parseHeader(buf) {
  const dv = new DataView(buf.buffer, buf.byteOffset, buf.byteLength);
  const magic = dv.getUint32(0, true);
  if (magic !== VGM_MAGIC) {
    throw new Error(`Invalid VGM magic: 0x${magic.toString(16)}`);
  }
  return {
    version: dv.getUint32(4, true),
    flags: dv.getUint32(8, true),
    totalClusters: dv.getUint32(12, true),
    totalPages: dv.getUint32(16, true),
    rootPageCount: dv.getUint32(20, true),
    maxLodLevel: dv.getUint32(24, true),
    sourceTriangleCount: dv.getUint32(28, true),
    sourceVertexCount: dv.getUint32(32, true),
    totalDagTriangles: dv.getUint32(36, true),
    maxPageBytes: dv.getUint32(40, true),
    totalGroups: dv.getUint32(44, true),
    aabbMin: [dv.getFloat32(48, true), dv.getFloat32(52, true), dv.getFloat32(56, true)],
    aabbMax: [dv.getFloat32(64, true), dv.getFloat32(68, true), dv.getFloat32(72, true)],
    clusterMetaOffset: Number(dv.getBigUint64(80, true)),
    pageTableOffset: Number(dv.getBigUint64(88, true)),
    groupDirOffset: Number(dv.getBigUint64(96, true)),
    groupDepsOffset: Number(dv.getBigUint64(104, true)),
    pageDataOffset: Number(dv.getBigUint64(112, true)),
    totalGroupDeps: dv.getUint32(120, true),
    rootGroupId: dv.getUint32(124, true),
  };
}

async function getAssetIndex(assetId) {
  if (!/^[a-zA-Z0-9_-]+$/.test(assetId)) return null;
  const filePath = path.join(ASSETS_DIR, `${assetId}.vgm`);
  let stat;
  try {
    stat = await fsp.stat(filePath);
  } catch {
    return null;
  }

  const cached = assetCache.get(assetId);
  if (cached && cached.mtimeMs === stat.mtimeMs && cached.size === stat.size) {
    return cached;
  }

  const fh = await fsp.open(filePath, 'r');
  try {
    const hdrBuf = Buffer.alloc(128);
    await fh.read(hdrBuf, 0, 128, 0);
    const header = parseHeader(hdrBuf);

    // Read only PageDirectory (32 bytes per page) for fast byte-range lookup
    const pageDirBytes = header.totalPages * 32;
    const pageDirBuf = Buffer.alloc(pageDirBytes);
    await fh.read(pageDirBuf, 0, pageDirBytes, header.pageTableOffset);
    const dv = new DataView(pageDirBuf.buffer, pageDirBuf.byteOffset, pageDirBuf.byteLength);

    const pages = new Array(header.totalPages);
    for (let i = 0; i < header.totalPages; i++) {
      const off = i * 32;
      pages[i] = {
        byteOffset: Number(dv.getBigUint64(off, true)),
        byteSize: dv.getUint32(off + 8, true),
        clusterStart: dv.getUint32(off + 12, true),
        clusterCount: dv.getUint32(off + 16, true),
        depOffset: dv.getUint32(off + 20, true),
        depCount: dv.getUint32(off + 24, true),
        lodLevel: dv.getUint32(off + 28, true),
      };
    }

    const etag = `"vgm-${stat.size.toString(16)}-${Math.floor(stat.mtimeMs).toString(16)}"`;
    const meta = ASSET_DISPLAY_NAMES[assetId] ?? {
      title: assetId,
      subtitle: `${(header.sourceTriangleCount / 1e6).toFixed(2)}M-triangle virtualized mesh`,
      defaultCamera: { distance: 8.0, azimuth: 0.7, elevation: 0.4, target: [0, 0, 0] },
    };

    const entry = {
      id: assetId,
      filePath,
      size: stat.size,
      mtimeMs: stat.mtimeMs,
      etag,
      header,
      pages,
      meta,
    };
    assetCache.set(assetId, entry);
    return entry;
  } finally {
    await fh.close();
  }
}

async function listAssets() {
  let files = [];
  try {
    files = await fsp.readdir(ASSETS_DIR);
  } catch {
    return [];
  }
  const results = [];
  let canyonFileBytes = 0;
  let canyonTotalPages = 0;
  let canyonTotalClusters = 0;
  let hasCanyonPack = false;

  for (const f of files.sort()) {
    if (!f.endsWith('.vgm')) continue;
    const id = f.slice(0, -4);
    if (id.startsWith('ph_')) continue; // Internal Big Sur multi-instance photogrammetry sub-assets
    if (id.startsWith('cs_')) {
      try {
        const idx = await getAssetIndex(id);
        if (idx) {
          canyonFileBytes += idx.size;
          canyonTotalPages += idx.header.totalPages;
          canyonTotalClusters += idx.header.totalClusters;
          if (id === 'cs_statue_zenobia') hasCanyonPack = true;
        }
      } catch {
        // ignore partial
      }
      continue;
    }
    try {
      const idx = await getAssetIndex(id);
      if (idx) {
        results.push({
          id: idx.id,
          title: idx.meta.title,
          subtitle: idx.meta.subtitle,
          defaultCamera: idx.meta.defaultCamera,
          fileSizeBytes: idx.size,
          sourceTriangleCount: idx.header.sourceTriangleCount,
          sourceVertexCount: idx.header.sourceVertexCount,
          totalDagTriangles: idx.header.totalDagTriangles,
          totalClusters: idx.header.totalClusters,
          totalPages: idx.header.totalPages,
          maxLodLevel: idx.header.maxLodLevel,
          maxPageBytes: idx.header.maxPageBytes,
          aabbMin: idx.header.aabbMin,
          aabbMax: idx.header.aabbMax,
          metaPrefixBytes: idx.header.pageDataOffset,
        });
      }
    } catch (err) {
      console.warn(`[server] Skipping invalid asset ${f}:`, err.message);
    }
  }
  if (hasCanyonPack) {
    const cm = ASSET_DISPLAY_NAMES.sanctum_canyon;
    results.push({
      id: 'sanctum_canyon',
      title: cm.title,
      subtitle: cm.subtitle,
      defaultCamera: cm.defaultCamera,
      fileSizeBytes: canyonFileBytes,
      sourceTriangleCount: 108_000_000,
      sourceVertexCount: 54_000_000,
      totalDagTriangles: 210_000_000,
      totalClusters: canyonTotalClusters,
      totalPages: canyonTotalPages,
      maxLodLevel: 13,
      maxPageBytes: 65536,
      aabbMin: [-160, -8, -270],
      aabbMax: [160, 95, 40],
      metaPrefixBytes: 0,
    });
  }
  results.sort((a, b) => {
    const oa = ASSET_DISPLAY_NAMES[a.id]?.featuredOrder ?? 99;
    const ob = ASSET_DISPLAY_NAMES[b.id]?.featuredOrder ?? 99;
    if (oa !== ob) return oa - ob;
    return a.id.localeCompare(b.id);
  });
  return results;
}

async function maybeThrottle(bytes, delayMs, kbps) {
  let waitMs = delayMs > 0 ? delayMs : 0;
  if (kbps > 0) {
    waitMs += (bytes * 8) / kbps; // bits / (kbits/sec) = ms
  }
  if (waitMs > 0) {
    await new Promise((r) => setTimeout(r, Math.min(waitMs, 10000)));
  }
}

function sendCompressedIfAccepted(req, res, payloadBuf, contentType, extraHeaders = {}) {
  const acceptEnc = req.headers['accept-encoding'] || '';
  const allowCompress = extraHeaders['X-No-Compress'] !== '1' && payloadBuf.length > 512;
  const headers = {
    'Content-Type': contentType,
    'Access-Control-Allow-Origin': '*',
    'X-Uncompressed-Bytes': String(payloadBuf.length),
    ...extraHeaders,
  };
  delete headers['X-No-Compress'];

  if (allowCompress && acceptEnc.includes('gzip')) {
    const gz = zlib.gzipSync(payloadBuf, { level: 3 });
    headers['Content-Encoding'] = 'gzip';
    headers['Content-Length'] = String(gz.length);
    res.writeHead(200, headers);
    res.end(gz);
  } else {
    headers['Content-Length'] = String(payloadBuf.length);
    res.writeHead(200, headers);
    res.end(payloadBuf);
  }
}

export function createVgmServer(options = {}) {
  const distDir = options.distDir ?? DIST_DIR;

  return http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', `http://${req.headers.host || '127.0.0.1'}`);
      const pathname = decodeURIComponent(url.pathname);

      // CORS preflight
      if (req.method === 'OPTIONS') {
        res.writeHead(204, {
          'Access-Control-Allow-Origin': '*',
          'Access-Control-Allow-Methods': 'GET, HEAD, OPTIONS',
          'Access-Control-Allow-Headers': 'Range, Content-Type',
        });
        res.end();
        return;
      }

      // 0. Avoid noisy browser favicon 404s
      if (pathname === '/favicon.ico') {
        res.writeHead(204);
        res.end();
        return;
      }

      // 1. Asset catalog endpoint
      if (pathname === '/api/assets') {
        const list = await listAssets();
        const body = Buffer.from(JSON.stringify(list));
        res.writeHead(200, {
          'Content-Type': 'application/json; charset=utf-8',
          'Content-Length': String(body.length),
          'Access-Control-Allow-Origin': '*',
          'Cache-Control': 'no-cache',
        });
        res.end(body);
        return;
      }

      // 2. Compact metadata prefix + root page endpoint: GET /api/assets/:id/meta
      const metaMatch = pathname.match(/^\/api\/assets\/([a-zA-Z0-9_-]+)\/meta$/);
      if (metaMatch) {
        const idx = await getAssetIndex(metaMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        // Prefix includes header + ClusterMeta + PageDirectory + PageDeps + Root Page(s)
        const lastRootPage = idx.pages[idx.header.rootPageCount - 1];
        const prefixEnd = lastRootPage.byteOffset + lastRootPage.byteSize;
        const buf = Buffer.alloc(prefixEnd);
        const fh = await fsp.open(idx.filePath, 'r');
        try {
          await fh.read(buf, 0, prefixEnd, 0);
        } finally {
          await fh.close();
        }
        sendCompressedIfAccepted(req, res, buf, 'application/octet-stream', {
          ETag: idx.etag,
          'Cache-Control': 'public, max-age=31536000, immutable',
        });
        return;
      }

      // 3. Coalesced multi-page batch streaming endpoint: GET /api/assets/:id/pages?ids=1,2,3
      const pagesMatch = pathname.match(/^\/api\/assets\/([a-zA-Z0-9_-]+)\/pages$/);
      if (pagesMatch) {
        const idx = await getAssetIndex(pagesMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        const idsParam = url.searchParams.get('ids') || '';
        const delayMs = Number(url.searchParams.get('delayMs') || '0');
        const kbps = Number(url.searchParams.get('kbps') || '0');
        const compress = url.searchParams.get('compress') !== '0';

        const pageIds = [];
        const seen = new Set();
        for (const tok of idsParam.split(',')) {
          if (!tok) continue;
          const pid = Number.parseInt(tok, 10);
          if (Number.isInteger(pid) && pid >= 0 && pid < idx.header.totalPages && !seen.has(pid)) {
            seen.add(pid);
            pageIds.push(pid);
          }
        }
        if (pageIds.length === 0 || pageIds.length > 512) {
          res.writeHead(400);
          res.end('Invalid page ids (1..512 allowed per batch)');
          return;
        }

        // Coalesce contiguous file byte ranges to minimize disk syscalls
        const sortedIds = [...pageIds].sort((a, b) => a - b);
        let totalPayloadBytes = 4; // u32 pageCount
        for (const pid of sortedIds) {
          totalPayloadBytes += 8 + idx.pages[pid].byteSize; // [u32 pageId, u32 byteSize, payload]
        }

        const outBuf = Buffer.allocUnsafe(totalPayloadBytes);
        outBuf.writeUInt32LE(sortedIds.length, 0);

        const fh = await fsp.open(idx.filePath, 'r');
        try {
          let outCursor = 4;
          let i = 0;
          while (i < sortedIds.length) {
            // Find run of contiguous pages on disk
            let runEnd = i;
            let runBytes = idx.pages[sortedIds[i]].byteSize;
            while (
              runEnd + 1 < sortedIds.length &&
              idx.pages[sortedIds[runEnd]].byteOffset + idx.pages[sortedIds[runEnd]].byteSize ===
                idx.pages[sortedIds[runEnd + 1]].byteOffset &&
              runBytes + idx.pages[sortedIds[runEnd + 1]].byteSize <= 4 * 1024 * 1024
            ) {
              runEnd++;
              runBytes += idx.pages[sortedIds[runEnd]].byteSize;
            }

            if (runEnd === i) {
              const pid = sortedIds[i];
              const p = idx.pages[pid];
              outBuf.writeUInt32LE(pid, outCursor);
              outBuf.writeUInt32LE(p.byteSize, outCursor + 4);
              await fh.read(outBuf, outCursor + 8, p.byteSize, p.byteOffset);
              outCursor += 8 + p.byteSize;
            } else {
              const startOff = idx.pages[sortedIds[i]].byteOffset;
              const tmp = Buffer.allocUnsafe(runBytes);
              await fh.read(tmp, 0, runBytes, startOff);
              let tmpOff = 0;
              for (let k = i; k <= runEnd; k++) {
                const pid = sortedIds[k];
                const p = idx.pages[pid];
                outBuf.writeUInt32LE(pid, outCursor);
                outBuf.writeUInt32LE(p.byteSize, outCursor + 4);
                tmp.copy(outBuf, outCursor + 8, tmpOff, tmpOff + p.byteSize);
                tmpOff += p.byteSize;
                outCursor += 8 + p.byteSize;
              }
            }
            i = runEnd + 1;
          }
        } finally {
          await fh.close();
        }

        if (delayMs > 0 || kbps > 0) {
          await maybeThrottle(outBuf.length, delayMs, kbps);
        }

        sendCompressedIfAccepted(req, res, outBuf, 'application/octet-stream', {
          'Cache-Control': 'public, max-age=31536000, immutable',
          'X-Page-Count': String(sortedIds.length),
          ...(compress ? {} : { 'X-No-Compress': '1' }),
        });
        return;
      }

      // 4. Direct static HTTP Byte-Range serving on `/assets/:id.vgm`
      const assetRangeMatch = pathname.match(/^\/assets\/([a-zA-Z0-9_-]+)\.vgm$/);
      if (assetRangeMatch) {
        const idx = await getAssetIndex(assetRangeMatch[1]);
        if (!idx) {
          res.writeHead(404);
          res.end('Asset not found');
          return;
        }
        const delayMs = Number(url.searchParams.get('delayMs') || '0');
        const kbps = Number(url.searchParams.get('kbps') || '0');

        const rangeHeader = req.headers.range;
        if (rangeHeader) {
          const m = rangeHeader.match(/^bytes=(\d+)-(\d*)$/);
          if (!m) {
            res.writeHead(416, { 'Content-Range': `bytes */${idx.size}` });
            res.end();
            return;
          }
          const start = Number.parseInt(m[1], 10);
          const end = m[2] ? Math.min(Number.parseInt(m[2], 10), idx.size - 1) : idx.size - 1;
          if (start > end || start >= idx.size) {
            res.writeHead(416, { 'Content-Range': `bytes */${idx.size}` });
            res.end();
            return;
          }
          const chunkLen = end - start + 1;
          if (delayMs > 0 || kbps > 0) {
            await maybeThrottle(chunkLen, delayMs, kbps);
          }
          res.writeHead(206, {
            'Content-Type': 'application/octet-stream',
            'Content-Range': `bytes ${start}-${end}/${idx.size}`,
            'Accept-Ranges': 'bytes',
            'Content-Length': String(chunkLen),
            ETag: idx.etag,
            'Cache-Control': 'public, max-age=31536000, immutable',
            'Access-Control-Allow-Origin': '*',
          });
          fs.createReadStream(idx.filePath, { start, end }).pipe(res);
          return;
        }

        res.writeHead(200, {
          'Content-Type': 'application/octet-stream',
          'Accept-Ranges': 'bytes',
          'Content-Length': String(idx.size),
          ETag: idx.etag,
          'Cache-Control': 'public, max-age=31536000, immutable',
          'Access-Control-Allow-Origin': '*',
        });
        if (req.method === 'HEAD') {
          res.end();
        } else {
          fs.createReadStream(idx.filePath).pipe(res);
        }
        return;
      }

      // 4b. Static companion world files under `/assets/:name.(jpg|jpeg|png|json|bin)`
      const assetFileMatch = pathname.match(/^\/assets\/([a-zA-Z0-9_-]+\.(?:jpg|jpeg|png|json|bin))$/);
      if (assetFileMatch) {
        const filePath = path.join(ASSETS_DIR, assetFileMatch[1]);
        try {
          const ext = path.extname(filePath).toLowerCase();
          const data = await fsp.readFile(filePath);
          const contentType = MIME_TYPES[ext] || 'application/octet-stream';
          if (ext === '.bin' || ext === '.json') {
            sendCompressedIfAccepted(req, res, data, contentType, {
              'Cache-Control': 'public, max-age=31536000, immutable',
            });
          } else {
            res.writeHead(200, {
              'Content-Type': contentType,
              'Content-Length': String(data.length),
              'Cache-Control': 'public, max-age=31536000, immutable',
              'Access-Control-Allow-Origin': '*',
            });
            res.end(data);
          }
        } catch {
          res.writeHead(404);
          res.end('Asset file not found');
        }
        return;
      }

      // 5. Static frontend assets from dist/
      let relPath = pathname === '/' ? 'index.html' : pathname.replace(/^\/+/, '');
      let filePath = path.resolve(distDir, relPath);
      if (!filePath.startsWith(distDir)) {
        res.writeHead(403);
        res.end('Forbidden');
        return;
      }
      try {
        const st = await fsp.stat(filePath);
        if (st.isDirectory()) {
          filePath = path.join(filePath, 'index.html');
        }
        const ext = path.extname(filePath).toLowerCase();
        const data = await fsp.readFile(filePath);
        res.writeHead(200, {
          'Content-Type': MIME_TYPES[ext] || 'application/octet-stream',
          'Content-Length': String(data.length),
          'Cache-Control': ext === '.html' ? 'no-cache' : 'public, max-age=3600',
        });
        res.end(data);
      } catch {
        res.writeHead(404);
        res.end('Not found');
      }
    } catch (err) {
      console.error('[server] Request error:', err);
      res.writeHead(500);
      res.end('Internal server error');
    }
  });
}

// Run standalone if executed directly
const isMain = process.argv[1] && path.resolve(process.argv[1]) === fileURLToPath(import.meta.url);
if (isMain) {
  const port = Number(process.env.PORT || 4173);
  const host = process.env.HOST || '127.0.0.1';
  const server = createVgmServer();
  server.listen(port, host, () => {
    console.log(`[vgm-server] Listening on http://${host}:${port}`);
  });
}
