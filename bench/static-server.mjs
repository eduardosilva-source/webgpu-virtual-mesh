import http from 'node:http';
import fsp from 'node:fs/promises';
import path from 'node:path';

const MIME = {
  '.html': 'text/html; charset=utf-8',
  '.js': 'application/javascript; charset=utf-8',
  '.mjs': 'application/javascript; charset=utf-8',
  '.css': 'text/css; charset=utf-8',
  '.json': 'application/json; charset=utf-8',
  '.jpg': 'image/jpeg',
  '.jpeg': 'image/jpeg',
  '.png': 'image/png',
  '.webp': 'image/webp',
  '.svg': 'image/svg+xml',
  '.vgs': 'application/octet-stream',
  '.gz': 'application/octet-stream',
};

/**
 * 100% dumb static file server (ONLY standard GET + HTTP Range 206 Partial Content).
 * ZERO `/api/*` routes, ZERO dynamic compression, ZERO server-side mesh logic —
 * proves our `dist-static/` bundle works identically on NeuralColumn, S3, R2, Netlify, or GitHub Pages!
 */
export function createDumbStaticServer(rootDir) {
  const absRoot = path.resolve(rootDir);
  return http.createServer(async (req, res) => {
    try {
      const url = new URL(req.url || '/', 'http://127.0.0.1');
      let rel = decodeURIComponent(url.pathname).replace(/^\/+/, '');
      if (!rel) rel = 'index.html';
      let filePath = path.resolve(absRoot, rel);
      if (!filePath.startsWith(absRoot)) {
        res.writeHead(403);
        res.end();
        return;
      }
      let st;
      try {
        st = await fsp.stat(filePath);
        if (st.isDirectory()) {
          filePath = path.join(filePath, 'index.html');
          st = await fsp.stat(filePath);
        }
      } catch {
        if (url.pathname === '/favicon.ico') {
          res.writeHead(204);
          res.end();
          return;
        }
        console.warn('[dumb-static] 404:', url.pathname);
        res.writeHead(404);
        res.end('Not found');
        return;
      }

      const ext = path.extname(filePath).toLowerCase();
      const mime = MIME[ext] || 'application/octet-stream';
      const range = req.headers.range;
      if (range) {
        const m = /^bytes=(\d*)-(\d*)$/.exec(range);
        if (!m) {
          res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
          res.end();
          return;
        }
        const start = m[1] ? Number.parseInt(m[1], 10) : 0;
        const end = m[2] ? Math.min(st.size - 1, Number.parseInt(m[2], 10)) : st.size - 1;
        if (start > end || start >= st.size) {
          res.writeHead(416, { 'Content-Range': `bytes */${st.size}` });
          res.end();
          return;
        }
        const len = end - start + 1;
        const buf = Buffer.allocUnsafe(len);
        const fh = await fsp.open(filePath, 'r');
        try {
          await fh.read(buf, 0, len, start);
        } finally {
          await fh.close();
        }
        res.writeHead(206, {
          'Content-Type': mime,
          'Content-Length': String(len),
          'Content-Range': `bytes ${start}-${end}/${st.size}`,
          'Accept-Ranges': 'bytes',
          'Access-Control-Allow-Origin': '*',
        });
        res.end(buf);
        return;
      }

      const data = await fsp.readFile(filePath);
      res.writeHead(200, {
        'Content-Type': mime,
        'Content-Length': String(data.length),
        'Accept-Ranges': 'bytes',
        'Access-Control-Allow-Origin': '*',
      });
      res.end(data);
    } catch (err) {
      res.writeHead(500);
      res.end(String(err));
    }
  });
}
