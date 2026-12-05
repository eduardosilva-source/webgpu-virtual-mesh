#!/usr/bin/env node
/**
 * Build & Incremental Content-Addressed Deployer for `dist-static/` -> NeuralColumn.
 *
 * Uses NeuralColumn's chunked SHA-256 upload protocol (`POST /v1/sites/{site}/uploads` ->
 * parallel `PUT` of only missing/changed files -> `POST .../finish`), so routine JS/CSS/shader
 * updates upload only ~0.6 MB in ~3 seconds while skipping all ~268 MB of unchanged `.vgs` / `.wtex` blobs!
 *
 * Usage:
 *   NEURALCOLUMN_TOKEN=nct_... npm run deploy                   # pack + incremental upload
 *   NEURALCOLUMN_TOKEN=nct_... npm run deploy -- --fast         # vite build + refresh JS/CSS/HTML only + upload (~3s!)
 *   NEURALCOLUMN_TOKEN=nct_... npm run deploy -- --skip-build   # upload existing dist-static/ as-is
 *   NEURALCOLUMN_TOKEN=nct_... node tools/deploy-static.mjs --site <siteId> [--dir dist-static]
 */

import crypto from 'node:crypto';
import fs from 'node:fs';
import fsp from 'node:fs/promises';
import path from 'node:path';
import { execSync } from 'node:child_process';
import { fileURLToPath } from 'node:url';

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const ROOT = path.resolve(__dirname, '..');
const API_BASE = process.env.NEURALCOLUMN_API || 'https://api.neuralcolumn.com';
const DEFAULT_SITE = process.env.NEURALCOLUMN_SITE || '5olo1y6pahz3pcgg';

function getArg(flag, fallback = null) {
  const idx = process.argv.indexOf(flag);
  if (idx >= 0 && idx + 1 < process.argv.length) return process.argv[idx + 1];
  return fallback;
}

function hasFlag(flag) {
  return process.argv.includes(flag);
}

async function walkFiles(dir, relBase = '') {
  const out = [];
  for (const e of await fsp.readdir(dir, { withFileTypes: true })) {
    const abs = path.join(dir, e.name);
    const rel = relBase ? `${relBase}/${e.name}` : e.name;
    if (e.isDirectory()) {
      out.push(...(await walkFiles(abs, rel)));
    } else {
      const buf = await fsp.readFile(abs);
      const sha256 = crypto.createHash('sha256').update(buf).digest('hex');
      out.push({ path: rel, abs, size: buf.length, sha256 });
    }
  }
  return out;
}

function refreshClientBundleInDistStatic(distDir, outDir) {
  const outAssets = path.join(outDir, 'assets');
  fs.mkdirSync(outAssets, { recursive: true });
  for (const f of fs.readdirSync(outAssets)) {
    if (f.endsWith('.js') || f.endsWith('.css')) fs.unlinkSync(path.join(outAssets, f));
  }
  for (const f of fs.readdirSync(path.join(distDir, 'assets'))) {
    if (!f.endsWith('.map')) {
      fs.copyFileSync(path.join(distDir, 'assets', f), path.join(outAssets, f));
    }
  }
  // Every file at the top of dist/: index.html and whatever public/ holds (og.jpg, the link-preview image).
  for (const entry of fs.readdirSync(distDir, { withFileTypes: true })) {
    if (entry.isFile() && !entry.name.endsWith('.map')) {
      fs.copyFileSync(path.join(distDir, entry.name), path.join(outDir, entry.name));
    }
  }
  const reportSrc = path.join(ROOT, 'report');
  if (fs.existsSync(reportSrc)) {
    const reportDst = path.join(outDir, 'report');
    fs.rmSync(reportDst, { recursive: true, force: true });
    fs.cpSync(reportSrc, reportDst, { recursive: true });
  }
}

async function main() {
  const siteId = getArg('--site', DEFAULT_SITE);
  const outDir = path.resolve(ROOT, getArg('--dir', 'dist-static'));
  const token = getArg('--token', process.env.NEURALCOLUMN_TOKEN || '');
  const fastMode = hasFlag('--fast');
  const skipBuild = hasFlag('--skip-build');
  const concurrency = Math.max(1, Number.parseInt(getArg('--concurrency', '8'), 10) || 8);

  if (!skipBuild) {
    if (fastMode) {
      if (!fs.existsSync(path.join(outDir, 'static-assets', 'catalog.json'))) {
        throw new Error('dist-static/static-assets not packed yet — run `npm run pack:static` first (without --fast).');
      }
      console.log('[deploy] Fast mode: typechecking + building Vite client bundle...');
      execSync('npm run typecheck && npm run build:web && npm run check:trademarks', {
        cwd: ROOT,
        stdio: 'inherit',
      });
      refreshClientBundleInDistStatic(path.join(ROOT, 'dist'), outDir);
    } else {
      console.log('[deploy] Full build: typechecking + building + packing dist-static/...');
      execSync('npm run typecheck && npm run check:trademarks && npm run pack:static', {
        cwd: ROOT,
        stdio: 'inherit',
      });
    }
  }

  if (!token) {
    console.error('\n[deploy] Missing upload token! Set NEURALCOLUMN_TOKEN or pass --token <token>.');
    console.error('  Example:');
    console.error(`    NEURALCOLUMN_TOKEN=nct_... npm run deploy -- --fast`);
    console.error('\n  Or deploy `dist-static/` directly to any static host (Cloudflare Pages, Netlify, S3/R2, Vercel, GitHub Pages).');
    process.exit(1);
  }

  const files = await walkFiles(outDir);
  const totalBytes = files.reduce((s, f) => s + f.size, 0);
  console.log(`[deploy] Discovered ${files.length} files (${(totalBytes / 1048576).toFixed(2)} MB) in ${path.relative(ROOT, outDir)}/`);

  const byPath = new Map(files.map((f) => [f.path, f]));
  const bySha = new Map(files.map((f) => [f.sha256, f]));

  const initResp = await fetch(`${API_BASE}/v1/sites/${siteId}/uploads`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
    body: JSON.stringify({
      files: files.map((f) => ({ path: f.path, size: f.size, sha256: f.sha256 })),
    }),
  });
  const initText = await initResp.text();
  if (!initResp.ok) {
    throw new Error(`POST /uploads failed (${initResp.status}): ${initText}`);
  }
  const initJson = JSON.parse(initText);
  const uploadId = initJson.id || initJson.upload_id || initJson.uploadId;
  const missing = initJson.missing || [];
  console.log(`[deploy] Upload ${uploadId}: ${missing.length}/${files.length} files to upload (${files.length - missing.length} unchanged cached on server)`);

  let doneCount = 0;
  let doneBytes = 0;
  let cursor = 0;

  async function worker() {
    while (true) {
      const i = cursor++;
      if (i >= missing.length) return;
      const m = missing[i];
      const f = byPath.get(m.path) || bySha.get(m.sha256);
      if (!f) throw new Error(`Unknown missing entry: ${JSON.stringify(m)}`);
      const body = await fsp.readFile(f.abs);
      let ok = false;
      for (let attempt = 1; attempt <= 4; attempt++) {
        try {
          const putResp = await fetch(m.url, {
            method: 'PUT',
            headers: m.headers || {},
            body,
          });
          if (putResp.ok) {
            ok = true;
            break;
          }
          const txt = await putResp.text().catch(() => '');
          console.warn(`[deploy] PUT retry ${attempt} for ${f.path}: HTTP ${putResp.status} ${txt.slice(0, 120)}`);
        } catch (err) {
          console.warn(`[deploy] PUT retry ${attempt} for ${f.path}:`, err.message);
        }
        await new Promise((r) => setTimeout(r, 400 * attempt));
      }
      if (!ok) throw new Error(`Failed uploading ${f.path} after 4 attempts`);
      doneCount++;
      doneBytes += f.size;
      if (doneCount % 25 === 0 || doneCount === missing.length) {
        console.log(`[deploy] Uploaded ${doneCount}/${missing.length} files (${(doneBytes / 1048576).toFixed(1)} MB)`);
      }
    }
  }

  await Promise.all(Array.from({ length: Math.min(concurrency, Math.max(1, missing.length)) }, worker));

  console.log(`[deploy] Finalizing revision...`);
  const finResp = await fetch(`${API_BASE}/v1/sites/${siteId}/uploads/${uploadId}/finish`, {
    method: 'POST',
    headers: {
      Authorization: `Bearer ${token}`,
      'Content-Type': 'application/json',
    },
  });
  const finText = await finResp.text();
  if (!finResp.ok) {
    throw new Error(`POST /finish failed (${finResp.status}): ${finText}`);
  }
  const fin = JSON.parse(finText);
  console.log(`[deploy] Live revision ${fin.revision ?? fin.live ?? JSON.stringify(fin)}!`);
  if (fin.urls?.public) console.log(`  Public URL : ${fin.urls.public}`);
  if (fin.urls?.private) console.log(`  Private URL: ${fin.urls.private}`);
}

main().catch((err) => {
  console.error('[deploy] ERROR:', err.message || err);
  process.exit(1);
});
