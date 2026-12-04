#!/usr/bin/env node
/*
 * graph-compare.mjs - random patch graphs on labsound (qjsm) and in
 * headless Chrome, with the log-mel distance per graph.
 *
 *   node tools/graph-compare.mjs [count [seed]]
 *   node tools/graph-compare.mjs --file items.json     # [{ graph, midi }]
 *
 * Prints one line per graph (distance in dB, both raw peaks, the block types)
 * sorted by distance, then the mean. QJSM names the binary (default qjsm).
 */
import { execFileSync } from 'node:child_process';
import { openPage } from '../web/chrome-cdp.mjs';
import { serve } from '../web/serve.mjs';

import { readFileSync } from 'node:fs';

const args = process.argv.slice(2), file = args[0] == '--file' ? args[1] : null;
const [count = 50, seed = 1] = file ? [] : args.map(Number);
const items = file ? JSON.parse(readFileSync(file, 'utf8')) : null;
const env = { ...process.env, QUICKJS_MODULE_PATH: process.env.QUICKJS_MODULE_PATH ?? '/usr/local/lib/x86_64-linux-gnu/quickjs' };
const lab = JSON.parse(execFileSync(process.env.QJSM ?? 'qjsm', [new URL('graph-compare.js', import.meta.url).pathname, ...(file ? ['--file', file] : [String(count), String(seed)])], { env, encoding: 'utf8', maxBuffer: 1 << 28 }));
const server = await serve(0);
const page = await openPage(`http://127.0.0.1:${server.address().port}/web/graph-render.html`);
let chrome;

try {
  for(let i = 0; i < 300 && !(await page.evaluate('window.ready === true')); i++) await new Promise(r => setTimeout(r, 100));

  chrome = await page.evaluate(file ? `renderItems(${JSON.stringify(items)})` : `renderRandom(${count}, ${seed})`);
} finally {
  await page.close();
  server.close();
}

const rows = lab.map((l, i) => {
  const c = chrome[i];

  return { i, d: l.feat.reduce((s, x, k) => s + Math.abs(x - c.feat[k]), 0) / l.feat.length, lp: l.peak, cp: c.peak, types: l.types };
}).sort((a, b) => b.d - a.d);

for(const r of rows) console.log(`${String(r.i).padStart(3)} ${r.d.toFixed(2).padStart(6)} dB  peak lab ${r.lp.toFixed(3).padStart(8)} chr ${r.cp.toFixed(3).padStart(8)}  ${r.types}`);

const mean = rows.reduce((s, r) => s + r.d, 0) / rows.length;

console.log(`mean ${mean.toFixed(2)} dB, median ${rows[rows.length >> 1].d.toFixed(2)}, worst ${rows[0].d.toFixed(2)}, ${rows.filter(r => r.d > 3).length} above 3 dB of ${rows.length}`);
