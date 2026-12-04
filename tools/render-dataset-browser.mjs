#!/usr/bin/env node
/*
 * render-dataset-browser.mjs - tools/render-dataset.js with the browser's audio engine: headless Chrome renders the
 * patches (web/render-dataset.html), node writes the .nnw. For the synths whose real instrument is a WebAudio graph
 * (the glassloom organ): labsound sounds different (10.9 of doc/models/inverse-synth.md).
 *
 *   node tools/render-dataset-browser.mjs <out.nnw> <count> <seed> [synth.json] [--batch N]
 *
 * Example i has the seed `seed * 1000003 + i` and the same labels and notes as with tools/render-dataset.js; only the
 * audio engine differs. The output is the same .nnw (features [N, T, nMels], labels [N, P], midi [N]); meta also has
 * engine: 'chrome'. GLASSLOOM (default ~/Sources/glassloom) is served at /glassloom/, CHROME names the browser.
 */
import { readFileSync, writeFileSync } from 'node:fs';
import { relative, resolve } from 'node:path';
import { fileURLToPath } from 'node:url';
import { openPage } from '../web/chrome-cdp.mjs';
import { serve } from '../web/serve.mjs';

const root = resolve(fileURLToPath(new URL('..', import.meta.url)));
const args = process.argv.slice(2), bi = args.indexOf('--batch');
const batch = bi >= 0 ? +args.splice(bi, 2)[1] : 25;
const [out, countArg, seedArg, specArg = 'nn/synths/glassloom-organ.json'] = args;

if(!out || !countArg) {
  console.error('usage: render-dataset-browser.mjs <out.nnw> <count> <seed> [synth.json] [--batch N]');
  process.exit(1);
}

const count = +countArg, seed = +seedArg || 1;
const specPath = '/' + relative(root, resolve(specArg));

if(specPath.startsWith('/..')) throw new Error('the spec must be inside this checkout (the page fetches it from the server)');

const server = await serve(0);
const page = await openPage(`http://127.0.0.1:${server.address().port}/web/render-dataset.html`);
const f32 = s => {
  const b = Buffer.from(s, 'base64');

  /* a Buffer is a view into a shared pool: copy its own bytes */
  return new Float32Array(b.buffer.slice(b.byteOffset, b.byteOffset + b.byteLength));
};
let meta, features, labels, midis, T = 0, P = 0;

try {
  for(let i = 0; !(await page.evaluate('window.renderReady === true')); i++) {
    if(i > 600) throw new Error(`the page did not load: ${page.logs.slice(-3).join(' | ')}`);

    await new Promise(r => setTimeout(r, 100));
  }

  for(let from = 0; from < count; from += batch) {
    const to = Math.min(count, from + batch);
    const r = await page.evaluate(`renderBatch(${JSON.stringify(specPath)}, ${seed}, ${from}, ${to})`);

    if(!meta) {
      meta = { spec: r.spec, cfg: r.cfg };
      T = r.T;
      P = r.spec.params.length;
      features = new Float32Array(count * T * r.cfg.nMels);
      labels = new Float32Array(count * P);
      midis = new Float32Array(count);
    }

    features.set(f32(r.features), from * T * r.cfg.nMels);
    labels.set(f32(r.labels), from * P);
    midis.set(f32(r.midis), from);
    console.error(`${out}: ${to}/${count}`);
  }
} finally {
  await page.close();
  server.close();
}

const tensors = { features: [[count, T, meta.cfg.nMels], features], labels: [[count, P], labels], midi: [[count], midis] };
const index = {};
let off = 0;

for(const [k, [shape, a]] of Object.entries(tensors)) {
  index[k] = { shape, offset: off };
  off += a.byteLength;
}

let header = JSON.stringify({ meta: { synth: meta.spec.name, spec: meta.spec, features: meta.cfg, count, seed, engine: 'chrome' }, tensors: index });

header += ' '.repeat((4 - ((8 + header.length) % 4)) % 4);

const head = Buffer.alloc(8);

head.set([78, 78, 87, 49]);
head.writeUInt32LE(header.length, 4);
writeFileSync(out, Buffer.concat([head, Buffer.from(header), ...Object.values(tensors).map(([, a]) => Buffer.from(a.buffer, a.byteOffset, a.byteLength))]));
console.log(`wrote ${out}: ${count} examples, features [${count}, ${T}, ${meta.cfg.nMels}], engine chrome`);
