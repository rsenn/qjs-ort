// tools/render-dataset-browser.mjs on the glassloom organ: node web/render-dataset-browser-test.mjs
// renders 6 examples twice into a temp dir and checks the .nnw: header, shapes, finite values, labels in 0..1, the
// same labels and notes both times, and features that repeat to 0.5 dB (the browser's engine repeats to about 5e-7)
import { execFileSync } from 'node:child_process';
import { mkdtempSync, readFileSync, rmSync } from 'node:fs';
import { tmpdir } from 'node:os';
import { join } from 'node:path';
import { fileURLToPath } from 'node:url';

const tool = fileURLToPath(new URL('../tools/render-dataset-browser.mjs', import.meta.url));
const dir = mkdtempSync(join(tmpdir(), 'rdb-'));
let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};
const read = path => {
  const b = readFileSync(path), n = b.readUInt32LE(4), h = JSON.parse(b.toString('utf8', 8, 8 + n)), body = b.subarray(8 + n);
  const t = {};

  for(const [k, { shape, offset }] of Object.entries(h.tensors)) {
    const len = shape.reduce((a, c) => a * c, 1);

    t[k] = { shape, data: new Float32Array(body.buffer.slice(body.byteOffset + offset, body.byteOffset + offset + len * 4)) };
  }

  return { magic: b.toString('latin1', 0, 4), meta: h.meta, t };
};

try {
  for(const n of ['a', 'b']) execFileSync('node', [tool, join(dir, `${n}.nnw`), '6', '3', '--batch', '4'], { stdio: 'ignore', timeout: 120000 });

  const a = read(join(dir, 'a.nnw')), b = read(join(dir, 'b.nnw'));

  ok('magic', a.magic === 'NNW1');
  ok('engine and count', a.meta.engine === 'chrome' && a.meta.count === 6 && a.meta.synth === 'glassloom-organ');
  ok('shapes', a.t.features.shape.join() === '6,33,48' && a.t.labels.shape.join() === '6,19' && a.t.midi.shape.join() === '6');
  ok('features finite', a.t.features.data.every(Number.isFinite));
  ok('labels in 0..1', a.t.labels.data.every(x => x >= 0 && x <= 1));
  ok('midi in range', a.t.midi.data.every(x => x >= 36 && x <= 90));
  ok('same labels and notes twice', a.t.labels.data.every((x, i) => x === b.t.labels.data[i]) && a.t.midi.data.every((x, i) => x === b.t.midi.data[i]));

  let d = 0;

  for(let i = 0; i < a.t.features.data.length; i++) d = Math.max(d, Math.abs(a.t.features.data[i] - b.t.features.data[i]));

  ok('features repeat', d < 0.5, `max ${d.toFixed(4)} dB`);
} finally {
  rmSync(dir, { recursive: true, force: true });
}

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
