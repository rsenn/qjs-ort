#!/usr/bin/env node
import { readFileSync } from 'node:fs';
import { argv, exit, stderr, stdout } from 'node:process';
import { loadWeights } from '../nn/nn.js';

function usage() {
  stderr.write(
    'usage: nnw-dump.js <file.nnw> [--meta-only] [--tensors-only] [--values <name>] [--limit N]\n'
  );
  exit(1);
}

function parseArgs(args) {
  const opts = {
    file: null,
    meta: true,
    tensors: true,
    valuesName: null,
    limit: 16,
  };
  for (let i = 2; i < args.length; i++) {
    const a = args[i];
    if (a === '--meta-only') opts.tensors = false;
    else if (a === '--tensors-only') opts.meta = false;
    else if (a === '--values') opts.valuesName = args[++i] ?? usage();
    else if (a === '--limit') opts.limit = Number(args[++i] ?? usage());
    else if (a.startsWith('-')) usage();
    else if (!opts.file) opts.file = a;
    else usage();
  }
  if (!opts.file || Number.isNaN(opts.limit) || opts.limit < 0) usage();
  return opts;
}

function readFileBuffer(path) {
  let bytes;
  try {
    bytes = readFileSync(path);
  } catch (err) {
    stderr.write(`error: cannot read '${path}': ${err.message}\n`);
    exit(1);
  }
  return bytes.buffer.slice(bytes.byteOffset, bytes.byteOffset + bytes.byteLength);
}

function stats(arr) {
  let min = Infinity, max = -Infinity, sum = 0, finite = 0, nans = 0, infs = 0;
  for (let i = 0; i < arr.length; i++) {
    const v = arr[i];
    if (Number.isNaN(v)) { nans++; continue; }
    if (!Number.isFinite(v)) { infs++; continue; }
    if (v < min) min = v;
    if (v > max) max = v;
    sum += v;
    finite++;
  }
  return {
    min: finite ? min : NaN,
    max: finite ? max : NaN,
    mean: finite ? sum / finite : NaN,
    nans,
    infs,
  };
}

function fmt(n) {
  return Number.isNaN(n) ? 'NaN' : Number(n.toPrecision(6)).toString();
}

const opts = parseArgs(argv);
const buf = readFileBuffer(opts.file);
const { meta, tensors } = loadWeights(buf);
const names = Object.keys(tensors);

let totalParams = 0;
for (const name of names) {
  totalParams += tensors[name].data.length;
}

stdout.write(`file: ${opts.file} (${buf.byteLength} bytes, ${names.length} tensors, ${totalParams} floats)\n`);

if (opts.meta) {
  stdout.write('\n== meta ==\n');
  stdout.write(JSON.stringify(meta, null, 2) + '\n');
}

if (opts.tensors) {
  stdout.write('\n== tensors ==\n');
  for (const name of names) {
    const { shape, data } = tensors[name];
    const s = stats(data);
    const shapeStr = `[${shape.join(', ')}]`;
    const byteOffset = data.byteOffset;
    stdout.write(
      `${name}\n` +
      `  shape=${shapeStr} count=${data.length} bytes=${data.byteLength} file_offset=${byteOffset}\n` +
      `  min=${fmt(s.min)} max=${fmt(s.max)} mean=${fmt(s.mean)}` +
      (s.nans || s.infs ? ` (nan=${s.nans}, inf=${s.infs})` : '') +
      '\n'
    );
  }
}

if (opts.valuesName !== null) {
  const t = tensors[opts.valuesName];
  if (!t) {
    stderr.write(`\nerror: unknown tensor '${opts.valuesName}'\n`);
    exit(1);
  }
  const n = Math.min(opts.limit, t.data.length);
  const slice = Array.from(t.data.subarray(0, n), fmt);
  stdout.write(`\n== values: ${opts.valuesName} (first ${n} of ${t.data.length}) ==\n`);
  stdout.write(`[${slice.join(', ')}]\n`);
}
