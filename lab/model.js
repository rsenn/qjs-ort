/*
 * model.js - open an ONNX model, inspect it, run it, summarise the outputs.
 *
 * A Model wraps an ort Session with the config files that sit next to the
 * file (config.json labels, preprocessor_config.json sizes) and helpers
 * for the first look at a model nobody documented.
 */
import { Session, Tensor } from 'ort';
import { performance } from 'perf_hooks';
import fs from 'fs';
import path from 'path';

const ctor = { float32: Float32Array, float64: Float64Array, int32: Int32Array, int64: BigInt64Array, uint8: Uint8Array, bool: Uint8Array };

function readJSON(file) {
  try {
    return JSON.parse(fs.readFileSync(file, 'utf8'));
  } catch(e) {
    return null;
  }
}

/* min, max, mean of a typed array of numbers or bigints */
export function stats(a) {
  let min = Infinity,
    max = -Infinity,
    sum = 0;

  for(let i = 0; i < a.length; i++) {
    const v = Number(a[i]);

    if(v < min) min = v;
    if(v > max) max = v;
    sum += v;
  }

  return { min, max, mean: a.length ? sum / a.length : NaN };
}

/* indices of the k largest values, largest first
 * @param {ArrayLike<number>} a
 * @param {number} [k]
 * @returns {{index: number, value: number}[]} */
export function topK(a, k = 5) {
  const idx = Array.from({ length: a.length }, (_, i) => i);

  idx.sort((x, y) => a[y] - a[x]);

  return idx.slice(0, k).map(index => ({ index, value: a[index] }));
}

/* @param {ArrayLike<number>} a
 * @returns {Float32Array} softmax of a */
export function softmax(a) {
  const out = new Float32Array(a.length);
  const m = stats(a).max;
  let sum = 0;

  for(let i = 0; i < a.length; i++) sum += out[i] = Math.exp(a[i] - m);
  for(let i = 0; i < a.length; i++) out[i] /= sum;

  return out;
}

export class Model {
  /* @param {string} file  .onnx path
   * @param {object} [options]  Session options (providers, graphOptimization, ...) */
  constructor(file, options) {
    const dir = path.dirname(file);

    this.file = file;
    this.session = new Session(file, options);
    /* a repository with an onnx/ folder keeps its config files at the root, one level up */
    const find = name => readJSON(path.join(dir, name)) || (path.basename(dir) == 'onnx' ? readJSON(path.join(dir, '..', name)) : null);

    this.config = find('config.json');
    this.preprocessor = find('preprocessor_config.json');
  }

  get inputs() {
    return this.session.inputs;
  }

  get outputs() {
    return this.session.outputs;
  }

  /* class names from config.json (id2label), or null */
  get labels() {
    const m = this.config && this.config.id2label;

    if(!m) return null;

    const out = [];

    for(const k in m) out[+k] = m[k];

    return out;
  }

  /* One line per input and output, as a string.
   * @returns {string} */
  describe() {
    const line = (kind, v) => `${kind} ${v.name}: ${v.type ?? '?'} [${(v.dims ?? []).map(d => (d < 0 ? '?' : d)).join(', ')}]`;

    return [path.basename(this.file), ...this.inputs.map(v => line('in ', v)), ...this.outputs.map(v => line('out', v))].join('\n');
  }

  /* Inputs filled with zeros or random values, for a first run.
   * @param {object} [o]
   * @param {object} [o.dims]  per input name, replaces the dims (dynamic dims need it or become 1)
   * @param {boolean} [o.random]  random floats in 0..1 instead of zeros
   * @returns {Object<string, Tensor>} */
  fakeInputs(o = {}) {
    const feed = {};

    for(const { name, type, dims } of this.inputs) {
      const d = (o.dims && o.dims[name]) || dims.map(x => (x < 0 ? 1 : x));
      const n = d.reduce((a, b) => a * b, 1);

      if(type == 'string') {
        feed[name] = new Tensor('string', Array(n).fill(''), d);
        continue;
      }

      if(!ctor[type]) throw new Error(`input ${name}: no filler for type ${type}`);

      const data = new ctor[type](n);

      if(o.random && type.startsWith('float')) for(let i = 0; i < n; i++) data[i] = Math.random();

      feed[name] = new Tensor(type, data, d);
    }

    return feed;
  }

  /* Run the model, timing it.
   * @param {Object<string, Tensor>|Tensor} feed  a single Tensor goes to the first input
   * @param {number} [repeat]  runs, the time is the best of them, default 1
   * @returns {{ outputs: Object<string, Tensor>, ms: number }} */
  run(feed, repeat = 1) {
    const input = feed instanceof Tensor ? { [this.inputs[0].name]: feed } : feed;
    let outputs,
      ms = Infinity;

    for(let i = 0; i < repeat; i++) {
      const t = performance.now();

      outputs = this.session.run(input);
      ms = Math.min(ms, performance.now() - t);
    }

    return { outputs, ms };
  }

  /* Shape and statistics of every output, as a string.
   * @param {Object<string, Tensor>} outputs
   * @returns {string} */
  summarize(outputs) {
    const rows = [];

    for(const name in outputs) {
      const t = outputs[name];
      const dims = `[${t.dims.join(', ')}]`;

      if(t.type == 'string') {
        rows.push(`${name}: string ${dims} ${JSON.stringify(t.data.slice(0, 4))}`);
        continue;
      }

      const s = stats(t.data);

      rows.push(`${name}: ${t.type} ${dims}  min ${s.min.toPrecision(4)}  max ${s.max.toPrecision(4)}  mean ${s.mean.toPrecision(4)}`);
    }

    return rows.join('\n');
  }
}

/* @param {string} file
 * @param {object} [options]
 * @returns {Model} */
export function open(file, options) {
  return new Model(file, options);
}
