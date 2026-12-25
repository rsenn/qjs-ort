/* separate.js: htdemucs_ft source separation on ort.so, a port of
 * demucs.apply.apply_model (shifts, overlapping chunks). Quickjs only.
 *
 * A view is { data: Float32Array[2], offset, length }: a window into a
 * longer signal, like demucs' TensorChunk, so that padding can use the
 * neighbouring audio
 */
import { Session, Tensor } from 'ort';

export const RATE = 44100;
export const SOURCES = ['drums', 'bass', 'other', 'vocals'];

const SEGMENT = 343980; /* 7.8 s, what the models were trained on */

/* view: the window [offset, offset+length) of another view, cut at its end */
function view(v, offset, length) {
  const at = v.offset + offset;

  return { data: v.data, offset: at, length: Math.min(length, v.data[0].length - at) };
}

/* padded: `target` samples centred on the view, zeros only where the
 * underlying signal ends
 */
function padded(v, target) {
  const start = v.offset - ((target - v.length) >> 1);
  const from = Math.max(0, start), to = Math.min(v.data[0].length, start + target);

  return v.data.map(x => {
    const out = new Float32Array(target);

    out.set(x.subarray(from, to), from - start);

    return out;
  });
}

/* predict: one segment through the model, trimmed back to the view */
function predict(session, v) {
  const input = new Float32Array(2 * SEGMENT);
  const at = (SEGMENT - v.length) >> 1;

  padded(v, SEGMENT).forEach((x, c) => input.set(x, c * SEGMENT));

  const out = session.run({ mix: new Tensor('float32', input, [1, 2, SEGMENT]) }).source.data;

  return [0, 1].map(c => out.slice(c * SEGMENT + at, c * SEGMENT + at + v.length));
}

/* split: overlapping segments, cross-faded with triangular weights */
function split(session, v, overlap, tick) {
  const n = v.length, stride = Math.trunc((1 - overlap) * SEGMENT);
  const weight = new Float32Array(SEGMENT);
  const sum = new Float32Array(n);
  const out = [new Float32Array(n), new Float32Array(n)];
  const half = SEGMENT >> 1;

  for(let i = 0; i < SEGMENT; i++) weight[i] = (i < half ? i + 1 : SEGMENT - i) / Math.max(half, SEGMENT - half);

  for(let offset = 0; offset < n; offset += stride) {
    const chunk = predict(session, view(v, offset, SEGMENT));
    const len = chunk[0].length;

    for(let i = 0; i < len; i++) {
      out[0][offset + i] += weight[i] * chunk[0][i];
      out[1][offset + i] += weight[i] * chunk[1][i];
      sum[offset + i] += weight[i];
    }

    tick();
  }

  for(const x of out) for(let i = 0; i < n; i++) x[i] /= sum[i];

  return out;
}

/* shifted: the mean over random time shifts of up to 0.5 s */
function shifted(session, mix, { shifts, overlap, random }, tick) {
  const n = mix[0].length;
  const whole = { data: mix, offset: 0, length: n };

  if(!shifts) return split(session, whole, overlap, tick);

  const max = RATE / 2;
  const wide = { data: padded(whole, n + 2 * max), offset: 0, length: n + 2 * max };
  const out = [new Float32Array(n), new Float32Array(n)];

  for(let s = 0; s < shifts; s++) {
    const offset = Math.floor(random() * (max + 1));
    const res = split(session, view(wide, offset, n + max - offset), overlap, tick);

    for(let c = 0; c < 2; c++) for(let i = 0; i < n; i++) out[c][i] += res[c][max - offset + i] / shifts;
  }

  return out;
}

/* mulberry32: a small seeded random generator, [0, 1) */
function generator(seed) {
  return () => {
    let t = (seed = (seed + 0x6d2b79f5) | 0);

    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
}

/* separate: splits stereo 44.1 kHz audio into sources.
 *
 * ```js
 * const { vocals } = separate(decode(file, RATE, 2), models, { sources: ['vocals'] });
 * ```
 *
 *   Float32Array[2]  mix
 *   object           models         { 'vocals.onnx': path, ... }
 *   string[]         opts.sources   which of SOURCES to compute
 *   number           opts.shifts    random shifts to average, 0 = none
 *   number           opts.overlap   of neighbouring segments, [0, 1)
 *   number           opts.seed      of the shifts
 *   object           opts.session   Session options (providers, threads)
 *   function         opts.progress  (done, total, source)
 *
 *   returns  { <source>: Float32Array[2] }
 */
export function separate(mix, models, { sources = SOURCES, shifts = 1, overlap = 0.25, seed = 0, session, progress } = {}) {
  const n = mix[0].length;
  const ref = new Float64Array(n);
  let mean = 0, std = 0;

  /* normalised by the mono mix, as the demucs command line does */
  for(let i = 0; i < n; i++) mean += ref[i] = (mix[0][i] + mix[1][i]) / 2;

  mean /= n;

  for(let i = 0; i < n; i++) std += (ref[i] - mean) ** 2;

  std = Math.sqrt(std / (n - 1)) || 1;

  const norm = mix.map(x => x.map(s => (s - mean) / std));
  const stride = Math.trunc((1 - overlap) * SEGMENT);
  const random = generator(seed);
  const total = sources.length * Math.max(1, shifts) * Math.ceil((n + (shifts ? RATE / 2 : 0)) / stride);
  const result = {};
  let done = 0;

  for(const name of sources) {
    const s = new Session(models[`${name}.onnx`], session);
    const out = shifted(s, norm, { shifts, overlap, random }, () => progress?.(++done, total, name));

    s.release();
    result[name] = out.map(x => x.map(v => v * std + mean));
  }

  return result;
}

/*
 * parts of this file are ported from demucs (https://github.com/adefossez/demucs),
 * MIT License
 *
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 *
 * Permission is hereby granted, free of charge, to any person obtaining a copy of
 * this software and associated documentation files (the "Software"), to deal in
 * the Software without restriction, including without limitation the rights to
 * use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of
 * the Software, and to permit persons to whom the Software is furnished to do so,
 * subject to the following conditions:
 *
 * The above copyright notice and this permission notice shall be included in all
 * copies or substantial portions of the Software.
 *
 * THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
 * IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY, FITNESS
 * FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR
 * COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER
 * IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM, OUT OF OR IN
 * CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.
 */
