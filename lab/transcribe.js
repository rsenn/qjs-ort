/* transcribe.js: the ByteDance piano transcriber on ort.so, a port of
 * piano_transcription_inference 0.0.6 (segmenting, regression
 * post-processing, note and pedal detection, MIDI). Quickjs only.
 *
 * "if bgn" of the original treats frame 0 as no onset; the tests below
 * keep that
 */
import { Session, Tensor } from 'ort';
import { write } from './smf.js';

export const RATE = 16000;

const SEGMENT = 10 * RATE;
const FRAMES_PER_SECOND = 100;
const BEGIN_NOTE = 21; /* A0 */

/* output name => columns: the 88 keys, or the one pedal */
const OUTPUTS = {
  reg_onset_output: 88,
  reg_offset_output: 88,
  frame_output: 88,
  velocity_output: 88,
  reg_pedal_onset_output: 1,
  reg_pedal_offset_output: 1,
  pedal_frame_output: 1,
};

/* infer: the model's curves of the whole signal, from 10 s segments that
 * overlap by half.
 *
 *   Session       session
 *   Float32Array  audio     16 kHz mono
 *   function      progress  (done, total)
 *
 *   returns  { <output>: { data: Float32Array, frames, width } }
 */
export function infer(session, audio, progress) {
  const whole = new Float32Array(Math.max(1, Math.ceil(audio.length / SEGMENT)) * SEGMENT);
  const count = (2 * whole.length) / SEGMENT - 1;
  const result = {};

  whole.set(audio);

  for(let k = 0; k < count; k++) {
    const input = whole.slice((k * SEGMENT) / 2, (k * SEGMENT) / 2 + SEGMENT);
    const out = session.run({ audio: new Tensor('float32', input, [1, SEGMENT]) });

    for(const [name, width] of Object.entries(OUTPUTS)) {
      const data = out[name].data;
      const rows = data.length / width; /* 1001, the last one is extra */
      const used = count == 1 ? rows : rows - 1;
      const from = k == 0 ? 0 : used / 4;
      const to = k == count - 1 ? used : (used * 3) / 4;

      /* deframe: the middle half of each segment, plus the outer ends */
      const r = (result[name] ??= { parts: [], frames: 0, width });

      r.parts.push(data.slice(from * width, to * width));
      r.frames += to - from;
    }

    progress?.(k + 1, count);
  }

  for(const r of Object.values(result)) {
    let at = 0;

    r.data = new Float32Array(r.frames * r.width);

    for(const p of r.parts) {
      r.data.set(p, at);
      at += p.length;
    }

    delete r.parts;
  }

  return result;
}

const column = ({ data, frames, width }, k) => Float32Array.from({ length: frames }, (_, i) => data[i * width + k]);

/* peaks: the frames where a regressed curve has a local maximum above the
 * threshold, and the sub-frame shift of each
 */
function peaks(x, threshold, neighbour) {
  const hit = new Uint8Array(x.length);
  const shift = new Float32Array(x.length);

  for(let n = neighbour; n < x.length - neighbour; n++) {
    let ok = x[n] > threshold;

    for(let i = 0; ok && i < neighbour; i++) ok = !(x[n - i] < x[n - i - 1] || x[n + i] < x[n + i + 1]);

    if(!ok) continue;

    hit[n] = 1;
    shift[n] = (x[n + 1] - x[n - 1]) / (x[n] - (x[n - 1] > x[n + 1] ? x[n + 1] : x[n - 1])) / 2;
  }

  return { hit, shift };
}

/* notesOfKey: pairs each onset of one key with its offset.
 *
 *   returns  [[onset frame, offset frame, onset shift, offset shift, velocity]]
 */
function notesOfKey(frame, onset, offset, velocity, threshold = 0.1) {
  const out = [];
  let bgn = 0, gone = 0, off = 0;
  const push = (fin, offShift) => out.push([bgn, fin, onset.shift[bgn], offShift, velocity[bgn]]);

  for(let i = 0; i < frame.length; i++) {
    if(onset.hit[i]) {
      /* struck again before it ended */
      if(bgn) {
        push(Math.max(i - 1, 0), 0);
        gone = off = 0;
      }

      bgn = i;
    }

    if(!bgn || i <= bgn) continue;

    if(frame[i] <= threshold && !gone) gone = i;

    if(offset.hit[i] && !off) off = i;

    if(gone) {
      const fin = off && off - bgn > gone - off ? off : gone;

      push(fin, offset.shift[fin]);
      bgn = gone = off = 0;
    }

    if(bgn && (i - bgn >= 600 || i == frame.length - 1)) {
      push(i, offset.shift[i]);
      bgn = gone = off = 0;
    }
  }

  return out;
}

/* pedalPresses: the sustain pedal.
 *
 *   returns  [[onset frame, offset frame, offset shift]]
 */
function pedalPresses(frame, offset, threshold = 0.5) {
  const out = [];
  let bgn = 0, gone = 0, off = 0;

  for(let i = 1; i < frame.length; i++) {
    if(frame[i] >= threshold && frame[i] > frame[i - 1] && !bgn) bgn = i;

    if(!bgn || i <= bgn) continue;

    if(frame[i] <= threshold && !gone) gone = i;

    if(offset.hit[i] && !off) off = i;

    if(off) {
      out.push([bgn, off, offset.shift[off]]);
      bgn = gone = off = 0;
    }

    if(gone && i - gone >= 10) {
      out.push([bgn, gone, offset.shift[gone]]);
      bgn = gone = off = 0;
    }
  }

  return out;
}

/* events: note and pedal events from the curves of infer().
 *
 *   returns  { notes: [{ onset, offset, note, velocity }],
 *              pedals: [{ onset, offset }] }, times in seconds
 */
export function events(curves) {
  const notes = [];
  const seconds = (frame, shift) => Math.fround((frame + shift) / FRAMES_PER_SECOND);

  for(let k = 0; k < 88; k++) {
    const onset = peaks(column(curves.reg_onset_output, k), 0.3, 2);
    const offset = peaks(column(curves.reg_offset_output, k), 0.3, 4);
    const velocity = column(curves.velocity_output, k);

    for(const [a, b, sa, sb, v] of notesOfKey(column(curves.frame_output, k), onset, offset, velocity))
      notes.push({ onset: seconds(a, sa), offset: seconds(b, sb), note: BEGIN_NOTE + k, velocity: Math.trunc(Math.fround(v) * 128) });
  }

  const offset = peaks(column(curves.reg_pedal_offset_output, 0), 0.2, 4);
  const pedals = pedalPresses(column(curves.pedal_frame_output, 0), offset).map(([a, b, s]) => ({
    onset: seconds(a, 0),
    offset: seconds(b, s),
  }));

  return { notes, pedals };
}

/* transcribe: audio to note and pedal events.
 *
 * ```js
 * const { notes, pedals } = transcribe(decode(file, RATE, 1)[0], model);
 * ```
 *
 *   Float32Array  audio          16 kHz mono
 *   string        model          path of note-pedal.onnx
 *   object        opts.session   Session options
 *   function      opts.progress  (done, total)
 */
export function transcribe(audio, model, { session, progress } = {}) {
  const s = new Session(model, session);
  const curves = infer(s, audio, progress);

  s.release();

  return events(curves);
}

/* midiFile: the events as a Standard MIDI File, the timing of the original
 * (384 ticks per beat at 120 bpm, pedal as controller 64)
 */
export function midiFile({ notes, pedals }) {
  const tick = t => Math.trunc(Math.fround(t * 768)); /* float32, as numpy does it */
  const list = [];

  for(const n of notes) list.push({ t: n.onset, bytes: [0x90, n.note, n.velocity] }, { t: n.offset, bytes: [0x90, n.note, 0] });

  for(const p of pedals) list.push({ t: p.onset, bytes: [0xb0, 64, 127] }, { t: p.offset, bytes: [0xb0, 64, 0] });

  list.sort((a, b) => a.t - b.t);

  const track = list.filter(e => tick(e.t) >= 0).map(e => ({ tick: tick(e.t), bytes: e.bytes }));
  const end = track.length ? track[track.length - 1].tick + 1 : 1;
  const tempo = [
    { tick: 0, meta: 0x51, data: Uint8Array.of(0x07, 0xa1, 0x20) },
    { tick: 0, meta: 0x58, data: Uint8Array.of(4, 2, 24, 8) },
  ];

  return write({ format: 1, ppq: 384, tracks: [{ end: 1, events: tempo }, { end, events: track }] });
}

/*
 * parts of this file are ported from piano_transcription_inference (https://github.com/qiuqiangkong/piano_transcription_inference),
 * MIT License
 *
 * Copyright (c) 2026 Qiuqiang Kong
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
