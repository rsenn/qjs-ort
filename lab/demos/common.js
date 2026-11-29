/*
 * common.js - helpers of the four Case demos (lab/demos/case*.js): a note list, a tiny MIDI writer, an additive
 * voice to hear it, note F1, argument parsing. Runs on qjsm.
 */
import * as std from 'std';
import * as os from 'os';
import { saveWav } from '../audio.js';

/* results go to out/demo/ of the current directory (the demo runner starts in the project root, or where you started
 * an installed shell), never into the install prefix */
export const outDir = 'out/demo/';

os.exec(['mkdir', '-p', outDir]);

export const mtof = m => 440 * Math.pow(2, (m - 69) / 12);

const names = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'];
export const noteName = m => names[m % 12] + (Math.floor(m / 12) - 1);

/* --key value arguments after the script name; other words land in o._
 * @returns {object} */
export function options(defaults) {
  const o = { ...defaults, _: [] };
  const a = scriptArgs.slice(1);

  for(let i = 0; i < a.length; i++) {
    if(!a[i].startsWith('--')) {
      o._.push(a[i]);
      continue;
    }

    const k = a[i].slice(2);

    if(!(k in defaults)) throw new Error(`unknown option ${a[i]}, known: ${Object.keys(defaults).map(x => '--' + x).join(' ')}`);

    o[k] = typeof defaults[k] == 'number' ? +a[++i] : a[++i];
  }

  return o;
}

/* Standard MIDI file, format 0, one track, 480 ticks per quarter.
 * @param {string} file
 * @param {{start: number, end: number, pitch: number, vel?: number}[]} notes  seconds
 * @param {number} bpm */
export function writeMidi(file, notes, bpm = 120) {
  const tick = s => Math.round((s * bpm * 480) / 60);
  const ev = [];

  for(const n of notes) {
    ev.push([tick(n.start), 1, n.pitch, n.vel || 90]);
    ev.push([tick(n.end), 0, n.pitch, 0]);
  }

  ev.sort((a, b) => a[0] - b[0] || a[1] - b[1]);

  const t = [0x00, 0xff, 0x51, 0x03];
  const us = Math.round(60000000 / bpm);
  let last = 0;

  t.push((us >> 16) & 255, (us >> 8) & 255, us & 255);

  for(const [at, on, p, v] of ev) {
    let d = at - last;
    const vl = [d & 127];

    last = at;
    while((d >>= 7)) vl.unshift((d & 127) | 128);
    t.push(...vl, on ? 0x90 : 0x80, p, v);
  }

  t.push(0, 0xff, 0x2f, 0);

  const head = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0];
  const len = t.length;
  const bytes = Uint8Array.from([...head, 0x4d, 0x54, 0x72, 0x6b, len >>> 24, (len >> 16) & 255, (len >> 8) & 255, len & 255, ...t]);
  const f = std.open(file, 'wb');

  f.write(bytes.buffer, 0, bytes.length);
  f.close();
}

/* Notes as sound: a few harmonics, quick attack, exponential decay.
 * @returns {Float32Array} */
export function renderNotes(notes, rate, { detuneCents = 0, tail = 0.3 } = {}) {
  const total = Math.max(...notes.map(n => n.end)) + tail;
  const out = new Float32Array(Math.ceil(total * rate));

  for(const n of notes) {
    const f = mtof(n.pitch) * Math.pow(2, detuneCents / 1200);
    const a = Math.round(n.start * rate);
    const b = Math.min(out.length, Math.round((n.end + 0.1) * rate));
    const amp = 0.25 * (n.vel || 90) / 127;

    for(let i = a; i < b; i++) {
      const t = (i - a) / rate;
      const gate = n.end - n.start;
      const env = Math.min(1, t / 0.008) * Math.exp(-1.5 * t) * (t < gate ? 1 : Math.exp(-(t - gate) * 60));
      let s = 0;

      for(let h = 1; h <= 4 && f * h < rate / 2.2; h++) s += Math.sin(2 * Math.PI * f * h * t) / h;
      out[i] += amp * env * s;
    }
  }

  return out;
}

export function save(name, data, rate) {
  return saveWav(outDir + name, data, rate);
}

/* note matching as mir_eval does it: onset within tol seconds, pitch within half a semitone
 * @returns {{p: number, r: number, f: number, hit: number}} */
export function noteF1(truth, found, tol = 0.05) {
  const used = new Set();
  let hit = 0;

  for(const t of truth) {
    const i = found.findIndex((e, j) => !used.has(j) && Math.abs(e.start - t.start) <= tol && Math.abs(e.pitch - t.pitch) <= 0.5);

    if(i >= 0) {
      used.add(i);
      hit++;
    }
  }

  const p = found.length ? hit / found.length : 0;
  const r = truth.length ? hit / truth.length : 0;

  return { p, r, f: p + r ? (2 * p * r) / (p + r) : 0, hit };
}
