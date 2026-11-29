/*
 * midi-model.js - skytnt/midi-model-tv2o-medium (a MIDI event transformer) on ort.so, and the MIDI and fluidsynth
 * plumbing around it. Quickjs only (ort, child_process); no printing, so the shell and examples/midi-model.js share it.
 *
 * The model is two networks. model_base.onnx (12 llama layers) reads one event per step, an event is a row of 8
 * tokens, and returns a hidden vector. model_token.onnx (3 layers) turns that vector into the tokens of the next
 * event one by one: first the event type, then its parameters (time1, time2, track, channel, pitch, ...). Both keep
 * a key/value cache that is fed back as past_key_values.N.key/value and comes out as present.N.key/value.
 * The loop is the one of SkyTNT/midi-model app_onnx.py; the tokenizer is its MIDITokenizerV2 (config.json of the
 * model lists the same numbers).
 *
 *   const m = openMidiModel('models/skytnt--midi-model-tv2o-medium');
 *   const rows = promptRows({ bpm: 120, patches: { 0: 0, 9: 128 } });
 *   for(const row of m.generate(rows, { events: 256, seed: 1 })) ...
 *   writeMidi('out.mid', detokenize([...rows, ...generated]));
 *   renderWav('out.mid', 'out.wav');
 */
import * as std from 'std';
import fs from 'fs';
import process from 'process';
import path from 'path';
import { execSync } from 'child_process';
import { Session, Tensor } from 'ort';
import { SndFile, SFM_READ, SFM_WRITE, SF_FORMAT_WAV, SF_FORMAT_PCM_16 } from 'sndfile';

/* ---- tokenizer (MIDITokenizerV2) ---- */

export const REPO = 'skytnt/midi-model-tv2o-medium';
export const FILES = ['onnx/model_base.onnx', 'onnx/model_token.onnx'];

const events = {
  note: ['time1', 'time2', 'track', 'channel', 'pitch', 'velocity', 'duration'],
  patch_change: ['time1', 'time2', 'track', 'channel', 'patch'],
  control_change: ['time1', 'time2', 'track', 'channel', 'controller', 'value'],
  set_tempo: ['time1', 'time2', 'track', 'bpm'],
  time_signature: ['time1', 'time2', 'track', 'nn', 'dd'],
  key_signature: ['time1', 'time2', 'track', 'sf', 'mi']
};
const sizes = { time1: 128, time2: 16, duration: 2048, track: 128, channel: 16, pitch: 128, velocity: 128, patch: 128, controller: 128, value: 128, bpm: 384, nn: 16, dd: 4, sf: 15, mi: 2 };

export const PAD = 0;
export const BOS = 1;
export const EOS = 2;
export const ROW = 8;

/* token ids: pad, bos, eos, the six event types, then the parameter ranges in the order of `sizes` */
const eventId = {};
const idEvent = {};
const paramBase = {};
let vocab = 3;

for(const name of Object.keys(events)) {
  eventId[name] = vocab;
  idEvent[vocab] = name;
  vocab++;
}
for(const [p, n] of Object.entries(sizes)) {
  paramBase[p] = vocab;
  vocab += n;
}

export const VOCAB = vocab; /* 3406 */

/* one event as a row of tokens
 * @param {string} name  note, patch_change, control_change, set_tempo, time_signature, key_signature
 * @param {number[]} params  the values in the order of the event's parameters (time1, time2, track, ...)
 * @returns {number[]} ROW tokens */
export function event2row(name, params) {
  const row = [eventId[name], ...params.map((v, i) => paramBase[events[name][i]] + v)];

  while(row.length < ROW) row.push(PAD);

  return row;
}

/* The tokens of a prompt: bos, optional tempo, time and key signature, then one patch_change per channel.
 * @param {object} [o]
 * @param {number} [o.bpm]  0 leaves the tempo to the model
 * @param {number[]} [o.timeSig]  [numerator, denominator], 2, 4 or 8 as the denominator
 * @param {number} [o.key]  sharps (positive) or flats (negative), -7 to 7, with o.minor
 * @param {Object<number, number>} [o.patches]  channel -> GM program; channel 9 is drums (128 = standard kit)
 * @returns {number[][]} rows */
export function promptRows(o = {}) {
  const rows = [[BOS, ...Array(ROW - 1).fill(PAD)]];

  if(o.timeSig) rows.push(event2row('time_signature', [0, 0, 0, o.timeSig[0] - 1, { 2: 1, 4: 2, 8: 3 }[o.timeSig[1]] ?? 2]));
  if(o.key !== undefined) rows.push(event2row('key_signature', [0, 0, 0, o.key + 7, o.minor ? 1 : 0]));
  if(o.bpm) rows.push(event2row('set_tempo', [0, 0, 0, Math.min(383, o.bpm)]));

  let track = 1;

  for(const [c, p] of Object.entries(o.patches || {})) rows.push(event2row('patch_change', [0, 0, track++, +c, p % 128]));

  return rows;
}

/* Tokens of notes played so far, so the model continues them.
 * @param {{start: number, end: number, pitch: number, vel?: number, channel?: number}[]} notes  start and end in 16ths
 * @param {{channel: number, patch: number}[]} [patches]  program changes, at time 0
 * @param {number} [bpm]
 * @returns {number[][]} rows, bos first */
export function notesToRows(notes, patches = [], bpm = 0) {
  const timed = [];
  const track = new Map();
  const trackOf = c => {
    if(!track.has(c)) track.set(c, track.size + 1);

    return track.get(c);
  };

  if(bpm) timed.push({ t: 0, order: 0, name: 'set_tempo', rest: [0, Math.min(383, bpm)] });
  for(const p of patches) timed.push({ t: 0, order: 1, name: 'patch_change', rest: [trackOf(p.channel), p.channel, p.patch % 128] });
  for(const n of notes) {
    const c = n.channel ?? 0;

    timed.push({ t: Math.round(n.start), order: 2, name: 'note', rest: [trackOf(c), c, Math.max(0, Math.min(127, n.pitch)), Math.max(1, Math.min(127, n.vel ?? 90)), Math.max(1, Math.min(2047, Math.round(n.end - n.start)))] });
  }

  timed.sort((a, b) => a.t - b.t || a.order - b.order);

  const rows = [[BOS, ...Array(ROW - 1).fill(PAD)]];
  let beat = 0;

  for(const e of timed) {
    const b = Math.floor(e.t / 16);

    /* time1 is the number of beats since the previous event, time2 the sixteenth inside the beat */
    while(b - beat > 127) {
      beat += 127;
      rows.push(event2row('set_tempo', [127, 0, 0, Math.max(1, bpm || 120)]));
    }

    const dt = b - beat;

    beat = b;
    rows.push(event2row(e.name, e.name == 'set_tempo' ? [dt, e.t % 16, 0, ...e.rest.slice(1)] : [dt, e.t % 16, ...e.rest]));
  }

  return rows;
}

/* Rows of tokens to a score: { ticks, events: [{ t, name, ... }] }, ticks at 480 per beat, notes with duration.
 * Rows that are not events (bos, eos, padding) and out of range ones are skipped, a note that overlaps a later one of
 * the same pitch on the same channel is cut short, as the original does.
 * @param {number[][]} rows
 * @returns {{ticks: number, events: object[]}} */
export function detokenize(rows) {
  const out = [];
  let t1 = 0;

  for(const row of rows) {
    const name = idEvent[row[0]];

    if(!name) continue;

    const names = events[name];
    const v = names.map((p, i) => row[1 + i] - paramBase[p]);

    if(!v.every((x, i) => x >= 0 && x < sizes[names[i]])) continue;

    t1 += v[0];

    const t = Math.round(((t1 * 16 + v[1]) * 480) / 16);
    const e = { t, name, track: v[2] };

    if(name == 'note') Object.assign(e, { channel: v[3], pitch: v[4], vel: v[5], dur: Math.round((v[6] * 480) / 16) });
    else if(name == 'patch_change') Object.assign(e, { channel: v[3], patch: v[4] });
    else if(name == 'control_change') Object.assign(e, { channel: v[3], controller: v[4], value: v[5] });
    else if(name == 'set_tempo') e.tempo = Math.floor(60000000 / Math.max(1, v[3]));
    else if(name == 'time_signature') Object.assign(e, { nn: v[3] + 1, dd: v[4] + 1 });
    else Object.assign(e, { sf: v[3] - 7, mi: v[4] });

    out.push(e);
  }

  /* overlapping notes: walk backwards and cut each to the start of the next one with the same channel and pitch */
  const next = new Map();

  for(let i = out.length - 1; i >= 0; i--) {
    const e = out[i];

    if(e.name != 'note') continue;

    const key = e.channel * 128 + e.pitch;

    if(next.has(key)) e.dur = Math.min(e.dur, Math.max(0, next.get(key) - e.t));

    next.set(key, e.t);
  }

  return { ticks: 480, events: out.filter(e => e.name != 'note' || e.dur > 0).sort((a, b) => a.t - b.t) };
}

/* ---- standard MIDI file ---- */

const varlen = n => {
  const b = [n & 127];

  while((n >>= 7)) b.unshift((n & 127) | 128);

  return b;
};

/* Write a score as a format 0 file.
 * @param {string} file
 * @param {{ticks: number, events: object[]}} score */
export function writeMidi(file, score) {
  const ev = [];

  for(const e of score.events) {
    if(e.name == 'note') {
      ev.push({ t: e.t, o: 2, d: [0x90 | e.channel, e.pitch, Math.max(1, e.vel)] });
      ev.push({ t: e.t + e.dur, o: 0, d: [0x80 | e.channel, e.pitch, 0] });
    } else if(e.name == 'patch_change') ev.push({ t: e.t, o: 1, d: [0xc0 | e.channel, e.patch] });
    else if(e.name == 'control_change') ev.push({ t: e.t, o: 1, d: [0xb0 | e.channel, e.controller, e.value] });
    else if(e.name == 'set_tempo') ev.push({ t: e.t, o: 1, d: [0xff, 0x51, 3, (e.tempo >> 16) & 255, (e.tempo >> 8) & 255, e.tempo & 255] });
    else if(e.name == 'time_signature') ev.push({ t: e.t, o: 1, d: [0xff, 0x58, 4, e.nn, e.dd, 24, 8] });
    else if(e.name == 'key_signature') ev.push({ t: e.t, o: 1, d: [0xff, 0x59, 2, e.sf & 255, e.mi] });
  }

  ev.sort((a, b) => a.t - b.t || a.o - b.o);

  const track = [];
  let last = 0;

  for(const e of ev) {
    track.push(...varlen(e.t - last), ...e.d);
    last = e.t;
  }

  track.push(0, 0xff, 0x2f, 0);

  const n = track.length;
  const bytes = Uint8Array.from([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, score.ticks >> 8, score.ticks & 255, 0x4d, 0x54, 0x72, 0x6b, n >>> 24, (n >> 16) & 255, (n >> 8) & 255, n & 255, ...track]);

  fs.mkdirSync(path.dirname(path.resolve(file)), { recursive: true });
  fs.writeFileSync(file, bytes);
}

/* Read a .mid file into notes and program changes, as the prompt of a continuation wants them.
 * @param {string} file
 * @returns {{notes: object[], patches: object[], bpm: number, ticks: number}}  notes in 16ths of a beat */
export function readMidi(file) {
  const f = std.open(file, 'rb');

  if(!f) throw new Error(`cannot open ${file}`);

  f.seek(0, std.SEEK_END);

  const size = f.tell();
  const buf = new ArrayBuffer(size);

  f.seek(0, std.SEEK_SET);
  f.read(buf, 0, size);
  f.close();

  const b = new Uint8Array(buf);
  const u32 = i => ((b[i] << 24) | (b[i + 1] << 16) | (b[i + 2] << 8) | b[i + 3]) >>> 0;
  const u16 = i => (b[i] << 8) | b[i + 1];

  if(u32(0) != 0x4d546864) throw new Error(`${file} is not a MIDI file`);

  const ticks = u16(12);
  const notes = [];
  const patches = new Map();
  let bpm = 0;
  let pos = 8 + u32(4);

  if(ticks & 0x8000) throw new Error('SMPTE time division is not supported');

  while(pos + 8 <= b.length) {
    /* the chunk length is the file's word: never read past the file, a forged one must not spin the loop */
    const end = Math.min(b.length, pos + 8 + u32(pos + 4));
    const open = new Map();
    let i = pos + 8;
    let t = 0;
    let run = 0;

    pos = end;

    while(i < end) {
      let d = 0;

      do d = (d << 7) | (b[i] & 127);
      while(b[i++] & 128);
      t += d;

      let s = b[i];

      if(s == 0xff) {
        const type = b[i + 1];
        let len = 0;
        let j = i + 2;

        do len = (len << 7) | (b[j] & 127);
        while(b[j++] & 128);

        if(type == 0x51 && !bpm) bpm = Math.round(60000000 / ((b[j] << 16) | (b[j + 1] << 8) | b[j + 2]));

        i = j + len;
        continue;
      }

      if(s == 0xf0 || s == 0xf7) {
        let len = 0;
        let j = i + 1;

        do len = (len << 7) | (b[j] & 127);
        while(b[j++] & 128);
        i = j + len;
        continue;
      }

      if(s & 128) {
        run = s;
        i++;
      } else s = run;

      const c = s & 15;
      const kind = s >> 4;
      const sixteenths = (t * 16) / ticks;

      if(kind == 9 && b[i + 1] > 0) {
        open.set(c * 128 + b[i], { start: sixteenths, pitch: b[i], vel: b[i + 1], channel: c });
      } else if(kind == 8 || kind == 9) {
        const n = open.get(c * 128 + b[i]);

        if(n) {
          open.delete(c * 128 + b[i]);
          notes.push({ ...n, end: sixteenths });
        }
      } else if(kind == 12) {
        if(!patches.has(c)) patches.set(c, b[i]);
      }

      i += kind == 12 || kind == 13 ? 1 : 2;
    }
  }

  notes.sort((a, b) => a.start - b.start);

  return { notes, patches: [...patches].map(([channel, patch]) => ({ channel, patch })), bpm, ticks };
}

/* ---- fluidsynth ---- */

/* FluidR3_GS.sf2 last: some systems ship a 3 MB file under that name with no presets in it */
const soundfonts = ['/usr/share/sounds/sf3/default-GM.sf3', '/usr/share/sounds/sf2/default-GM.sf2', '/usr/share/sounds/sf2/TimGM6mb.sf2', '/usr/share/sounds/sf3/MuseScore_General.sf3', '/usr/share/soundfonts/FluidR3_GM.sf2', '/usr/share/soundfonts/default.sf2', '/usr/share/sounds/sf2/FluidR3_GM.sf2', '/usr/share/sounds/sf2/FluidR3_GS.sf2'];

/* @returns {string|null} $SOUNDFONT or the first General MIDI soundfont found in the usual places */
export function findSoundfont() {
  const list = process.env.SOUNDFONT ? [process.env.SOUNDFONT, ...soundfonts] : soundfonts;

  return list.find(f => fs.existsSync(f)) ?? null;
}

const quote = s => `'${String(s).replace(/'/g, "'\\''")}'`;

/* scale a sound file in place so its peak is peakDb dBFS (fluidsynth's default gain leaves a sparse piece 20 dB down) */
function normalize(file, peakDb) {
  const r = new SndFile(file, SFM_READ);
  const { channels, samplerate, frames } = r;
  const data = new Float32Array(frames * channels);
  const got = r.read(data, frames);
  let peak = 0;

  r.close();

  for(let i = 0; i < got * channels; i++) peak = Math.max(peak, Math.abs(data[i]));

  if(peak == 0) throw new Error(`${file} is silent (fluidsynth made no sound)`);

  const g = Math.pow(10, peakDb / 20) / peak;

  for(let i = 0; i < got * channels; i++) data[i] *= g;

  const w = new SndFile(file, SFM_WRITE, { samplerate, channels, format: SF_FORMAT_WAV | SF_FORMAT_PCM_16 });

  w.write(data, got);
  w.close();
}

/* Render a .mid to a .wav with the fluidsynth command.
 * @param {string} mid
 * @param {string} wav
 * @param {object} [o]
 * @param {string} [o.soundfont]  default: findSoundfont()
 * @param {number} [o.rate]  default 44100
 * @param {number} [o.peakDb]  the peak of the result, default -1 dBFS
 * @returns {string} wav */
export function renderWav(mid, wav, o = {}) {
  const sf = o.soundfont || findSoundfont();

  if(!sf) throw new Error('no soundfont found: install fluid-soundfont-gm or set $SOUNDFONT to a .sf2 file');

  const log = `${wav}.log`;

  fs.mkdirSync(path.dirname(path.resolve(wav)), { recursive: true });

  try {
    execSync(`fluidsynth -ni -g 1 -r ${o.rate || 44100} -F ${quote(wav)} ${quote(sf)} ${quote(mid)} > ${quote(log)} 2>&1`);
  } catch(e) {
    throw new Error(`fluidsynth failed, see ${log}`);
  }

  if(/No preset found/.test(fs.readFileSync(log, 'utf8'))) throw new Error(`${sf} has no instruments in it (fluidsynth: No preset found), the ${wav} is silent: set $SOUNDFONT or .set soundfont to another General MIDI .sf2/.sf3`);

  fs.unlinkSync(log);
  normalize(wav, o.peakDb ?? -1);

  return wav;
}

/* play a sound file with the first player installed
 * @returns {string} the command used */
export function play(file) {
  for(const cmd of ['paplay', 'aplay -q', 'ffplay -nodisp -autoexit -loglevel quiet']) {
    try {
      execSync(`command -v ${cmd.split(' ')[0]} > /dev/null`);
    } catch(e) {
      continue;
    }

    execSync(`${cmd} ${quote(file)} > /dev/null 2>&1`);

    return cmd.split(' ')[0];
  }

  throw new Error('no player found (paplay, aplay, ffplay)');
}

/* ---- the model ---- */

/* seeded generator, mulberry32 */
const rng = seed => {
  let a = seed >>> 0;

  return () => {
    let t = (a = (a + 0x6d2b79f5) >>> 0);

    t = Math.imul(t ^ (t >>> 15), t | 1);
    t ^= t + Math.imul(t ^ (t >>> 7), t | 61);

    return ((t ^ (t >>> 14)) >>> 0) / 4294967296;
  };
};

/* the ids a step may produce: the event types and eos for the first token, then the range of the next parameter */
const allowedIds = (name, i, disable) => {
  if(i == 0) {
    const ids = Object.entries(eventId).filter(([n]) => !disable.has(n)).map(([, id]) => id);

    return [...ids, EOS];
  }

  const params = events[name];

  if(i > params.length) return [PAD];

  const p = params[i - 1];
  const ids = Array.from({ length: sizes[p] }, (_, k) => paramBase[p] + k);

  return p == 'channel' && disable.has('channels') ? ids.filter(id => !disable.get('channels').has(id - paramBase.channel)) : ids;
};

/* softmax over the logits, zero outside the allowed ids, top-p then top-k, then a draw (app_onnx.py sample_top_p_k) */
function sample(logits, allowed, temp, topP, topK, r) {
  let max = -Infinity;

  for(let i = 0; i < logits.length; i++) if(logits[i] > max) max = logits[i];

  let sum = 0;

  for(let i = 0; i < logits.length; i++) sum += Math.exp((logits[i] - max) / temp);

  const cand = allowed.map(id => [id, Math.exp((logits[id] - max) / temp) / sum]).sort((a, b) => b[1] - a[1]);
  let cum = 0;
  let total = 0;

  for(let k = 0; k < cand.length; k++) {
    cum += cand[k][1];

    if(cum - cand[k][1] > topP || k >= topK) cand[k][1] = 0;
    else total += cand[k][1];
  }

  let x = r() * total;

  for(const [id, p] of cand) if(p > 0 && (x -= p) < 0) return id;

  return cand[0][0];
}

/* the key/value cache of one session: names of the past inputs, empty tensors to start from */
function cacheInfo(session) {
  return session.inputs.filter(i => i.name.startsWith('past_key_values')).map(i => ({ name: i.name, present: i.name.replace('past_key_values', 'present'), heads: i.dims[1], dim: i.dims[3] }));
}

const empty = c => new Tensor('float32', new Float32Array(0), [1, c.heads, 0, c.dim]);

export class MidiModel {
  /* @param {string} basePath  model_base.onnx
   * @param {string} tokenPath  model_token.onnx
   * @param {object} [o]  o.threads: intra-op threads of both sessions */
  constructor(basePath, tokenPath, o = {}) {
    const so = o.threads ? { intraOpThreads: o.threads } : {};

    this.base = new Session(basePath, so);
    this.token = new Session(tokenPath, so);
    this.baseCache = cacheInfo(this.base);
    this.tokenCache = cacheInfo(this.token);
    this.hiddenSize = this.base.outputs.find(x => x.name == 'hidden')?.dims[2] ?? 1024;
  }

  /**
   * Continue a prompt, one event at a time.
   * @param {number[][]} prompt  rows of ROW tokens, bos first (promptRows, notesToRows)
   * @param {object} [o]
   * @param {number} [o.events]  stop when the sequence, prompt included, has this many rows, default 256
   * @param {number} [o.temp]  default 1
   * @param {number} [o.topP]  default 0.98
   * @param {number} [o.topK]  default 20
   * @param {number} [o.seed]  default 0
   * @param {boolean} [o.noPatchChange]  the model keeps the instruments of the prompt
   * @param {boolean} [o.noControlChange]
   * @param {number[]} [o.channels]  only these channels may play (default all)
   * @returns {Generator<number[]>}  the rows the model makes, one per step; ends at eos or the limit */
  *generate(prompt, o = {}) {
    const { events: max = 256, temp = 1, topP = 0.98, topK = 20, seed = 0 } = o;
    const r = rng(seed);
    const disable = new Map();

    if(o.noPatchChange) disable.set('patch_change', 1);
    if(o.noControlChange) disable.set('control_change', 1);
    if(o.channels) disable.set('channels', new Set(Array.from({ length: 16 }, (_, c) => c).filter(c => !o.channels.includes(c))));

    const rows = prompt.slice(-4096);
    let past = this.baseCache.map(empty);
    let done = 0;

    while(rows.length < max) {
      /* the base net reads the rows it has not seen yet */
      const fresh = rows.slice(done);
      const x = new BigInt64Array(fresh.length * ROW);

      fresh.forEach((row, i) => row.forEach((v, j) => (x[i * ROW + j] = BigInt(v))));

      const inputs = { x: new Tensor('int64', x, [1, fresh.length, ROW]) };

      this.baseCache.forEach((c, i) => (inputs[c.name] = past[i]));

      const out = this.base.run(inputs);

      past = this.baseCache.map(c => out[c.present]);

      /* last hidden vector */
      const h = out.hidden.data;
      const hidden = Float32Array.from(h.subarray(h.length - this.hiddenSize));
      let tpast = this.tokenCache.map(empty);
      let name = '';
      let seq = [];

      for(let i = 0; i < ROW; i++) {
        const allowed = allowedIds(name, i, disable);
        const ti = {
          hidden: new Tensor('float32', i == 0 ? hidden : new Float32Array(0), [1, i == 0 ? 1 : 0, this.hiddenSize]),
          x: i == 0 ? new Tensor('int64', new BigInt64Array(0), [1, 0]) : new Tensor('int64', BigInt64Array.of(BigInt(seq[i - 1])), [1, 1])
        };

        this.tokenCache.forEach((c, k) => (ti[c.name] = tpast[k]));

        const to = this.token.run(ti);

        tpast = this.tokenCache.map(c => to[c.present]);

        const y = to.y.data;
        const id = sample(y.subarray(y.length - VOCAB), allowed, temp, topP, topK, r);

        seq.push(id);

        if(i == 0) {
          if(id == EOS) break;

          name = idEvent[id];
        } else if(events[name].length == i) break;
      }

      if(seq[0] == EOS) return;

      while(seq.length < ROW) seq.push(PAD);

      done = rows.length;
      rows.push(seq);

      yield seq;
    }
  }
}

/* @param {string} dir  where `.download skytnt/midi-model-tv2o-medium` put the files, default models/skytnt--midi-model-tv2o-medium
 * @returns {{base: string, token: string}|null}  paths, null when a file is missing */
export function modelFiles(dir = 'models/skytnt--midi-model-tv2o-medium') {
  const base = path.join(dir, FILES[0]);
  const token = path.join(dir, FILES[1]);

  return fs.existsSync(base) && fs.existsSync(token) ? { base, token } : null;
}

/* @param {string} [dir]
 * @param {object} [o]  MidiModel options
 * @returns {MidiModel} */
export function openMidiModel(dir, o) {
  const f = modelFiles(dir);

  if(!f) throw new Error(`the model files are not in ${dir || 'models/skytnt--midi-model-tv2o-medium'}: .download ${REPO} ${FILES[0]} and ${FILES[1]}`);

  return new MidiModel(f.base, f.token, o);
}

/**
 * The whole job in one call: prompt (instruments or a .mid file), generate, write the .mid, render it.
 * @param {object} o
 * @param {string} [o.model]  directory of the downloaded model, default models/skytnt--midi-model-tv2o-medium
 * @param {MidiModel} [o.loaded]  an open model (the shell keeps one, loading takes a few seconds)
 * @param {string} [o.from]  a .mid file to continue; without it the model starts from the instruments
 * @param {number[]} [o.patches]  GM programs for channels 0, 1, 2, ... (9 is skipped, it is the drums)
 * @param {boolean} [o.drums]  add a drum kit on channel 9
 * @param {number} [o.bpm]  default 120 (a file keeps its own tempo)
 * @param {number} [o.events]  new events to make, default 256
 * @param {number} [o.temp]
 * @param {number} [o.topP]
 * @param {number} [o.topK]
 * @param {number} [o.seed]
 * @param {number} [o.threads]
 * @param {string} [o.out]  output path without extension, default out/midi-model/compose
 * @param {string} [o.soundfont]
 * @param {boolean} [o.render]  render the .wav with fluidsynth, default true
 * @param {(n: number, total: number, row: number[]) => void} [o.progress]  called after every event
 * @returns {{mid: string, wav: string|null, model: MidiModel, prompt: number, made: number, notes: number, beats: number, seconds: number}} */
export function compose(o = {}) {
  const steps = composeSteps(o);

  for(;;) {
    const s = steps.next();

    if(s.done) return s.value;
  }
}

/**
 * compose() as a generator: it yields { made, total, row } after every event and returns the result, so a caller
 * that must stay responsive (the playground server) can wait for its event loop between events. Same options.
 * @param {object} o  see compose
 * @returns {Generator<{made: number, total: number, row: number[]}, object>} */
export function* composeSteps(o = {}) {
  const model = o.loaded || openMidiModel(o.model, { threads: o.threads });
  const out = o.out || 'out/midi-model/compose';
  const n = o.events ?? 256;
  let prompt;
  let channels;

  if(o.from) {
    const m = readMidi(o.from);

    prompt = notesToRows(m.notes, m.patches, m.bpm || o.bpm || 120);
    channels = [...new Set(m.notes.map(x => x.channel))];
  } else {
    const patches = {};
    let c = 0;

    for(const p of o.patches || []) {
      patches[c] = p;
      c = c == 8 ? 10 : c + 1;
    }

    if(o.drums) patches[9] = 128;

    prompt = promptRows({ bpm: o.bpm || 120, patches });
    channels = Object.keys(patches).map(Number);
  }

  const gen = { temp: o.temp, topP: o.topP, topK: o.topK, seed: o.seed, events: prompt.length + n };

  if(channels.length) Object.assign(gen, { channels, noPatchChange: true });

  const rows = prompt.slice();
  const t0 = Date.now();
  let made = 0;

  for(const row of model.generate(prompt, gen)) {
    rows.push(row);
    made++;
    if(o.progress) o.progress(made, n, row);

    yield { made, total: n, row };
  }

  const score = detokenize(rows);
  const mid = `${out}.mid`;

  writeMidi(mid, score);

  const wav = o.render === false ? null : renderWav(mid, `${out}.wav`, { soundfont: o.soundfont, rate: o.rate });
  const notes = score.events.filter(e => e.name == 'note');
  const last = notes.reduce((a, e) => Math.max(a, e.t + e.dur), 0);

  return { mid, wav, model, prompt: prompt.length - 1, made, notes: notes.length, beats: last / 480, seconds: (Date.now() - t0) / 1000 };
}

const flagNames = new Set(['drums', 'no-render', 'play', 'fetch']);
const optionNames = new Set([...flagNames, 'patch', 'from', 'bpm', 'events', 'temp', 'top-p', 'top-k', 'seed', 'out', 'model', 'soundfont', 'threads']);

/**
 * The words of a command line (--patch 0,33 --drums --events 300 ...) as the options of compose(). Also gives
 * o.play and o.fetch. Throws on an unknown or incomplete option.
 * @param {string[]} words
 * @returns {object} */
export function parseComposeArgs(words) {
  const o = {};

  for(let i = 0; i < words.length; i++) {
    const k = words[i].replace(/^--/, '');
    const camel = k.replace(/-(\w)/g, (m, c) => c.toUpperCase());

    if(!words[i].startsWith('--') || !optionNames.has(k)) throw new Error(`unknown argument ${words[i]}`);

    if(flagNames.has(k)) o[camel] = true;
    else if(i + 1 < words.length) o[camel] = words[++i];
    else throw new Error(`${words[i]} needs a value`);
  }

  if(o.noRender) o.render = false;
  if(o.patch !== undefined) o.patches = String(o.patch).split(',').map(Number);
  if(!o.from && !o.patches && !o.drums) o.patches = [0];

  for(const k of ['bpm', 'events', 'temp', 'topP', 'topK', 'seed', 'threads']) if(o[k] !== undefined) o[k] = +o[k];

  return o;
}
