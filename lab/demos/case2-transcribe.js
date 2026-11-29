/*
 * case2-transcribe.js - Case 2 (notes from aubio data) as a demo: aubio's own `notes` object, the baseline the
 * frame tagger of doc/AM-DNN-CASES.md has to beat.
 *
 *   qjsm lab/demos/case2-transcribe.js [FILE.wav] [--seed N] [--noise DB] [--detune CENTS]
 *
 * Without a file it makes its own ground truth: a random melody (a C major walk with repeated notes and rests) is
 * rendered, detuned and mixed with noise, so the right answer is known. With a file it only transcribes and writes
 * the notes. Prints the notes found, then note F1 (onset 50 ms, pitch 50 cents) when there is a truth, raw and with aubio's constant lag removed. White noise at -40 dB already makes aubio drop most notes (`--noise -40`), and writes
 * out/demo/case2-notes.mid (plus case2-source.wav/.mid for the synthetic case).
 */
import { AubioNotes } from 'aubio';
import { loadMono } from '../audio.js';
import { options, noteName, writeMidi, renderNotes, save, noteF1, outDir } from './common.js';
import { rng } from '../../nn/synths/params.js';

const o = options({ seed: 3, noise: -60, detune: 12 });
const file = o._[0];
const sr = 22050;
const hop = 256;
let audio;
let truth = null;

if(file) {
  audio = loadMono(file, sr).data;
} else {
  const r = rng(o.seed);
  const scale = [60, 62, 64, 65, 67, 69, 71, 72];
  let t = 0.2;
  let i = 3;

  truth = [];
  while(t < 7) {
    const d = [0.25, 0.25, 0.5, 0.5, 1][Math.floor(r() * 5)];

    i = Math.max(0, Math.min(scale.length - 1, i + Math.floor(r() * 5) - 2));
    truth.push({ start: t, end: t + d * 0.9, pitch: scale[i] - (r() < 0.3 ? 12 : 0), vel: 80 + Math.floor(r() * 40) });
    t += d;
  }

  audio = renderNotes(truth, sr, { detuneCents: o.detune });

  const amp = Math.pow(10, o.noise / 20);

  for(let k = 0; k < audio.length; k++) audio[k] += amp * (r() * 2 - 1);

  save('case2-source.wav', audio, sr);
  writeMidi(outDir + 'case2-source.mid', truth);
}

/* aubio notes: [new note, velocity, note-off of the previous] per hop */
const an = new AubioNotes('default', 1024, hop, sr);
const found = [];
let open = null;

for(let p = 0; p + hop <= audio.length; p += hop) {
  const [on, vel, off] = an.process(audio.subarray(p, p + hop));
  const t = p / sr;

  if(off > 0 && open) {
    open.end = t;
    found.push(open);
    open = null;
  }

  if(on > 0) {
    if(open) {
      open.end = t;
      found.push(open);
    }
    open = { start: t, end: t, pitch: on, vel };
  }
}
if(open) {
  open.end = audio.length / sr;
  found.push(open);
}

const clean = found.filter(n => n.end - n.start >= 0.04);

writeMidi(outDir + 'case2-notes.mid', clean.map(n => ({ ...n, pitch: Math.round(n.pitch), vel: Math.max(1, Math.min(127, Math.round(n.vel))) })));

console.log(`Case 2 demo: aubio notes baseline on ${file || `a synthetic melody (seed ${o.seed}, noise ${o.noise} dB, detune ${o.detune} cents)`}`);
console.log(`found ${clean.length} notes (${found.length - clean.length} shorter than 40 ms dropped)`);
console.log(clean.slice(0, 24).map(n => `${n.start.toFixed(2)}s ${noteName(Math.round(n.pitch))}`).join('  ') + (clean.length > 24 ? '  ...' : ''));

if(truth) {
  const s = noteF1(truth, clean);
  /* aubio reports an onset about a hop-and-a-bit late: the median offset to the nearest note within 0.3 s */
  const offs = truth.map(t => clean.map(n => n.start - t.start).filter(d => Math.abs(d) < 0.3).sort((a, b) => Math.abs(a) - Math.abs(b))[0]).filter(d => d !== undefined).sort((a, b) => a - b);
  const lag = offs.length ? offs[offs.length >> 1] : 0;
  const sl = noteF1(truth, clean.map(n => ({ ...n, start: n.start - lag })));
  const onset = (() => {
    let hit = 0;

    for(const t of truth) if(clean.some(n => Math.abs(n.start - t.start) <= 0.05)) hit++;

    return hit / truth.length;
  })();

  console.log('');
  console.log(`truth ${truth.length} notes: matched ${s.hit}, precision ${s.p.toFixed(2)}, recall ${s.r.toFixed(2)}, note F1 ${s.f.toFixed(2)}`);
  console.log(`aubio's onsets come ${(lag * 1000).toFixed(0)} ms late; with that removed: matched ${sl.hit}, F1 ${sl.f.toFixed(2)} (a frame tagger sees both sides of a note and has no such lag)`);
  console.log(`onset recall, raw, pitch ignored ${onset.toFixed(2)}`);
  console.log('a model has to clear this F1; the tagger of Case 2a is not trained yet');
}
console.log('wrote out/demo/case2-notes.mid' + (truth ? ', out/demo/case2-source.wav, out/demo/case2-source.mid' : ''));
if(truth) console.log('truth    ' + truth.map(n => `${n.start.toFixed(2)}s ${noteName(n.pitch)}`).join('  '));
