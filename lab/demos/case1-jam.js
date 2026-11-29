/*
 * case1-jam.js - Case 1 (compose / jam / improvise) as a demo: the baseline of doc/AM-DNN-CASES.md, a bigram model.
 *
 *   qjsm lab/demos/case1-jam.js [--seed N] [--bars N] [--temp T] [--bpm N]
 *
 * Trains a bigram over (interval, duration) tokens on four public-domain tunes, is primed with the first bar of
 * "the played part", continues it for --bars bars in C major, and writes out/demo/case1-jam.mid and .wav. The
 * numbers are the ones Case 1 wants for any model: notes in key, range, repetition, overlap with the training
 * set. The GRU of Case 1 has to beat this; it is not trained yet, so this is what a jam partner is today.
 */
import { options, noteName, writeMidi, renderNotes, save, outDir } from './common.js';
import { rng } from '../../nn/synths/params.js';

const o = options({ seed: 7, bars: 8, temp: 0.9, bpm: 100 });
const r = rng(o.seed);

/* (pitch, sixteenths) in C major, 4/4: bars of 16 */
const tunes = {
  'Ode to Joy': '64:4 64:4 65:4 67:4 67:4 65:4 64:4 62:4 60:4 60:4 62:4 64:4 64:6 62:2 62:8 64:4 64:4 65:4 67:4 67:4 65:4 64:4 62:4 60:4 60:4 62:4 64:4 62:6 60:2 60:8',
  'Frere Jacques': '60:4 62:4 64:4 60:4 60:4 62:4 64:4 60:4 64:4 65:4 67:8 64:4 65:4 67:8 67:2 69:2 67:2 65:2 64:4 60:4 67:2 69:2 67:2 65:2 64:4 60:4 60:4 55:4 60:8',
  'Twinkle': '60:4 60:4 67:4 67:4 69:4 69:4 67:8 65:4 65:4 64:4 64:4 62:4 62:4 60:8 67:4 67:4 65:4 65:4 64:4 64:4 62:8 67:4 67:4 65:4 65:4 64:4 64:4 62:8',
  'Au clair de la lune': '60:4 60:4 60:4 62:4 64:8 62:8 60:4 64:4 62:4 62:4 60:16 60:4 60:4 60:4 62:4 64:8 62:8 60:4 64:4 62:4 62:4 60:16'
};

const parse = s => s.split(' ').map(t => t.split(':').map(Number));
const corpus = Object.values(tunes).map(parse);

/* tokens: interval to the previous note (clamped +-7) and the length class */
const lens = [2, 4, 6, 8, 16];
const nearest = d => lens.reduce((b, x) => (Math.abs(x - d) < Math.abs(b - d) ? x : b));
const tok = (iv, d) => `${Math.max(-7, Math.min(7, iv))}/${nearest(d)}`;

const table = new Map();
const trainTokens = [];

for(const tune of corpus) {
  let prev = null;

  for(let i = 1; i < tune.length; i++) {
    const t = tok(tune[i][0] - tune[i - 1][0], tune[i][1]);

    trainTokens.push(t);
    if(prev) {
      if(!table.has(prev)) table.set(prev, new Map());
      table.get(prev).set(t, (table.get(prev).get(t) || 0) + 1);
    }
    prev = t;
  }
}

/* the played part: bar one of Ode to Joy; the model continues it */
const bar = 16;
const played = [];
let pos = 0;

for(const [p, d] of corpus[0]) {
  if(pos >= bar) break;
  played.push({ pitch: p, d });
  pos += d;
}

const inKey = p => [0, 2, 4, 5, 7, 9, 11].includes(p % 12);
const notes = played.slice();
let prevTok = tok(notes[notes.length - 1].pitch - notes[notes.length - 2].pitch, notes[notes.length - 1].d);
let steps = pos;

while(steps < (o.bars + 1) * bar) {
  const row = table.get(prevTok) || table.get(table.keys().next().value);
  const last = notes[notes.length - 1].pitch;
  const cand = [];
  let sum = 0;

  for(const [t, c] of row) {
    const [iv, d] = t.split('/').map(Number);
    const p = last + iv;

    /* masks of Case 1: stay in the key and in a singable range, no overshooting the bar line */
    if(!inKey(p) || p < 55 || p > 79) continue;

    const w = Math.pow(c, 1 / o.temp);

    cand.push([t, p, d, w]);
    sum += w;
  }

  if(!cand.length) {
    prevTok = trainTokens[Math.floor(r() * trainTokens.length)];
    continue;
  }

  let x = r() * sum;
  let pick = cand[cand.length - 1];

  for(const c of cand) if((x -= c[3]) < 0) { pick = c; break; }

  notes.push({ pitch: pick[1], d: pick[2] });
  prevTok = pick[0];
  steps += pick[2];
}

/* seconds: a sixteenth is a quarter of a beat */
const sec = (60 / o.bpm) / 4;
let t = 0;
const timed = notes.map(n => {
  const x = { start: t * sec, end: (t + n.d) * sec * 0.95, pitch: n.pitch, vel: 90 };

  t += n.d;

  return x;
});

writeMidi(outDir + 'case1-jam.mid', timed, o.bpm);
save('case1-jam.wav', renderNotes(timed, 22050), 22050);

console.log(`Case 1 demo: bigram jam baseline, seed ${o.seed}, ${o.bars} bars at ${o.bpm} bpm`);
console.log(`played   ${notes.slice(0, played.length).map(n => noteName(n.pitch)).join(' ')}`);
console.log(`answer   ${notes.slice(played.length).map(n => noteName(n.pitch)).join(' ')}`);

/* the checks of Case 1 */
const gen = notes.slice(played.length);
const pitches = gen.map(n => n.pitch);
const grams = (a, n) => new Set(a.slice(n - 1).map((_, i) => a.slice(i, i + n).join(',')));
const trainPitches = corpus.flatMap(s => s.map(n => n[0]));
const g4 = grams(pitches, 4);
const t4 = grams(trainPitches, 4);
let copied = 0;

for(const g of g4) if(t4.has(g)) copied++;

console.log('');
console.log(`notes in key        ${((100 * pitches.filter(inKey).length) / pitches.length).toFixed(0)} %`);
console.log(`range               ${noteName(Math.min(...pitches))} to ${noteName(Math.max(...pitches))}`);
console.log(`distinct 4-grams    ${((100 * g4.size) / Math.max(1, pitches.length - 3)).toFixed(0)} % of positions (low = repetitive)`);
console.log(`copied from corpus  ${((100 * copied) / g4.size).toFixed(0)} % of the 4-grams (high = memorised)`);
console.log(`wrote out/demo/case1-jam.mid and out/demo/case1-jam.wav`);
