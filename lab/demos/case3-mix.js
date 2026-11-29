/*
 * case3-mix.js - Case 3 (mix analysis with advice) as a demo: the measurement layer 3a plus the fixed-threshold
 * rules that are the baseline of doc/AM-DNN-CASES.md. No model.
 *
 *   qjsm lab/demos/case3-mix.js [FILE.wav] [--seed N] [--fault mud|phase|squash|harsh|none]
 *
 * Without a file it builds a 12 s stereo "mix" (bass, chords, noise hats), keeps a clean copy as the reference and
 * injects a fault between 4 s and 8 s: mud (+8 dB bell at 320 Hz), harsh (+8 dB at 3.2 kHz), phase (right channel
 * inverted below about 150 Hz), squash (hard clipping). Then it measures per-second octave-band levels (against the
 * reference), stereo correlation per band, crest factor and clipping, and prints advice with time range, band and
 * confidence. With a file the reference is the file's own long-term average, so only departures inside the track show.
 */
import { loadMono } from '../audio.js';
import { options } from './common.js';
import { rng } from '../../nn/synths/params.js';
import { fft } from '../../nn/features.js';
import { SndFile, SFM_READ } from 'sndfile';

const o = options({ seed: 5, fault: 'mud' });
const sr = 22050;
const bands = [63, 125, 250, 500, 1000, 2000, 4000, 8000];

/* ---- synthetic mix ---- */
function biquad(type, f, q, gainDb) {
  const A = Math.pow(10, gainDb / 40), w = (2 * Math.PI * f) / sr, al = Math.sin(w) / (2 * q), c = Math.cos(w);
  let b0, b1, b2, a0, a1, a2;

  if(type == 'peak') [b0, b1, b2, a0, a1, a2] = [1 + al * A, -2 * c, 1 - al * A, 1 + al / A, -2 * c, 1 - al / A];
  else[b0, b1, b2, a0, a1, a2] = [(1 - c) / 2, 1 - c, (1 - c) / 2, 1 + al, -2 * c, 1 - al];

  return x => {
    const y = new Float32Array(x.length);
    let x1 = 0, x2 = 0, y1 = 0, y2 = 0;

    for(let i = 0; i < x.length; i++) {
      const v = (b0 * x[i] + b1 * x1 + b2 * x2 - a1 * y1 - a2 * y2) / a0;

      x2 = x1; x1 = x[i]; y2 = y1; y1 = v; y[i] = v;
    }

    return y;
  };
}

function makeMix(seed) {
  const r = rng(seed), N = 12 * sr, L = new Float32Array(N), R = new Float32Array(N);
  const bass = [45, 45, 48, 43], chord = [[57, 60, 64], [57, 60, 64], [55, 59, 62], [55, 59, 62]];

  for(let beat = 0; beat < 24; beat++) {
    const a = Math.round(beat * 0.5 * sr), len = Math.round(0.48 * sr), bi = (beat >> 2) % 4;

    for(let i = 0; i < len && a + i < N; i++) {
      const t = i / sr, e = Math.exp(-3 * t), fb = 440 * Math.pow(2, (bass[bi] - 69) / 12);
      let s = 0.45 * e * Math.sin(2 * Math.PI * fb * t) + 0.12 * e * Math.sin(4 * Math.PI * fb * t);

      for(const n of chord[bi]) {
        const f = 440 * Math.pow(2, (n - 69) / 12);

        for(let h = 1; h <= 5; h++) s += (0.05 / h) * Math.sin(2 * Math.PI * f * h * t + n) * Math.exp(-2 * t);
      }

      const hat = (r() * 2 - 1) * 0.06 * Math.exp(-40 * t);

      L[a + i] += s + hat;
      R[a + i] += s * 0.95 + hat * 0.8;
    }
  }

  return [L, R];
}

function inject(L, R, fault) {
  const a = 4 * sr, b = 8 * sr, mixIn = (x, y) => { const z = Float32Array.from(x); for(let i = a; i < b; i++) z[i] = y[i]; return z; };

  if(fault == 'mud') return [mixIn(L, biquad('peak', 320, 1, 8)(L)), mixIn(R, biquad('peak', 320, 1, 8)(R))];
  if(fault == 'harsh') return [mixIn(L, biquad('peak', 3200, 1, 8)(L)), mixIn(R, biquad('peak', 3200, 1, 8)(R))];
  if(fault == 'phase') {
    const lp = biquad('lp', 250, 0.707, 0)(R), inv = Float32Array.from(R);

    for(let i = a; i < b; i++) inv[i] = R[i] - 2 * lp[i];

    return [L, inv];
  }
  if(fault == 'squash') {
    const g = x => { const z = Float32Array.from(x); for(let i = a; i < b; i++) z[i] = Math.max(-0.25, Math.min(0.25, x[i] * 6)); return z; };

    return [g(L), g(R)];
  }

  return [L, R];
}

/* ---- measurement: per second, per octave band ---- */
const N = 4096, hann = Float64Array.from({ length: N }, (_, i) => 0.5 - 0.5 * Math.cos((2 * Math.PI * i) / (N - 1)));

function measure(L, R) {
  const secs = Math.floor(L.length / sr), out = [];

  for(let s = 0; s < secs; s++) {
    const lev = new Float64Array(bands.length), cross = new Float64Array(bands.length), pl = new Float64Array(bands.length), pr = new Float64Array(bands.length);
    let peak = 0, sq = 0, clip = 0;

    for(let i = s * sr; i < (s + 1) * sr; i++) {
      const m = Math.max(Math.abs(L[i]), Math.abs(R[i]));

      peak = Math.max(peak, m);
      sq += (L[i] * L[i] + R[i] * R[i]) / 2;
      if(m >= 0.999) clip++;
    }

    for(let o = s * sr; o + N <= (s + 1) * sr; o += N / 2) {
      const lr = new Float64Array(N), li = new Float64Array(N), rr = new Float64Array(N), ri = new Float64Array(N);

      for(let i = 0; i < N; i++) { lr[i] = L[o + i] * hann[i]; rr[i] = R[o + i] * hann[i]; }
      fft(lr, li);
      fft(rr, ri);

      for(let k = 1; k < N / 2; k++) {
        const f = (k * sr) / N, b = bands.findIndex(c => f >= c / Math.SQRT2 && f < c * Math.SQRT2);

        if(b < 0) continue;
        pl[b] += lr[k] * lr[k] + li[k] * li[k];
        pr[b] += rr[k] * rr[k] + ri[k] * ri[k];
        cross[b] += lr[k] * rr[k] + li[k] * ri[k];
      }
    }

    const rms = Math.sqrt(sq / sr);

    out.push({
      level: Array.from(pl, (v, b) => 10 * Math.log10((v + pr[b]) / 2 + 1e-12)),
      corr: Array.from(cross, (v, b) => v / Math.sqrt(pl[b] * pr[b] + 1e-20)),
      crest: 20 * Math.log10((peak + 1e-9) / (rms + 1e-9)),
      clip,
      rmsDb: 20 * Math.log10(rms + 1e-9)
    });
  }

  return out;
}

/* ---- input ---- */
let L, R, ref, what;

if(o._[0]) {
  const f = new SndFile(o._[0], SFM_READ), { channels, samplerate, frames } = f, raw = new Float32Array(frames * channels);

  f.read(raw, frames);
  f.close();
  L = new Float32Array(frames);
  R = new Float32Array(frames);
  for(let i = 0; i < frames; i++) { L[i] = raw[i * channels]; R[i] = raw[i * channels + (channels > 1 ? 1 : 0)]; }
  if(samplerate != sr) {
    const rs = (x) => loadMono(o._[0], sr).data;
    L = rs(); R = L;
    console.log(`(file resampled to mono at ${sr} Hz: stereo checks are off)`);
  }
  what = o._[0];
} else {
  const [cl, cr] = makeMix(o.seed);

  ref = measure(cl, cr);
  [L, R] = inject(cl, cr, o.fault);
  what = `a synthetic mix (seed ${o.seed}), fault "${o.fault}" between 4 s and 8 s`;
}

const m = measure(L, R);

if(!ref) ref = [{ level: bands.map((_, b) => m.reduce((a, x) => a + x.level[b], 0) / m.length) }];

const refLevel = b => (ref.length == 1 ? ref[0].level[b] : ref[Math.min(ref.length - 1, m.indexOf(cur))]?.level[b]);
let cur;

/* ---- the baseline rules ---- */
const flags = [];

m.forEach((x, s) => {
  cur = x;

  bands.forEach((c, b) => {
    const dev = x.level[b] - refLevel(b);

    if(dev > 4) flags.push({ s, kind: c < 500 ? 'mud' : 'harsh', band: c, dev, text: `${c} Hz band ${dev.toFixed(1)} dB over the reference: cut about ${Math.min(6, Math.round(dev * 0.7))} dB around ${c} Hz` });
    else if(dev < -6 && c < 500) flags.push({ s, kind: 'thin', band: c, dev, text: `${c} Hz band ${(-dev).toFixed(1)} dB under the reference: thin` });

    if(c <= 125 && x.corr[b] < -0.2) flags.push({ s, kind: 'phase', band: c, dev: x.corr[b], text: `L/R correlation ${x.corr[b].toFixed(2)} at ${c} Hz: check phase / polarity` });
  });

  if(x.clip > 0) flags.push({ s, kind: 'clipped', band: 0, dev: x.clip, text: `${x.clip} clipped samples` });
  if(x.crest < 6) flags.push({ s, kind: 'squashed', band: 0, dev: x.crest, text: `crest factor ${x.crest.toFixed(1)} dB: over-compressed` });
});

/* merge consecutive seconds of the same kind and band */
const merged = [];

for(const f of flags) {
  const last = merged.find(g => g.kind == f.kind && g.band == f.band && g.e == f.s - 1);

  if(last) { last.e = f.s; last.devs.push(f.dev); last.text = f.text; } else merged.push({ ...f, e: f.s, devs: [f.dev] });
}

merged.sort((a, b) => b.e - b.s - (a.e - a.s) || b.devs.length - a.devs.length);

console.log(`Case 3 demo: measurement layer and threshold rules on ${what}`);
console.log('');
console.log('sec   crest  rms dB  ' + bands.map(b => String(b).padStart(6)).join(''));

m.forEach((x, s) => console.log(`${String(s).padStart(3)}   ${x.crest.toFixed(1).padStart(5)}  ${x.rmsDb.toFixed(1).padStart(6)}  ` + x.level.map((v, b) => (v - (ref.length == 1 ? ref[0].level[b] : ref[s].level[b])).toFixed(1).padStart(6)).join('')));
console.log('(band columns: dB against the reference)');
console.log('');

if(!merged.length) console.log('advice: nothing to report');
else {
  console.log('advice:');
  for(const g of merged.slice(0, 8)) console.log(`  ${String(g.s).padStart(2)}-${g.e + 1} s  ${g.text}${g.e > g.s ? ` (${g.e - g.s + 1} s)` : ''}`);
}

console.log('');
console.log('the baseline is fixed thresholds on these numbers; the judgement model of Case 3b has to lower the false alarms');
