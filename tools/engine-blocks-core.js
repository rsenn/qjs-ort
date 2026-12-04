/*
 * engine-blocks-core.js - the building blocks of the glassloom organ (app/synth/keys.js), one per case, rendered
 * through an OfflineAudioContext and measured, so labsound (qjsm) and the browser (Chrome) can be compared block
 * by block. Shared by tools/engine-blocks.js (qjsm) and tools/engine-blocks.mjs (Chrome, compares both).
 *
 *   const rows = await runBlocks(OfflineAudioContext, hz = 440);   // [{ name, peak, head, tail, bands: [dB], harm: [dB] }]
 *
 * The test tone is 440 Hz by default (hz) at 22050 Hz, 0.8 s. head = rms dB of 0.02..0.15 s, tail = rms dB of 0.5..0.8 s, bands =
 * energy dB re the fundamental in 0-1, 1-3, 3-6, 6-11 kHz, harm = level dB of harmonics 1..6.
 */
export const SR = 22050, DUR = 0.8;

/* the test tone in Hz, set by runBlocks(Offline, hz) */
let F0 = 440;

const N = Math.round(DUR * SR);

/* the organ's own curve and settings */
const curve = new Float32Array(2048);

for(let i = 0; i < 2048; i++) curve[i] = Math.tanh(2.5 * (i / 1023.5 - 1) + 0.3) - Math.tanh(0.3);

/* name -> function(ctx, out) that builds the graph into `out` (a gain connected to the destination) */
const cases = {
  /* a plain sine, 0.5 gain */
  sine: (c, o) => {
    const s = c.createOscillator(), g = c.createGain();
    s.frequency.value = F0;
    g.gain.value = 0.5;
    s.connect(g);
    g.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the amp envelope of the voice: attack ramp, hold, setTargetAtTime release (tail after the gate) */
  envelope: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), t = 0, dur = 0.15, att = 0.004, rel = 0.03;
    s.frequency.value = F0;
    g.gain.setValueAtTime(0, t);
    g.gain.linearRampToValueAtTime(0.5, t + att);
    g.gain.setValueAtTime(0.5, t + dur);
    g.gain.setTargetAtTime(0, t + dur, rel);
    s.connect(g);
    g.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the click: a sine whose gain decays by setTargetAtTime from the start */
  click: (c, o) => {
    const s = c.createOscillator(), g = c.createGain();
    s.frequency.value = F0;
    g.gain.setValueAtTime(0.5, 0);
    g.gain.setTargetAtTime(0, 0, 0.025);
    s.connect(g);
    g.connect(o);
    s.start(0);
    s.stop(0.2);
  },
  /* the waveshaper of the voice, oversample 2x, fed by a gain of 0.5 */
  shaper2x: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), w = c.createWaveShaper();
    s.frequency.value = F0;
    g.gain.value = 0.5;
    w.curve = curve;
    w.oversample = '2x';
    s.connect(g);
    g.connect(w);
    w.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the same, no oversampling */
  shaper1x: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), w = c.createWaveShaper();
    s.frequency.value = F0;
    g.gain.value = 0.5;
    w.curve = curve;
    w.oversample = 'none';
    s.connect(g);
    g.connect(w);
    w.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the organ's open band-pass (2500 Hz, Q 0.5) and low-pass (5000 Hz) on a 440 Hz sawtooth (many harmonics) */
  filters: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), bp = c.createBiquadFilter(), lp = c.createBiquadFilter();
    s.type = 'sawtooth';
    s.frequency.value = F0;
    g.gain.value = 0.3;
    bp.type = 'bandpass';
    bp.frequency.value = 2500;
    bp.Q.value = 0.5;
    lp.type = 'lowpass';
    lp.frequency.value = 5000;
    s.connect(g);
    g.connect(bp);
    bp.connect(lp);
    lp.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* a bare sawtooth and a square: is the oscillator band-limited? */
  sawtooth: (c, o) => {
    const s = c.createOscillator(), g = c.createGain();
    s.type = 'sawtooth';
    s.frequency.value = 1760;
    g.gain.value = 0.3;
    s.connect(g);
    g.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the Leslie: a 6.4 Hz oscillator through a gain of 9 into the detune of the tone */
  vibrato: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), v = c.createOscillator(), l = c.createGain();
    s.frequency.value = F0;
    g.gain.value = 0.5;
    v.frequency.value = 6.4;
    l.gain.value = 9;
    v.connect(l);
    l.connect(s.detune);
    s.connect(g);
    g.connect(o);
    v.start(0);
    s.start(0);
    s.stop(0.8);
  },
  /* the shaper fed silence (gain 0): the curve at 0 is not exactly 0 between two curve points, so a DC offset shows as tail */
  shaperSilence: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), w = c.createWaveShaper();
    s.frequency.value = F0;
    g.gain.value = 0;
    w.curve = curve;
    w.oversample = '2x';
    s.connect(g);
    g.connect(w);
    w.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* the voice chain: enveloped tone, band-pass, pre gain, shaper 2x, low-pass; the tail after the gate (0.15 s) */
  chain: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), bp = c.createBiquadFilter(), pre = c.createGain(), w = c.createWaveShaper(), lp = c.createBiquadFilter();
    s.frequency.value = F0;
    g.gain.setValueAtTime(0, 0);
    g.gain.linearRampToValueAtTime(0.5, 0.004);
    g.gain.setValueAtTime(0.5, 0.15);
    g.gain.setTargetAtTime(0, 0.15, 0.03);
    bp.type = 'bandpass';
    bp.frequency.value = 2500;
    bp.Q.value = 0.5;
    pre.gain.value = 2;
    w.curve = curve;
    w.oversample = '2x';
    lp.type = 'lowpass';
    lp.frequency.value = 5000;
    s.connect(g);
    g.connect(bp);
    bp.connect(pre);
    pre.connect(w);
    w.connect(lp);
    lp.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* a tone through nothing but a bandpass 2500 Q 0.5 after the envelope: tail of the filter alone */
  bandpassTail: (c, o) => {
    const s = c.createOscillator(), g = c.createGain(), bp = c.createBiquadFilter();
    s.frequency.value = F0;
    g.gain.setValueAtTime(0.5, 0);
    g.gain.setValueAtTime(0.5, 0.15);
    g.gain.setTargetAtTime(0, 0.15, 0.03);
    bp.type = 'bandpass';
    bp.frequency.value = 2500;
    bp.Q.value = 0.5;
    s.connect(g);
    g.connect(bp);
    bp.connect(o);
    s.start(0);
    s.stop(0.8);
  },
  /* a tone stopped by stop() at 0.15 s with no gain release: is there a click or a tail? */
  stopped: (c, o) => {
    const s = c.createOscillator(), g = c.createGain();
    s.frequency.value = F0;
    g.gain.value = 0.5;
    s.connect(g);
    g.connect(o);
    s.start(0);
    s.stop(0.15);
  }
};

function fft(re, im) {
  const n = re.length;

  for(let i = 1, j = 0; i < n; i++) {
    let bit = n >> 1;

    for(; j & bit; bit >>= 1) j ^= bit;

    j ^= bit;

    if(i < j) {
      [re[i], re[j]] = [re[j], re[i]];
      [im[i], im[j]] = [im[j], im[i]];
    }
  }

  for(let len = 2; len <= n; len <<= 1) {
    const a = (-2 * Math.PI) / len, wr = Math.cos(a), wi = Math.sin(a);

    for(let i = 0; i < n; i += len) {
      let cr = 1, ci = 0;

      for(let k = 0; k < len / 2; k++) {
        const u = i + k, v = i + k + len / 2, xr = re[v] * cr - im[v] * ci, xi = re[v] * ci + im[v] * cr;

        re[v] = re[u] - xr;
        im[v] = im[u] - xi;
        re[u] += xr;
        im[u] += xi;
        [cr, ci] = [cr * wr - ci * wi, cr * wi + ci * wr];
      }
    }
  }
}

const db = x => 10 * Math.log10(x + 1e-20);
const rms = (d, a, b) => {
  let s = 0;

  for(let i = a; i < b; i++) s += d[i] * d[i];

  return db(s / Math.max(1, b - a));
};

export function analyse(name, d) {
  const M = 4096, re = new Float64Array(M), im = new Float64Array(M), a = Math.round(0.02 * SR);

  for(let i = 0; i < M; i++) re[i] = (d[a + i] ?? 0) * (0.5 - 0.5 * Math.cos((2 * Math.PI * i) / M));

  fft(re, im);

  const pw = k => re[k] * re[k] + im[k] * im[k], bin = f => Math.round((f * M) / SR);
  const band = (lo, hi) => {
    let s = 0;

    for(let k = bin(lo); k < bin(hi); k++) s += pw(k);

    return s;
  };
  const ref = band(F0 * 0.8, F0 * 1.2) + 1e-20;
  const harm = [1, 2, 3, 4, 5, 6].map(h => db(band(F0 * h * 0.97, F0 * h * 1.03) / ref));
  let peak = 0;

  for(const x of d) peak = Math.max(peak, Math.abs(x));

  return {
    name,
    peak: +peak.toFixed(4),
    head: +rms(d, a, Math.round(0.15 * SR)).toFixed(1),
    tail: +rms(d, Math.round(0.5 * SR), N).toFixed(1),
    bands: [[0, 1000], [1000, 3000], [3000, 6000], [6000, 11000]].map(([l, h]) => +db(band(l, h) / ref).toFixed(1)),
    harm: harm.map(x => +x.toFixed(1))
  };
}

export async function runBlocks(Offline, hz = 440) {
  const rows = [];

  F0 = hz;

  for(const [name, build] of Object.entries(cases)) {
    const ctx = new Offline(1, N, SR), out = ctx.createGain();

    out.connect(ctx.destination);
    build(ctx, out);
    rows.push(analyse(name, Float32Array.from((await ctx.startRendering()).getChannelData(0))));
  }

  return rows;
}
