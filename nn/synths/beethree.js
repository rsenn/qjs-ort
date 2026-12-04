/*
 * beethree.js - the offline STK BeeThree organ of the inverse synth model.
 *
 * render(values, midi, spec) -> Float32Array, deterministic: the same
 * values and note always give the same samples. values are in real units
 * (see beethree.json, denormalised by params.js). The gate of the spec's
 * protocol is the key down time, the rest of the duration is the tail.
 *
 * Needs the qjs 'stk' module with setAdsr() and setFeedback() on the FM
 * instruments (qjs-sound after 2026-12-04): on qjsm with stk.so, in a page with
 * the wasm build behind an import map ('stk' is web/stk-wasm.mjs). The raw
 * waves come from STK_RAWWAVES, or the qjs-sound checkout or an installed STK
 * next to it on qjsm, and are embedded in the wasm build in a page.
 */
import { Stk, BeeThree } from 'stk';

/* qjsm has 'std'; a page has none and gets the raw waves from the wasm build (see web/stk-wasm.mjs) */
const std = await import('std').catch(() => null);

const mtof = m => 440 * Math.pow(2, (m - 69) / 12);

/* the instrument's own ratios and envelopes (BeeThree.cpp), the spec's cents and envelope values replace them */
const RATIOS = [0.999, 1.997, 3.006, 6.009];
const ADSR = [
  [0.005, 0.003, 1.0, 0.01],
  [0.005, 0.003, 1.0, 0.01]
];

let rawwaves = null;

/* the directory with sinewave.raw and fwavblnk.raw, found once */
function findRawwaves() {
  if(rawwaves) return rawwaves;

  if(!std) return (rawwaves = globalThis.STK_RAWWAVES ?? '/third_party/stk/rawwaves/');

  const home = std.getenv('HOME') ?? '';
  const dirs = [std.getenv('STK_RAWWAVES'), `${home}/Sources/quickjs/qjs-sound/third_party/stk/rawwaves/`, '/usr/local/share/stk/rawwaves/', '/usr/share/stk/rawwaves/'];

  for(const d of dirs) {
    if(!d) continue;

    const dir = d.endsWith('/') ? d : d + '/';
    const f = std.open(dir + 'sinewave.raw', 'rb');

    if(f) {
      f.close();
      return (rawwaves = dir);
    }
  }

  throw new Error('beethree: no STK rawwaves directory, set STK_RAWWAVES');
}

export function render(v, midi, spec) {
  const sr = spec.sampleRate, p = spec.protocol;
  const N = Math.round(p.duration * sr), gate = Math.round(p.gate * sr);

  Stk.setRawwavePath(findRawwaves());
  Stk.setSampleRate(sr);

  const b = new BeeThree();

  b.setFrequency(mtof(midi));

  for(let i = 0; i < 4; i++) {
    b.setRatio(i, RATIOS[i] * Math.pow(2, v[`op${i + 1}Cents`] / 1200));
    b.setGain(i, v[`op${i + 1}Gain`]);
  }

  b.setAdsr(0, ...ADSR[0]);
  b.setAdsr(1, ...ADSR[1]);
  b.setAdsr(2, v.op3Attack, v.op3Decay, v.op3Sustain, v.op3Release);
  b.setAdsr(3, v.op4Attack, v.op4Decay, v.op4Sustain, v.op4Release);
  b.setFeedback(v.feedback);
  b.setModulationDepth(v.vibDepth);
  b.setModulationSpeed(v.vibSpeed);

  /* keyOn after the gains: noteOn would overwrite them from the amplitude */
  b.keyOn();

  const out = new Float32Array(N);

  for(let i = 0; i < N; i++) {
    if(i == gate) b.keyOff();

    const x = b.tick();

    if(!Number.isFinite(x)) throw new Error('beethree: non-finite sample');

    out[i] = x;
  }

  return out;
}
