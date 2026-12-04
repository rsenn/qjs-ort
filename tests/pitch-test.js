// pitch-test.js - the pure-JS pitch estimator on sines, a sawtooth, a silent frame and noise
import { estimateMidi } from '../nn/pitch.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};
const sr = 22050;
const mtof = m => 440 * Math.pow(2, (m - 69) / 12);
const make = (f, shape) => Float32Array.from({ length: Math.round(0.7 * sr) }, (_, i) => {
  const ph = (f * i) / sr;

  return shape == 'saw' ? 2 * (ph - Math.floor(ph + 0.5)) : Math.sin(2 * Math.PI * ph);
});

for(const m of [40, 52, 60, 69, 84]) {
  const got = estimateMidi(make(mtof(m), 'sine'), sr);

  ok(`sine ${m}`, Math.abs(got - m) < 0.1, `${got.toFixed(2)}`);
}

for(const m of [47, 66]) {
  const got = estimateMidi(make(mtof(m), 'saw'), sr);

  ok(`saw ${m}`, Math.abs(got - m) < 0.2, `${got.toFixed(2)}`);
}

ok('silence has no pitch', estimateMidi(new Float32Array(sr), sr) == -1);

let seed = 7;
const noise = Float32Array.from({ length: sr }, () => ((seed = (seed * 1664525 + 1013904223) >>> 0) / 4294967296) * 2 - 1);

ok('noise has no clear pitch', estimateMidi(noise, sr) == -1);

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
