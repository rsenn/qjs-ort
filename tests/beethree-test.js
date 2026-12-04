// beethree-test.js - the BeeThree organ renders deterministically, and its default parameters are the instrument's own sound
import * as std from 'std';
import { Stk, BeeThree } from 'stk';
import { loadRenderer } from '../nn/synths/synth.js';
import { sampleLabels, denormalize, normalize, rng } from '../nn/synths/params.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};

const spec = JSON.parse(std.loadFile(new URL('../nn/synths/beethree.json', import.meta.url).pathname));
const render = await loadRenderer(spec);
const same = (a, b) => a.length == b.length && a.every((v, i) => v === b[i]);
const N = Math.round(spec.protocol.duration * spec.sampleRate);

ok('spec names its renderer', spec.renderer == 'beethree.js');
ok('19 parameters, all floats', spec.params.length == 19 && spec.params.every(p => p.type == 'float'));
ok('every off name is a parameter', Object.keys(spec.off).every(n => spec.params.some(p => p.name == n)));

// random patches: finite, protocol length, deterministic after other renders
const lab = sampleLabels(spec, rng(5)), v = denormalize(spec, lab);
const a = await render(v, 60, spec);
await render(denormalize(spec, sampleLabels(spec, rng(6))), 72, spec);
const b = await render(v, 60, spec);

ok('protocol length', a.length == N, `${a.length}`);
ok('finite', a.every(Number.isFinite));
ok('deterministic', same(a, b));
ok('another note differs', !same(a, await render(v, 61, spec)));

// the instrument's own settings, as parameters, give the instrument's own sound (noteOn at amplitude 1)
const dflt = { op1Gain: 0.758, op2Gain: 0.758, op3Gain: 1, op4Gain: 0.758, op1Cents: 0, op2Cents: 0, op3Cents: 0, op4Cents: 0, feedback: 0.1,
  op3Attack: 0.005, op3Decay: 0.003, op3Sustain: 1, op3Release: 0.01, op4Attack: 0.005, op4Decay: 0.001, op4Sustain: 0.4, op4Release: 0.03,
  vibDepth: 0, vibSpeed: 6 };
const mine = await render(dflt, 60, spec);

Stk.setSampleRate(spec.sampleRate);

const ref = new BeeThree();
const plain = new Float32Array(N);

ref.noteOn(440 * Math.pow(2, (60 - 69) / 12), 1.0);

for(let i = 0; i < N; i++) {
  if(i == Math.round(spec.protocol.gate * spec.sampleRate)) ref.noteOff(0.5);
  plain[i] = ref.tick();
}

let d = 0, pk = 0;
for(let i = 0; i < N; i++) {
  d = Math.max(d, Math.abs(mine[i] - plain[i]));
  pk = Math.max(pk, Math.abs(plain[i]));
}

ok('plain BeeThree is not silent', pk > 0.05, `peak ${pk.toFixed(3)}`);
ok('default parameters match the instrument', d < 0.02 * pk, `max difference ${d.toExponential(2)} of peak ${pk.toFixed(3)}`);

// the knobs do something: a long release keeps sounding after the gate, a short one does not
const tail = r => {
  const x = render({ ...dflt, op3Release: r, op4Release: r }, 60, spec);

  return x;
};
const rms = (x, from) => Math.sqrt(x.slice(from).reduce((s, y) => s + y * y, 0) / (x.length - from));
const from = Math.round((spec.protocol.gate + 0.2) * spec.sampleRate);
const longer = rms(await tail(0.3), from), shorter = rms(await tail(0.005), from);

ok('release changes the tail', longer > 3 * shorter, `${longer.toExponential(2)} against ${shorter.toExponential(2)}`);
ok('cents change the sound', !same(mine, await render({ ...dflt, op2Cents: 25 }, 60, spec)));

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
