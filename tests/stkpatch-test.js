// stkpatch-test.js - the STK patch renders deterministically, the spec names its renderer and its switch shares
import * as std from 'std';
import { loadRenderer } from '../nn/synths/synth.js';
import { sampleLabels, denormalize, rng } from '../nn/synths/params.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};

const spec = JSON.parse(std.loadFile(new URL('../nn/synths/stkpatch.json', import.meta.url).pathname));
const render = await loadRenderer(spec);
const same = (a, b) => a.length == b.length && a.every((v, i) => v === b[i]);

ok('spec names its renderer', spec.renderer == 'stkpatch.js');
ok('loadRenderer gives a function', typeof render == 'function');

// the same values and note give the same samples, also after other renders in between
const lab = sampleLabels(spec, rng(5)), v = denormalize(spec, lab);
const a = await render(v, 57, spec);
await render(denormalize(spec, sampleLabels(spec, rng(6))), 70, spec);
const b = await render(v, 57, spec);

ok('renders the protocol length', a.length == Math.round(spec.protocol.duration * spec.sampleRate), `${a.length}`);
ok('finite and not silent', a.every(Number.isFinite) && a.some(x => Math.abs(x) > 1e-4));
ok('deterministic', same(a, b));
ok('another note differs', !same(a, await render(v, 58, spec)));

// the switch shares: from the spec, the legacy table when the spec has none, {} for none
const zeros = (s, n) => {
  const r = rng(1);
  let z = 0;

  for(let i = 0; i < n; i++) z += sampleLabels(s, r)[spec.params.findIndex(p => p.name == 'noiseLevel')] == 0 ? 1 : 0;

  return z / n;
};
const { off, ...old } = spec;

ok('spec off table gives zeros', Math.abs(zeros(spec, 2000) - 0.5) < 0.05, `${zeros(spec, 2000)}`);
ok('no off in the spec: the stkpatch table', same([zeros(old, 200)], [zeros(spec, 200)]));
ok('empty off table: no zeros', zeros({ ...spec, off: {} }, 500) == 0);

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
