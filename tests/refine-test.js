// refine-test.js - the CMA-ES refinement of nn/synths/refine.js on toy targets
import { refine, refineAsync } from '../nn/synths/refine.js';
import { rng } from '../nn/synths/params.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};

const spec = {
  params: [
    ...Array.from({ length: 8 }, (_, i) => ({ name: 'f' + i, type: 'float', min: 0, max: 1, scale: 'linear' })),
    { name: 'kind', type: 'choice', choices: ['a', 'b', 'c'] }
  ]
};

// a target the guess is far from: L1 to a fixed vector, choice 'c'
const r = rng(9), target = Float32Array.from(spec.params, (p, i) => (p.type == 'choice' ? 2 : 0.1 + 0.8 * r()));
const l1 = l => {
  let d = 0;
  for(let i = 0; i < l.length; i++) d += Math.abs(l[i] - target[i]);
  return d / l.length;
};
const start = Float32Array.from(spec.params, p => (p.type == 'choice' ? 0 : 0.5));

const res = refine({ spec, start, evaluate: l1, evals: 600, seed: 1 });
ok('distance falls a lot', res.distance < l1(start) / 5, `${l1(start).toFixed(4)} -> ${res.distance.toFixed(4)}`);
ok('picks the right choice', res.labels[8] == 2, `kind ${res.labels[8]}`);
ok('stays inside the box', res.labels.every((v, i) => spec.params[i].type == 'choice' || (v >= 0 && v <= 1)));
ok('stays within the budget', res.evals <= 600 + 6, `${res.evals} evals`);
ok('history never rises', res.history.every((v, i) => i == 0 || v <= res.history[i - 1]));

// same seed, same result
const again = refine({ spec, start, evaluate: l1, evals: 600, seed: 1 });
ok('deterministic', again.distance == res.distance && again.labels.every((v, i) => v == res.labels[i]));

// an exact zero is reachable (switched-off module)
const zt = Float32Array.from(target);
zt[0] = 0;
const z = refine({ spec, start, evaluate: l => l.reduce((a, v, i) => a + Math.abs(v - zt[i]), 0) / l.length, evals: 600, seed: 2 });
ok('can land on an exact 0', z.labels[0] == 0, `f0 ${z.labels[0]}`);

// an evaluate that returns a Promise gives the same search
const viaAsync = await refineAsync({ spec, start, evaluate: async l => l1(l), evals: 600, seed: 1 });
ok('async evaluate, same result', viaAsync.distance === res.distance && viaAsync.evals === res.evals && viaAsync.labels.every((v, i) => v === res.labels[i]));

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
