/*
 * case4-synth.js - Case 4 (which synth parameters give this sound) as a demo, with the trained model.
 *
 *   qjsm lab/demos/case4-synth.js [--seed N] [--midi N] [--refine N] [--model FILE]
 *
 * Draws a random STK patch (the "unknown synth setting"), renders it as the target, lets out/synth-params.nnw guess
 * the parameters from the target's log-mel, optionally refines with a CMA-ES search (--refine N renders), and prints
 * truth against guess per parameter with the log-mel distance in dB against random patches. Writes
 * out/demo/case4-target.wav and case4-match.wav to compare by ear. For a real recording use tools/match-synth.js.
 */
import * as std from 'std';
import { options, save, outDir } from './common.js';
import { SynthParams } from '../../nn/models/synth-params.js';
import { render } from '../../nn/synths/stkpatch.js';
import { denormalize, sampleLabels, rng } from '../../nn/synths/params.js';
import { refine } from '../../nn/synths/refine.js';
import { logMel, melFilterbank } from '../../nn/features.js';

/* the model: out/ of the current directory (a model you trained), else the one the install carries */
const shared = new URL('../../out/synth-params.nnw', import.meta.url).pathname;
const o = options({ seed: 11, midi: 0, refine: 0, model: std.open('out/synth-params.nnw', 'rb') ? 'out/synth-params.nnw' : shared });
const f = std.open(o.model, 'rb');

if(!f) throw new Error(`no model at ${o.model}: .train synth-params first (see .mine)`);

f.seek(0, std.SEEK_END);

const n = f.tell();
const buf = new ArrayBuffer(n);

f.seek(0, std.SEEK_SET);
f.read(buf, 0, n);
f.close();

const model = SynthParams.load(buf);
const { spec, features: cfg } = model;
const fb = melFilterbank(cfg);
const r = rng(o.seed);
const truth = sampleLabels(spec, r);
const midi = o.midi || spec.protocol.midiMin + Math.floor(r() * (spec.protocol.midiMax - spec.protocol.midiMin + 1));
const target = render(denormalize(spec, truth), midi, spec);
const targetMel = logMel(target, cfg, fb).data;

const distance = m => {
  let d = 0;

  for(let i = 0; i < m.length; i++) d += Math.abs(m[i] - targetMel[i]);

  return d / m.length;
};
const dist = l => distance(logMel(render(denormalize(spec, l), midi, spec), cfg, fb).data);

let guess = model.predict(targetMel, midi);
const guessDist = dist(guess);

if(o.refine) {
  guess = refine({ spec, start: guess, evaluate: l => { try { return dist(l); } catch(e) { return 1e3; } }, evals: o.refine }).labels;
}

const final = dist(guess);
const rr = rng(o.seed + 1000);
const randoms = Array.from({ length: 20 }, () => dist(sampleLabels(spec, rr))).sort((a, b) => a - b);
const tv = denormalize(spec, truth);
const gv = denormalize(spec, guess);
const show = (p, v) => (p.type == 'choice' ? p.choices[v] : v.toPrecision(3) + (p.unit ? ' ' + p.unit : ''));

save('case4-target.wav', target, spec.sampleRate);
save('case4-match.wav', render(gv, midi, spec), spec.sampleRate);

console.log(`Case 4 demo: synth-params model on a random ${spec.name} patch (seed ${o.seed}), note ${midi}`);
console.log('');
console.log('parameter    truth        guess');

for(const p of spec.params) console.log(`${p.name.padEnd(12)} ${String(show(p, tv[p.name])).padEnd(12)} ${show(p, gv[p.name])}`);

console.log('');
console.log(`log-mel distance to the target: model ${guessDist.toFixed(2)} dB${o.refine ? `, refined (${o.refine} renders) ${final.toFixed(2)} dB` : ''}`);
console.log(`20 random patches: median ${randoms[10].toFixed(2)} dB, best ${randoms[0].toFixed(2)} dB`);
console.log('(parameters can differ and still sound alike: judge by the distance and by listening)');
console.log('wrote out/demo/case4-target.wav and out/demo/case4-match.wav');
