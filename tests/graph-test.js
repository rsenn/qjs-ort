// graph-test.js - the Case 8 patch graph: validation, seeded generator, token round trip, spec bridge and the Web Audio interpreter
import { blocks, TYPES } from '../nn/graph/blocks.js';
import { validate, randomGraph, encode, decode, quantize, specFromGraph, graphFromValues, defaultProtocol } from '../nn/graph/graph.js';
import { renderGraph, render } from '../nn/graph/webaudio.js';
import { toFaust } from '../nn/graph/faust.js';
import { rng, sampleLabels, denormalize } from '../nn/synths/params.js';

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};
const same = (a, b) => a.length == b.length && a.every((v, i) => v === b[i]);
const node = (type, params = {}) => ({ type, params: { ...Object.fromEntries(blocks[type].params.map(p => [p.name, p.type == 'choice' ? p.choices[0] : p.min])), ...params } });
const problems = g => validate(g).join(' | ');

const good = { nodes: [node('osc'), node('gain', { gain: 0.5 }), node('out')], edges: [{ from: 0, to: 1, slot: 'input' }, { from: 1, to: 2, slot: 'input' }] };

ok('a small graph is valid', validate(good).length == 0, problems(good));
ok('a back edge is rejected', /higher index/.test(problems({ ...good, edges: [...good.edges, { from: 2, to: 1, slot: 'input' }] })));
ok('a slot the block lacks is rejected', /no slot/.test(problems({ ...good, edges: [...good.edges, { from: 0, to: 1, slot: 'freqMod', amount: 1 }] })));
ok('a modulation edge needs an amount in range', /amount/.test(problems({ ...good, edges: [...good.edges, { from: 0, to: 0 + 1, slot: 'gainMod', amount: 2 }] })));
ok('an input edge has no amount', /no amount/.test(problems({ ...good, edges: [{ ...good.edges[0], amount: 1 }, good.edges[1]] })));
ok('two outs are rejected', /out must be/.test(problems({ nodes: [node('osc'), node('out'), node('out')], edges: [{ from: 0, to: 1, slot: 'input' }, { from: 1, to: 2, slot: 'input' }] })));
ok('an output that goes nowhere is rejected', /goes nowhere/.test(problems({ nodes: [node('osc'), node('osc'), node('out')], edges: [{ from: 0, to: 2, slot: 'input' }] })));
ok('a processor without input is rejected', /no input edge/.test(problems({ nodes: [node('osc'), node('gain'), node('out')], edges: [{ from: 0, to: 2, slot: 'input' }, { from: 1, to: 2, slot: 'input' }] })));
ok('a param out of range is rejected', /out of range/.test(problems({ ...good, nodes: [node('osc'), node('gain', { gain: 9 }), good.nodes[2]] })));
ok('an audio rate cutoff modulation is rejected', /lfo only/.test(problems({ nodes: [node('osc'), node('osc'), node('filter'), node('out')], edges: [{ from: 0, to: 2, slot: 'input' }, { from: 1, to: 2, slot: 'freqMod', amount: 1 }, { from: 2, to: 3, slot: 'input' }] })));
ok('a duplicate edge is rejected', /duplicate/.test(problems({ ...good, edges: [...good.edges, good.edges[0]] })));

const graphs = Array.from({ length: 300 }, (_, i) => randomGraph(rng(i + 1)));
const bad = graphs.map((g, i) => [i, validate(g)]).filter(([, e]) => e.length);

ok('300 random graphs are valid', bad.length == 0, bad.length ? `seed ${bad[0][0] + 1}: ${bad[0][1].join(' | ')}` : '');
ok('the generator is deterministic', JSON.stringify(randomGraph(rng(7))) == JSON.stringify(randomGraph(rng(7))) && JSON.stringify(randomGraph(rng(7))) != JSON.stringify(randomGraph(rng(8))));

const used = new Set(graphs.flatMap(g => g.nodes.map(n => n.type)));
const sizes = new Set(graphs.map(g => g.nodes.length));

ok('every block type is used', TYPES.every(t => used.has(t)), TYPES.filter(t => !used.has(t)).join(' '));
ok('sizes 3 to 6', [3, 4, 5, 6].every(n => sizes.has(n)) && sizes.size == 4, [...sizes].join(' '));
ok('modulation edges occur', graphs.some(g => g.edges.some(e => e.slot == 'freqMod')) && graphs.some(g => g.edges.some(e => e.slot == 'gainMod')));

const rt = graphs.filter(g => {
  const t = encode(g), q = decode(t);

  return validate(q).length == 0 && same(encode(q), t);
});

ok('tokens round trip (re-encoding the decoded graph is the same)', rt.length == graphs.length, `${rt.length}/${graphs.length}`);
ok('quantize is idempotent', JSON.stringify(quantize(quantize(graphs[3]))) == JSON.stringify(quantize(graphs[3])));
ok('tokens are small integers', graphs.every(g => encode(g).every(x => Number.isInteger(x) && x >= 0 && x < 32)));

const g0 = graphs.find(g => g.nodes.length == 5 && g.edges.some(e => e.slot != 'input')), spec = specFromGraph(g0, 'graph-test');
const lab = sampleLabels(spec, rng(3)), vals = denormalize(spec, lab);
const g1 = graphFromValues(spec, vals);

ok('the spec has one param per node param and modulation edge', spec.params.length == g0.nodes.reduce((n, x) => n + blocks[x.type].params.length, 0) + g0.edges.filter(e => e.slot != 'input').length);
ok('values of a spec make a valid graph', validate(g1).length == 0, problems(g1));

const proto = defaultProtocol, sr = 22050, N = Math.round(proto.duration * sr);
let silent = 0, peak = 0;

for(let i = 0; i < 60; i++) {
  const g = graphs[i], midi = 36 + ((i * 7) % 55), a = await renderGraph(g, midi, proto, sr), b = await renderGraph(g, midi, proto, sr);

  if(a.length != N || !a.every(Number.isFinite) || !same(a, b)) ok(`graph ${i} renders finite and repeatable`, false, `${g.nodes.map(n => n.type).join(' ')}`);

  const p = a.reduce((m, x) => Math.max(m, Math.abs(x)), 0);

  if(p < 1e-4) silent++;

  peak = Math.max(peak, p);
}


ok('at most 15% of 60 random graphs are silent', silent <= 9, `${silent} silent, peak ${peak.toFixed(2)}`);

const a = await render(vals, 60, spec), b = await renderGraph(g1, 60, spec.protocol, spec.sampleRate);

ok('render(values, midi, spec) is the same as renderGraph', same(a, b));

/* the Faust source is only checked for shape: no Faust compiler is installed here */
const balanced = t => {
  let d = 0;

  for(const c of t) {
    d += c == '(' ? 1 : c == ')' ? -1 : 0;

    if(d < 0) return false;
  }

  return d == 0;
};
const fx = graphs.slice(0, 200).map(g => ({ g, f: toFaust(g) }));
const defs = ({ g, f }) => g.nodes.every((_, i) => new RegExp(`^n${i} = `, 'm').test(f.dsp));

ok('faust: every node is defined and process is the last node', fx.every(x => defs(x) && x.f.dsp.trimEnd().endsWith(`process = n${x.g.nodes.length - 1};`)));
ok('faust: parentheses are balanced', fx.every(x => balanced(x.f.dsp)));
ok('faust: no undefined or NaN in the source', fx.every(x => !/undefined|NaN|Infinity/.test(x.f.dsp)));
ok('faust: the envelope function is there when an adsr is', fx.every(x => x.g.nodes.some(n => n.type == 'adsr') == /^wenv\(/m.test(x.f.dsp)));
ok('faust: a non-sine wave and noise are listed as approximations', toFaust({ nodes: [node('osc', { wave: 'sawtooth' }), node('out')], edges: [{ from: 0, to: 1, slot: 'input' }] }).approximations.length == 1);

console.log(fails ? `${fails} FAILED` : 'all passed');
if(fails) throw new Error(`${fails} failed`);
