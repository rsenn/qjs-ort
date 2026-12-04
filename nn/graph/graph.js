/*
 * graph.js - the patch graph of Case 8: format, validation, a seeded
 * random generator, the integer token format and the bridge to the synth
 * specs of nn/synths. Pure JS.
 *
 * A graph is JSON:
 *
 * ```js
 * { nodes: [{ type: 'osc', params: { wave: 'sine', ratio: 1, detune: 0 } },
 *           { type: 'out', params: {} }],
 *   edges: [{ from: 0, to: 1, slot: 'input' }] }
 * ```
 *
 * A node is named by its index. Edges go from a lower to a higher index, so
 * a graph has no cycle by construction, and the last node is the only out.
 * An edge into freqMod or gainMod has an amount.
 */
import { blocks, TYPES, SLOT_AMOUNT } from './blocks.js';
import { denormalize, sampleLabels } from '../synths/params.js';

export const MAX_NODES = 8;
export const BINS = 32;
export const SLOTS = ['input', 'freqMod', 'gainMod'];

const inRange = (p, x) => x >= p.min - 1e-9 && x <= p.max + 1e-9;

/* list of problems, empty for a valid graph */
export function validate(g, maxNodes = MAX_NODES) {
  const e = [], n = g?.nodes?.length ?? 0;

  if(!Array.isArray(g?.nodes) || !Array.isArray(g?.edges)) return ['nodes and edges must be arrays'];
  if(n < 2 || n > maxNodes) e.push(`${n} nodes, need 2 to ${maxNodes}`);

  g.nodes.forEach((node, i) => {
    const b = blocks[node.type];

    if(!b) return e.push(`node ${i}: unknown type ${node.type}`);

    for(const p of b.params) {
      const x = node.params?.[p.name];

      if(p.type == 'choice' ? !p.choices.includes(x) : !(typeof x == 'number' && inRange(p, x))) e.push(`node ${i}: ${p.name} = ${x} is out of range`);
    }

    if(node.type == 'out' != (i == n - 1)) e.push(`node ${i}: out must be the last node and the only one`);
  });

  const seen = new Set(), outs = new Array(n).fill(0), ins = new Array(n).fill(0);

  g.edges.forEach((ed, k) => {
    const from = g.nodes[ed.from], to = g.nodes[ed.to], key = `${ed.from}>${ed.to}:${ed.slot}`;

    if(!from || !to) return e.push(`edge ${k}: node out of range`);
    if(!(ed.from < ed.to)) e.push(`edge ${k}: must go to a higher index`);
    if(!blocks[to.type]?.slots.includes(ed.slot)) return e.push(`edge ${k}: ${to.type} has no slot ${ed.slot}`);
    if(seen.has(key)) e.push(`edge ${k}: duplicate`);

    seen.add(key);
    outs[ed.from]++;

    if(ed.slot == 'freqMod' && to.type == 'filter' && from.type != 'lfo') e.push(`edge ${k}: a filter cutoff is modulated by an lfo only`);

    if(ed.slot == 'input') {
      ins[ed.to]++;

      if('amount' in ed) e.push(`edge ${k}: an input edge has no amount`);
    } else if(!(typeof ed.amount == 'number' && inRange(SLOT_AMOUNT[ed.slot], ed.amount))) e.push(`edge ${k}: amount ${ed.amount} is out of range`);
  });

  g.nodes.forEach((node, i) => {
    if(i < n - 1 && !outs[i]) e.push(`node ${i}: output goes nowhere`);
    if(blocks[node.type]?.slots.includes('input') && !ins[i]) e.push(`node ${i}: ${node.type} has no input edge`);
  });

  return e;
}

export function check(g, maxNodes) {
  const e = validate(g, maxNodes);

  if(e.length) throw new Error(`invalid graph: ${e.join(', ')}`);

  return g;
}

/* values of a block from a label vector (choice index to its name) */
function valuesOf(type, labels) {
  const b = blocks[type], v = denormalize(b, labels);

  for(const p of b.params) if(p.type == 'choice') v[p.name] = p.choices[v[p.name]];

  return v;
}

/*
 * random valid graph, deterministic for the generator r.
 *
 * Starts with a source, then processors and sources in any order, then out.
 * Each node with an input takes one or two edges from earlier nodes, a
 * modulation slot is filled with probability 0.3 (a filter cutoff only from
 * an lfo). A node whose output goes nowhere is wired to a later processor.
 */
export function randomGraph(r, { maxNodes = 6 } = {}) {
  const n = 3 + Math.floor(r() * (Math.min(maxNodes, MAX_NODES) - 2)), types = [], edges = [];
  const mid = TYPES.filter(t => t != 'out'), pick = a => a[Math.floor(r() * a.length)];

  types.push(pick(mid.filter(t => blocks[t].role == 'source' && t != 'lfo')));

  for(let i = 1; i < n - 1; i++) types.push(pick(mid));

  types.push('out');

  const has = (i, s) => blocks[types[i]].slots.includes(s), amount = s => SLOT_AMOUNT[s].min + (SLOT_AMOUNT[s].max - SLOT_AMOUNT[s].min) * r();
  const add = (from, to, slot) => {
    if(edges.some(e => e.from == from && e.to == to && e.slot == slot)) return;

    edges.push(slot == 'input' ? { from, to, slot } : { from, to, slot, amount: amount(slot) });
  };

  for(let i = 1; i < n; i++) {
    if(has(i, 'input')) {
      add(Math.min(i - 1, Math.floor(r() * i * 1.5)), i, 'input');

      if(i > 1 && r() < 0.3) add(Math.floor(r() * (i - 1)), i, 'input');
    }
  }

  for(let i = 1; i < n; i++) {
    for(const s of ['freqMod', 'gainMod']) {
      if(!has(i, s) || r() >= 0.3) continue;

      /* audio rate cutoff modulation makes a resonant biquad blow up in Chrome, so a filter takes an lfo */
      const from = [];

      for(let j = 0; j < i; j++) if(!(types[i] == 'filter' && s == 'freqMod') || types[j] == 'lfo') from.push(j);

      if(from.length) add(pick(from), i, s);
    }
  }

  for(let i = 0; i < n - 1; i++) {
    if(edges.some(e => e.from == i)) continue;

    const to = [];

    for(let j = i + 1; j < n; j++) if(has(j, 'input')) to.push(j);

    add(i, pick(to), 'input');
  }

  edges.sort((a, b) => a.to - b.to || SLOTS.indexOf(a.slot) - SLOTS.indexOf(b.slot) || a.from - b.from);

  return {
    nodes: types.map(type => ({ type, params: valuesOf(type, sampleLabels({ params: blocks[type].params, off: {} }, r)) })),
    edges
  };
}

/*
 * integer tokens:
 *
 * ```
 * n, then per node: type id, one bin per param (a choice is its index),
 * then m, then per edge: from, to, slot id, amount bin (0 for input)
 * ```
 *
 * A float is quantised to BINS levels of its normalised value. Edges are in
 * canonical order (to, slot, from), so decode(encode(g)) is the canonical
 * quantised form of g and encoding it again gives the same tokens.
 */
const bin = (p, x) => Math.round((p.scale == 'log' ? Math.log(x / p.min) / Math.log(p.max / p.min) : (x - p.min) / (p.max - p.min)) * (BINS - 1));
const unbin = (p, k) => {
  const u = k / (BINS - 1);

  return p.scale == 'log' ? p.min * Math.pow(p.max / p.min, u) : p.min + (p.max - p.min) * u;
};

export function encode(g) {
  const t = [g.nodes.length], edges = [...g.edges].sort((a, b) => a.to - b.to || SLOTS.indexOf(a.slot) - SLOTS.indexOf(b.slot) || a.from - b.from);

  for(const node of g.nodes) {
    t.push(TYPES.indexOf(node.type));

    for(const p of blocks[node.type].params) t.push(p.type == 'choice' ? p.choices.indexOf(node.params[p.name]) : bin(p, node.params[p.name]));
  }

  t.push(edges.length);

  for(const e of edges) t.push(e.from, e.to, SLOTS.indexOf(e.slot), e.slot == 'input' ? 0 : bin(SLOT_AMOUNT[e.slot], e.amount));

  return t;
}

export function decode(t) {
  let i = 0;
  const next = () => t[i++], nodes = [], edges = [], n = next();

  for(let k = 0; k < n; k++) {
    const type = TYPES[next()], params = {};

    for(const p of blocks[type].params) {
      const x = next();

      params[p.name] = p.type == 'choice' ? p.choices[x] : unbin(p, x);
    }

    nodes.push({ type, params });
  }

  for(let m = next(), k = 0; k < m; k++) {
    const from = next(), to = next(), slot = SLOTS[next()], a = next();

    edges.push(slot == 'input' ? { from, to, slot } : { from, to, slot, amount: unbin(SLOT_AMOUNT[slot], a) });
  }

  return { nodes, edges };
}

/* the quantised canonical form of a graph, what a model can name */
export const quantize = g => decode(encode(g));

export const defaultProtocol = { duration: 0.8, gate: 0.15, velocity: 1.0, midiMin: 36, midiMax: 90 };

/*
 * synth spec for the graph's topology, so a fixed graph plugs into the
 * tools that take a spec (render-dataset, eval-synth): one parameter n<i>_<name>
 * per node parameter and e<k>_amount per modulation edge. The renderer is
 * webaudio.js.
 */
export function specFromGraph(g, name = 'graph', sampleRate = 22050) {
  const params = [];

  g.nodes.forEach((node, i) => {
    for(const p of blocks[node.type].params) params.push({ ...p, name: `n${i}_${p.name}` });
  });
  g.edges.forEach((e, k) => {
    if(e.slot != 'input') params.push({ name: `e${k}_amount`, type: 'float', ...SLOT_AMOUNT[e.slot] });
  });

  return {
    name,
    description: `Case 8 patch graph of ${g.nodes.length} nodes (${g.nodes.map(n => n.type).join(' ')}), rendered through Web Audio.`,
    renderer: '../graph/webaudio.js',
    off: {},
    sampleRate,
    protocol: defaultProtocol,
    graph: { nodes: g.nodes.map(n => ({ type: n.type })), edges: g.edges.map(({ from, to, slot }) => ({ from, to, slot })) },
    params
  };
}

/* the graph of a spec made by specFromGraph, with the values of one example (a choice is its index) */
export function graphFromValues(spec, v) {
  const value = (i, p) => (p.type == 'choice' ? p.choices[v[`n${i}_${p.name}`]] : v[`n${i}_${p.name}`]);

  return {
    nodes: spec.graph.nodes.map((n, i) => ({ type: n.type, params: Object.fromEntries(blocks[n.type].params.map(p => [p.name, value(i, p)])) })),
    edges: spec.graph.edges.map((e, k) => (e.slot == 'input' ? { ...e } : { ...e, amount: v[`e${k}_amount`] }))
  };
}
