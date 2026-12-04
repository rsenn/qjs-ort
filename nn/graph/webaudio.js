/*
 * webaudio.js - the interpreter of a patch graph (nn/graph/graph.js) on an
 * OfflineAudioContext: labsound on qjsm, the page's own in a browser.
 *
 *   const audio = await renderGraph(graph, midi, protocol, sampleRate);
 *   const audio = await render(values, midi, spec);   // synth.js contract
 *
 * One note of the protocol, key down for the gate, the rest of the duration
 * is the tail. Deterministic: the same graph and note give the same samples.
 * The Web Audio result is the reference of the other emitters (faust.js).
 *
 * Every param is set with setValueAtTime(v, 0), not .value, so no engine
 * has a chance to glide it from its default.
 */
import { check, graphFromValues } from './graph.js';
import { rng } from '../synths/params.js';

let Offline = null;

const hz = midi => 440 * Math.pow(2, (midi - 69) / 12);

/* the soft clip of the shaper block, drive 0..1 */
function shaperCurve(drive) {
  const k = 1 + 7 * drive, curve = new Float32Array(2048);

  for(let i = 0; i < 2048; i++) curve[i] = Math.tanh(k * (i / 1023.5 - 1) + 0.3) - Math.tanh(0.3);

  return curve;
}

/* the parts of a node: input is where input edges connect, mods the AudioParams of the modulation slots */
function makeNode(ctx, node, index, note) {
  const { f0, sr, gate, end } = note, p = node.params;
  const set = (param, v) => (param.setValueAtTime(v, 0), param);
  const part = (out, input = null, mods = {}) => ({ out, input, mods });

  switch (node.type) {
    case 'osc':
    case 'lfo': {
      const o = ctx.createOscillator();

      o.type = p.wave;

      set(o.frequency, node.type == 'osc' ? Math.min(f0 * p.ratio, 0.45 * sr) : p.rate);

      if(node.type == 'osc') set(o.detune, p.detune);

      o.start(0);
      o.stop(end);

      return part(o, null, { freqMod: o.frequency });
    }

    case 'noise': {
      const n = Math.round(end * sr), b = ctx.createBuffer(1, n, sr), d = b.getChannelData(0), r = rng(1000 + index), s = ctx.createBufferSource();

      for(let i = 0; i < n; i++) d[i] = r() * 2 - 1;

      s.buffer = b;
      s.start(0);

      return part(s);
    }

    case 'gain': {
      const g = ctx.createGain();

      set(g.gain, p.gain);

      return part(g, g, { gainMod: g.gain });
    }

    case 'adsr': {
      const g = ctx.createGain(), t1 = Math.min(p.attack, gate / 2), t2 = Math.min(t1 + p.decay, gate);

      set(g.gain, 0);
      g.gain.linearRampToValueAtTime(1, t1);
      g.gain.linearRampToValueAtTime(p.sustain, t2);
      g.gain.setValueAtTime(p.sustain, gate);
      g.gain.setTargetAtTime(0, gate, p.release);

      return part(g, g);
    }

    case 'filter': {
      const f = ctx.createBiquadFilter();

      f.type = p.type;
      set(f.frequency, Math.min(f0 * p.ratio, 0.45 * sr));
      set(f.Q, p.q);

      return part(f, f, { freqMod: f.frequency });
    }

    case 'shaper': {
      const w = ctx.createWaveShaper();

      w.curve = shaperCurve(p.drive);
      w.oversample = '2x';

      return part(w, w);
    }

    case 'delay': {
      const input = ctx.createGain(), dry = ctx.createGain(), wet = ctx.createGain(), fb = ctx.createGain(), out = ctx.createGain(), d = ctx.createDelay(0.5);

      set(d.delayTime, p.time);
      set(dry.gain, 1 - p.mix);
      set(wet.gain, p.mix);
      set(fb.gain, p.feedback);
      set(input.gain, 1);
      set(out.gain, 1);
      input.connect(dry);
      dry.connect(out);
      input.connect(d);
      d.connect(wet);
      wet.connect(out);
      d.connect(fb);
      fb.connect(d);

      return part(out, input);
    }

    default: {
      const g = ctx.createGain();

      set(g.gain, 1);
      g.connect(ctx.destination);

      return part(g, g);
    }
  }
}

/* build the node graph of g into ctx, connected to its destination */
export function build(ctx, g, note) {
  const parts = g.nodes.map((n, i) => makeNode(ctx, n, i, note));

  for(const e of g.edges) {
    const from = parts[e.from].out;

    if(e.slot == 'input') {
      from.connect(parts[e.to].input);
      continue;
    }

    const a = ctx.createGain();

    a.gain.setValueAtTime(e.slot == 'freqMod' ? e.amount * note.f0 : e.amount, 0);
    from.connect(a);
    a.connect(parts[e.to].mods[e.slot]);
  }
}

/* scale x to a peak of db dBFS, a silent signal stays as it is */
export function normalizePeak(x, db = -9) {
  let p = 0;

  for(const v of x) p = Math.max(p, Math.abs(v));

  if(p < 1e-6) return x;

  const k = Math.pow(10, db / 20) / p;

  return x.map(v => v * k);
}

/*
 * opts.normalize false returns the raw samples. By default the peak is
 * scaled to -9 dBFS, as the target of a model is (nn/pitch.js, noteFromFile).
 */
export async function renderGraph(g, midi, protocol, sampleRate, { normalize = true } = {}) {
  const N = Math.round(protocol.duration * sampleRate);

  check(g);

  Offline ??= globalThis.OfflineAudioContext ?? (await import('labsound')).OfflineAudioContext;

  const ctx = new Offline(1, N, sampleRate);

  build(ctx, g, { f0: hz(midi), sr: sampleRate, gate: protocol.gate, end: protocol.duration });

  const out = Float32Array.from((await ctx.startRendering()).getChannelData(0));

  for(const x of out) if(!Number.isFinite(x)) throw new Error('graph: non-finite sample');

  return normalize ? normalizePeak(out) : out;
}

export const render = (values, midi, spec) => renderGraph(graphFromValues(spec, values), midi, spec.protocol, spec.sampleRate);
