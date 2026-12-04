/*
 * faust.js - emit a patch graph (nn/graph/graph.js) as Faust source.
 *
 *   const { dsp, approximations } = toFaust(graph, { gate: 0.15 });
 *
 * Mono, one note: the host sets f0 (Hz) and holds gate high for the key
 * down time from sample 0. Web Audio is the reference (webaudio.js), so
 * the blocks are written from the Web Audio formulas, not from the nearest
 * library function:
 *
 *   filter   RBJ biquad through fi.tf2, lowpass and highpass Q in dB
 *   adsr     linear attack and decay, exponential release (setTargetAtTime)
 *   shaper   tanh(k x + 0.3) - tanh(0.3), no oversampling
 *   delay    feedback loop minus the one sample of the ~ operator
 *
 * approximations lists the blocks that are not sample for sample the
 * same as Web Audio (a band-limited oscillator wave, the noise stream,
 * the shaper's oversampling). The source is not compiled here: no Faust
 * compiler is installed on this machine.
 */
import { check } from './graph.js';

const num = x => (x < 0 ? `(${x})` : String(x));
const WAVE = { sine: 'os.osc', sawtooth: 'os.sawtooth', square: 'os.square', triangle: 'os.triangle' };

/* the envelope function, emitted once: t1 and t2 in s, sustain, release time constant in s */
const ENVELOPE = `// envelope of Web Audio: linear to 1 at t1, linear to s at t2, then exponential release from s
wenv(t1, t2, s, r) = ba.if(g, hold, s * exp(-trel / (r * ma.SR)))
with {
  g = gate > 0;
  tup = (+(1) : *(g)) ~ _;
  trel = (+(1) : *(1 - g)) ~ _;
  a = t1 * ma.SR;
  b = t2 * ma.SR;
  hold = ba.if(tup < a, tup / a, ba.if(tup < b, 1 + (s - 1) * (tup - a) / (b - a), s));
};
`;

/* sum of the edges into a slot of node i, 0 if none; amounts scale freqMod by f0 */
function slotSum(g, i, slot) {
  const terms = g.edges.filter(e => e.to == i && e.slot == slot).map(e => (slot == 'input' ? `n${e.from}` : `n${e.from} * ${num(e.amount)}${slot == 'freqMod' ? ' * f0' : ''}`));

  return terms.length ? terms.join(' + ') : '0';
}

/* coefficients of the Web Audio biquad as local definitions, fc in Hz, q as in the block */
function biquad(type, fc, q) {
  const common = `  fc = max(0, min(0.5 * ma.SR, ${fc}));
  w0 = 2 * ma.PI * fc / ma.SR;
  c = cos(w0);
  s = sin(w0);`;

  if(type == 'bandpass') return `${common}
  al = s / (2 * ${num(q)});
  b0 = al; b1 = 0; b2 = 0 - al;
  a0 = 1 + al; a1 = 0 - 2 * c; a2 = 1 - al;`;

  const alq = `s / (2 * pow(10, ${num(q)} / 20))`;

  return type == 'lowpass'
    ? `${common}
  al = ${alq};
  b0 = (1 - c) / 2; b1 = 1 - c; b2 = (1 - c) / 2;
  a0 = 1 + al; a1 = 0 - 2 * c; a2 = 1 - al;`
    : `${common}
  al = ${alq};
  b0 = (1 + c) / 2; b1 = 0 - (1 + c); b2 = (1 + c) / 2;
  a0 = 1 + al; a1 = 0 - 2 * c; a2 = 1 - al;`;
}

export function toFaust(g, { gate = 0.15 } = {}) {
  const out = [], notes = [], gt = num(gate);
  let needEnvelope = false;

  check(g);

  g.nodes.forEach((node, i) => {
    const p = node.params, input = slotSum(g, i, 'input'), name = `n${i}`;

    switch (node.type) {
      case 'osc': {
        const f = `max(0 - 0.5 * ma.SR, min(0.5 * ma.SR, (f0 * ${num(p.ratio)} + ${slotSum(g, i, 'freqMod')}) * pow(2, ${num(p.detune)} / 1200)))`;

        out.push(`${name} = ${WAVE[p.wave]}(${f});`);

        if(p.wave != 'sine') notes.push(`node ${i}: ${p.wave} is not band-limited like the Web Audio wave`);

        break;
      }

      case 'lfo':
        out.push(`${name} = ${WAVE[p.wave]}(${num(p.rate)});`);

        if(p.wave != 'sine') notes.push(`node ${i}: ${p.wave} is not band-limited like the Web Audio wave`);

        break;

      case 'noise':
        out.push(`${name} = no.noise;`);
        notes.push(`node ${i}: noise is another random stream than the seeded Web Audio buffer`);
        break;

      case 'gain':
        out.push(`${name} = (${input}) * (${num(p.gain)} + ${slotSum(g, i, 'gainMod')});`);
        break;

      case 'adsr': {
        const t1 = `min(${num(p.attack)}, ${gt} / 2)`;

        needEnvelope = true;
        out.push(`${name} = (${input}) * wenv(${t1}, min(${t1} + ${num(p.decay)}, ${gt}), ${num(p.sustain)}, ${num(p.release)});`);
        break;
      }

      case 'filter': {
        const fc = `f0 * ${num(p.ratio)} + ${slotSum(g, i, 'freqMod')}`;

        out.push(`${name} = (${input}) : fi.tf2(b0 / a0, b1 / a0, b2 / a0, a1 / a0, a2 / a0)\nwith {\n${biquad(p.type, fc, p.q)}\n};`);
        break;
      }

      case 'shaper':
        out.push(`${name} = (${input}) : shape\nwith { k = ${1 + 7 * p.drive}; shape(x) = ma.tanh(k * x + 0.3) - ma.tanh(0.3); };`);
        notes.push(`node ${i}: the shaper has no 2x oversampling`);
        break;

      case 'delay':
        out.push(`${name} = (${input}) <: *(${1 - p.mix}), (((+ : de.fdelay(16384, ${p.time} * ma.SR - 1)) ~ *(${p.feedback})) : *(${p.mix})) :> _;`);
        break;

      default:
        out.push(`${name} = ${input};`);
    }
  });

  const dsp = `import("stdfaust.lib");

// patch graph of ${g.nodes.length} nodes: ${g.nodes.map(n => n.type).join(' ')}
f0 = hslider("f0", 261.63, 20, 4000, 0.01);
gate = button("gate");

${needEnvelope ? ENVELOPE + '\n' : ''}${out.join('\n')}

process = n${g.nodes.length - 1};
`;

  return { dsp, approximations: notes };
}
