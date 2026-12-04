/*
 * blocks.js - the catalogue of building blocks of Case 8.
 *
 * One entry per block type. params use the spec format of
 * nn/synths/params.js (float with min, max, scale, or choice), so
 * denormalize, normalize and sampleLabels work on a block as they do on a
 * synth spec.
 *
 * Every block has an output. A block with slots has inputs:
 *
 *   input     audio summed from every edge into it (processors only)
 *   freqMod   adds amount * f0 Hz to the frequency (osc, filter)
 *   gainMod   adds amount to the gain (gain)
 *
 * The order of the types is the type id of the token format. Pure JS.
 */

export const WAVES = ['sine', 'sawtooth', 'square', 'triangle'];
export const FILTERS = ['lowpass', 'highpass', 'bandpass'];

/* the range of the amount of an edge into a modulation slot */
export const SLOT_AMOUNT = {
  freqMod: { min: 0, max: 8, scale: 'linear', unit: 'f0' },
  gainMod: { min: 0, max: 1, scale: 'linear', unit: 'gain' }
};

export const blocks = {
  /* pitch following oscillator: ratio times the note, detune in cents */
  osc: {
    role: 'source',
    slots: ['freqMod'],
    params: [
      { name: 'wave', type: 'choice', choices: WAVES },
      { name: 'ratio', type: 'float', min: 0.25, max: 8, scale: 'log' },
      { name: 'detune', type: 'float', min: -50, max: 50, scale: 'linear', unit: 'cents' }
    ]
  },
  /* low frequency oscillator, +-1, meant for a modulation slot */
  lfo: {
    role: 'source',
    slots: [],
    params: [
      { name: 'wave', type: 'choice', choices: ['sine', 'triangle', 'square'] },
      { name: 'rate', type: 'float', min: 0.1, max: 20, scale: 'log', unit: 'Hz' }
    ]
  },
  /* white noise, a seeded buffer of the node index */
  noise: { role: 'source', slots: [], params: [] },
  /* multiplies by gain plus the modulation */
  gain: {
    role: 'processor',
    slots: ['input', 'gainMod'],
    params: [{ name: 'gain', type: 'float', min: 0, max: 1.5, scale: 'linear' }]
  },
  /* envelope times in s, key down for the gate, then the release */
  adsr: {
    role: 'processor',
    slots: ['input'],
    params: [
      { name: 'attack', type: 'float', min: 0.002, max: 0.3, scale: 'log', unit: 's' },
      { name: 'decay', type: 'float', min: 0.01, max: 0.5, scale: 'log', unit: 's' },
      { name: 'sustain', type: 'float', min: 0, max: 1, scale: 'linear' },
      { name: 'release', type: 'float', min: 0.01, max: 0.4, scale: 'log', unit: 's' }
    ]
  },
  /* biquad, cutoff = ratio times the note, q in dB for lowpass and highpass, linear for bandpass */
  filter: {
    role: 'processor',
    slots: ['input', 'freqMod'],
    params: [
      { name: 'type', type: 'choice', choices: FILTERS },
      { name: 'ratio', type: 'float', min: 0.25, max: 32, scale: 'log' },
      { name: 'q', type: 'float', min: 0.5, max: 10, scale: 'log' }
    ]
  },
  /* soft clip tanh(k x + 0.3) - tanh(0.3) with k = 1 + 7 drive, oversample 2x */
  shaper: {
    role: 'processor',
    slots: ['input'],
    params: [{ name: 'drive', type: 'float', min: 0, max: 1, scale: 'linear' }]
  },
  /* feedback delay, time at least one render quantum so the loop is legal */
  delay: {
    role: 'processor',
    slots: ['input'],
    params: [
      { name: 'time', type: 'float', min: 0.01, max: 0.25, scale: 'log', unit: 's' },
      { name: 'feedback', type: 'float', min: 0, max: 0.85, scale: 'linear' },
      { name: 'mix', type: 'float', min: 0, max: 1, scale: 'linear' }
    ]
  },
  /* the last node of a graph, the only one, the sum of its inputs is the sound (renderers normalise the peak) */
  out: { role: 'processor', slots: ['input'], params: [] }
};

export const TYPES = Object.keys(blocks);

/* defaults at the middle of every range, a choice at its first entry */
export function defaults(type) {
  const v = {};

  for(const p of blocks[type].params) v[p.name] = p.type == 'choice' ? p.choices[0] : p.scale == 'log' ? p.min * Math.pow(p.max / p.min, 0.5) : (p.min + p.max) / 2;

  return v;
}
