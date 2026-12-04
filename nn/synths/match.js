/*
 * match.js - the core of tools/match-synth.js as functions: a sound in, synth parameters and a rendering out.
 * Shared by that tool and the playground server. Quickjs only (stk for the rendering, aubio for the pitch).
 *
 *   const note = cutNote(mono, model.spec);                      // first sound, trimmed or padded to the protocol
 *   const midi = detectMidi(note, model.spec);                   // -1 when there is no pitch
 *   const r = matchNote(model, note, midi, { refine: 0 });       // { labels, values, audio, distance, guess }
 */
import { AubioPitch } from 'aubio';
import { render } from './stkpatch.js';
import { denormalize } from './params.js';
import { refine as search, refineAsync as searchAsync } from './refine.js';
import { loadRenderer } from './synth.js';
import { logMel, melFilterbank } from '../features.js';

/* Cut a recording at the first sound (a few ms before it) and trim or pad it to the protocol length.
 * @param {Float32Array} full  mono, at spec.sampleRate
 * @param {object} spec  the model's synth spec (sampleRate, protocol)
 * @returns {Float32Array|null}  null when the recording is silent */
export function cutNote(full, spec) {
  const sr = spec.sampleRate;
  const N = Math.round(spec.protocol.duration * sr);
  let peak = 0;
  let start = 0;

  for(const x of full) peak = Math.max(peak, Math.abs(x));

  if(peak == 0) return null;

  while(start < full.length && Math.abs(full[start]) < peak * 0.01) start++;

  start = Math.max(0, start - Math.round(0.005 * sr));

  const note = new Float32Array(N);

  note.set(full.subarray(start, start + N));

  return note;
}

/* The note's pitch: median of the confident frames inside the gate.
 * @returns {number}  MIDI note, -1 when none was found */
export function detectMidi(x, spec) {
  const sr = spec.sampleRate;
  const hop = 512;
  const p = new AubioPitch('yinfft', 2048, hop, sr);
  const found = [];

  p.setUnit('midi');

  for(let o = 0; o + hop <= Math.round(spec.protocol.gate * sr); o += hop) {
    const [m] = p.process(x.subarray(o, o + hop));

    if(m > 0 && p.confidence > 0.6) found.push(m);
  }

  if(!found.length) return -1;

  found.sort((a, b) => a - b);

  return Math.round(found[found.length >> 1]);
}

/**
 * Predict the parameters of a note, optionally search around them, render and measure.
 * @param {SynthParams} model
 * @param {Float32Array} note  from cutNote
 * @param {number} midi
 * @param {{refine?: number}} [o]  refine: renders of the CMA-ES search, 0 (default) for the model's guess alone
 * @returns {{labels: Float32Array, values: object, audio: Float32Array, distance: number, guess: number}}
 *   distance is the log-mel distance in dB of the result, guess that of the model's own guess */
export function matchNote(model, note, midi, o = {}) {
  const { spec, features: cfg } = model;
  const fb = melFilterbank(cfg);
  const targetMel = logMel(note, cfg, fb).data;
  const distance = m => {
    let d = 0;

    for(let i = 0; i < m.length; i++) d += Math.abs(m[i] - targetMel[i]);

    return d / m.length;
  };
  const renderLabels = l => render(denormalize(spec, l), midi, spec);
  let labels = model.predict(targetMel, midi);
  const guess = distance(logMel(renderLabels(labels), cfg, fb).data);

  if(o.refine) {
    /* a patch that blows up (non-finite sample) is simply a bad candidate */
    const evaluate = l => {
      try {
        return distance(logMel(renderLabels(l), cfg, fb).data);
      } catch(e) {
        return 1e3;
      }
    };

    labels = search({ spec, start: labels, evaluate, evals: o.refine, onGeneration: o.onGeneration }).labels;
  }

  const audio = renderLabels(labels);

  return { labels, values: denormalize(spec, labels), audio, distance: distance(logMel(audio, cfg, fb).data), guess };
}

/**
 * matchNote for any renderer of the spec (spec.renderer, see synth.js), which may be asynchronous, and any model
 * whose predict() may return a Promise (SynthParams, SynthParamsOrt).
 * @param {{refine?: number, render?: function}} [o]  render: replaces the renderer named by the spec
 * @returns {Promise<{labels, values, audio, distance, guess}>} */
export async function matchNoteAsync(model, note, midi, o = {}) {
  const { spec, features: cfg } = model;
  const render = o.render ?? (await loadRenderer(spec));
  const fb = melFilterbank(cfg);
  const targetMel = logMel(note, cfg, fb).data;
  const distance = m => {
    let d = 0;

    for(let i = 0; i < m.length; i++) d += Math.abs(m[i] - targetMel[i]);

    return d / m.length;
  };
  const renderLabels = async l => render(denormalize(spec, l), midi, spec);
  let labels = await model.predict(targetMel, midi);
  const guess = distance(logMel(await renderLabels(labels), cfg, fb).data);

  if(o.refine) {
    /* a patch that blows up (non-finite sample) is simply a bad candidate */
    const evaluate = async l => {
      try {
        return distance(logMel(await renderLabels(l), cfg, fb).data);
      } catch(e) {
        return 1e3;
      }
    };

    labels = (await searchAsync({ spec, start: labels, evaluate, evals: o.refine, onGeneration: o.onGeneration })).labels;
  }

  const audio = await renderLabels(labels);

  return { labels, values: denormalize(spec, labels), audio, distance: distance(logMel(audio, cfg, fb).data), guess };
}
