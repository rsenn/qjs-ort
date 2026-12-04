/*
 * match-core.js - the parts of matching a recording that run anywhere (qjsm, node, a page): cut a note out of a
 * recording, then predict, search, render and measure with any model and any renderer of the spec.
 *
 *   const note = cutNote(mono, spec);                                  // first sound, trimmed or padded to the protocol
 *   const r = await matchNoteAsync(model, note, midi, { refine: 200 }); // { labels, values, audio, distance, guess }
 *
 * nn/synths/match.js adds the qjsm-only parts (aubio pitch, the synchronous stkpatch path) and re-exports these.
 */
import { denormalize } from './params.js';
import { refineAsync as searchAsync } from './refine.js';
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
