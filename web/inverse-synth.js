/*
 * inverse-synth.js - the inverse synth model in a page: a sound in, the parameters of a synth out.
 *
 * Needs an import map for 'ort' (web/ort-web.mjs), 'onnxruntime-web' and 'stk' (web/stk-wasm.mjs), as
 * web/inverse-synth.html has; the page is served by web/serve.mjs. Everything here is also what the self-test
 * (?selftest) runs.
 *
 *   const m = await loadModel(entry);                       // entry of web/inverse-synth.json "models"
 *   const note = await noteFromFile(file, m.spec, { peak: -9 });
 *   const r = await matchNoteAsync(m.model, note.samples, note.midi, { refine: 100 });
 *   preset(m.spec, note.midi, r.values)                      // what to save
 */
import { SynthParamsOrt } from '../nn/models/synth-params-ort.js';
import { cutNote, matchNoteAsync } from '../nn/synths/match-core.js';
import { estimateMidi } from '../nn/pitch.js';
import { loadRenderer } from '../nn/synths/synth.js';
import { denormalize, sampleLabels, rng } from '../nn/synths/params.js';

export { matchNoteAsync };

/*
 * A budget of renders per page, a guard against a wasm heap that cannot grow. The qjs-sound build of 2026-12-04 ran out
 * after 197 to 338 renders (fixed 64 MB heap, a dropped Echo or JCRev freed only when the host GC ran); since the
 * rebuild with ALLOW_MEMORY_GROWTH=1 and the leak fix (qjs-sound-2) 400 renders pass, 1500 on their side. A search
 * turns a failing render into a bad score, so without a guard a dead heap looked like "no improvement".
 */
const RENDER_LIMIT = 1000;
let rendersUsed = 0;

export const rendersLeft = () => RENDER_LIMIT - rendersUsed;

const counted = render => async (...a) => {
  if(rendersUsed >= RENDER_LIMIT) throw new Error('render budget used up: reload the page');

  rendersUsed++;

  try {
    return await render(...a);
  } catch(e) {
    console.log(`render ${rendersUsed} failed: ${String(e.message).slice(0, 60)}`);
    throw e;
  }
};

const json = async url => {
  const r = await fetch(url);

  if(!r.ok) throw new Error(`${url}: ${r.status}`);

  return r.json();
};

/* the model of a list entry: the session on onnxruntime-web, its spec and the renderer of the spec */
export async function loadModel(entry) {
  const [meta, bytes] = await Promise.all([json(entry.meta), fetch(entry.onnx).then(r => r.arrayBuffer())]);
  const model = await SynthParamsOrt.load(new Uint8Array(bytes), meta);

  return { model, spec: meta.spec, render: counted(await loadRenderer(meta.spec)) };
}

/* the spec of a list entry without a model, to audition the synth */
export async function loadSpec(entry) {
  const spec = await json(entry.spec);

  return { model: null, spec, render: counted(await loadRenderer(spec)) };
}

/* a random patch of the spec, rendered; seed picks it */
export async function randomPatch(m, seed = 1) {
  const r = rng(seed), { midiMin, midiMax } = m.spec.protocol;
  const labels = sampleLabels(m.spec, r);
  const midi = midiMin + Math.floor(r() * (midiMax - midiMin + 1));
  const values = denormalize(m.spec, labels);

  return { labels, values, midi, audio: await m.render(values, midi, m.spec) };
}

/* decode an audio file, mix to mono, resample to the spec's rate, cut at the first sound */
export async function noteFromFile(file, spec, { peak = null, midi = null } = {}) {
  const ctx = new AudioContext();
  const buf = await ctx.decodeAudioData(await file.arrayBuffer());

  await ctx.close();

  const sr = spec.sampleRate, len = Math.max(1, Math.round(buf.duration * sr));
  const off = new OfflineAudioContext(1, len, sr), src = off.createBufferSource();

  src.buffer = buf;
  src.connect(off.destination);
  src.start();

  const mono = (await off.startRendering()).getChannelData(0);
  const samples = cutNote(mono, spec);

  if(!samples) throw new Error('the recording is silent');

  if(peak !== null) {
    let pk = 0;

    for(const x of samples) pk = Math.max(pk, Math.abs(x));

    const g = Math.pow(10, peak / 20) / pk;

    for(let i = 0; i < samples.length; i++) samples[i] *= g;
  }

  return { samples, midi: midi ?? estimateMidi(samples, sr) };
}

/* the result as a preset: what a designer saves and a synth loads */
export function preset(spec, midi, values) {
  return { synth: spec.name, source: spec.source ?? null, midi: Math.round(midi), params: values };
}

/* play a Float32Array at the spec's rate */
export function play(samples, sr) {
  const ctx = new AudioContext({ sampleRate: sr }), b = ctx.createBuffer(1, samples.length, sr);

  b.copyToChannel(samples, 0);

  const s = ctx.createBufferSource();

  s.buffer = b;
  s.connect(ctx.destination);
  s.start();
  s.onended = () => ctx.close();
}

/*
 * the self-test. With a model: render a random patch, predict its parameters from the audio, search around the guess
 * and report the distances. Without one (a synth that is not trained yet): render the patch twice and check that the
 * result is finite, not silent and the same both times (to 1e-5 of the peak). checksum is the sum of |x| of the first render, to compare
 * with a native run (qjsm renders the same patch of the same seed).
 */
export async function selftest(m, { refine = 24, seed = 5 } = {}) {
  const t = await randomPatch(m, seed);
  const checksum = t.audio.reduce((s, x) => s + Math.abs(x), 0);

  if(!m.model) {
    const again = await m.render(t.values, t.midi, m.spec);
    let peak = 0, maxDiff = 0;

    if(again.length != t.audio.length) throw new Error('two renders of one patch differ in length');

    for(let i = 0; i < t.audio.length; i++) {
      if(!Number.isFinite(t.audio[i])) throw new Error(`non-finite sample at ${i}`);

      peak = Math.max(peak, Math.abs(t.audio[i]));
      maxDiff = Math.max(maxDiff, Math.abs(again[i] - t.audio[i]));
    }

    if(!(peak > 1e-4)) throw new Error('the render is silent');
    /* labsound and STK repeat exactly; the browser's own OfflineAudioContext only to about 5e-7 */
    if(maxDiff > 1e-5 * peak) throw new Error(`two renders of one patch differ by ${maxDiff} (peak ${peak})`);

    return { synth: m.spec.name, midi: t.midi, samples: t.audio.length, checksum, peak, maxDiff };
  }

  const r = await matchNoteAsync(m.model, t.audio, t.midi, { refine: Math.min(refine, rendersLeft() - 2), render: m.render });

  return { synth: m.spec.name, midi: t.midi, samples: t.audio.length, checksum, guess: r.guess, distance: r.distance };
}
