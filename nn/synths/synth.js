/*
 * synth.js - find the renderer of a synth spec.
 *
 *   const render = await loadRenderer(spec);
 *   const audio = await render(denormalize(spec, labels), midi, spec);
 *
 * The spec names its renderer in "renderer": a module path relative to
 * this directory (default stkpatch.js, for specs stored before the field
 * existed). The module exports render(values, midi, spec), which returns a
 * Float32Array or a Promise of one (a WebAudio renderer is async), so
 * callers await it. Needs dynamic import.
 */

const here = import.meta.url.replace(/^file:\/\//, '');
const dir = here.slice(0, here.lastIndexOf('/') + 1);

export async function loadRenderer(spec) {
  const name = spec.renderer ?? 'stkpatch.js';
  const mod = await import(name.startsWith('/') ? name : dir + name);

  if(typeof mod.render != 'function') throw new TypeError(`renderer '${name}' has no render()`);

  return mod.render;
}
