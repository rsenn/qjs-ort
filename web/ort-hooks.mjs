/* node resolve hook: the bare name 'ort' is web/ort-web.mjs, as the import map of a page does it */
const shim = new URL('./ort-web.mjs', import.meta.url).href;

export async function resolve(specifier, context, next) {
  if(specifier === 'ort') return { url: shim, shortCircuit: true };

  return next(specifier, context);
}
