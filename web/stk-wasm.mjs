/*
 * stk-wasm.mjs - the 'stk' module of qjsm for a page: the real STK bindings from the wasm build of qjs-sound.
 *
 * An import map points the bare name 'stk' here, so nn/synths/stkpatch.js and beethree.js run unchanged. The
 * build is /qjs-sound/build/wasm/em-sound.js (qjs-sound built with -DBUILD_WASM=ON -DWASM_MODULES=ON); the
 * server (web/serve.mjs) serves the checkout at /qjs-sound/. Top-level await: the import settles once the wasm
 * is up, and everything after that is synchronous.
 *
 * loadWasm() of the lab switches off copying JS typed arrays into the C side before each call (qjsMirrorIn(false)),
 * so a renderer must not write into a StkFrames buffer and then pass it to C: it reads zeros, and with the copy on
 * every call rescans every live buffer (45 s per note). The renderers feed filters and effects one sample at a
 * time instead.
 */
import { loadWasm } from '/qjs-sound/lab/web-modules.js';

const w = await loadWasm(new URL(globalThis.QJS_SOUND_WASM ?? '/qjs-sound/build/wasm/em-sound.js', location.href).href);

if(!w.stk) throw new Error('the wasm build has no stk module: build qjs-sound with -DWASM_MODULES=ON');

w.stk.Stk.setRawwavePath(w.rawwavePath);

export const { Stk, StkFrames, BlitSaw, BlitSquare, SineWave, Noise, ADSR, BiQuad, Echo, JCRev, BeeThree } = w.stk;
