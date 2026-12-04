// stkpatch-determinism-test.js - the STK patch renders the same samples every time
//
//   1. 40 random patches, each rendered twice with a different patch rendered in between: bit-identical, finite, not silent
//   2. the 40 cover every filter type and every effect on and off (else the test says so)
//   3. a fingerprint of 8 patches computed by two separate processes (this script run again with this qjsm):
//      equal, so no uninitialised state or address-dependent value leaks into a render (FreeVerb did)
//
// Run: QUICKJS_MODULE_PATH=<dir of stk.so>;<modules> qjsm tests/stkpatch-determinism-test.js
import * as std from 'std';
import * as os from 'os';
import { loadRenderer } from '../nn/synths/synth.js';
import { sampleLabels, denormalize, rng } from '../nn/synths/params.js';

const spec = JSON.parse(std.loadFile(new URL('../nn/synths/stkpatch.json', import.meta.url).pathname));
const render = await loadRenderer(spec);
const { midiMin, midiMax } = spec.protocol;

/* patch number k: its labels, values and note, all from one seed */
function patch(k) {
  const r = rng(9000 + k), lab = sampleLabels(spec, r), midi = midiMin + Math.floor(r() * (midiMax - midiMin + 1));

  return { v: denormalize(spec, lab), midi };
}

/* FNV-1a over the bits of the samples */
function fingerprint(a) {
  const u = new Uint32Array(a.buffer, a.byteOffset, a.length);
  let h = 0x811c9dc5;

  for(const x of u) h = Math.imul(h ^ x, 0x01000193) >>> 0;

  return h.toString(16).padStart(8, '0');
}

if(scriptArgs.includes('--fingerprint')) {
  const out = [];

  for(let k = 0; k < 8; k++) {
    const { v, midi } = patch(k);

    out.push(fingerprint(await render(v, midi, spec)));
  }

  console.log(out.join(' '));
  std.exit(0);
}

let fails = 0;
const ok = (name, cond, extra = '') => {
  if(!cond) fails++;
  console.log(`${cond ? 'ok  ' : 'FAIL'} ${name} ${extra}`);
};
const N = 40, seen = { filterType: new Set(), echo: [0, 0], reverb: [0, 0], noise: [0, 0], osc2: [0, 0], sub: [0, 0] };
let same = 0, finite = 0, loud = 0, first = null;

for(let k = 0; k < N; k++) {
  const { v, midi } = patch(k), other = patch(k + 100);
  const a = await render(v, midi, spec);

  await render(other.v, other.midi, spec);

  const b = await render(v, midi, spec);

  same += a.length == b.length && a.every((x, i) => x === b[i]) ? 1 : 0;
  finite += a.every(Number.isFinite) ? 1 : 0;
  loud += a.some(x => Math.abs(x) > 1e-4) ? 1 : 0;
  seen.filterType.add(v.filterType);
  seen.echo[v.echoMix > 0 ? 1 : 0]++;
  seen.reverb[v.reverbMix > 0 ? 1 : 0]++;
  seen.noise[v.noiseLevel > 0 ? 1 : 0]++;
  seen.osc2[v.osc2Level > 0 ? 1 : 0]++;
  seen.sub[v.subLevel > 0 ? 1 : 0]++;

  if(k == 0) first = fingerprint(a);
}

ok(`${N} patches render twice with another patch in between: identical`, same == N, `${same}/${N}`);
ok('all finite', finite == N, `${finite}/${N}`);
ok('all audible', loud == N, `${loud}/${N}`);
ok('every filter type seen', seen.filterType.size == 3, [...seen.filterType].join());

for(const k of ['echo', 'reverb', 'noise', 'osc2', 'sub']) ok(`${k} on and off both seen`, seen[k][0] > 0 && seen[k][1] > 0, `off ${seen[k][0]}, on ${seen[k][1]}`);

/* two separate processes: popen runs a shell, so name this qjsm by its real path */
const [self] = os.readlink('/proc/self/exe');
const run = () => {
  const p = std.popen(`${self} ${scriptArgs[0] ?? 'tests/stkpatch-determinism-test.js'} --fingerprint`, 'r');
  const s = p.readAsString().trim();

  p.close();

  return s;
};
const p1 = run(), p2 = run();

ok('fingerprints of 8 patches, process 1 and 2 equal', p1.length > 0 && p1 == p2, p1);
ok('and equal to this process', p1.split(' ')[0] == first, `${first}`);

if(fails) throw new Error(`${fails} failed`);
console.log('ok');
