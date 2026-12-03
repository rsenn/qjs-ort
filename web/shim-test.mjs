/*
 * shim-test.mjs - tests for ort-web.mjs, run with node: node shim-test.mjs
 *
 * the model is a 85 byte Add of two float32[3] inputs a and b to c
 */

import { Session, Tensor, version, providers } from './ort-web.mjs';

const ADD3 = Uint8Array.from(Buffer.from('CAg6TQoTCgFhCgFiEgFjGgNhZGQiA0FkZBIDEgFnWg8KAWESCgoICAESBAoCCANaDwoBYhIKCggIARIECgIIA2IPCgFjEgoKCAgBEgQKAggDQgIQDQ==', 'base64'));
let failed = 0;

function check(name, ok) {
  console.log(`${ok ? 'ok  ' : 'FAIL'} ${name}`);
  if(!ok) failed++;
}

async function throws(name, type, fn) {
  try {
    await fn();
    check(`${name} throws ${type.name}`, false);
  } catch(e) {
    check(`${name} throws ${type.name}`, e instanceof type);
  }
}

check('version is a string', typeof version === 'string');
check('providers has wasm', providers.includes('wasm'));

// Tensor
const t = new Tensor('float32', new Float32Array([1, 2, 3]), [3]);
check('tensor type/dims', t.type === 'float32' && t.dims.join() === '3');
check('tensor dims is a copy', t.dims !== t.dims);
check('tensor tag', Object.prototype.toString.call(t) === '[object Tensor]');
check('scalar tensor', new Tensor('int32', new Int32Array(1), []).dims.length === 0);
check('string tensor copied', (() => { const a = ['x']; const s = new Tensor('string', a, [1]); a[0] = 'y'; return s.data[0] === 'x'; })());

await throws('bad type', TypeError, () => new Tensor('int8', new Int8Array(1), [1]));
await throws('wrong array', TypeError, () => new Tensor('float32', new Float64Array(1), [1]));
await throws('int64 needs BigInt64Array', TypeError, () => new Tensor('int64', new Int32Array(1), [1]));
await throws('dims mismatch', RangeError, () => new Tensor('float32', new Float32Array(2), [3]));
await throws('negative dim', RangeError, () => new Tensor('float32', new Float32Array(0), [-1]));
await throws('NUL in string', TypeError, () => new Tensor('string', ['a\0'], [1]));

// Session
await throws('new Session', TypeError, () => new Session('x'));
await throws('bad source', TypeError, () => Session.create(42));
await throws('unknown provider', Error, () => Session.create(ADD3, { providers: ['cuda'] }));
await throws('bad graphOptimization', TypeError, () => Session.create(ADD3, { graphOptimization: 'x' }));
await throws('bad threads', RangeError, () => Session.create(ADD3, { intraOpThreads: -1 }));
await throws('not a model', Error, () => Session.create(new Uint8Array(11)));

const s = await Session.create(ADD3, { providers: ['cpu'], graphOptimization: 'all', logLevel: 'error', intraOpThreads: 1 });
check('session tag', Object.prototype.toString.call(s) === '[object Session]');
check('inputNames', s.inputNames.join() === 'a,b');
check('outputNames', s.outputNames.join() === 'c');
check('inputs metadata', s.inputs[0].name === 'a' && s.inputs[0].type === 'float32' && s.inputs[0].dims.join() === '3');
check('outputs metadata', s.outputs[0].name === 'c' && s.outputs[0].type === 'float32');

const out = await s.run({ a: t, b: new Tensor('float32', new Float32Array([10, 20, 30]), [3]) });
check('run result', out.c instanceof Tensor && out.c.type === 'float32' && out.c.dims.join() === '3' && [...out.c.data].join() === '11,22,33');
check('run with outputNames', (await s.run({ a: t, b: t }, ['c'])).c.data[2] === 6);

await throws('missing input', TypeError, () => s.run({ a: t }));
await throws('unknown input', TypeError, () => s.run({ a: t, b: t, z: t }));
await throws('non-Tensor input', TypeError, () => s.run({ a: t, b: new Float32Array(3) }));
await throws('unknown output', TypeError, () => s.run({ a: t, b: t }, ['q']));

const bytes = new Uint8Array(ADD3.length + 8);
bytes.set(ADD3, 4);
check('typed array view source', (await Session.create(bytes.subarray(4, 4 + ADD3.length))).inputNames.length === 2);
check('ArrayBuffer source', (await Session.create(ADD3.buffer.slice(ADD3.byteOffset, ADD3.byteOffset + ADD3.byteLength))).outputNames[0] === 'c');

s.release();
s.release();
check('names after release', s.inputNames.join() === 'a,b');
await throws('run after release', Error, () => s.run({ a: t, b: t }));
await throws('inputs after release', Error, () => s.inputs);

console.log(failed ? `${failed} FAILED` : 'all passed');
process.exit(failed ? 1 : 0);
