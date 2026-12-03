/* session-create-test.js - Session.create() returns a Promise of a Session */

import { Session, Tensor } from 'ort';

/* the 85 byte Add model: inputs a and b, float32[3], output c */
const ADD3 = Uint8Array.from([8, 8, 58, 77, 10, 19, 10, 1, 97, 10, 1, 98, 18, 1, 99, 26, 3, 97, 100, 100, 34, 3, 65, 100, 100, 18, 3, 18, 1, 103, 90, 15, 10, 1, 97, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 3, 90, 15, 10, 1, 98, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 3, 98, 15, 10, 1, 99, 18, 10, 10, 8, 8, 1, 18, 4, 10, 2, 8, 3, 66, 2, 16, 13]);
let failed = 0;

function check(name, ok) {
  console.log((ok ? 'ok   ' : 'FAIL ') + name);
  if(!ok) failed++;
}

async function rejects(name, type, fn) {
  try {
    await fn();
    check(name, false);
  } catch(e) {
    check(name, e instanceof type);
  }
}

const p = Session.create(ADD3);
check('returns a Promise', p instanceof Promise);

const s = await p;
check('resolves to a Session', s instanceof Session && Object.prototype.toString.call(s) === '[object Session]');
check('inputNames', s.inputNames.join() === 'a,b');

const a = new Tensor('float32', new Float32Array([1, 2, 3]), [3]);
const out = await s.run({ a, b: a });
check('run works on the created session', [...out.c.data].join() === '2,4,6');
s.release();

const o = await Session.create(ADD3, { graphOptimization: 'all', intraOpThreads: 1 });
check('options are passed', o.outputNames.join() === 'c');
o.release();

await rejects('no argument rejects with TypeError', TypeError, () => Session.create());
await rejects('number rejects with TypeError', TypeError, () => Session.create(42));
await rejects('bad option rejects with RangeError', RangeError, () => Session.create(ADD3, { intraOpThreads: -1 }));
await rejects('bad model rejects with Error', Error, () => Session.create(new Uint8Array(11)));

const { create } = Session;
const d = await create(ADD3);
check('detached create works', d instanceof Session);
d.release();

class Sub extends Session {}
check('subclass create gives a Sub', (await Sub.create(ADD3)) instanceof Sub);

console.log(failed ? failed + ' FAILED' : 'all passed');
