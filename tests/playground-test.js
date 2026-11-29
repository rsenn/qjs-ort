// playground-test.js - the ort-playground server over a real WebSocket.
// Large uploads are in playground-limits.mjs (run by node): the qjsm WebSocket client
// does not get a message of more than about 1 MB out, see BUGS.
//
//   qjsm lab/playground/server.js --port 18780 --local &      (waits for "model ready")
//   qjsm tests/playground-test.js ws://127.0.0.1:18780/

import * as cv from 'opencv';
import fs from 'fs';
import { saveWav } from '../lab/audio.js';

const url = process.argv[2] || 'ws://127.0.0.1:18780/';
let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

const ws = new WebSocket(url);
ws.binaryType = 'arraybuffer';

const waiting = new Map();
const png = new Map();
let nextId = 1;

ws.addEventListener('message', e => {
  if(typeof e.data == 'string') {
    const m = JSON.parse(e.data);
    const w = waiting.get(m.id) || waiting.get(0);

    if(w && (m.result || m.error || m.tasks)) w(m);
  } else {
    const n = new DataView(e.data).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(e.data, 4, n)));

    png.set(head.id, new Uint8Array(e.data, 4 + n));
  }
});

const opened = new Promise((res, rej) => {
  ws.addEventListener('open', res);
  ws.addEventListener('error', () => rej(new Error('cannot connect to ' + url)));
});

/* send a control message or a job and wait for its end */
function ask(msg, file) {
  const id = nextId++;

  return new Promise(resolve => {
    waiting.set(id, resolve);

    if(!file) return ws.send(JSON.stringify({ id, ...msg }));

    const head = new TextEncoder().encode(JSON.stringify({ id, ...msg }));
    const out = new Uint8Array(4 + head.length + file.length);

    new DataView(out.buffer).setUint32(0, head.length, true);
    out.set(head, 4);
    out.set(file, 4 + head.length);
    ws.send(out.buffer);
  }).then(m => ({ ...m, id }));
}

/* a PNG of a bright disc on dark, as the browser would upload a picture */
function picture() {
  const m = new cv.Mat(240, 320, cv.CV_8UC3);

  m.setTo(new cv.Scalar(30, 30, 30));
  cv.circle(m, new cv.Point(160, 120), 70, new cv.Scalar(60, 200, 255), -1);

  return new Uint8Array(cv.imencode('.png', m));
}

try {
  await opened;

  const t = await ask({ op: 'tasks' });
  check('tasks: three, with a code template each', t.tasks.length == 3 && t.tasks.every(x => x.title && x.code.includes('openModel')));
  check('tasks: ORT version and upload limit', /^\d+\.\d+/.test(t.ort) && t.limits.maxUploadMB > 0);

  const c = await ask({ task: 'classify', options: { top: 3 } }, picture());
  check('classify: three labelled probabilities', c.result && c.result.items.length == 3 && c.result.items.every(i => i.label && i.p >= 0 && i.p <= 1));
  check('classify: reports the time', c.ms > 0);

  const s = await ask({ task: 'segment' }, picture());
  check('segment: an svg of the picture size', s.result && s.result.svg.startsWith('<svg') && s.result.width == 320 && s.result.height == 240);
  const p = png.get(s.id);
  check('segment: the overlay arrives as a PNG', p && p[0] == 0x89 && p[1] == 0x50 && p[2] == 0x4e && p[3] == 0x47);

  const tone = new Float32Array(48000 * 3);

  for(let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48000);

  saveWav('out/lab/playground-tone.wav', tone, 48000);

  const a = await ask({ task: 'tag', options: { top: 5 } }, new Uint8Array(fs.readFileSync('out/lab/playground-tone.wav')));
  check('tag: five tags from a wav', a.result && a.result.items.length == 5);

  check('unknown task is refused', (await ask({ task: 'nope' }, picture())).error == 'unknown task');
  check('an empty file is refused', (await ask({ task: 'classify' }, new Uint8Array(0))).error == 'no file');
  check('bytes that are no picture give a plain error', (await ask({ task: 'classify' }, new Uint8Array(500).fill(7))).error == 'that file could not be read');
  check('an unknown op is refused', (await ask({ op: 'nope' })).error == 'unknown op');
} catch(e) {
  console.log('FAIL', e.message);
  failed++;
}

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
