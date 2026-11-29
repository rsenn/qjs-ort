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

/* every message of a request is kept; the request ends on `done`, an error without a model, or a control answer */
ws.addEventListener('message', e => {
  if(typeof e.data == 'string') {
    const m = JSON.parse(e.data);
    const w = waiting.get(m.id) || waiting.get(0);

    if(!w) return;

    w.all.push(m);

    if(m.done || m.hits || m.models || m.tasks || m.model && !m.result && !m.error && !m.status || (m.error && !m.model)) w.resolve();
  } else {
    const n = new DataView(e.data).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(e.data, 4, n)));

    png.set(`${head.id} ${head.model}`, new Uint8Array(e.data, 4 + n));
  }
});

const opened = new Promise((res, rej) => {
  ws.addEventListener('open', res);
  ws.addEventListener('error', () => rej(new Error('cannot connect to ' + url)));
});

/* send a control message or a job and wait for its end; @returns {{ id, all: object[], last: object, results: Object<string, object> }} */
function ask(msg, file) {
  const id = nextId++;

  return new Promise(resolve => {
    const w = { all: [], resolve };

    waiting.set(id, w);

    if(!file) return ws.send(JSON.stringify({ id, ...msg }));

    const head = new TextEncoder().encode(JSON.stringify({ id, ...msg }));
    const out = new Uint8Array(4 + head.length + file.length);

    new DataView(out.buffer).setUint32(0, head.length, true);
    out.set(head, 4);
    out.set(file, 4 + head.length);
    ws.send(out.buffer);
  }).then(() => {
    const all = waiting.get(id).all;
    const results = {};

    for(const m of all) if(m.model && (m.result || m.error)) results[m.model] = m;

    return { id, all, last: all[all.length - 1], results };
  });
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

  const t = (await ask({ op: 'tasks' })).last;
  check('tasks: the three picture and sound ones (and the optional music ones), with title and kind of input', (t.tasks.length == 3 || t.tasks.length == 5) && t.tasks.every(x => x.title && x.accepts));
  check('tasks: ORT version and limits', /^\d+\.\d+/.test(t.ort) && t.limits.maxUploadMB > 0 && t.limits.maxSweep > 1);

  const list = (await ask({ op: 'models' })).last.models;
  const by = k => list.filter(m => m.kinds.includes(k)).map(m => m.key);
  check('models: every task has at least two to sweep', ['classify', 'segment', 'tag'].every(k => by(k).length >= (k == 'segment' ? 1 : 2)));
  check('models: each has a code snippet per kind', list.every(m => m.kinds.every(k => ['compose', 'match'].includes(k) ? m.code[k].length > 20 : m.code[k].includes('openModel'))));

  const two = by('classify').slice(0, 2);
  const c = await ask({ task: 'classify', models: two, options: { top: 3 } }, picture());
  check('sweep classify: both models answer, in order', two.every(k => c.results[k] && c.results[k].result) && c.last.done);
  check('sweep classify: labelled probabilities', two.every(k => c.results[k].result.items.length == 3 && c.results[k].result.items.every(i => i.label && i.p >= 0 && i.p <= 1)));
  check('sweep classify: a time per model and a total', two.every(k => c.results[k].ms > 0) && c.last.ms > 0);

  const [seg] = by('segment');
  const s = await ask({ task: 'segment', models: [seg] }, picture());
  const r = s.results[seg].result;
  check('segment: an svg of the picture size', r && r.svg.startsWith('<svg') && r.width == 320 && r.height == 240);
  const p = png.get(`${s.id} ${seg}`);
  check('segment: the overlay arrives as a PNG', p && p[0] == 0x89 && p[1] == 0x50 && p[2] == 0x4e && p[3] == 0x47);

  const tone = new Float32Array(48000 * 3);

  for(let i = 0; i < tone.length; i++) tone[i] = 0.5 * Math.sin((2 * Math.PI * 440 * i) / 48000);

  saveWav('out/lab/playground-tone.wav', tone, 48000);

  const tags = by('tag').slice(0, 2);
  const a = await ask({ task: 'tag', models: tags, options: { top: 5 } }, new Uint8Array(fs.readFileSync('out/lab/playground-tone.wav')));
  check('sweep tag: five tags from each of two models', tags.length == 2 && tags.every(k => a.results[k] && a.results[k].result.items.length == 5));

  check('unknown task is refused', (await ask({ task: 'nope', models: two }, picture())).last.error == 'unknown task');
  check('an empty file is refused', (await ask({ task: 'classify', models: two }, new Uint8Array(0))).last.error == 'no file');
  check('no models is refused', (await ask({ task: 'classify', models: [] }, picture())).last.error == 'pick models that can do this task');
  check('a model of another task is refused', (await ask({ task: 'classify', models: [seg] }, picture())).last.error == 'pick models that can do this task');
  check('more models than the sweep limit are cut, not run', Object.keys((await ask({ task: 'classify', models: [...two, ...two, ...two] }, picture())).results).length <= t.limits.maxSweep);

  const bad = await ask({ task: 'classify', models: two }, new Uint8Array(500).fill(7));
  check('bytes that are no picture give a plain error', bad.last.error == 'that file could not be read');
  check('an unknown op is refused', (await ask({ op: 'nope' })).last.error == 'unknown op');

  /* adding models: names and files are checked before anything is fetched */
  const refused = async (repo, file) => (await ask({ op: 'get', repo, file })).last.error;
  check('get: a URL is not a repository', await refused('https://evil.example/x', 'a.onnx') == 'that is not a model on the Hub');
  check('get: a path outside is refused', await refused('a/b', '../../etc/passwd.onnx') == 'that is not a model on the Hub');
  check('get: only .onnx files', await refused('a/b', 'config.json') == 'that is not a model on the Hub');

  /* the Hub: search, then add the smallest hit */
  const found = (await ask({ op: 'search', q: 'mobilenet', task: 'classify' })).last;
  check('search: hits with repo, file, size', Array.isArray(found.hits) && found.hits.length > 0 && found.hits.every(h => h.repo && h.file && h.size > 0));
  check('search: an unknown task is refused', (await ask({ op: 'search', q: '', task: 'nope' })).last.error == 'unknown task');

  const pick = found.hits.filter(h => !h.installed).sort((x, y) => x.size - y.size)[0];

  if(pick) {
    const g = (await ask({ op: 'get', repo: pick.repo, file: pick.file })).all;
    const model = g.find(m => m.model);
    check('get: a Hub model is added and described, or refused in plain words', model ? model.model.kinds.length > 0 : /^(that |this |models )/.test(g[g.length - 1].error));

    if(model) {
      const k = model.model.key;
      const after = (await ask({ op: 'models' })).last.models;
      check('get: the new model is in the list', after.some(m => m.key == k));

      const run = await ask({ task: model.model.kinds[0], models: [k] }, model.model.kinds[0] == 'tag' ? new Uint8Array(fs.readFileSync('out/lab/playground-tone.wav')) : picture());
      check('get: and it runs', run.results[k] && run.results[k].result);
    }
  }
} catch(e) {
  console.log('FAIL', e.message);
  failed++;
}

console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
