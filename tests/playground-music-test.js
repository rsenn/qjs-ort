// playground-music-test.js - the music tasks of the ort-playground server over a real WebSocket.
//
//   qjsm lab/playground/server.js --port 18781 --local &      (needs the MIDI model in models/ for compose, out/synth-params.nnw for match)
//   qjsm tests/playground-music-test.js ws://127.0.0.1:18781/
//
// A task the server does not offer is skipped, not failed.
import fs from 'fs';
import * as std from 'std';

const url = process.argv[2] || 'ws://127.0.0.1:18781/';
let failed = 0;
const check = (name, ok) => {
  console.log(ok ? 'ok  ' : 'FAIL', name);
  if(!ok) failed++;
};

const ws = new WebSocket(url);
ws.binaryType = 'arraybuffer';

const waiting = new Map();
const files = [];
let nextId = 1;

ws.addEventListener('message', e => {
  if(typeof e.data == 'string') {
    const m = JSON.parse(e.data);
    const w = waiting.get(m.id) || waiting.get(0);

    if(!w) return;

    w.all.push({ ...m, at: Date.now() });

    if(m.done || m.hits || m.models || m.tasks || (m.error && !m.model)) w.resolve();
  } else {
    const n = new DataView(e.data).getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(e.data, 4, n)));

    files.push({ ...head, bytes: new Uint8Array(e.data, 4 + n) });
  }
});

const opened = new Promise((res, rej) => {
  ws.addEventListener('open', res);
  ws.addEventListener('error', () => rej(new Error('cannot connect to ' + url)));
});

function ask(msg, file) {
  const id = nextId++;

  return new Promise(resolve => {
    const w = { all: [], resolve };

    waiting.set(id, w);

    if(!file && !msg.task) return ws.send(JSON.stringify({ id, ...msg }));

    file = file || new Uint8Array(0);

    const head = new TextEncoder().encode(JSON.stringify({ id, ...msg }));
    const out = new Uint8Array(4 + head.length + file.length);

    new DataView(out.buffer).setUint32(0, head.length, true);
    out.set(head, 4);
    out.set(file, 4 + head.length);
    ws.send(out.buffer);
  }).then(() => ({ id, all: waiting.get(id).all, last: waiting.get(id).all.at(-1) }));
}

/* bytes of a file (fs.readFileSync gives text here) */
const readFile = path => {
  const f = std.open(path, 'rb');

  f.seek(0, std.SEEK_END);

  const n = f.tell();
  const buf = new ArrayBuffer(n);

  f.seek(0, std.SEEK_SET);
  f.read(buf, 0, n);
  f.close();

  return new Uint8Array(buf);
};

await opened;

const { last: t } = await ask({ op: 'tasks' });
const keys = t.tasks.map(x => x.key);
const modelsMsg = (await ask({ op: 'models' })).last;
const modelKey = task => modelsMsg.models.find(m => m.kinds.includes(task))?.key;

check('the picture and sound tasks are still offered', ['classify', 'segment', 'tag'].every(k => keys.includes(k)));

/* a note to match: the target of the Case 4 demo, made by `.demo 4` */
if(keys.includes('match') && fs.existsSync('out/demo/case4-target.wav')) {
  const key = modelKey('match');
  const r = await ask({ task: 'match', models: [key], options: {} }, readFile('out/demo/case4-target.wav'));
  const res = r.all.find(m => m.result)?.result;

  check('match: a result with the parameters', res && res.kind == 'synth' && res.params.length == 18);
  check('match: the pitch is found (note 65)', res && res.midi == 65);
  check('match: the distance is a small number of dB', res && res.distance > 0 && res.distance < 6);
  check('match: the rendering comes back as a wav', files.some(f => f.id == r.id && f.kind == 'audio' && String.fromCharCode(...f.bytes.subarray(0, 4)) == 'RIFF'));

  const bad = await ask({ task: 'match', models: [key], options: {} }, new TextEncoder().encode('not audio at all'));

  check('match: a file that is no sound is refused', bad.all.some(m => m.error));
} else console.log('skip match (task not offered or no out/demo/case4-target.wav)');

if(keys.includes('compose')) {
  const key = modelKey('compose');
  const t0 = Date.now();
  const r = await ask({ task: 'compose', models: [key], options: { events: 12, patches: [0], seed: 1 } });
  const res = r.all.find(m => m.result)?.result;
  const progress = r.all.filter(m => m.detail);

  check('compose: a result with notes', res && res.kind == 'music' && res.notes > 0 && res.events == 12);
  check('compose: progress arrives while it runs, not at the end', progress.length >= 3 && progress[0].at < r.all.at(-1).at - 500);
  check('compose: a wav and a midi file come back', ['audio', 'midi'].every(k => files.some(f => f.id == r.id && f.kind == k && f.bytes.length > 100)));
  check('compose: the midi file is a MIDI file', String.fromCharCode(...files.find(f => f.id == r.id && f.kind == 'midi').bytes.subarray(0, 4)) == 'MThd');

  /* the options are clamped: a thousand events become the server's limit */
  const lim = t.limits.maxEvents;

  check('compose: the server states its event limit', lim > 0 && lim <= 256);

  const cont = await ask({ task: 'compose', models: [key], options: { events: 8 } }, readFile(`out/midi-model/example.mid`));

  check('compose: continues an uploaded MIDI file', cont.all.some(m => m.result && m.result.fromFile));

  const forged = new Uint8Array([0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 1, 0xe0, 0x4d, 0x54, 0x72, 0x6b, 0xff, 0xff, 0xff, 0xff, 1, 2, 3]);
  const tf = Date.now();
  const f = await ask({ task: 'compose', models: [key], options: { events: 8 } }, forged);

  check('compose: a forged MIDI length is handled fast', Date.now() - tf < 5000 && f.all.some(m => m.done || m.error));

  const junk = await ask({ task: 'compose', models: [key], options: {} }, new TextEncoder().encode('this is not midi'));

  check('compose: a file that is no MIDI is refused', junk.all.some(m => m.error));
  console.log(`compose took ${Date.now() - t0} ms in all`);
} else console.log('skip compose (task not offered)');

ws.close();
console.log(failed ? `${failed} failed` : 'all passed');
process.exit(failed ? 1 : 0);
